"""Provider-agnostic search interface: ``search(query)`` with cache, rate limiting and fallback."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from frugal_dr import meter
from frugal_dr.cache import Cache, make_key
from frugal_dr.config import CACHE_DIR, RATE_LIMITS, SEARCH_PRICES
from frugal_dr.costs import Ledger
from frugal_dr.ratelimit import CircuitBreaker, RateLimiter


class SearchError(RuntimeError):
    """A provider failed (after retries) or returned nothing usable."""


@dataclass
class SearchResult:
    url: str
    title: str = ""
    snippet: str = ""
    published: str | None = None
    source: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SearchResult:
        return cls(**d)


@dataclass
class SearchRequest:
    """What the agent asks for; providers map it to their own API."""

    query: str
    objective: str | None = None
    extra_queries: list[str] = field(default_factory=list)
    max_results: int = 8
    exclude_domains: list[str] = field(default_factory=list)

    def cache_payload(self, provider: str) -> dict[str, Any]:
        d = asdict(self)
        d["provider"] = provider
        return d


class Provider(ABC):
    """A search API. Subclasses implement ``_search`` only."""

    name: str = "base"
    max_retries: int = 3
    retry_wait: float = 30.0

    def __init__(self, timeout: float = 30.0, transport: httpx.BaseTransport | None = None):
        self.http = httpx.Client(timeout=timeout, transport=transport, follow_redirects=True)
        self.limiter = RateLimiter(self.name, RATE_LIMITS.get(self.name, 1.0), CACHE_DIR)
        self.breaker = CircuitBreaker(threshold=3)

    @property
    def available(self) -> bool:
        return True

    @abstractmethod
    def _search(self, req: SearchRequest) -> list[SearchResult]: ...

    def request(self, method: str, url: str, **kw: Any) -> httpx.Response:
        """HTTP with rate limiting and the retry rules shared by all providers.

        429/5xx wait ``Retry-After`` (or ``retry_wait``) seconds; at most ``max_retries`` retries.
        """
        last = ""
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire()
            try:
                r = self.http.request(method, url, **kw)
            except httpx.HTTPError as err:
                last = f"{type(err).__name__}: {err}"
            else:
                if r.status_code == 200:
                    return r
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
                if attempt < self.max_retries:
                    ra = r.headers.get("Retry-After", "")
                    time.sleep(float(ra) if ra.isdigit() else self.retry_wait)
                    continue
            if attempt < self.max_retries:
                time.sleep(min(self.retry_wait, 3.0 * (attempt + 1)))
        raise SearchError(f"{self.name}: {last}")


def _excluded(url: str, domains: list[str]) -> bool:
    host = httpx.URL(url).host.lower() if url.startswith("http") else ""
    return any(host == d or host.endswith("." + d) for d in domains)


class SearchService:
    """``search(request)`` over an ordered list of providers with cache and fallback.

    The first available provider that returns results wins. Each provider has its own rate
    limiter and circuit breaker. Real calls are charged to the ledger; cached calls are free.
    """

    def __init__(self, providers: list[Provider], cache: Cache, ledger: Ledger) -> None:
        self.providers = providers
        self.cache = cache
        self.ledger = ledger

    def search(
        self, req: SearchRequest | str, providers: list[str] | None = None
    ) -> list[SearchResult]:
        """Search with the first working provider (optionally restricted to ``providers``)."""
        if isinstance(req, str):
            req = SearchRequest(query=req)
        errors: list[str] = []
        for p in self.providers:
            if providers is not None and p.name not in providers:
                continue
            if not p.available or p.breaker.open:
                continue
            key = make_key(req.cache_payload(p.name))
            hit = self.cache.get("search", key)
            if hit is not None:
                meter.current().add_search(hit["cost"], hit["seconds"], cached=True)
                return [SearchResult.from_dict(d) for d in hit["results"]]
            price = SEARCH_PRICES.get(p.name, 0.0)
            if price > 0:
                self.ledger.check(p.name)
            t0 = time.monotonic()
            try:
                results = [r for r in p._search(req) if not _excluded(r.url, req.exclude_domains)]
            except SearchError as err:
                p.breaker.record(False)
                errors.append(str(err))
                continue
            seconds = time.monotonic() - t0
            if price > 0:
                self.ledger.record(p.name, "search", price)
            if not results:
                # An empty body counts as a failure (e.g. Ollama's exhausted quota returns 200).
                p.breaker.record(False)
                errors.append(f"{p.name}: empty result")
                meter.current().add_search(price, seconds, cached=False)
                continue
            p.breaker.record(True)
            self.cache.set(
                "search",
                key,
                {"results": [r.to_dict() for r in results], "cost": price, "seconds": seconds},
            )
            meter.current().add_search(price, seconds, cached=False)
            return results
        if errors:
            raise SearchError("; ".join(errors))
        return []
