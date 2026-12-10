"""Per-question accounting of tokens, cost, searches and latency (via a context variable)."""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields


@dataclass
class Meter:
    """Accumulates usage of one question/run, including calls served from cache.

    ``cost_usd`` is what the calls cost when first made (cache hits keep their original cost),
    so per-question cost is the same whether a run is fresh or replayed from cache.
    """

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    embed_tokens: int = 0
    cost_usd: float = 0.0
    search_calls: int = 0
    search_cost_usd: float = 0.0
    fetches: int = 0
    cache_hits: int = 0
    api_seconds: float = 0.0
    by_model: dict[str, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add_llm(self, model: str, usage: dict, cost: float, seconds: float, cached: bool) -> None:
        with self._lock:
            self.llm_calls += 1
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            details = usage.get("completion_tokens_details") or {}
            self.reasoning_tokens += int(details.get("reasoning_tokens") or 0)
            self.cost_usd += cost
            self.api_seconds += seconds
            self.by_model[model] = self.by_model.get(model, 0.0) + cost
            self.cache_hits += int(cached)

    def add_embed(self, tokens: int, cost: float, cached: bool) -> None:
        with self._lock:
            self.embed_tokens += tokens
            self.cost_usd += cost
            self.cache_hits += int(cached)

    def add_search(self, cost: float, seconds: float, cached: bool) -> None:
        with self._lock:
            self.search_calls += 1
            self.search_cost_usd += cost
            self.api_seconds += seconds
            self.cache_hits += int(cached)

    def add_fetch(self, cached: bool) -> None:
        with self._lock:
            self.fetches += 1
            self.cache_hits += int(cached)

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}
        d["by_model"] = dict(d["by_model"])
        d["cost_usd"] = round(d["cost_usd"], 8)
        d["search_cost_usd"] = round(d["search_cost_usd"], 6)
        d["api_seconds"] = round(d["api_seconds"], 3)
        d["by_model"] = {k: round(v, 8) for k, v in d["by_model"].items()}
        return d


_current: contextvars.ContextVar[Meter | None] = contextvars.ContextVar("meter", default=None)


def current() -> Meter:
    """The active meter, or a throwaway one if none is active."""
    m = _current.get()
    return m if m is not None else Meter()


@contextmanager
def metered() -> Iterator[Meter]:
    """Activate a fresh meter for the enclosed block."""
    m = Meter()
    token = _current.set(m)
    try:
        yield m
    finally:
        _current.reset(token)
