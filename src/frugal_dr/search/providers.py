"""Concrete search providers: Parallel (web), Ollama web_search (fallback), OpenAlex, Semantic Scholar."""

from __future__ import annotations

import httpx

from frugal_dr.config import env
from frugal_dr.search.base import Provider, SearchError, SearchRequest, SearchResult


class ParallelProvider(Provider):
    """Parallel Search API, ``fast`` mode ($1 per 1,000 requests, <= 10 results)."""

    name = "parallel"
    url = "https://api.parallel.ai/v1/search"
    retry_wait = 5.0

    def __init__(self, api_key: str | None = None, max_chars_total: int = 8000, **kw):
        super().__init__(**kw)
        self.api_key = api_key or env("PARALLEL_API_KEY")
        self.max_chars_total = max_chars_total

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _search(self, req: SearchRequest) -> list[SearchResult]:
        queries = [req.query, *req.extra_queries][:3]
        advanced: dict = {"max_results": min(req.max_results, 10)}
        if req.exclude_domains:
            advanced["source_policy"] = {"exclude_domains": req.exclude_domains}
        body = {
            "mode": "fast",
            "objective": req.objective or req.query,
            "search_queries": queries,
            "max_chars_total": self.max_chars_total,
            "advanced_settings": advanced,
        }
        r = self.request("POST", self.url, json=body, headers={"x-api-key": self.api_key})
        data = r.json()
        return [
            SearchResult(
                url=it["url"],
                title=it.get("title") or "",
                snippet="\n".join(it.get("excerpts") or []),
                published=it.get("publish_date"),
                source=self.name,
            )
            for it in data.get("results", [])
        ]


class OllamaWebProvider(Provider):
    """Ollama ``web_search`` as a free fallback. Empty bodies are treated as failures."""

    name = "ollama"
    url = "https://ollama.com/api/web_search"
    retry_wait = 5.0

    def __init__(self, api_key: str | None = None, **kw):
        super().__init__(**kw)
        self.api_key = api_key or env("OLLAMA_TOKEN")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _search(self, req: SearchRequest) -> list[SearchResult]:
        r = self.request(
            "POST",
            self.url,
            json={"query": req.query, "max_results": min(req.max_results, 10)},
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            items = r.json().get("results") or []
        except ValueError as err:
            raise SearchError("ollama: non-JSON body") from err
        return [
            SearchResult(
                url=it.get("url", ""),
                title=it.get("title") or "",
                snippet=(it.get("content") or "")[:3000],
                source=self.name,
            )
            for it in items
            if it.get("url")
        ]


class OpenAlexProvider(Provider):
    """OpenAlex works search (>= 1 s between requests, never parallel, 10 credits per search).

    Uses ``filter=title_and_abstract.search:`` and a minimal ``select=`` as in the usage guide.
    """

    name = "openalex"
    url = "https://api.openalex.org/works"

    def __init__(self, api_key: str | None = None, mailto: str | None = None, **kw):
        super().__init__(**kw)
        self.api_key = api_key or env("OPENALEX_TOKEN")
        self.mailto = mailto or env("OPENALEX_MAILTO")
        self.remaining: int | None = None

    @property
    def available(self) -> bool:
        return bool(self.api_key) and (self.remaining is None or self.remaining > 50)

    def _search(self, req: SearchRequest) -> list[SearchResult]:
        q = req.query.replace(",", " ").replace(":", " ")
        params = {
            "filter": f"title_and_abstract.search:{q}",
            "per_page": min(req.max_results, 25),
            "select": "id,doi,title,publication_year,abstract_inverted_index,primary_location",
            "api_key": self.api_key,
        }
        if self.mailto:
            params["mailto"] = self.mailto
        r = self.request(
            "GET", self.url, params=params, headers={"User-Agent": "frugal-deep-research/1.0"}
        )
        rem = r.headers.get("X-RateLimit-Remaining")
        if rem and rem.isdigit():
            self.remaining = int(rem)
        out = []
        for w in r.json().get("results", []):
            loc = (w.get("primary_location") or {}).get("landing_page_url")
            url = w.get("doi") or loc or w.get("id")
            if not url:
                continue
            out.append(
                SearchResult(
                    url=url,
                    title=w.get("title") or "",
                    snippet=_invert_abstract(w.get("abstract_inverted_index"))[:3000],
                    published=str(w.get("publication_year") or "") or None,
                    source=self.name,
                )
            )
        return out


class SemanticScholarProvider(Provider):
    """Semantic Scholar Graph API search (>= 15 s between request starts, never parallel)."""

    name = "semantic_scholar"
    url = "https://api.semanticscholar.org/graph/v1/paper/search"

    def __init__(self, api_key: str | None = None, **kw):
        super().__init__(**kw)
        self.api_key = api_key or env("SEMANTIC_TOKEN")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _search(self, req: SearchRequest) -> list[SearchResult]:
        r = self.request(
            "GET",
            self.url,
            params={
                "query": req.query,
                "limit": min(req.max_results, 20),
                "fields": "title,url,abstract,year,externalIds",
            },
            headers={"x-api-key": self.api_key},
        )
        out = []
        for p in r.json().get("data") or []:
            doi = (p.get("externalIds") or {}).get("DOI")
            url = f"https://doi.org/{doi}" if doi else p.get("url")
            if url:
                out.append(
                    SearchResult(
                        url=url,
                        title=p.get("title") or "",
                        snippet=(p.get("abstract") or "")[:3000],
                        published=str(p.get("year") or "") or None,
                        source=self.name,
                    )
                )
        return out


def _invert_abstract(inv: dict[str, list[int]] | None) -> str:
    """Rebuild an OpenAlex abstract from its inverted index."""
    if not inv:
        return ""
    pos: dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def default_web_providers(transport: httpx.BaseTransport | None = None) -> list[Provider]:
    return [ParallelProvider(transport=transport), OllamaWebProvider(transport=transport)]


def default_academic_providers(transport: httpx.BaseTransport | None = None) -> list[Provider]:
    return [OpenAlexProvider(transport=transport), SemanticScholarProvider(transport=transport)]
