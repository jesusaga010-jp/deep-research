"""Wires cache, ledger, LLM client, search service and page fetcher together."""

from __future__ import annotations

from dataclasses import dataclass, field

from frugal_dr.cache import Cache
from frugal_dr.config import CACHE_DIR, EVAL_EXCLUDED_DOMAINS, RESULTS_DIR
from frugal_dr.costs import Ledger
from frugal_dr.llm import LLMClient
from frugal_dr.search.base import SearchService
from frugal_dr.search.fetch import PageFetcher
from frugal_dr.search.providers import default_academic_providers, default_web_providers


@dataclass
class Runtime:
    llm: LLMClient
    web: SearchService
    academic: SearchService
    fetcher: PageFetcher
    exclude_domains: list[str] = field(default_factory=list)

    @classmethod
    def create(cls, fresh: bool = False, eval_mode: bool = False) -> Runtime:
        """Build the default runtime.

        ``fresh`` disables cache reads (responses are still written), so every call is real.
        ``eval_mode`` excludes benchmark-hosting domains from web search.
        """
        cache = Cache(CACHE_DIR / "api_cache.sqlite", read_enabled=not fresh)
        ledger = Ledger(RESULTS_DIR / "spend_ledger.jsonl")
        return cls(
            llm=LLMClient(cache, ledger),
            web=SearchService(default_web_providers(), cache, ledger),
            academic=SearchService(default_academic_providers(), cache, ledger),
            fetcher=PageFetcher(cache),
            exclude_domains=list(EVAL_EXCLUDED_DOMAINS) if eval_mode else [],
        )
