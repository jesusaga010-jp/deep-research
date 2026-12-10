"""Baselines: closed-book LLM and single-search RAG. Both use the same writer model as A."""

from __future__ import annotations

from frugal_dr import prompts
from frugal_dr.agents.base import AgentOutput, format_evidence
from frugal_dr.config import WRITER_MODEL
from frugal_dr.runtime import Runtime
from frugal_dr.search.base import SearchError, SearchRequest


def closed_book(rt: Runtime, question: str) -> AgentOutput:
    """DeepSeek answers from its own knowledge, no search."""
    res = rt.llm.chat(
        WRITER_MODEL,
        [{"role": "user", "content": prompts.CLOSED_BOOK.format(question=question)}],
        max_tokens=3000,
        reasoning=True,
    )
    return AgentOutput.from_report(res.text, {})


def simple_rag(rt: Runtime, question: str, k: int = 5) -> AgentOutput:
    """One web search with the question, top-k results (query-focused excerpts) and one answer."""
    try:
        results = rt.web.search(
            SearchRequest(
                query=question,
                objective=question,
                max_results=k,
                exclude_domains=rt.exclude_domains,
            )
        )[:k]
    except SearchError as err:
        results = []
        trace = [{"step": "search_error", "error": str(err)}]
    else:
        trace = [{"step": "search", "urls": [r.url for r in results]}]
    evidence = {
        f"E{i}": {"url": r.url, "title": r.title, "text": r.snippet}
        for i, r in enumerate(results, start=1)
    }
    block = format_evidence([(e, v["title"], v["text"]) for e, v in evidence.items()], 2500)
    res = rt.llm.chat(
        WRITER_MODEL,
        [{"role": "user", "content": prompts.RAG.format(question=question, evidence=block)}],
        max_tokens=3000,
        reasoning=True,
    )
    return AgentOutput.from_report(res.text, evidence, trace=trace)
