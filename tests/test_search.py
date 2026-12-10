import json

import httpx
import pytest

from frugal_dr import meter
from frugal_dr.cache import Cache
from frugal_dr.config import RATE_LIMITS
from frugal_dr.costs import Ledger
from frugal_dr.search import base as search_base
from frugal_dr.search.base import (
    Provider,
    SearchError,
    SearchRequest,
    SearchResult,
    SearchService,
    _excluded,
)
from frugal_dr.search.fetch import chunk_text
from frugal_dr.search.providers import (
    OpenAlexProvider,
    ParallelProvider,
    _invert_abstract,
)


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(search_base, "CACHE_DIR", tmp_path / "rl")
    for k in list(RATE_LIMITS):
        monkeypatch.setitem(RATE_LIMITS, k, 0.0)
    monkeypatch.setattr(search_base.time, "sleep", lambda s: None)


class Fake(Provider):
    name = "fake"

    def __init__(self, results=None, error=None, name=None):
        super().__init__()
        if name:
            self.name = name
        self.results = results if results is not None else []
        self.error = error
        self.calls = 0

    def _search(self, req):
        self.calls += 1
        if self.error:
            raise SearchError(self.error)
        return list(self.results)


def R(url, title="t"):
    return SearchResult(url=url, title=title, snippet="s", source="fake")


@pytest.fixture
def svc_parts(tmp_path):
    cache = Cache(tmp_path / "c.db")
    ledger = Ledger(tmp_path / "l.jsonl", caps={"parallel": 5.0})
    return cache, ledger


def make_service(parts, providers):
    return SearchService(providers, *parts)


def test_returns_results_and_string_request(svc_parts):
    p = Fake([R("https://a.com/1")])
    res = make_service(svc_parts, [p]).search("hello")
    assert [r.url for r in res] == ["https://a.com/1"]


def test_cache_hit_avoids_second_call(svc_parts):
    p = Fake([R("https://a.com/1")])
    svc = make_service(svc_parts, [p])
    with meter.metered() as m:
        first = svc.search(SearchRequest("q"))
        second = svc.search(SearchRequest("q"))
    assert p.calls == 1
    assert first == second
    assert m.search_calls == 2
    assert m.cache_hits == 1


def test_different_request_not_cached(svc_parts):
    p = Fake([R("https://a.com/1")])
    svc = make_service(svc_parts, [p])
    svc.search(SearchRequest("q1"))
    svc.search(SearchRequest("q2"))
    assert p.calls == 2


def test_fallback_on_search_error(svc_parts):
    bad = Fake(error="boom", name="bad")
    good = Fake([R("https://b.com")], name="good")
    res = make_service(svc_parts, [bad, good]).search("q")
    assert [r.url for r in res] == ["https://b.com"]
    assert bad.calls == 1 and good.calls == 1


def test_empty_results_fall_back_and_count_as_failure(svc_parts):
    empty = Fake([], name="empty")
    good = Fake([R("https://b.com")], name="good")
    res = make_service(svc_parts, [empty, good]).search("q")
    assert len(res) == 1
    assert empty.breaker.failures == 1
    assert good.breaker.failures == 0


def test_all_fail_raises_and_empty_not_cached(svc_parts):
    cache, _ = svc_parts
    p = Fake([], name="empty")
    svc = make_service(svc_parts, [p])
    with pytest.raises(SearchError, match="empty result"):
        svc.search("q")
    assert cache.count("search") == 0


def test_no_providers_returns_empty(svc_parts):
    assert make_service(svc_parts, []).search("q") == []


def test_provider_restriction(svc_parts):
    a = Fake([R("https://a.com")], name="a")
    b = Fake([R("https://b.com")], name="b")
    res = make_service(svc_parts, [a, b]).search("q", providers=["b"])
    assert res[0].url == "https://b.com"
    assert a.calls == 0


def test_open_breaker_skips_provider(svc_parts):
    bad = Fake(error="x", name="bad")
    good = Fake([R("https://b.com")], name="good")
    svc = make_service(svc_parts, [bad, good])
    for i in range(4):
        svc.search(f"q{i}")
    assert bad.calls == 3  # skipped once the breaker opened


def test_exclude_domains_including_subdomains(svc_parts):
    p = Fake(
        [
            R("https://github.com/x"),
            R("https://gist.github.com/y"),
            R("https://notgithub.com/z"),
            R("https://good.org/w"),
        ]
    )
    req = SearchRequest("q", exclude_domains=["github.com"])
    urls = [r.url for r in make_service(svc_parts, [p]).search(req)]
    assert urls == ["https://notgithub.com/z", "https://good.org/w"]


def test_all_results_excluded_counts_as_empty(svc_parts):
    p = Fake([R("https://github.com/x")])
    with pytest.raises(SearchError):
        make_service(svc_parts, [p]).search(SearchRequest("q", exclude_domains=["github.com"]))


def test_excluded_helper():
    assert _excluded("https://a.b.example.com/x", ["example.com"])
    assert _excluded("https://EXAMPLE.com", ["example.com"])
    assert not _excluded("https://badexample.com", ["example.com"])
    assert not _excluded("doi:10.1/abc", ["example.com"])


def test_ledger_charged_only_on_real_calls(svc_parts):
    _, ledger = svc_parts
    p = Fake([R("https://a.com")], name="parallel")
    svc = make_service(svc_parts, [p])
    svc.search("q")
    svc.search("q")  # cache hit
    assert p.calls == 1
    assert ledger.total("parallel") == pytest.approx(0.001)
    svc.search("other")
    assert ledger.total("parallel") == pytest.approx(0.002)


def test_free_provider_not_charged(svc_parts):
    _, ledger = svc_parts
    make_service(svc_parts, [Fake([R("https://a.com")], name="openalex")]).search("q")
    assert ledger.total("openalex") == 0.0
    assert not ledger.path.exists() or ledger.path.read_text() == ""


def test_failed_call_not_charged(svc_parts):
    _, ledger = svc_parts
    svc = make_service(svc_parts, [Fake(error="x", name="parallel")])
    with pytest.raises(SearchError):
        svc.search("q")
    assert ledger.total("parallel") == 0.0


def test_budget_blocks_paid_provider(svc_parts):
    from frugal_dr.costs import BudgetExceeded

    _, ledger = svc_parts
    ledger.record("parallel", "search", 4.0)
    p = Fake([R("https://a.com")], name="parallel")
    with pytest.raises(BudgetExceeded):
        make_service(svc_parts, [p]).search("q")
    assert p.calls == 0


# ------------------------------------------------------------------ providers


def test_parallel_provider_body_and_mapping():
    seen = {}

    def handler(request):
        seen["req"] = request
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://x.com/a",
                        "title": "A",
                        "excerpts": ["one", "two"],
                        "publish_date": "2024-01-01",
                    },
                    {"url": "https://x.com/b"},
                ]
            },
        )

    p = ParallelProvider(api_key="secret", transport=httpx.MockTransport(handler))
    res = p._search(
        SearchRequest(
            "main q",
            objective="obj",
            extra_queries=["e1", "e2", "e3"],
            max_results=50,
            exclude_domains=["bad.com"],
        )
    )
    body = json.loads(seen["req"].content)
    assert seen["req"].headers["x-api-key"] == "secret"
    assert body["mode"] == "fast"
    assert body["objective"] == "obj"
    assert body["search_queries"] == ["main q", "e1", "e2"]
    assert body["advanced_settings"]["max_results"] == 10
    assert body["advanced_settings"]["source_policy"] == {"exclude_domains": ["bad.com"]}
    assert res[0].snippet == "one\ntwo"
    assert res[0].published == "2024-01-01"
    assert res[0].source == "parallel"
    assert res[1].title == "" and res[1].snippet == ""


def test_parallel_objective_defaults_to_query_and_no_source_policy():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": []})

    p = ParallelProvider(api_key="k", transport=httpx.MockTransport(handler))
    p._search(SearchRequest("hello", max_results=3))
    assert seen["body"]["objective"] == "hello"
    assert seen["body"]["advanced_settings"] == {"max_results": 3}


def test_parallel_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("PARALLEL_API_KEY", raising=False)
    assert not ParallelProvider(api_key=None).available


def test_provider_request_retries_then_raises():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="no")

    p = ParallelProvider(api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(SearchError):
        p._search(SearchRequest("q"))
    assert len(calls) == p.max_retries + 1


def test_provider_request_no_retry_on_400():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, text="no")

    p = ParallelProvider(api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(SearchError):
        p._search(SearchRequest("q"))
    assert len(calls) == 1


def test_openalex_provider_maps_results_and_tracks_quota():
    def handler(request):
        assert request.url.params["filter"].startswith("title_and_abstract.search:")
        return httpx.Response(
            200,
            headers={"X-RateLimit-Remaining": "40"},
            json={
                "results": [
                    {
                        "doi": "https://doi.org/10.1/x",
                        "title": "T",
                        "publication_year": 2020,
                        "abstract_inverted_index": {"hello": [0], "world": [1]},
                    },
                    {"title": "no url"},
                ]
            },
        )

    p = OpenAlexProvider(api_key="k", transport=httpx.MockTransport(handler))
    res = p._search(SearchRequest("a, b: c"))
    assert len(res) == 1
    assert res[0].snippet == "hello world"
    assert res[0].published == "2020"
    assert p.remaining == 40
    assert not p.available  # quota below threshold


def test_invert_abstract():
    inv = {"world": [1, 4], "hello": [0], "again": [2], "and": [3]}
    assert _invert_abstract(inv) == "hello world again and world"
    assert _invert_abstract(None) == ""
    assert _invert_abstract({}) == ""


# ------------------------------------------------------------------ chunking


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n\n ") == []
    assert chunk_text(None) == []


def test_chunk_text_short_is_single_chunk():
    assert chunk_text("Hello world.") == ["Hello world."]


def test_chunk_text_respects_target_and_overlaps():
    sentences = [f"Sentence number {i} has some filler words in it." for i in range(60)]
    text = " ".join(sentences)
    chunks = chunk_text(text, target_chars=300, overlap_chars=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 50 + 1 for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev[-30:] in nxt
    joined = " ".join(chunks)
    assert "Sentence number 0 " in joined and "Sentence number 59 " in joined


def test_chunk_text_hard_splits_long_unbroken_text():
    chunks = chunk_text("x" * 1000, target_chars=200, overlap_chars=20)
    assert len(chunks) >= 5
    assert all(len(c) <= 200 for c in chunks)


def test_chunk_text_paragraphs_packed():
    text = "para one.\n\npara two.\n\npara three."
    assert chunk_text(text, target_chars=1000) == ["para one.\npara two.\npara three."]
