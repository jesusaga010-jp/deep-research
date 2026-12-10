import json

import httpx
import numpy as np
import pytest
from pydantic import BaseModel

from frugal_dr import llm as llm_mod
from frugal_dr.cache import Cache
from frugal_dr.config import EMBED_DIM, FAST_MODEL
from frugal_dr.costs import Ledger
from frugal_dr.llm import LLMClient, LLMError, truncate_renorm


def chat_body(text, prompt=1000, completion=200):
    return {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


class Server:
    """Scripted MockTransport handler recording requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        resp = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(resp, httpx.Response):
            return resp
        return httpx.Response(200, json=resp)


@pytest.fixture
def make(tmp_path):
    def _make(responses, **kw):
        server = Server(responses)
        cache = Cache(tmp_path / "cache.db")
        ledger = Ledger(tmp_path / "ledger.jsonl", caps={"deepinfra": 10.0})
        client = LLMClient(cache, ledger, api_key="k", transport=httpx.MockTransport(server), **kw)
        return client, server, ledger

    return _make


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)


def ledger_lines(ledger):
    return [ln for ln in ledger.path.read_text().splitlines() if ln.strip()]


MSG = [{"role": "user", "content": "hi"}]


def test_chat_returns_text_and_records_cost(make):
    client, server, ledger = make([chat_body("hello")])
    res = client.chat(FAST_MODEL, MSG)
    assert res.text == "hello"
    assert not res.cached
    assert res.cost == pytest.approx(250e-6)
    lines = ledger_lines(ledger)
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["provider"] == "deepinfra"
    assert "hello" not in lines[0]
    assert server.requests[0].headers["authorization"] == "Bearer k"


def test_second_identical_call_is_cache_hit(make):
    client, server, ledger = make([chat_body("hello")])
    first = client.chat(FAST_MODEL, MSG)
    second = client.chat(FAST_MODEL, MSG)
    assert len(server.requests) == 1
    assert len(ledger_lines(ledger)) == 1
    assert second.cached and second.text == "hello"
    assert second.cost == first.cost


def test_reasoning_effort_none_by_default(make):
    client, server, _ = make([chat_body("x")])
    client.chat(FAST_MODEL, MSG)
    payload = json.loads(server.requests[0].content)
    assert payload["reasoning_effort"] == "none"
    assert payload["model"] == FAST_MODEL


def test_reasoning_enabled_omits_effort(make):
    client, server, _ = make([chat_body("x")])
    client.chat(FAST_MODEL, MSG, reasoning=True)
    assert "reasoning_effort" not in json.loads(server.requests[0].content)


def test_json_mode_sets_response_format(make):
    client, server, _ = make([chat_body("{}")])
    client.chat(FAST_MODEL, MSG, json_mode=True)
    assert json.loads(server.requests[0].content)["response_format"] == {"type": "json_object"}


class Out(BaseModel):
    value: int


def test_chat_json_valid(make):
    client, server, _ = make([chat_body('```json\n{"value": 3}\n```')])
    assert client.chat_json(FAST_MODEL, MSG, Out).value == 3
    assert len(server.requests) == 1


def test_chat_json_retries_once_on_invalid_json(make):
    client, server, ledger = make([chat_body("not json"), chat_body('{"value": 7}')])
    assert client.chat_json(FAST_MODEL, MSG, Out).value == 7
    assert len(server.requests) == 2
    second = json.loads(server.requests[1].content)
    assert second["messages"][-1]["role"] == "user"
    assert "invalid" in second["messages"][-1]["content"]
    assert len(ledger_lines(ledger)) == 2


def test_chat_json_retries_on_schema_error_then_raises(make):
    client, server, _ = make([chat_body('{"value": "abc"}')])
    with pytest.raises(LLMError):
        client.chat_json(FAST_MODEL, MSG, Out)
    assert len(server.requests) == 2


def test_retries_on_503_then_succeeds(make):
    client, server, _ = make([httpx.Response(503, text="busy"), chat_body("ok")])
    assert client.chat(FAST_MODEL, MSG).text == "ok"
    assert len(server.requests) == 2


def test_non_retryable_status_fails_immediately(make):
    client, server, _ = make([httpx.Response(400, text="bad")])
    with pytest.raises(LLMError):
        client.chat(FAST_MODEL, MSG)
    assert len(server.requests) == 1


def test_gives_up_after_max_retries(make):
    client, server, _ = make([httpx.Response(503, text="busy")], max_retries=2)
    with pytest.raises(LLMError):
        client.chat(FAST_MODEL, MSG)
    assert len(server.requests) == 3


def test_missing_api_key_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    client = LLMClient(
        Cache(tmp_path / "c.db"),
        Ledger(tmp_path / "l.jsonl", caps={}),
        api_key=None,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    with pytest.raises(LLMError):
        client.chat(FAST_MODEL, MSG)


def embed_body(n, tokens=10):
    rng = np.random.default_rng(0)
    return {
        "data": [
            # shuffled order to check sorting by index
            {"index": i, "embedding": (rng.normal(size=4096) + 1).tolist()}
            for i in reversed(range(n))
        ],
        "usage": {"prompt_tokens": tokens},
    }


def test_embed_truncates_normalizes_and_caches(make):
    client, server, ledger = make([embed_body(2)])
    out = client.embed(["a", "b"])
    assert out.shape == (2, EMBED_DIM)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)
    assert len(server.requests) == 1
    assert len(ledger_lines(ledger)) == 1
    # cached per text: no new request
    again = client.embed(["b", "a"])
    assert len(server.requests) == 1
    np.testing.assert_allclose(again[0], out[1])
    np.testing.assert_allclose(again[1], out[0])


def test_embed_only_requests_missing_texts(make):
    client, server, _ = make([embed_body(1), embed_body(1)])
    client.embed(["a"])
    client.embed(["a", "b"])
    assert len(server.requests) == 2
    assert json.loads(server.requests[1].content)["input"] == ["b"]


def test_embed_empty(make):
    client, server, _ = make([embed_body(0)])
    assert client.embed([]).shape == (0, EMBED_DIM)
    assert server.requests == []


def test_truncate_renorm():
    v = truncate_renorm([3.0, 4.0, 100.0], dim=2)
    np.testing.assert_allclose(v, [0.6, 0.8], rtol=1e-6)
    assert v.dtype == np.float32
    assert np.allclose(truncate_renorm(np.arange(1, 2000, dtype=float)).shape, (EMBED_DIM,))


def test_truncate_renorm_zero_vector():
    assert not truncate_renorm([0.0, 0.0, 0.0]).any()
