import json

import pytest

from frugal_dr.config import FAST_MODEL, WRITER_MODEL
from frugal_dr.costs import BudgetExceeded, Ledger, llm_cost, provider_of, search_cost


def test_llm_cost_glm_no_cache():
    usage = {"prompt_tokens": 1000, "completion_tokens": 200}
    # (1000*0.15 + 200*0.50) / 1e6
    assert llm_cost(FAST_MODEL, usage) == pytest.approx(250e-6)


def test_llm_cost_glm_cached_tokens():
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "prompt_tokens_details": {"cached_tokens": 400},
    }
    # 600*0.15 + 400*0.03 + 200*0.5 = 90 + 12 + 100
    assert llm_cost(FAST_MODEL, usage) == pytest.approx(202e-6)


def test_llm_cost_deepseek():
    usage = {"prompt_tokens": 2000, "completion_tokens": 500}
    # 2000*0.098 + 500*0.294 = 196 + 147
    assert llm_cost(WRITER_MODEL, usage) == pytest.approx(343e-6)


def test_llm_cost_deepseek_cached():
    usage = {
        "prompt_tokens": 2000,
        "completion_tokens": 500,
        "prompt_tokens_details": {"cached_tokens": 1500},
    }
    # 500*0.098 + 1500*0.006 + 500*0.294 = 49 + 9 + 147
    assert llm_cost(WRITER_MODEL, usage) == pytest.approx(205e-6)


def test_llm_cost_cached_clamped_to_prompt():
    usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 999}}
    assert llm_cost(FAST_MODEL, usage) == pytest.approx(100 * 0.03 / 1e6)


def test_llm_cost_missing_fields_is_zero():
    assert llm_cost(FAST_MODEL, {}) == 0.0


def test_provider_and_search_cost():
    assert provider_of(FAST_MODEL) == "deepinfra"
    assert provider_of("parallel") == "parallel"
    assert search_cost("parallel", 3) == pytest.approx(0.003)
    assert search_cost("unknown") == 0.0


def test_ledger_persists_totals(tmp_path):
    path = tmp_path / "sub" / "ledger.jsonl"
    led = Ledger(path, caps={"deepinfra": 10.0})
    led.record("deepinfra", "m", 0.25)
    led.record("deepinfra", "m", 0.5)
    led.record("parallel", "search", 0.001)
    again = Ledger(path, caps={"deepinfra": 10.0})
    assert again.total("deepinfra") == pytest.approx(0.75)
    assert again.total("parallel") == pytest.approx(0.001)
    assert again.total("nothing") == 0.0


def test_ledger_check_threshold(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", caps={"deepinfra": 100.0})
    led.record("deepinfra", "m", 79.0)
    led.check("deepinfra")  # below 80 %: fine
    led.record("deepinfra", "m", 1.0)
    with pytest.raises(BudgetExceeded):
        led.check("deepinfra")


def test_ledger_check_survives_reload(tmp_path):
    path = tmp_path / "l.jsonl"
    Ledger(path, caps={"deepinfra": 10.0}).record("deepinfra", "m", 9.0)
    with pytest.raises(BudgetExceeded):
        Ledger(path, caps={"deepinfra": 10.0}).check("deepinfra")


def test_ledger_check_without_cap_never_raises(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", caps={})
    led.record("ollama", "x", 1e9)
    led.check("ollama")


def test_ledger_writes_metadata_only(tmp_path):
    path = tmp_path / "l.jsonl"
    led = Ledger(path, caps={})
    led.record("deepinfra", "model-x", 0.01, prompt_tokens=5, completion_tokens=7)
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert set(rec) == {
        "provider",
        "item",
        "cost",
        "prompt_tokens",
        "completion_tokens",
    }
    assert rec["provider"] == "deepinfra"
    assert rec["item"] == "model-x"
