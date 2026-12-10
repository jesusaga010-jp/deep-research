import math

import pytest

from frugal_dr.eval.metrics import (
    bootstrap_ci,
    citation_precision,
    judge_agreement,
    paired_diff,
    summarize,
)


def rec(i, correct, cost=0.01, search=0.002, labels=(), error=None, lat=2.0):
    r = {
        "id": f"q{i}",
        "judge": {"correct": correct},
        "citation_judgments": [{"label": lb} for lb in labels],
        "latency_s": lat,
        "meter": {
            "cost_usd": cost,
            "search_cost_usd": search,
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "llm_calls": 4,
            "search_calls": 2,
            "fetches": 1,
        },
    }
    if error:
        r["error"] = error
    return r


def test_summarize_basic():
    recs = [
        rec(1, True, cost=0.01, labels=["supported", "supported", "partial"]),
        rec(2, False, cost=0.03, labels=["unsupported"]),
        rec(3, True, cost=0.02, labels=[]),
        rec(4, True, cost=0.02, lat=4.0),
    ]
    s = summarize(recs)
    assert s["n"] == 4 and s["errors"] == 0
    assert s["accuracy"] == pytest.approx(0.75)
    assert s["accuracy_ci95"][0] <= 0.75 <= s["accuracy_ci95"][1]
    # micro average: 4 claims, 2 supported, 1 partial
    assert s["citation_claims"] == 4
    assert s["citation_precision"] == pytest.approx(0.5)
    assert s["citation_partial"] == pytest.approx(0.25)
    assert s["llm_cost_usd_mean"] == pytest.approx(0.02)
    assert s["search_cost_usd_mean"] == pytest.approx(0.002)
    assert s["cost_usd_mean"] == pytest.approx(0.022)
    assert s["cost_usd_total"] == pytest.approx(0.088)
    assert s["latency_s_mean"] == pytest.approx(2.5)
    assert s["latency_s_median"] == pytest.approx(2.0)
    assert s["llm_calls_mean"] == 4


def test_summarize_counts_errors_and_excludes_from_costs():
    err = {"id": "q9", "error": "boom"}
    recs = [rec(1, True, cost=0.10), err]
    s = summarize(recs)
    assert s["n"] == 2
    assert s["errors"] == 1
    # error record has no judge, so accuracy is over judged records only
    assert s["accuracy"] == 1.0
    assert s["llm_cost_usd_mean"] == pytest.approx(0.10)


def test_summarize_empty():
    s = summarize([])
    assert s["n"] == 0
    assert math.isnan(s["accuracy"])
    assert math.isnan(s["cost_usd_mean"])
    assert s["cost_usd_total"] == 0


def test_citation_precision_none():
    out = citation_precision([{"citation_judgments": None}, {}])
    assert out["claims"] == 0 and math.isnan(out["precision"])


def test_bootstrap_ci_deterministic_and_brackets_mean():
    vals = [0.5, 1.7, 3.1, 2.2, 0.9, 4.0, 2.8, 1.1, 3.3, 2.0]
    a = bootstrap_ci(vals, seed=3)
    assert a == bootstrap_ci(vals, seed=3)
    assert a != bootstrap_ci(vals, seed=4)
    mean = sum(vals) / len(vals)
    assert a[0] <= mean <= a[1]
    assert min(vals) <= a[0] and a[1] <= max(vals)


def test_bootstrap_ci_constant_and_empty():
    assert bootstrap_ci([2.0, 2.0, 2.0]) == (2.0, 2.0)
    lo, hi = bootstrap_ci([])
    assert math.isnan(lo) and math.isnan(hi)


def test_paired_diff_counts():
    a = [rec(1, True), rec(2, True), rec(3, False), rec(4, False), rec(5, True)]
    b = [rec(1, True), rec(2, False), rec(3, True), rec(4, False), rec(6, False)]
    d = paired_diff(a, b)
    assert d["n"] == 4  # q5 / q6 not shared
    assert d["a_only"] == 1
    assert d["b_only"] == 1
    assert d["diff"] == pytest.approx(0.0)
    assert d["ci95"][0] <= 0.0 <= d["ci95"][1]


def test_paired_diff_positive():
    a = [rec(i, True) for i in range(5)]
    b = [rec(i, False) for i in range(5)]
    d = paired_diff(a, b)
    assert d["diff"] == 1.0 and d["a_only"] == 5 and d["b_only"] == 0


def test_paired_diff_no_overlap():
    d = paired_diff([rec(1, True)], [rec(2, True)])
    assert d["n"] == 0 and math.isnan(d["diff"])


def test_judge_agreement_kappa_hand_computed():
    pairs = [(True, True)] * 4 + [(True, False)] * 1 + [(False, True)] * 2 + [(False, False)] * 3
    labels = [{"judge": j, "manual": m} for j, m in pairs]
    out = judge_agreement(labels)
    # agreement 7/10; p_judge 0.5, p_manual 0.6 -> pe 0.5; kappa (0.7-0.5)/0.5
    assert out["n"] == 10
    assert out["agreement"] == pytest.approx(0.7)
    assert out["kappa"] == pytest.approx(0.4)


def test_judge_agreement_perfect_and_empty():
    labels = [{"judge": True, "manual": True}, {"judge": False, "manual": False}]
    assert judge_agreement(labels)["kappa"] == pytest.approx(1.0)
    assert judge_agreement([{"judge": True, "manual": True}])["kappa"] == 1.0
    assert math.isnan(judge_agreement([])["agreement"])
