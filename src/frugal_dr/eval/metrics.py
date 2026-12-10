"""Metric aggregation from saved run records (no API calls)."""

from __future__ import annotations

import random
import statistics
from typing import Any


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n_boot))
    return (means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1])


def citation_precision(records: list[dict[str, Any]]) -> dict[str, float | int]:
    """Micro-averaged share of cited claims labelled supported (partial counted separately)."""
    labels = [c["label"] for r in records for c in (r.get("citation_judgments") or [])]
    n = len(labels)
    if not n:
        return {"claims": 0, "precision": float("nan"), "partial": float("nan")}
    return {
        "claims": n,
        "precision": labels.count("supported") / n,
        "partial": labels.count("partial") / n,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy (with 95 % bootstrap CI), citation precision, cost, tokens, latency, searches."""
    ok = [r for r in records if not r.get("error")]
    correct = [1.0 if r["judge"]["correct"] else 0.0 for r in records if r.get("judge")]
    lo, hi = bootstrap_ci(correct)
    m = [r["meter"] for r in ok]

    def mean(key: str) -> float:
        return statistics.fmean(x[key] for x in m) if m else float("nan")

    lat = [r["latency_s"] for r in ok]
    return {
        "n": len(records),
        "errors": len(records) - len(ok),
        "accuracy": statistics.fmean(correct) if correct else float("nan"),
        "accuracy_ci95": [lo, hi],
        **{f"citation_{k}": v for k, v in citation_precision(records).items()},
        "cost_usd_mean": statistics.fmean(x["cost_usd"] + x["search_cost_usd"] for x in m)
        if m
        else float("nan"),
        "llm_cost_usd_mean": mean("cost_usd"),
        "search_cost_usd_mean": mean("search_cost_usd"),
        "cost_usd_total": sum(x["cost_usd"] + x["search_cost_usd"] for x in m),
        "prompt_tokens_mean": mean("prompt_tokens"),
        "completion_tokens_mean": mean("completion_tokens"),
        "llm_calls_mean": mean("llm_calls"),
        "searches_mean": mean("search_calls"),
        "fetches_mean": mean("fetches"),
        "latency_s_mean": statistics.fmean(lat) if lat else float("nan"),
        "latency_s_median": statistics.median(lat) if lat else float("nan"),
    }


def paired_diff(a: list[dict], b: list[dict], seed: int = 0) -> dict[str, float]:
    """Accuracy difference A-B on shared question IDs, with a paired bootstrap CI."""
    ja = {r["id"]: r["judge"]["correct"] for r in a if r.get("judge")}
    jb = {r["id"]: r["judge"]["correct"] for r in b if r.get("judge")}
    ids = sorted(set(ja) & set(jb))
    diffs = [float(ja[i]) - float(jb[i]) for i in ids]
    lo, hi = bootstrap_ci(diffs, seed=seed)
    return {
        "n": len(ids),
        "diff": statistics.fmean(diffs) if diffs else float("nan"),
        "ci95": [lo, hi],
        "a_only": sum(1 for i in ids if ja[i] and not jb[i]),
        "b_only": sum(1 for i in ids if jb[i] and not ja[i]),
    }


def judge_agreement(labels: list[dict]) -> dict[str, float | int]:
    """Agreement between the LLM judge and manual labels (and Cohen's kappa)."""
    n = len(labels)
    if not n:
        return {"n": 0, "agreement": float("nan"), "kappa": float("nan")}
    agree = sum(1 for x in labels if bool(x["judge"]) == bool(x["manual"])) / n
    pj = sum(bool(x["judge"]) for x in labels) / n
    pm = sum(bool(x["manual"]) for x in labels) / n
    pe = pj * pm + (1 - pj) * (1 - pm)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "agreement": agree, "kappa": kappa}
