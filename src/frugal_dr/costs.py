"""Cost computation from API ``usage`` and a persistent spend ledger with budget guard."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frugal_dr.config import BUDGET_CAPS, PRICES, SEARCH_PRICES, STOP_FRACTION, Price


class BudgetExceeded(RuntimeError):
    """Raised before a paid call when spend reached the stop threshold."""


def llm_cost(model: str, usage: dict[str, Any], prices: dict[str, Price] = PRICES) -> float:
    """USD cost of one chat/embedding call from its ``usage`` block.

    Cached prompt tokens are billed at the cached price when the provider reports them.
    Reasoning tokens are already part of ``completion_tokens``.
    """
    price = prices[model]
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0) if price.cached_input is not None else 0
    cached = min(cached, prompt)
    cost = (prompt - cached) * price.input + completion * price.output
    if cached:
        cost += cached * (price.cached_input or 0.0)
    return cost / 1_000_000


def provider_of(model_or_api: str) -> str:
    """Which budget a model/API is charged to."""
    if model_or_api in PRICES:
        return "deepinfra"
    return model_or_api


@dataclass
class Ledger:
    """Append-only JSONL ledger of *real* (non-cached) paid calls.

    Only metadata is written (provider, model, tokens, cost); never prompts or outputs.
    """

    path: Path
    caps: dict[str, float] = field(default_factory=lambda: dict(BUDGET_CAPS))
    stop_fraction: float = STOP_FRACTION

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._totals: dict[str, float] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    p = rec["provider"]
                    self._totals[p] = self._totals.get(p, 0.0) + float(rec["cost"])

    def total(self, provider: str) -> float:
        with self._lock:
            return self._totals.get(provider, 0.0)

    def check(self, provider: str) -> None:
        """Raise BudgetExceeded if the provider reached the stop threshold."""
        cap = self.caps.get(provider)
        if cap is not None and self.total(provider) >= cap * self.stop_fraction:
            raise BudgetExceeded(
                f"{provider}: spent ${self.total(provider):.4f} >= "
                f"{self.stop_fraction:.0%} of cap ${cap:.2f}"
            )

    def record(self, provider: str, item: str, cost: float, **meta: Any) -> None:
        rec = {"provider": provider, "item": item, "cost": cost}
        rec.update(meta)
        with self._lock:
            self._totals[provider] = self._totals.get(provider, 0.0) + cost
            with self.path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")


def search_cost(api: str, n_requests: int = 1) -> float:
    return SEARCH_PRICES.get(api, 0.0) * n_requests
