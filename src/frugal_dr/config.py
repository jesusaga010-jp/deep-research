"""Central configuration: models, prices, budget caps and paths.

Prices are USD per 1M tokens as listed by DeepInfra (effective price after the listed
discount; update them if the listing changes). Search prices are USD per request.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

# Keys are read from the environment only. An optional ENV_FILE points to a dotenv file that is
# loaded without overriding variables that are already set.
if os.environ.get("ENV_FILE"):
    load_dotenv(os.environ["ENV_FILE"], override=False)
load_dotenv(ROOT / ".env", override=False)

CACHE_DIR = Path(os.environ.get("FDR_CACHE_DIR", ROOT / "cache"))
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"

# Model roles: a fast model for routing/filtering and a stronger one for extraction/writing.
FAST_MODEL = "zai-org/GLM-5.3-Flash"  # classify, plan, filter, verify, judge
WRITER_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"  # evidence extraction, writer
EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
EMBED_DIM = 1024
LOCAL_EMBED_MODEL = "qwen3-embedding:0.6b"


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens."""

    input: float
    output: float = 0.0
    cached_input: float | None = None


PRICES: dict[str, Price] = {
    FAST_MODEL: Price(input=0.15, output=0.50, cached_input=0.03),
    # List price 0.20 / 0.60 with a 51 % discount shown by DeepInfra.
    WRITER_MODEL: Price(input=0.098, output=0.294, cached_input=0.006),
    EMBED_MODEL: Price(input=0.010),
    LOCAL_EMBED_MODEL: Price(input=0.0),
}

SEARCH_PRICES: dict[str, float] = {
    "parallel": 0.001,  # fast mode, <= 10 results
    "ollama": 0.0,
    "openalex": 0.0,
    "semantic_scholar": 0.0,
    "fetch": 0.0,
}

# Spending caps (USD). Paid calls stop once spend reaches STOP_FRACTION of the cap.
BUDGET_CAPS: dict[str, float] = {
    "deepinfra": float(os.environ.get("FDR_DEEPINFRA_CAP", "10.0")),
    "parallel": float(os.environ.get("FDR_PARALLEL_CAP", "5.0")),
}
STOP_FRACTION = 0.8

# Minimum seconds between request starts, per API (from each provider's published limits).
RATE_LIMITS: dict[str, float] = {
    "semantic_scholar": 15.0,
    "openalex": 1.0,
    "parallel": 0.12,
    "ollama": 1.0,
    "deepinfra": 0.0,
    "fetch": 0.2,
}

# Domains excluded from web search during evaluation to avoid reading the benchmark's answers.
EVAL_EXCLUDED_DOMAINS: list[str] = [
    "huggingface.co",
    "github.com",
    "kaggle.com",
    "paperswithcode.com",
    "arxiv.org",
    "openreview.net",
]


def env(name: str) -> str | None:
    """Return an environment variable or None if unset/empty."""
    value = os.environ.get(name)
    return value or None
