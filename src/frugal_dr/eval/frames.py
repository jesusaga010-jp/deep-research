"""FRAMES benchmark (google/frames-benchmark, Apache-2.0): download and fixed-seed sampling."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from frugal_dr.config import DATA_DIR

FRAMES_URL = "https://huggingface.co/datasets/google/frames-benchmark/resolve/main/test.tsv"
SAMPLE_SEED = 20261208
SAMPLE_SIZE = 50


@dataclass
class Item:
    id: str
    question: str
    answer: str
    reasoning_types: str


def download(path: Path = DATA_DIR / "frames_test.tsv") -> Path:
    """Download the FRAMES test split if it is not present."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = httpx.get(FRAMES_URL, follow_redirects=True, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load(path: Path) -> list[Item]:
    """Parse the TSV (first, unnamed column is the row index used as ID)."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    header = rows[0]
    i_prompt, i_answer = header.index("Prompt"), header.index("Answer")
    i_types = header.index("reasoning_types")
    return [
        Item(
            id=f"frames-{r[0]}",
            question=r[i_prompt].strip(),
            answer=r[i_answer].strip(),
            reasoning_types=r[i_types].strip(),
        )
        for r in rows[1:]
        if len(r) > i_types
    ]


def sample(items: list[Item], n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> list[Item]:
    """Deterministic sample: sort by ID, then ``random.Random(seed).sample``."""
    pool = sorted(items, key=lambda it: int(it.id.split("-")[1]))
    return random.Random(seed).sample(pool, n)


def save_sample(items: list[Item], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(asdict(it)) for it in items) + "\n")


def load_sample(path: Path) -> list[Item]:
    return [Item(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
