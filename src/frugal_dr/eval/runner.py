"""Run systems over the FRAMES sample, judge them, and save public + private logs."""

from __future__ import annotations

import contextvars
import json
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from frugal_dr.agents.base import AgentOutput
from frugal_dr.config import RESULTS_DIR
from frugal_dr.costs import BudgetExceeded
from frugal_dr.eval.frames import Item
from frugal_dr.eval.judge import judge_accuracy, judge_citations
from frugal_dr.llm import LLMError
from frugal_dr.meter import metered
from frugal_dr.runtime import Runtime

System = Callable[[Runtime, str], AgentOutput]

RUNS_DIR = RESULTS_DIR / "runs"
PRIVATE_DIR = RESULTS_DIR / "private"


def get_systems() -> dict[str, System]:
    """Registry of evaluated systems (imported lazily to keep start-up light)."""
    from frugal_dr.agents.baselines import closed_book, simple_rag
    from frugal_dr.agents.cartesian import CartesianAgent, CartesianConfig
    from frugal_dr.agents.librarian import LibrarianAgent

    systems: dict[str, System] = {
        "closed_book": closed_book,
        "rag": simple_rag,
        "A_cartesian": CartesianAgent(),
        "A_bm25_only": CartesianAgent(CartesianConfig(use_vectors=False)),
        "B_librarian": LibrarianAgent(),
    }
    return systems


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}


def run_one(rt: Runtime, system: System, name: str, item: Item) -> dict:
    """Run, judge and return the public record; the private trace is written to disk."""
    t0 = time.monotonic()
    error = None
    with metered() as m:
        try:
            out = system(rt, item.question)
        except BudgetExceeded:
            raise
        except Exception as err:  # recorded as a failed question, never silently dropped
            out = AgentOutput(report="", final_answer="")
            error = f"{type(err).__name__}: {err}"
            trace_txt = traceback.format_exc()
        else:
            trace_txt = ""
    latency = time.monotonic() - t0
    agent_meter = m.to_dict()
    judge_error = None
    with metered() as jm:
        acc = judge_accuracy(rt.llm, item.question, item.answer, out.final_answer, out.report)
        try:
            cites = judge_citations(rt.llm, out.report, out.evidence) if out.evidence else []
        except LLMError as err:  # recorded; the question still counts for accuracy
            cites, judge_error = [], str(err)
    record = {
        "id": item.id,
        "system": name,
        "question": item.question,
        "gold": item.answer,
        "reasoning_types": item.reasoning_types,
        "final_answer": out.final_answer,
        "report": out.report,
        "citations": {
            k: {"url": v["url"], "title": v.get("title", "")} for k, v in out.evidence.items()
        },
        "judge": acc,
        "citation_judgments": cites,
        "meter": agent_meter,
        "judge_meter": jm.to_dict(),
        "latency_s": round(latency, 2),
        "error": error,
        "judge_error": judge_error,
        "notes": out.notes,
    }
    priv = PRIVATE_DIR / name
    priv.mkdir(parents=True, exist_ok=True)
    (priv / f"{item.id}.json").write_text(
        json.dumps(
            {
                "record": record,
                "evidence": out.evidence,
                "trace": out.trace,
                "traceback": trace_txt,
            },
            indent=1,
            default=str,
        )
    )
    return record


def run_system(
    rt: Runtime,
    name: str,
    items: list[Item],
    workers: int = 3,
    resume: bool = True,
    out_dir: Path = RUNS_DIR,
) -> Path:
    """Run one system over ``items``, appending one JSON line per question."""
    system = get_systems()[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.jsonl"
    if not resume and path.exists():
        path.unlink()
    todo = [it for it in items if it.id not in _done_ids(path)]
    lock = threading.Lock()

    def task(it: Item) -> None:
        rec = run_one(rt, system, name, it)
        with lock, path.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[{name}] {it.id} correct={rec['judge']['correct']} "
            f"cost=${rec['meter']['cost_usd'] + rec['meter']['search_cost_usd']:.4f} "
            f"t={rec['latency_s']}s err={rec['error']}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(contextvars.copy_context().run, task, it) for it in todo]
        for f in futures:
            f.result()
    # Keep the file in sample order for readability.
    order = {it.id: i for i, it in enumerate(items)}
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    lines.sort(key=lambda ln: order.get(json.loads(ln)["id"], 10**9))
    path.write_text("\n".join(lines) + "\n")
    return path


def load_runs(out_dir: Path = RUNS_DIR) -> dict[str, list[dict]]:
    runs = {}
    for p in sorted(out_dir.glob("*.jsonl")):
        runs[p.stem] = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    return runs
