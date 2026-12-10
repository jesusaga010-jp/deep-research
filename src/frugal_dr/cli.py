"""Command line: ``frugal-dr run|sample|evaluate|reproduce|spend``."""

from __future__ import annotations

import argparse
import json
import sys

from frugal_dr.config import DATA_DIR, RESULTS_DIR

SAMPLE_PATH = DATA_DIR / "frames_sample.jsonl"


def cmd_run(args: argparse.Namespace) -> None:
    from frugal_dr.eval.runner import get_systems
    from frugal_dr.meter import metered
    from frugal_dr.runtime import Runtime

    rt = Runtime.create(fresh=args.fresh)
    with metered() as m:
        out = get_systems()[args.system](rt, args.question)
    print(out.report)
    print("\nSources:")
    for eid, ev in out.evidence.items():
        print(f"  [{eid}] {ev['title']} - {ev['url']}")
    print("\nUsage:", json.dumps(m.to_dict()))


def cmd_sample(args: argparse.Namespace) -> None:
    from frugal_dr.eval import frames

    items = frames.sample(frames.load(frames.download()), n=args.n, seed=args.seed)
    frames.save_sample(items, SAMPLE_PATH)
    print(f"wrote {len(items)} items to {SAMPLE_PATH.relative_to(DATA_DIR.parent)}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from frugal_dr.costs import BudgetExceeded
    from frugal_dr.eval import frames
    from frugal_dr.eval.report import build
    from frugal_dr.eval.runner import run_system
    from frugal_dr.runtime import Runtime

    if not SAMPLE_PATH.exists():
        sys.exit("missing data/frames_sample.jsonl: run `frugal-dr sample` first")
    items = frames.load_sample(SAMPLE_PATH)
    if args.offset or args.limit:
        items = items[args.offset : args.offset + args.limit if args.limit else None]
    out_dir = RESULTS_DIR / (args.out or "runs")
    rt = Runtime.create(fresh=args.fresh, eval_mode=True)
    for name in args.systems:
        try:
            run_system(
                rt, name, items, workers=args.workers, resume=not args.restart, out_dir=out_dir
            )
        except BudgetExceeded as err:
            print(f"STOPPED by budget guard: {err}")
            break
    if out_dir == RESULTS_DIR / "runs":
        build()


def cmd_reproduce(_: argparse.Namespace) -> None:
    from frugal_dr.eval.report import build

    if not list((RESULTS_DIR / "runs").glob("*.jsonl")):
        sys.exit("no run logs in results/runs/: run `frugal-dr evaluate` first")
    m = build()
    for k, v in m["systems"].items():
        print(
            f"{k:14s} n={v['n']:3d} acc={v['accuracy']:.3f} "
            f"cite_prec={v['citation_precision']:.3f} cost=${v['cost_usd_mean']:.5f}"
        )
    print("wrote results/metrics.json, results/tables.md, results/figures/")


def cmd_spend(_: argparse.Namespace) -> None:
    from frugal_dr.config import BUDGET_CAPS, STOP_FRACTION
    from frugal_dr.eval.report import spend_totals

    for p, v in spend_totals().items():
        cap = BUDGET_CAPS.get(p)
        extra = f" / cap ${cap:.2f} (stop at {STOP_FRACTION:.0%})" if cap else ""
        print(f"{p}: ${v:.4f}{extra}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="frugal-dr", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="answer one question")
    p.add_argument("question")
    p.add_argument("--system", default="A_cartesian")
    p.add_argument("--fresh", action="store_true", help="ignore cached API responses")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("sample", help="download FRAMES and write the fixed-seed sample")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261208)
    p.set_defaults(func=cmd_sample)
    p = sub.add_parser("evaluate", help="run systems on the sample (spends money)")
    p.add_argument("--systems", nargs="+", default=["closed_book", "rag", "A_cartesian"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--fresh", action="store_true", help="ignore cached API responses")
    p.add_argument("--restart", action="store_true", help="discard existing run logs first")
    p.add_argument("--out", default="", help="subfolder of results/ (default: runs)")
    p.set_defaults(func=cmd_evaluate)
    sub.add_parser(
        "reproduce", help="recompute metrics/tables/figures from logs (free)"
    ).set_defaults(func=cmd_reproduce)
    sub.add_parser("spend", help="show real spend from the ledger").set_defaults(func=cmd_spend)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
