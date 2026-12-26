"""Baseline vs looped benchmarks on the local GPU; everything goes to logs/<date>_<name>/.

    python scripts/run_benchmarks.py --estimate-only
    python scripts/run_benchmarks.py --benchmarks gsm8k --n 8 --name smoke
    python scripts/run_benchmarks.py --configs baseline-cache baseline-nocache 12-15:2:0.5 12-15:3:0.5

Needs transformers (with qwen3_5), datasets and accelerate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen.bench_plan import add_benchmark_arguments, describe_plan, plan_from_args  # noqa: E402
from looped_qwen.logging_utils import RunLogger  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_benchmark_arguments(parser)
    parser.add_argument("--logs-root", default="logs")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this time (0: no limit)")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args(argv)

    plan = plan_from_args(args)
    print(describe_plan(plan, args.gpu))
    if args.estimate_only:
        return

    from looped_qwen.bench_runner import run_plan

    logger = RunLogger(args.name, args.logs_root, config={**plan, "dtype": args.dtype, "where": "local"})
    logger.write_cost({"where": "local", "actual_usd": 0.0})
    run_plan(plan, logger, args.dtype, max_seconds=args.max_minutes * 60 or None)
    print(f"logs: {logger.dir}")


if __name__ == "__main__":
    main()
