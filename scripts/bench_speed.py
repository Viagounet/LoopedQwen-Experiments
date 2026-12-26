"""Inference and training speed on the local GPU: HF without cache, HF with cache, SGLang.

    python scripts/bench_speed.py                                  # everything
    python scripts/bench_speed.py --engines sglang --configs baseline-cache 12-15:2:0.5 12-15:3:0.5
    python scripts/bench_speed.py --engines train --batch-sizes 1 4 --prompt-lengths 512
    python scripts/bench_speed.py --from-verl logs/<grpo run>/verl  # GRPO step by phase, no GPU

The protocol is described in looped_qwen/speed.py and docs/benchmarks_grpo.md. SGLang needs
the patch of patches/ for looped configs. On Modal: scripts/modal_benchmarks.py::speed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen.bench_runner import DEFAULT_CONFIGS, parse_config  # noqa: E402
from looped_qwen.logging_utils import RunLogger  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="speed")
    parser.add_argument("--logs-root", default="logs")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-2B-Base")
    parser.add_argument("--engines", nargs="+", choices=("hf", "train", "sglang"), default=["hf", "train", "sglang"])
    parser.add_argument("--configs", nargs="+", default=list(DEFAULT_CONFIGS))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-positions", type=int, default=150_000,
                        help="skip cache-free cells that process more token positions per call")
    parser.add_argument("--max-minutes", type=float, default=0, help="stop between cells after this time (0: no limit)")
    parser.add_argument("--from-verl", type=Path, help="only import the logs of a verl run (step time by phase)")
    args = parser.parse_args(argv)

    if args.from_verl:
        from looped_qwen.verl_run import import_verl_logs

        logger = RunLogger(args.name, args.logs_root, config={"from_verl": args.from_verl})
        logger.write_cost({"where": "local", "actual_usd": 0.0})
        import_verl_logs(logger, args.from_verl)
        print(f"logs: {logger.dir}")
        return

    from looped_qwen.speed import Grid, run_speed

    grid = Grid(tuple(args.batch_sizes), tuple(args.prompt_lengths), args.new_tokens, args.repeats, args.seed)
    configs = [parse_config(c) for c in args.configs]
    logger = RunLogger(args.name, args.logs_root, config={**vars(args), "where": "local"})
    logger.write_cost({"where": "local", "actual_usd": 0.0})
    run_speed(logger, args.model_id, args.engines, configs, grid, args.max_positions, args.max_minutes * 60 or None)
    print(f"logs: {logger.dir}")


if __name__ == "__main__":
    main()
