#!/usr/bin/env python
"""Perplexity of Qwen3.5 baseline vs training-free looped configurations.

Example:
    python scripts/eval_perplexity.py --text-file sample.txt --output results/ppl.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

from looped_qwen.eval import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_TEXT,
    format_table,
    load_model_and_tokenizer,
    run_grid,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", help="Evaluation text (default: a short built-in sample).")
    src.add_argument("--text-file", type=Path, help="UTF-8 text file to evaluate on.")
    p.add_argument("--windows", nargs="+", default=["8-11", "12-15"], help="Inclusive layer windows.")
    p.add_argument("--iterations", nargs="+", type=int, default=[1, 2, 3], help="Loop counts K.")
    p.add_argument("--alphas", nargs="+", type=float, default=[0.3, 0.5, 0.7, 1.0], help="Damping values.")
    p.add_argument("--max-length", type=int, default=1024, help="Tokens per chunk.")
    p.add_argument("--max-chunks", type=int, default=4, help="Max chunks evaluated (0 = all).")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device-map", default="auto")
    p.add_argument("--no-pattern-check", action="store_true", help="Allow windows not aligned on the 4-layer motif.")
    p.add_argument("--output", type=Path, default=Path("results/perplexity.json"), help="JSON report path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    text = args.text_file.read_text(encoding="utf-8") if args.text_file else (args.text or DEFAULT_TEXT)

    model, tokenizer = load_model_and_tokenizer(args.model_id, args.dtype, args.device_map)
    report = run_grid(
        model,
        tokenizer,
        text,
        windows=args.windows,
        iterations=args.iterations,
        alphas=args.alphas,
        max_length=args.max_length,
        max_chunks=args.max_chunks or None,
        pattern_period=None if args.no_pattern_check else 4,
    )
    report["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "text"}
    report["model_id"] = args.model_id

    print(format_table(report))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nJSON report written to {args.output}")

    if any(v != 0.0 for v in report["parity_max_abs_diff"].values()):
        # Expected to be exactly 0; a tiny value can come from non-deterministic GPU kernels,
        # a large one means the loop hooks interfere with the model (investigate before trusting results).
        print("WARNING: K=1/alpha=1 does not reproduce the baseline exactly; see parity_max_abs_diff.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
