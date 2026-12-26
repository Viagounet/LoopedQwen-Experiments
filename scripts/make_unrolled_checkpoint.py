"""Write an unrolled (deeper) Qwen3.5 checkpoint equal to the loop with alpha = 1.

    python scripts/make_unrolled_checkpoint.py --source DIR --target NEW_DIR --window 12-15 --iterations 2

``--source`` is a local HF snapshot directory. The copies are independent weights. A
damped loop (alpha < 1) cannot be written this way: see docs/verl_sglang.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen.config import LoopConfig  # noqa: E402
from looped_qwen.unroll import REPORT_NAME, unroll_checkpoint  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True, help="must not exist yet")
    parser.add_argument("--window", default="12-15", help="inclusive, aligned on 4 layers")
    parser.add_argument("--iterations", type=int, default=2)
    args = parser.parse_args(argv)

    loop = LoopConfig.from_window(args.window, iterations=args.iterations, alpha=1.0)
    report = unroll_checkpoint(args.source, args.target, loop)
    print(
        f"{report['source_layers']} -> {report['unrolled_layers']} layers, {report['written_tensors']} tensors, "
        f"{report['total_bytes'] / 1e9:.2f} GB in {args.target} (map: {REPORT_NAME})"
    )


if __name__ == "__main__":
    main()
