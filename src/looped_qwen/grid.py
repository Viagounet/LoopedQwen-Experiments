"""Torch-free helpers: build the config grid and format the report table.

Kept free of torch/transformers so the Modal local entrypoint can validate arguments and
print results on a machine without torch.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Optional, Sequence

from .config import LoopConfig


def build_grid(
    windows: Sequence[str], iterations: Sequence[int], alphas: Sequence[float], pattern_period: Optional[int] = 4
) -> list[LoopConfig]:
    """Cartesian product windows x iterations x alphas (validates every config)."""
    return [
        LoopConfig.from_window(w, iterations=k, alpha=a, pattern_period=pattern_period)
        for w, k, a in itertools.product(windows, iterations, alphas)
    ]


def format_table(report: dict[str, Any]) -> str:
    """Plain-text table: baseline, then one row per configuration in run order."""
    base_ppl = report["baseline"]["ppl"]
    lines = [
        f"tokens={report['tokens']}  chunks={report['num_chunks']}  "
        f"parity(K=1,a=1 vs baseline, max|diff|)={report['parity_max_abs_diff']}",
        f"{'config':<22} {'window':>7} {'K':>2} {'alpha':>6} {'ppl':>12} {'x base':>8} {'last rms':>9} {'last upd':>9}",
        f"{'baseline':<22} {'-':>7} {'-':>2} {'-':>6} {base_ppl:>12.3f} {1.0:>8.3f} {'-':>9} {'-':>9}",
    ]
    for r in report["results"]:
        last = r["stats"][0][-1] if r["stats"] and r["stats"][0] else None
        rms = f"{last['rms_out']:.2f}" if last else "-"
        upd = f"{last['update_rel']:.3f}" if last else "-"
        ratio = r["ppl"] / base_ppl if base_ppl and math.isfinite(r["ppl"]) else float("inf")
        lines.append(
            f"{r['label']:<22} {r['window']:>7} {r['iterations']:>2} {str(r['alpha']):>6} "
            f"{r['ppl']:>12.3f} {ratio:>8.3f} {rms:>9} {upd:>9}"
        )
    return "\n".join(lines)
