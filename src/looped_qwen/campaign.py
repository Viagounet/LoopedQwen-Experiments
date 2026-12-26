"""The planned Modal runs, in order, with their cost under the assumptions of ``costs``.

Tier 1 fits the credits available now ($25), timeouts included. Tier 2 adds the runs that
need the full budget ($50); its sizes should be revised with the timings tier 1 measures.
"""

from __future__ import annotations

from dataclasses import dataclass

from .bench_plan import make_plan, total_seconds
from .costs import BUDGET_TOTAL_USD, CREDITS_NOW_USD, SPEED_RUN_SECONDS, CostEstimate, estimate, grpo_run_seconds

LOOPED = ["12-15:2:0.5", "12-15:3:0.5"]
BENCH = {"cpu_cores": 4.0, "memory_gib": 24.0}  # as in scripts/modal_benchmarks.py
GRPO = {"cpu_cores": 8.0, "memory_gib": 64.0}  # as in scripts/modal_verl_grpo.py


@dataclass(frozen=True)
class PlannedRun:
    tier: int
    name: str
    purpose: str
    cost: CostEstimate


def _bench_seconds(gpu: str, benchmarks: list[str], configs: list[str], n: int, batch: int, backend: str) -> float:
    return total_seconds(make_plan(benchmarks, configs, n, batch_size=batch, backend=backend), gpu)


def campaign() -> list[PlannedRun]:
    every = ["gsm8k", "math", "hotpotqa"]
    hf_check = _bench_seconds("L4", ["gsm8k"], ["baseline-cache", "baseline-nocache", LOOPED[0]], 16, 16, "hf")
    main = _bench_seconds("L4", every, ["baseline-cache", *LOOPED], 0, 64, "sglang")
    large = _bench_seconds("L4", every, ["baseline-cache", *LOOPED], 500, 64, "sglang")

    trained_k2 = _bench_seconds("L4", every, LOOPED[:1], 500, 64, "sglang")
    trained_base = _bench_seconds("L4", every, ["baseline-cache"], 500, 64, "sglang")

    def run(tier, name, purpose, gpu, seconds, timeout_min, resources):
        return PlannedRun(tier, name, purpose, estimate(gpu, seconds, timeout_min * 60, **resources))

    return [
        run(1, "perplexity", "real model, K=1 parity, loop grid", "L4", 900, 30, BENCH),
        run(1, "parity", "SGLang log-probs vs HF", "L4", 900, 30, BENCH),
        run(1, "speed", "HF / SGLang / training speed", "L4", SPEED_RUN_SECONDS, 60, BENCH),
        run(1, "bench-hf-check", "HF end-to-end check, GSM8K n=16", "L4", hf_check, 45, BENCH),
        run(1, "bench-sglang", "3 benchmarks, n=200/100/100", "L4", main, 60, BENCH),
        run(1, "grpo-smoke", "verl, 2 steps, K=2", "A100-80GB", grpo_run_seconds("A100-80GB", 2, 4), 40, GRPO),
        run(1, "grpo-pilot-k2", "verl, 50 steps, K=2", "A100-80GB", grpo_run_seconds("A100-80GB", 50, 4), 120, GRPO),
        run(2, "grpo-pilot-base", "same, unmodified model", "A100-80GB", grpo_run_seconds("A100-80GB", 50), 120, GRPO),
        run(2, "bench-sglang-500", "3 benchmarks, n=500 each", "L4", large, 90, BENCH),
        run(2, "bench-trained-k2", "K=2 checkpoint, n=500", "L4", trained_k2, 45, BENCH),
        run(2, "bench-trained-base", "baseline checkpoint, n=500", "L4", trained_base, 45, BENCH),
        run(2, "grpo-k2-seed1", "second seed, K=2", "A100-80GB", grpo_run_seconds("A100-80GB", 50, 4), 120, GRPO),
        run(2, "grpo-base-seed1", "second seed, baseline", "A100-80GB", grpo_run_seconds("A100-80GB", 50), 120, GRPO),
    ]


def describe_campaign() -> str:
    lines = ["| tier | run | purpose | GPU | est. min | est. $ | timeout | ceiling $ |", "|---|---|---|---|---|---|---|---|"]
    expected = ceiling = 0.0
    runs = campaign()
    for i, r in enumerate(runs):
        expected += r.cost.expected_usd
        ceiling += r.cost.ceiling_usd
        lines.append(
            f"| {r.tier} | {r.name} | {r.purpose} | {r.cost.gpu} | {r.cost.seconds / 60:.0f} | {r.cost.expected_usd:.2f} "
            f"| {r.cost.timeout_s // 60} min | {r.cost.ceiling_usd:.2f} |"
        )
        if i + 1 == len(runs) or runs[i + 1].tier != r.tier:
            limit = CREDITS_NOW_USD if r.tier == 1 else BUDGET_TOTAL_USD
            lines.append(f"| {r.tier} | **cumulated** | limit ${limit:.0f} | | | **{expected:.2f}** | | **{ceiling:.2f}** |")
    return "\n".join(lines)
