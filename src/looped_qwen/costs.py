"""Modal cost estimates and budget guard (torch-free, runs on the client).

Prices: https://modal.com/pricing, read on 2026-12-26, in USD per second. Region pinning
and non-preemptible execution cost more and are not used by our scripts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

GPU_USD_PER_S = {
    "L4": 0.000206,
    "A10G": 0.000275,  # listed as "A10"
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
}
CPU_USD_PER_CORE_S = 0.0000131
MEMORY_USD_PER_GIB_S = 0.00000222

#: ASSUMED sustained FLOP/s of a bf16 full-sequence forward (roughly a third of the
#: peak). Not measured: recalibrate with a ``--calibrate`` run before a long one.
ASSUMED_FLOPS = {"L4": 2.0e13, "A10G": 4.0e13, "A100-40GB": 1.0e14, "A100-80GB": 1.0e14, "H100": 2.5e14}

#: ASSUMED new tokens/s of the unmodified model in SGLang with 32-64 concurrent requests.
ASSUMED_SGLANG_TOKENS_PER_S = {
    "L4": 1500.0, "A10G": 2500.0, "A100-40GB": 5000.0, "A100-80GB": 5000.0, "H100": 9000.0,
}

#: Default speed grid on L4, by hand from the rates above: cache-free HF 16 min, training 11,
#: three SGLang engines 8, start-up 4, rounded up.
SPEED_RUN_SECONDS = 2400.0

#: Text parameters applied per token by Qwen3.5-2B (order of magnitude; embeddings excluded).
TEXT_PARAMS = 1.8e9
NUM_LAYERS = 24

#: Raised from 50 on 2026-12-27: +20 USD authorized by the user for the two HotpotQA GRPO
#: runs (10 USD each, enforced by their timeout ceilings).
BUDGET_TOTAL_USD = 70.0
CREDITS_NOW_USD = 25.0


@dataclass(frozen=True)
class CostEstimate:
    gpu: str
    seconds: float
    expected_usd: float
    ceiling_usd: float  # price of running until the timeout
    timeout_s: int

    def describe(self) -> str:
        return (
            f"GPU {self.gpu}: ~{self.seconds / 60:.0f} min, ~${self.expected_usd:.2f} "
            f"(ceiling at the {self.timeout_s // 60} min timeout: ${self.ceiling_usd:.2f})"
        )


def container_usd(gpu: str, seconds: float, cpu_cores: float = 4.0, memory_gib: float = 16.0) -> float:
    if gpu not in GPU_USD_PER_S:
        raise ValueError(f"unknown GPU {gpu!r}; known: {sorted(GPU_USD_PER_S)}")
    rate = GPU_USD_PER_S[gpu] + cpu_cores * CPU_USD_PER_CORE_S + memory_gib * MEMORY_USD_PER_GIB_S
    return rate * seconds


def estimate(gpu: str, seconds: float, timeout_s: int, cpu_cores: float = 4.0, memory_gib: float = 16.0) -> CostEstimate:
    return CostEstimate(
        gpu=gpu,
        seconds=seconds,
        expected_usd=container_usd(gpu, min(seconds, timeout_s), cpu_cores, memory_gib),
        ceiling_usd=container_usd(gpu, timeout_s, cpu_cores, memory_gib),
        timeout_s=timeout_s,
    )


def recompute_seconds(
    gpu: str,
    examples: int,
    prompt_tokens: int,
    new_tokens: int,
    extra_layers: int = 0,
    flops: Optional[float] = None,
) -> float:
    """Generation time without a cache: every new token re-runs the whole sequence.

    Tokens processed per example = sum over steps of (prompt + step), and each costs
    2 FLOPs per parameter, scaled by the layers the loop adds.
    """
    processed = examples * (prompt_tokens * new_tokens + new_tokens * (new_tokens - 1) / 2)
    params = TEXT_PARAMS * (NUM_LAYERS + extra_layers) / NUM_LAYERS
    return processed * 2 * params / (flops or ASSUMED_FLOPS[gpu])


def sglang_seconds(gpu: str, examples: int, prompt_tokens: int, new_tokens: int, extra_layers: int = 0) -> float:
    """Cached, batched generation: assumed decode rate, plus the prefill FLOPs."""
    layers = (NUM_LAYERS + extra_layers) / NUM_LAYERS
    prefill = examples * prompt_tokens * 2 * TEXT_PARAMS * layers / ASSUMED_FLOPS[gpu]
    return prefill + examples * new_tokens * layers / ASSUMED_SGLANG_TOKENS_PER_S[gpu]


def grpo_step_seconds(
    gpu: str, prompts: int, samples: int, prompt_tokens: int, new_tokens: int, extra_layers: int = 0,
    use_ref: bool = False,
) -> dict[str, float]:
    """One GRPO step on a single GPU, by phase. ASSUMED constants: a plan, not a measurement."""
    sequences = prompts * samples
    params = TEXT_PARAMS * (NUM_LAYERS + extra_layers) / NUM_LAYERS
    forward = sequences * (prompt_tokens + new_tokens) * 2 * params / ASSUMED_FLOPS[gpu]
    return {
        "gen": sglang_seconds(gpu, sequences, prompt_tokens, new_tokens, extra_layers),
        "old_log_prob": forward,
        "ref": forward if use_ref else 0.0,
        "update_actor": 4 * forward,  # forward, checkpointed forward, backward (twice a forward)
        "update_weights": 15.0,  # weight copy, sleep/wake-up, optimizer offload
    }


def grpo_run_seconds(gpu: str, steps: int, extra_layers: int = 0) -> float:
    """Whole pilot run with the sizes of ``configs/verl_grpo_gsm8k.yaml`` (32 x 8 samples)."""
    startup = 600.0  # ASSUMED: download, Ray, FSDP and SGLang start, first validation
    # ASSUMED lengths: about 470 prompt tokens and 250 generated ones.
    step = sum(grpo_step_seconds(gpu, 32, 8, 470, 250, extra_layers).values())
    return startup + steps * step


def sft_run_seconds(steps: int, batch_size: int, extra_layers: int = 0) -> float:
    """SFT run of ``scripts/modal_sft.py`` on an A100. ASSUMED constants, not measured.

    1500 tokens/s is below what the speed run measured for a forward and backward on an L4
    (1700 to 1900), and examples are taken to be 700 tokens long once padded.
    """
    startup_and_save = 600.0
    return startup_and_save + steps * batch_size * 700 / 1500.0 * (NUM_LAYERS + extra_layers) / NUM_LAYERS


def spent_usd(logs_root: Union[str, Path] = "logs") -> float:
    """Total of the runs recorded in ``logs/*/cost.json`` (actual cost, else its ceiling)."""
    total = 0.0
    for path in sorted(Path(logs_root).glob("*/cost.json")):
        cost: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        actual = cost.get("actual_usd")
        total += float(cost.get("ceiling_usd") or 0.0) if actual is None else float(actual)
    return total


def check_budget(
    ceilings_usd: Sequence[float], already_spent_usd: float, limit_usd: float = CREDITS_NOW_USD
) -> None:
    """Refuse a launch whose worst case does not fit in what is left."""
    if limit_usd > BUDGET_TOTAL_USD:
        raise ValueError(f"limit ${limit_usd:.2f} is above the total budget of ${BUDGET_TOTAL_USD:.2f}")
    worst = sum(ceilings_usd)
    if already_spent_usd + worst > limit_usd:
        raise ValueError(
            f"worst case ${worst:.2f} + already logged ${already_spent_usd:.2f} is above ${limit_usd:.2f}; "
            "shorten the timeout or the run"
        )
