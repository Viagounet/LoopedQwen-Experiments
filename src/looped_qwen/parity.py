"""Compare SGLang's per-token log-probs with the full-sequence HF forward (the oracle).

SGLang decodes greedily with its cache; HF then scores the same tokens in one forward
without a cache. If two loop iterations shared a KV or DeltaNet slot, the generated
positions would drift while the prompt positions stayed fine, hence the two statistics.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch

from .config import LoopConfig
from .looped import LoopedQwen


@torch.inference_mode()
def token_logprobs(wrapper: LoopedQwen, token_ids: Sequence[int], config: Optional[LoopConfig]) -> list[float]:
    """Log-prob of tokens 1..n-1 given their prefix; ``config=None`` is the plain model."""
    ids = torch.tensor([list(token_ids)], device=next(wrapper.model.parameters()).device)
    hidden = wrapper.hidden_states(ids, torch.ones_like(ids), config=config, baseline=config is None)
    logprobs = torch.log_softmax(wrapper.lm_head(hidden[0, :-1]).float(), dim=-1)
    return logprobs.gather(-1, ids[0, 1:, None]).squeeze(-1).tolist()


def compare_logprobs(reference: Sequence[float], other: Sequence[float], prompt_tokens: int) -> dict[str, Any]:
    """Absolute differences, split between prompt (prefill) and generated (decode) tokens."""
    if len(reference) != len(other):
        raise ValueError(f"{len(reference)} reference log-probs for {len(other)}")
    deltas = [abs(a - b) for a, b in zip(reference, other)]
    prefill, decode = deltas[: prompt_tokens - 1], deltas[prompt_tokens - 1 :]
    if not prefill or not decode:
        raise ValueError("need at least two prompt tokens and one generated token")
    return {
        "prefill_mean": sum(prefill) / len(prefill), "prefill_max": max(prefill),
        "decode_mean": sum(decode) / len(decode), "decode_max": max(decode), "decode_tokens": len(decode),
    }


def verdict(rows: Sequence[dict[str, Any]], mean_tolerance: float = 0.05, decode_ratio: float = 3.0) -> dict[str, Any]:
    """Pass when both means are small and decoding is not much worse than prefill.

    The tolerance is a starting point for bf16 with different kernels, not a measured
    value: calibrate it on the unmodified model, which goes through the same check.
    """
    prefill = sum(r["prefill_mean"] for r in rows) / len(rows)
    decode = sum(r["decode_mean"] for r in rows) / len(rows)
    ok = prefill <= mean_tolerance and decode <= max(mean_tolerance, decode_ratio * prefill)
    return {"ok": ok, "prefill_mean": prefill, "decode_mean": decode, "mean_tolerance": mean_tolerance}
