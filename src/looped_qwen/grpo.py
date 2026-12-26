"""GSM8K reward used by verl, and the GRPO formulas as small reference functions.

Training itself runs in verl (``configs/verl_grpo_gsm8k.yaml``). verl loads this file by
path (``reward.custom_reward_function.path``), so it must only need the standard library
at import time. The formulas below are not used by verl: they pin down, with tests, what
we expect of it (zero advantage for equal rewards, clipping, no gradient on padding).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch

FORMAT_BONUS = 0.1
_FINAL_ANSWER = re.compile(r"####\s*(-?\$?\s?(?:\d[\d,]*(?:\.\d+)?|\.\d+))")


def _to_float(text: str) -> Optional[float]:
    try:
        return float(re.sub(r"[,$\s]", "", text))
    except ValueError:
        return None


def compute_score(
    data_source: str, solution_str: str, ground_truth: str, extra_info: Optional[dict[str, Any]] = None, **_: Any
) -> dict[str, float]:
    """``1`` for the exact answer plus ``FORMAT_BONUS`` for exactly one ``#### <number>``.

    Several markers earn nothing: otherwise listing guesses would be rewarded.
    """
    answers = _FINAL_ANSWER.findall(solution_str)
    well_formed = len(answers) == 1 and solution_str.count("####") == 1
    gold = _to_float(str(ground_truth))
    correct = well_formed and gold is not None and _to_float(answers[0]) == gold
    return {"score": float(correct) + FORMAT_BONUS * well_formed, "acc": float(correct), "format": float(well_formed)}


def group_advantages(rewards: "torch.Tensor", group_size: int, eps: float = 1e-6) -> "torch.Tensor":
    """Rewards ``[prompts * group_size]`` normalised within each group of samples."""
    if rewards.ndim != 1 or group_size < 2 or rewards.numel() % group_size:
        raise ValueError(f"need a flat tensor of whole groups of >= 2, got {tuple(rewards.shape)} / {group_size}")
    groups = rewards.view(-1, group_size)
    centered = groups - groups.mean(dim=1, keepdim=True)
    return (centered / (groups.std(dim=1, keepdim=True) + eps)).reshape(-1)


def grpo_loss(
    logprobs: "torch.Tensor",
    old_logprobs: "torch.Tensor",
    advantages: "torch.Tensor",
    mask: "torch.Tensor",
    clip: float = 0.2,
    ref_logprobs: "Optional[torch.Tensor]" = None,
    kl_coef: float = 0.0,
) -> "torch.Tensor":
    """Clipped policy loss over response tokens ``[batch, tokens]``, plus an optional KL term."""
    import torch

    mask = mask.to(logprobs.dtype)
    tokens = mask.sum().clamp_min(1.0)
    ratio = (logprobs - old_logprobs).exp()
    adv = advantages.unsqueeze(1)
    loss = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    if ref_logprobs is not None and kl_coef:
        log_ratio = ref_logprobs - logprobs
        loss = loss + kl_coef * (log_ratio.exp() - log_ratio - 1)  # low-variance KL(policy || ref)
    return (loss * mask).sum() / tokens
