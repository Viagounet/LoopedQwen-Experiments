"""Batched generation without a cache for looped models, and the cached HF baseline.

:func:`generate_recompute` re-runs the full sequence for every new token, for the looped
model or, with ``config=None``, for the unmodified one. The second case is the fair
reference of the loop: same code, same padding, no cache. :func:`generate_cached` is the
usual HF ``generate``; comparing the two baselines isolates the implementation effect.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import torch

from .config import LoopConfig
from .looped import LoopedQwen

#: Tokens decoded at each step to look for a stop string (longer than any we use).
_STOP_TAIL_TOKENS = 16


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int = 384
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    seed: int = 0
    stop_strings: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False  # always produce max_new_tokens (speed runs)

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.ignore_eos and (self.stop_strings or self.stop_token_ids):
            raise ValueError("ignore_eos excludes stop strings and stop tokens")


@dataclass
class Generation:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    finish_reason: str  # "stop" or "length"


@dataclass
class GenerationBatch:
    """Results in prompt order, plus the cost of the batch."""

    generations: list[Generation]
    seconds: float
    steps: int
    positions_processed: int  # token positions sent through the model, padding included
    loop_iterations: int  # passes over the window per forward (1 = unmodified model)
    iteration_stats: list[dict[str, float]] = field(default_factory=list)  # prompt forward only

    @property
    def new_tokens(self) -> int:
        return sum(len(g.token_ids) for g in self.generations)

    @property
    def seconds_per_token(self) -> float:
        return self.seconds / max(1, self.new_tokens)


def left_pad(prompts: Sequence[Sequence[int]], pad_id: int, device: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if not prompts or any(len(p) == 0 for p in prompts):
        raise ValueError("prompts must be non-empty")
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt):] = torch.tensor(list(prompt), dtype=torch.long)
        mask[row, width - len(prompt):] = 1
    return ids.to(device), mask.to(device)


def sample_next(logits: torch.Tensor, settings: GenerationSettings, generator: Optional[torch.Generator]) -> torch.Tensor:
    """Next token per row from ``[batch, vocab]`` logits: greedy, or temperature + top-p."""
    if settings.temperature == 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.float() / settings.temperature, dim=-1)
    if settings.top_p < 1:
        ordered, index = probs.sort(dim=-1, descending=True)
        # Drop a token when the tokens before it already reach top_p; the first always stays.
        ordered[ordered.cumsum(dim=-1) - ordered >= settings.top_p] = 0.0
        probs = torch.zeros_like(probs).scatter(-1, index, ordered)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def truncate_at_stop(text: str, stop_strings: Sequence[str]) -> tuple[str, bool]:
    cuts = [at for at in (text.find(s) for s in stop_strings) if at >= 0]
    return (text[: min(cuts)], True) if cuts else (text, False)


def _device_of(model: Any) -> torch.device:
    return next(model.parameters()).device


def _now(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _finish(tokenizer: Any, tokens: list[int], prompt_tokens: int, stopped: bool, settings: GenerationSettings) -> Generation:
    text, cut = truncate_at_stop(tokenizer.decode(tokens, skip_special_tokens=True), settings.stop_strings)
    return Generation(text, tokens, prompt_tokens, "stop" if stopped or cut else "length")


@torch.inference_mode()
def generate_recompute(
    wrapper: LoopedQwen,
    tokenizer: Any,
    prompts: Sequence[Sequence[int]],
    settings: GenerationSettings,
    config: Optional[LoopConfig] = None,
    pad_id: int = 0,
) -> GenerationBatch:
    """Generate for a batch of token-id prompts; ``config=None`` runs the unmodified model."""
    device = _device_of(wrapper.model)
    ids, mask = left_pad(prompts, pad_id, device)
    generator = None
    if settings.temperature > 0:
        generator = torch.Generator(device=device).manual_seed(settings.seed)

    outputs: list[list[int]] = [[] for _ in prompts]
    stopped = [False] * len(prompts)
    active = list(range(len(prompts)))  # prompt index of each row still in the batch
    stop_ids = set(settings.stop_token_ids)
    collect, positions, steps = wrapper.collect_stats, 0, 0
    iteration_stats: list[dict[str, float]] = []

    start = _now(device)
    try:
        for step in range(settings.max_new_tokens):
            # The diagnostics synchronise the GPU at every iteration: first forward only.
            wrapper.collect_stats = collect and step == 0
            position_ids = (mask.cumsum(dim=-1) - 1).clamp_min(0)
            hidden = wrapper.hidden_states(ids, mask, config=config, baseline=config is None, position_ids=position_ids)
            if step == 0:
                iteration_stats = [asdict(s) for s in wrapper.last_stats]
            steps += 1
            positions += ids.numel()
            next_ids = sample_next(wrapper.lm_head(hidden[:, -1, :]), settings, generator)

            keep = []
            for row, token in enumerate(next_ids.tolist()):
                index = active[row]
                outputs[index].append(token)
                done = token in stop_ids
                if not done and settings.stop_strings:
                    tail = tokenizer.decode(outputs[index][-_STOP_TAIL_TOKENS:], skip_special_tokens=True)
                    done = any(s in tail for s in settings.stop_strings)
                stopped[index] = done
                if not done:
                    keep.append(row)
            if not keep:
                break
            ids = torch.cat([ids, next_ids.unsqueeze(1)], dim=1)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            if len(keep) < len(active):
                rows = torch.tensor(keep, device=device)
                ids, mask = ids[rows], mask[rows]
                active = [active[row] for row in keep]
                first = int(mask.any(dim=0).int().argmax())  # drop columns that are now all padding
                ids, mask = ids[:, first:], mask[:, first:]
    finally:
        wrapper.collect_stats = collect
    seconds = _now(device) - start

    return GenerationBatch(
        generations=[
            _finish(tokenizer, tokens, len(prompt), done, settings)
            for tokens, prompt, done in zip(outputs, prompts, stopped)
        ],
        seconds=seconds,
        steps=steps,
        positions_processed=positions,
        loop_iterations=1 if config is None else config.iterations,
        iteration_stats=iteration_stats,
    )


@torch.inference_mode()
def generate_cached(
    model: Any, tokenizer: Any, prompts: Sequence[Sequence[int]], settings: GenerationSettings, pad_id: int = 0
) -> GenerationBatch:
    """Unmodified model through HF ``generate`` with its cache."""
    device = _device_of(model)
    ids, mask = left_pad(prompts, pad_id, device)
    kwargs: dict[str, Any] = {"do_sample": settings.temperature > 0}
    if settings.temperature > 0:
        torch.manual_seed(settings.seed)
        kwargs.update(temperature=settings.temperature, top_p=settings.top_p, top_k=0)
    if settings.stop_strings:
        kwargs.update(stop_strings=list(settings.stop_strings), tokenizer=tokenizer)
    if settings.stop_token_ids:
        kwargs["eos_token_id"] = list(settings.stop_token_ids)
    if settings.ignore_eos:
        kwargs["min_new_tokens"] = settings.max_new_tokens

    start = _now(device)
    sequences = model.generate(
        input_ids=ids, attention_mask=mask, max_new_tokens=settings.max_new_tokens, pad_token_id=pad_id,
        use_cache=True, **kwargs,
    )
    seconds = _now(device) - start

    new = sequences[:, ids.shape[1]:].tolist()
    stop_ids = set(settings.stop_token_ids)
    generations = []
    for row, prompt in zip(new, prompts):
        tokens, stopped = [], False
        for token in row:
            if token in stop_ids:
                tokens.append(token)
                stopped = True
                break
            if token == pad_id and not settings.ignore_eos:  # HF pads the rows a stop string finished early
                break
            tokens.append(token)
        if stopped and pad_id in stop_ids:
            # That last token may be padding after a stop string, not a generated one.
            before = tokenizer.decode(tokens[:-1], skip_special_tokens=True)
            if truncate_at_stop(before, settings.stop_strings)[1]:
                tokens.pop()
        generations.append(_finish(tokenizer, tokens, len(prompt), stopped, settings))
    steps = len(new[0])
    return GenerationBatch(
        generations=generations,
        seconds=seconds,
        steps=steps,
        positions_processed=ids.numel() + len(prompts) * max(0, steps - 1),
        loop_iterations=1,
    )
