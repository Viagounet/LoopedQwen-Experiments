"""Perplexity evaluation of baseline vs looped configurations (shared by local and Modal scripts).

``transformers`` is imported lazily so the core package only depends on torch.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from .config import LoopConfig
from .grid import build_grid, format_table
from .looped import LoopedQwen

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_TEXT",
    "EvalResult",
    "build_grid",
    "chunked_nll",
    "evaluate",
    "format_table",
    "load_model_and_tokenizer",
    "make_chunks",
    "parity_check",
    "run_grid",
]

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B-Base"

DEFAULT_TEXT = """\
The lighthouse keeper climbed the spiral stairs every evening at dusk, carrying a can of oil
and a rag folded into his coat pocket. For thirty years he had trimmed the wick, polished the
lens, and recorded the weather in a ledger whose pages had gone soft with salt. Ships no longer
needed him; satellites told them where the rocks were. Still, the light turned, and on stormy
nights fishermen said they felt better seeing it sweep across the water.

In mathematics, a fixed point of a function f is a value x such that f(x) = x. Iterating a
contraction mapping from any starting point converges to its unique fixed point, a result known
as the Banach fixed-point theorem. Many numerical methods, from Newton's method to the power
iteration for eigenvectors, can be understood as repeatedly applying a map until the output
stops changing. Damping the update, by moving only part of the way toward the new value, often
stabilises iterations that would otherwise oscillate or diverge.

The recipe called for two cups of flour, a pinch of salt, and butter cold enough to crack.
She cut the butter into small cubes, rubbed it into the flour with her fingertips until the
mixture looked like coarse sand, then added ice water one spoonful at a time. The dough rested
in the refrigerator for an hour while she peeled the apples and tossed them with sugar,
cinnamon, and the juice of half a lemon.
"""


@dataclass
class EvalResult:
    """Perplexity of one configuration over the evaluation chunks."""

    label: str
    window: Optional[str]
    iterations: Optional[int]
    alpha: Optional[Any]
    nll: float
    ppl: float
    tokens: int
    seconds: float
    stats: list[list[dict[str, float]]] = field(default_factory=list)  # per chunk, per iteration


def load_model_and_tokenizer(
    model_id: str = DEFAULT_MODEL_ID, dtype: str = "bfloat16", device_map: str = "auto"
) -> tuple[Any, Any]:
    """Load an HF causal LM in eval mode. Requires a transformers release with qwen3_5."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype, device_map=device_map)
    model.eval()
    return model, tokenizer


def make_chunks(tokenizer: Any, text: str, max_length: int, max_chunks: Optional[int]) -> list[torch.Tensor]:
    """Tokenize and split into non-overlapping chunks of at most ``max_length`` tokens."""
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    chunks = [ids[i : i + max_length] for i in range(0, ids.numel(), max_length)]
    chunks = [c for c in chunks if c.numel() >= 2]
    if max_chunks is not None:
        chunks = chunks[:max_chunks]
    if not chunks:
        raise ValueError("Text is too short to evaluate (need at least 2 tokens).")
    return [c.unsqueeze(0) for c in chunks]


def chunked_nll(
    hidden: torch.Tensor, lm_head: torch.nn.Module, input_ids: torch.Tensor, row_chunk: int = 256
) -> tuple[float, int]:
    """Sum of next-token NLL, computing vocab logits a few rows at a time (248k vocab)."""
    h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    targets = input_ids[:, 1:].reshape(-1).to(h.device)
    total = 0.0
    for i in range(0, h.shape[0], row_chunk):
        logits = lm_head(h[i : i + row_chunk]).float()
        total += F.cross_entropy(logits, targets[i : i + row_chunk], reduction="sum").item()
    return total, int(targets.numel())


def _input_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except AttributeError:
        return next(model.parameters()).device


@torch.inference_mode()
def evaluate(
    wrapper: LoopedQwen, chunks: Sequence[torch.Tensor], config: Optional[LoopConfig]
) -> EvalResult:
    """Perplexity of ``config`` (or of the unmodified model if ``config`` is None)."""
    device = _input_device(wrapper.model)
    head = wrapper.parts.lm_head
    assert head is not None
    total_nll, total_tokens, stats = 0.0, 0, []
    start = time.perf_counter()
    for ids in chunks:
        ids = ids.to(device)
        hidden = wrapper.hidden_states(ids, torch.ones_like(ids), config=config, baseline=config is None)
        nll, n = chunked_nll(hidden, head, ids)
        total_nll += nll
        total_tokens += n
        stats.append([asdict(s) for s in wrapper.last_stats])
    mean = total_nll / total_tokens
    return EvalResult(
        label="baseline" if config is None else config.label(),
        window=None if config is None else f"{config.start_layer}-{config.end_layer - 1}",
        iterations=None if config is None else config.iterations,
        alpha=None if config is None else config.alpha,
        nll=mean,
        ppl=math.exp(mean) if mean < 700 else float("inf"),
        tokens=total_tokens,
        seconds=time.perf_counter() - start,
        stats=stats,
    )


@torch.inference_mode()
def parity_check(
    wrapper: LoopedQwen, chunk: torch.Tensor, window: str, pattern_period: Optional[int] = 4
) -> float:
    """Max |looped(K=1, alpha=1) - baseline| on final hidden states; should be exactly 0."""
    device = _input_device(wrapper.model)
    ids = chunk.to(device)
    mask = torch.ones_like(ids)
    base = wrapper.hidden_states(ids, mask, baseline=True)
    cfg = LoopConfig.from_window(window, iterations=1, alpha=1.0, pattern_period=pattern_period)
    looped = wrapper.hidden_states(ids, mask, config=cfg)
    return (base.float() - looped.float()).abs().max().item()


def run_grid(
    model: Any,
    tokenizer: Any,
    text: str,
    windows: Sequence[str],
    iterations: Sequence[int],
    alphas: Sequence[float],
    max_length: int = 1024,
    max_chunks: Optional[int] = 4,
    pattern_period: Optional[int] = 4,
    on_result: Callable[[dict[str, Any]], None] = lambda row: None,
) -> dict[str, Any]:
    """Baseline + parity check + full grid; returns a JSON-serialisable dict.

    ``on_result`` receives each row as soon as it is measured.
    """
    grid = build_grid(windows, iterations, alphas, pattern_period)
    wrapper = LoopedQwen(model, grid[0])
    for cfg in grid:  # fail fast on invalid windows before spending GPU time
        wrapper.validate_config(cfg)
    chunks = make_chunks(tokenizer, text, max_length, max_chunks)

    baseline = evaluate(wrapper, chunks, None)
    on_result(asdict(baseline))
    parity = {w: parity_check(wrapper, chunks[0], w, pattern_period) for w in windows}
    results = []
    for cfg in grid:
        results.append(evaluate(wrapper, chunks, cfg))
        on_result(asdict(results[-1]))
    return {
        "model_layers": wrapper.num_layers,
        "text_model_path": wrapper.parts.text_model_path,
        "num_chunks": len(chunks),
        "tokens": baseline.tokens,
        "parity_max_abs_diff": parity,
        "baseline": asdict(baseline),
        "results": [asdict(r) for r in results],
    }
