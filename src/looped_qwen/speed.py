"""Speed measurements: generation (any engine) and one training forward/backward.

Protocol, the same for every engine: random token prompts of an exact length, greedy, end
of sequence ignored so that each request yields exactly ``new_tokens``, one warm-up call
per cell, then the median of ``repeats`` calls. A call with one new token gives the prefill
time; the rest of a full call is decoding. Quality is not measured here.
"""

from __future__ import annotations

import random
import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from .config import LoopConfig
from .generate import GenerationBatch
from .logging_utils import RunLogger

#: ``generate(prompts, new_tokens)`` for one engine and one configuration.
GenerateFn = Callable[[list[list[int]], int], GenerationBatch]
CELL_KEYS = ("kind", "batch_size", "prompt_tokens", "new_tokens")


@dataclass(frozen=True)
class Grid:
    batch_sizes: tuple[int, ...] = (1, 8, 32)
    prompt_lengths: tuple[int, ...] = (128, 512, 1024)
    new_tokens: int = 32
    repeats: int = 3
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.batch_sizes) < 1 or min(self.prompt_lengths) < 1 or self.repeats < 1:
            raise ValueError("batch sizes, prompt lengths and repeats must be >= 1")
        if self.new_tokens < 2:
            raise ValueError("new_tokens must be >= 2 to separate prefill from decoding")


def synthetic_prompts(batch_size: int, length: int, vocab_size: int, seed: int) -> list[list[int]]:
    """Random ordinary tokens, different in each row so that no prefix can be shared."""
    rng = random.Random(f"{seed}-{batch_size}-{length}")
    high = min(vocab_size, 100_000)  # special tokens sit at the end of the vocabulary
    return [[rng.randrange(high) for _ in range(length)] for _ in range(batch_size)]


def recompute_positions(batch_size: int, prompt_tokens: int, new_tokens: int) -> int:
    """Token positions a cache-free generation processes."""
    return batch_size * (prompt_tokens * new_tokens + new_tokens * (new_tokens - 1) // 2)


def _timed(generate: GenerateFn, prompts: list[list[int]], new_tokens: int, repeats: int) -> list[float]:
    seconds = []
    for _ in range(repeats):
        batch = generate(prompts, new_tokens)
        lengths = {len(g.token_ids) for g in batch.generations}
        if lengths != {new_tokens}:
            raise RuntimeError(f"expected {new_tokens} tokens per request, got {sorted(lengths)}: timing is void")
        seconds.append(batch.seconds)
    return seconds


def measure_generation(
    generate: GenerateFn,
    prompts: list[list[int]],
    new_tokens: int,
    repeats: int = 3,
    peak_memory: Callable[[], Optional[float]] = lambda: None,
    reset_memory: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """One cell: prefill time, decoding time per step, throughput, peak memory (GB)."""
    generate(prompts, new_tokens)  # warm-up: kernels, allocator, graphs
    reset_memory()
    first = _timed(generate, prompts, 1, repeats)
    full = _timed(generate, prompts, new_tokens, repeats)
    prefill, total = statistics.median(first), statistics.median(full)
    batch_size = len(prompts)
    return {
        "kind": "generation", "batch_size": batch_size, "prompt_tokens": len(prompts[0]), "new_tokens": new_tokens,
        "repeats": repeats, "seconds": total, "seconds_min": min(full), "seconds_max": max(full),
        "prefill_seconds": prefill,
        "ms_per_step": 1000 * max(0.0, total - prefill) / (new_tokens - 1),
        "tokens_per_second": batch_size * new_tokens / total,
        "peak_memory_gb": peak_memory(),
    }


def run_generation_grid(
    logger: RunLogger,
    engine: str,
    config: str,
    iterations: int,
    generate: GenerateFn,
    grid: Grid,
    vocab_size: int,
    max_positions: Optional[int] = None,
    out_of_time: Callable[[], bool] = lambda: False,
    **memory: Any,
) -> list[dict[str, Any]]:
    """Measure every cell and log it; ``max_positions`` skips cells too costly without a cache."""
    rows = []
    for length in grid.prompt_lengths:
        for batch_size in grid.batch_sizes:
            cell = f"{engine} / {config} / batch {batch_size} / prompt {length}"
            positions = recompute_positions(batch_size, length, grid.new_tokens)
            if max_positions is not None and positions > max_positions:
                logger.note(f"**Skipped:** {cell} ({positions} positions per call > {max_positions})")
                continue
            if out_of_time():
                logger.note(f"**Not run (time limit reached):** {cell}")
                continue
            prompts = synthetic_prompts(batch_size, length, vocab_size, grid.seed)
            row = {
                "series": f"{engine} {config}", "engine": engine, "config": config, "iterations": iterations,
                **measure_generation(generate, prompts, grid.new_tokens, grid.repeats, **memory),
            }
            logger.log_metrics(row)
            rows.append(row)
    return rows


# --- training -------------------------------------------------------------------------------


def measure_train_step(
    model: Any,
    wrapper: Any,
    loop: Optional[LoopConfig],
    batch_size: int,
    length: int,
    vocab_size: int,
    repeats: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Next-token loss forward and backward, without the optimizer (it does not depend on K)."""
    import torch

    from .generate import _device_of, _now

    device = _device_of(model)
    cuda = device.type == "cuda"
    ids = torch.tensor(synthetic_prompts(batch_size, length, vocab_size, seed), device=device)
    collect, wrapper.collect_stats = wrapper.collect_stats, False
    forward, backward = [], []
    try:
        for attempt in range(repeats + 1):  # the first one is the warm-up
            model.zero_grad(set_to_none=True)
            if cuda and attempt == 1:
                torch.cuda.reset_peak_memory_stats(device)
            start = _now(device)
            hidden = wrapper.hidden_states(ids, torch.ones_like(ids), config=loop, baseline=loop is None)
            logits = wrapper.lm_head(hidden[:, :-1]).float()
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
            middle = _now(device)
            loss.backward()
            end = _now(device)
            if attempt:
                forward.append(middle - start)
                backward.append(end - middle)
            del hidden, logits, loss
    finally:
        wrapper.collect_stats = collect
        model.zero_grad(set_to_none=True)
    seconds = statistics.median(f + b for f, b in zip(forward, backward))
    return {
        "kind": "train", "batch_size": batch_size, "prompt_tokens": length, "new_tokens": 0, "repeats": repeats,
        "seconds": seconds, "forward_seconds": statistics.median(forward),
        "backward_seconds": statistics.median(backward), "tokens_per_second": batch_size * length / seconds,
        "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9 if cuda else None,
    }


# --- report ---------------------------------------------------------------------------------


def add_ratios(rows: Sequence[Mapping[str, Any]], reference: str) -> list[dict[str, Any]]:
    """Copies of the rows with ``speedup``: throughput over the reference series in the same cell."""
    base = {tuple(r[k] for k in CELL_KEYS): r for r in rows if r["series"] == reference}
    result = []
    for row in rows:
        cell = base.get(tuple(row[k] for k in CELL_KEYS))
        speedup = row["tokens_per_second"] / cell["tokens_per_second"] if cell else None
        result.append({**row, "reference": reference, "speedup": speedup})
    return result


def write_speed_report(logger: RunLogger, rows: Sequence[Mapping[str, Any]], references: Mapping[str, str]) -> None:
    """Figures and table; ``references`` gives the reference series of each kind of row."""
    from . import figures

    if not rows:
        logger.note("No cell was measured: no result.")
        return
    panels = {
        "generation": (
            ("tokens_per_second", "Generation throughput", "new tokens / s"),
            ("ms_per_step", "Decoding time per step", "ms / step"),
            ("prefill_seconds", "Prefill time (one new token)", "s"),
            ("peak_memory_gb", "Peak memory during generation", "GB"),
            ("speedup", "Throughput relative to {reference}", "ratio"),
        ),
        "train": (
            ("tokens_per_second", "Training throughput (forward + backward)", "tokens / s"),
            ("forward_seconds", "Training forward", "s"),
            ("backward_seconds", "Training backward", "s"),
            ("peak_memory_gb", "Peak memory during training", "GB"),
            ("speedup", "Training throughput relative to {reference}", "ratio"),
        ),
    }
    for kind, metrics in panels.items():
        reference = references.get(kind, "")
        selected = add_ratios([r for r in rows if r["kind"] == kind], reference)
        if not selected:
            continue
        for metric, title, unit in metrics:
            if any(r.get(metric) is not None for r in selected):
                figures.plot_cells(selected, logger.figure_path(f"{kind}_{metric}"), metric,
                                   title.format(reference=reference), unit)
        table = [
            f"## Speed: {kind}", "",
            "| series | batch | prompt | s / call (min-max) | tokens/s | ms/step | peak GB | vs reference |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in selected:
            spread = f" ({r['seconds_min']:.3f}-{r['seconds_max']:.3f})" if "seconds_min" in r else ""
            step = f"{r['ms_per_step']:.2f}" if "ms_per_step" in r else "-"
            memory = f"{r['peak_memory_gb']:.1f}" if r["peak_memory_gb"] is not None else "-"
            ratio = f"{r['speedup']:.2f}x" if r["speedup"] is not None else "-"
            table.append(
                f"| {r['series']} | {r['batch_size']} | {r['prompt_tokens']} | {r['seconds']:.3f}{spread} "
                f"| {r['tokens_per_second']:.1f} | {step} | {memory} | {ratio} |"
            )
        logger.note("\n".join(table) + f"\n\nReference: {reference or 'none'}.")


# --- engines --------------------------------------------------------------------------------


def run_speed(
    logger: RunLogger,
    model_path: str,
    engines: Sequence[str],
    configs: Sequence[Any],
    grid: Grid,
    max_positions: int = 150_000,
    max_seconds: Optional[float] = None,
    on_progress: Callable[[], None] = lambda: None,
) -> list[dict[str, Any]]:
    """Measure ``engines`` (``hf``, ``train``, ``sglang``) for ``configs`` (``RunConfig`` items).

    ``baseline-cache`` runs with a cache, every other config without one under HF. SGLang
    always caches, so it skips ``baseline-nocache``. HF is unloaded before SGLang starts.
    """
    import gc

    import torch

    from .eval import load_model_and_tokenizer

    unknown = set(engines) - {"hf", "train", "sglang"}
    if unknown or not engines:
        raise ValueError(f"unknown or missing engines: {sorted(unknown)}")
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    clock = {"out_of_time": lambda: deadline is not None and time.monotonic() > deadline}
    rows: list[dict[str, Any]] = []

    if "hf" in engines or "train" in engines:
        model, tokenizer = load_model_and_tokenizer(model_path, "bfloat16", "cuda")
        if "hf" in engines:
            rows += _run_hf(logger, model, tokenizer, configs, grid, max_positions, clock)
            on_progress()
        if "train" in engines:
            rows += _run_train(logger, model, tokenizer, configs, grid, clock)
            on_progress()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if "sglang" in engines:
        rows += _run_sglang(logger, model_path, configs, grid, clock)
    series = [r["series"] for r in rows if r["kind"] == "generation"]
    preferred = ("sglang baseline-cache", "hf baseline-cache", "hf baseline-nocache")
    references = {
        "generation": next((s for s in preferred if s in series), series[0] if series else ""),
        "train": "train baseline",
    }
    write_speed_report(logger, rows, references)
    on_progress()
    return rows


def _run_hf(logger, model, tokenizer, configs, grid, max_positions, clock) -> list[dict[str, Any]]:
    import torch

    from .generate import GenerationSettings, generate_cached, generate_recompute
    from .looped import LoopedQwen

    wrapper = LoopedQwen(model, LoopConfig(0, 4, 1, 1.0), collect_stats=False)
    pad_id = tokenizer.eos_token_id
    memory = {
        "peak_memory": lambda: torch.cuda.max_memory_allocated() / 1e9,
        "reset_memory": torch.cuda.reset_peak_memory_stats,
    }
    rows = []
    for config in configs:
        def generate(prompts, new_tokens, config=config):
            settings = GenerationSettings(max_new_tokens=new_tokens, ignore_eos=True)
            if config.cached:
                return generate_cached(model, tokenizer, prompts, settings, pad_id)
            return generate_recompute(wrapper, tokenizer, prompts, settings, config.loop, pad_id)

        rows += run_generation_grid(
            logger, "hf", config.label, config.loop.iterations if config.loop else 1, generate, grid, len(tokenizer),
            max_positions=None if config.cached else max_positions, **clock, **memory,
        )
    return rows


def _run_train(logger, model, tokenizer, configs, grid, clock) -> list[dict[str, Any]]:
    import torch

    from .looped import LoopedQwen

    wrapper = LoopedQwen(model, LoopConfig(0, 4, 1, 1.0), collect_stats=False)
    model.train()
    model.gradient_checkpointing_enable()  # as in the GRPO configuration
    rows = []
    loops = list(dict.fromkeys([None, *(c.loop for c in configs if c.loop)]))
    for loop in loops:
        label = loop.label() if loop else "baseline"
        for length in grid.prompt_lengths:
            for batch_size in grid.batch_sizes:
                cell = f"train / {label} / batch {batch_size} / length {length}"
                if clock["out_of_time"]():
                    logger.note(f"**Not run (time limit reached):** {cell}")
                    continue
                try:
                    measured = measure_train_step(
                        model, wrapper, loop, batch_size, length, len(tokenizer), grid.repeats, grid.seed
                    )
                except torch.cuda.OutOfMemoryError:
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    logger.note(f"**Out of memory:** {cell}")
                    continue
                row = {"series": f"train {label}", "engine": "train", "config": label,
                       "iterations": loop.iterations if loop else 1, **measured}
                logger.log_metrics(row)
                rows.append(row)
    model.eval()
    return rows


def _run_sglang(logger, model_path, configs, grid, clock) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    from .generate import GenerationSettings
    from .sglang_backend import engine_kwargs, generate_sglang, open_engine

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    rows = []
    for config in configs:
        if config.loop is None and not config.cached:
            continue
        kwargs = engine_kwargs(
            model_path, config.loop, max_running_requests=max(grid.batch_sizes),
            context_length=max(grid.prompt_lengths) + grid.new_tokens + 8,
        )
        with open_engine(**kwargs) as engine:
            def generate(prompts, new_tokens, engine=engine):
                return generate_sglang(
                    engine, tokenizer, prompts, GenerationSettings(max_new_tokens=new_tokens, ignore_eos=True)
                )

            # SGLang reserves a fixed share of the GPU: its peak memory would say nothing.
            rows += run_generation_grid(
                logger, "sglang", config.label, config.loop.iterations if config.loop else 1, generate, grid,
                len(tokenizer), **clock,
            )
    return rows
