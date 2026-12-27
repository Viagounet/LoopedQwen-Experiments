"""Runs benchmarks x configurations and fills a run directory (local and Modal)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from .benchmarks import (
    BENCHMARKS, Benchmark, Example, bootstrap_interval, load_examples, paired_difference, render_prompt, stop_criteria,
    wilson_interval,
)
from .config import LoopConfig
from .logging_utils import RunLogger, read_jsonl

BASELINE_CACHED = "baseline-cache"
BASELINE_NOCACHE = "baseline-nocache"
DEFAULT_CONFIGS = (BASELINE_CACHED, BASELINE_NOCACHE, "12-15:2:0.5", "12-15:3:0.5")


@dataclass(frozen=True)
class RunConfig:
    label: str
    loop: Optional[LoopConfig] = None
    cached: bool = False


def parse_config(spec: str) -> RunConfig:
    """``baseline-cache``, ``baseline-nocache`` or ``START-END:K:ALPHA[/ALPHA...]``."""
    if spec == BASELINE_CACHED:
        return RunConfig(spec, cached=True)
    if spec == BASELINE_NOCACHE:
        return RunConfig(spec)
    try:
        window, iterations, alpha = spec.split(":")
        alphas = tuple(float(a) for a in alpha.split("/"))
        k = int(iterations)
    except ValueError as exc:
        raise ValueError(f"config must be a baseline or 'START-END:K:ALPHA', got {spec!r}") from exc
    loop = LoopConfig.from_window(window, iterations=k, alpha=alphas[0] if len(alphas) == 1 else alphas)
    return RunConfig(loop.label(), loop)


def _batches(prompts: Sequence[list[int]], batch_size: int) -> list[list[int]]:
    """Example indices grouped by similar prompt length, to limit padding."""
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def summarize(benchmark: str, config: str, rows: Sequence[Mapping[str, Any]], expected: int,
              seconds: float, steps: int) -> dict[str, Any]:
    n = len(rows)
    correct = sum(r["scores"]["correct"] for r in rows)
    low, high = wilson_interval(correct, n)
    tokens = sum(r["new_tokens"] for r in rows)
    summary = {
        "kind": "summary", "benchmark": benchmark, "config": config, "n": n, "complete": n == expected,
        "accuracy": correct / n, "ci_low": low, "ci_high": high,
        "format_rate": sum(r["scores"]["format"] for r in rows) / n,
        "truncated_rate": sum(r["finish_reason"] == "length" for r in rows) / n,
        "mean_new_tokens": tokens / n, "seconds": seconds,
        "ms_per_token": 1000 * seconds / max(1, tokens),
        "ms_per_step": 1000 * seconds / max(1, steps),
    }
    if "f1" in rows[0]["scores"]:
        f1 = [r["scores"]["f1"] for r in rows]
        summary["f1"] = sum(f1) / n
        summary["f1_low"], summary["f1_high"] = bootstrap_interval(f1)
    return summary


def run_benchmarks(
    model: Any,
    tokenizer: Any,
    logger: RunLogger,
    benchmarks: Sequence[str],
    configs: Sequence[RunConfig],
    sizes: Optional[Mapping[str, int]] = None,
    max_new_tokens: Optional[Mapping[str, int]] = None,
    batch_size: int = 16,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 0,
    max_seconds: Optional[float] = None,
    load: Callable[[Benchmark, int, int], list[Example]] = load_examples,
    on_progress: Callable[[], None] = lambda: None,
    generate: Optional[Callable[[list[list[int]], Any, RunConfig], Any]] = None,
    report: bool = True,
    prompt_format: str = "fewshot",
) -> list[dict[str, Any]]:
    """Evaluate every config on the same examples; returns the summaries.

    ``max_seconds`` stops cleanly between batches: what is done is summarised and marked
    ``complete: false``. ``on_progress`` runs after each config (Modal volume commit).
    ``generate(prompts, settings, config)`` replaces the HF generators; ``model`` is then unused.
    """
    from .generate import GenerationSettings, generate_cached, generate_recompute
    from .looped import LoopedQwen

    if len({c.label for c in configs}) != len(configs) or not configs:
        raise ValueError("configs must be non-empty with distinct labels")
    if generate is None:
        first_loop = next((c.loop for c in configs if c.loop), None)
        wrapper = LoopedQwen(model, first_loop or LoopConfig(0, 4, 1, 1.0))
        for config in configs:
            if config.loop:
                wrapper.validate_config(config.loop)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    summaries: list[dict[str, Any]] = []
    for name in benchmarks:
        bench = BENCHMARKS[name]
        examples = load(bench, (sizes or {}).get(name, bench.default_n), seed)
        texts = [render_prompt(bench, e, tokenizer, prompt_format) for e in examples]
        prompts = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
        stop_strings, stop_ids = stop_criteria(bench, tokenizer, prompt_format)
        logger.note(f"Prompt format of {name}: **{prompt_format}**. First prompt as sent:\n\n{_quote(texts[0], 6000)}")
        settings = GenerationSettings(
            max_new_tokens=(max_new_tokens or {}).get(name, bench.max_new_tokens), temperature=temperature,
            top_p=top_p, seed=seed, stop_strings=stop_strings, stop_token_ids=stop_ids,
        )
        for config in configs:
            rows: list[dict[str, Any]] = []
            seconds, steps = 0.0, 0
            for batch in _batches(prompts, batch_size):
                if deadline is not None and time.monotonic() > deadline:
                    break
                batch_prompts = [prompts[i] for i in batch]
                if generate is not None:
                    out = generate(batch_prompts, settings, config)
                elif config.cached:
                    out = generate_cached(model, tokenizer, batch_prompts, settings, pad_id)
                else:
                    out = generate_recompute(wrapper, tokenizer, batch_prompts, settings, config.loop, pad_id)
                seconds += out.seconds
                steps += out.steps
                for i, generation in zip(batch, out.generations):
                    prediction = bench.extract(generation.text)
                    row = {
                        "benchmark": name, "config": config.label, "id": examples[i].id,
                        "category": examples[i].category, "question": examples[i].question,
                        "gold": examples[i].answer, "prediction": prediction, "text": generation.text,
                        "scores": bench.score(prediction, examples[i].answer),
                        "prompt_tokens": generation.prompt_tokens, "new_tokens": len(generation.token_ids),
                        "finish_reason": generation.finish_reason,
                    }
                    rows.append(row)
                    logger.log_generation(row)
                logger.log_metrics({
                    "kind": "batch", "benchmark": name, "config": config.label, "examples": len(batch),
                    "seconds": out.seconds, "steps": out.steps, "new_tokens": out.new_tokens,
                    "positions_processed": out.positions_processed, "loop_iterations": out.loop_iterations,
                })
                for stat in out.iteration_stats:
                    logger.log_metrics({"kind": "iteration", "benchmark": name, "config": config.label, **stat})
            if rows:
                summaries.append(summarize(name, config.label, rows, len(examples), seconds, steps))
                logger.log_metrics(summaries[-1])
            else:
                logger.note(f"**Not run (time limit reached):** {name} / {config.label}")
            on_progress()
    if report:
        write_report(logger, summaries, [c.label for c in configs])
        on_progress()
    return summaries


def run_plan(
    plan: Mapping[str, Any],
    logger: RunLogger,
    dtype: str = "bfloat16",
    max_seconds: Optional[float] = None,
    on_progress: Callable[[], None] = lambda: None,
) -> list[dict[str, Any]]:
    """Run a ``bench_plan.make_plan`` description with its backend."""
    configs = [parse_config(c) for c in plan["configs"]]
    deadline = None if max_seconds is None else time.monotonic() + max_seconds

    def left() -> Optional[float]:
        return None if deadline is None else deadline - time.monotonic()

    options = {
        "sizes": plan["sizes"], "max_new_tokens": plan["max_new_tokens"], "batch_size": plan["batch_size"],
        "temperature": plan["temperature"], "top_p": plan["top_p"], "seed": plan["seed"], "on_progress": on_progress,
        "prompt_format": plan.get("format", "fewshot"),  # plans written before the option
    }
    if plan["backend"] == "hf":
        from .eval import load_model_and_tokenizer

        model, tokenizer = load_model_and_tokenizer(plan["model_id"], dtype)
        return run_benchmarks(model, tokenizer, logger, plan["benchmarks"], configs, max_seconds=left(), **options)

    from transformers import AutoTokenizer

    from .sglang_backend import engine_kwargs, generate_sglang, open_engine

    tokenizer = AutoTokenizer.from_pretrained(plan["model_id"])
    summaries: list[dict[str, Any]] = []
    for config in configs:  # one engine per config, so all its benchmarks run together
        if deadline is not None and left() <= 0:
            logger.note(f"**Not run (time limit reached):** {config.label}")
            continue
        kwargs = engine_kwargs(plan["model_id"], config.loop, max_running_requests=plan["batch_size"], seed=plan["seed"])
        with open_engine(**kwargs) as engine:

            def generate(prompts, settings, config, engine=engine):
                iterations = config.loop.iterations if config.loop else 1
                return generate_sglang(engine, tokenizer, prompts, settings, iterations)

            summaries += run_benchmarks(
                None, tokenizer, logger, plan["benchmarks"], [config], max_seconds=left(), report=False,
                generate=generate, **options,
            )
    write_report(logger, summaries, [c.label for c in configs])
    on_progress()
    return summaries


def compare_to_reference(
    generations: Sequence[Mapping[str, Any]], labels: Sequence[str], reference: str
) -> list[dict[str, Any]]:
    """Paired accuracy differences on the examples both configs completed."""
    scores: dict[tuple[str, str], dict[str, float]] = {}
    for g in generations:
        scores.setdefault((g["benchmark"], g["config"]), {})[g["id"]] = g["scores"]["correct"]
    rows = []
    for benchmark in dict.fromkeys(g["benchmark"] for g in generations):
        base = scores.get((benchmark, reference), {})
        for label in labels:
            other = scores.get((benchmark, label), {})
            shared = base.keys() & other.keys()
            if label == reference or not shared:
                continue
            diff, low, high = paired_difference({k: other[k] for k in shared}, {k: base[k] for k in shared})
            rows.append({"kind": "paired", "benchmark": benchmark, "config": label, "reference": reference,
                         "n": len(shared), "diff": diff, "diff_low": low, "diff_high": high})
    return rows


def _quote(text: str, limit: int = 900) -> str:
    text = text.strip() or "(empty)"
    if len(text) > limit:
        text = text[:limit] + " [...]"
    return "\n".join("> " + line for line in text.splitlines())


def write_report(logger: RunLogger, summaries: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> None:
    """Figures, result table and side-by-side examples from what the run logged."""
    from . import figures

    if not summaries:
        logger.note("No configuration completed a batch: no result.")
        return
    generations = read_jsonl(logger.dir / "generations.jsonl")
    iterations = [m for m in read_jsonl(logger.dir / "metrics.jsonl") if m.get("kind") == "iteration"]
    reference = BASELINE_NOCACHE if BASELINE_NOCACHE in labels else labels[0]
    paired = compare_to_reference(generations, labels, reference)
    for row in paired:
        logger.log_metrics(row)

    figures.plot_accuracy(summaries, logger.figure_path("accuracy"))
    figures.plot_metric_bars(summaries, logger.figure_path("latency_per_token"), "ms_per_token",
                             "Wall time per new token (whole batch)", "ms / token", fmt="{:.1f}")
    figures.plot_metric_bars(summaries, logger.figure_path("format_rate"), "format_rate",
                             "Answers in the expected format", "share", limits=(0, 1.15))
    f1 = [s for s in summaries if "f1" in s]
    if f1:
        figures.plot_metric_bars(f1, logger.figure_path("f1"), "f1", "Token F1 (95% bootstrap interval)", "F1",
                                 low="f1_low", high="f1_high", limits=(0, 1.15))
    figures.plot_length_ecdf(generations, logger.figure_path("answer_length"))
    if paired:
        figures.plot_paired_differences(paired, logger.figure_path("paired_difference"), reference)
    if iterations:
        figures.plot_iteration_stats(iterations, logger.figure_path("iteration_norms"))

    table = ["## Results", "", "| benchmark | config | n | accuracy | 95% CI | format | ms/token |", "|---|---|---|---|---|---|---|"]
    for s in summaries:
        table.append(
            f"| {s['benchmark']} | {s['config']} | {s['n']}{'' if s['complete'] else ' (partial)'} | {s['accuracy']:.3f} "
            f"| [{s['ci_low']:.3f}, {s['ci_high']:.3f}] | {s['format_rate']:.2f} | {s['ms_per_token']:.1f} |"
        )
    logger.note("\n".join(table))
    _write_examples(logger, generations, reference)


def _write_examples(logger: RunLogger, generations: Sequence[Mapping[str, Any]], reference: str, per_kind: int = 2) -> None:
    """For each benchmark: items a config changed (gained, lost), then the first items."""
    logger.note("## Qualitative examples\n\nPicked by rule: items where a config and the reference disagree, then the first ids.")
    for benchmark in dict.fromkeys(g["benchmark"] for g in generations):
        by_id: dict[str, dict[str, Mapping[str, Any]]] = {}
        for g in generations:
            if g["benchmark"] == benchmark:
                by_id.setdefault(g["id"], {})[g["config"]] = g
        picked: list[str] = []
        for wanted in (1.0, -1.0):
            changed = [
                key for key in sorted(by_id)
                if reference in by_id[key] and any(
                    g["scores"]["correct"] - by_id[key][reference]["scores"]["correct"] == wanted for g in by_id[key].values()
                )
            ]
            picked += [key for key in changed if key not in picked][:per_kind]
        picked += [key for key in sorted(by_id) if key not in picked][: max(0, 2 - len(picked))]
        for key in picked:
            some = next(iter(by_id[key].values()))
            blocks = [f"### {benchmark} / {key}", f"**Question:** {some['question']}", f"**Gold:** `{some['gold']}`"]
            for config, g in by_id[key].items():
                verdict = "correct" if g["scores"]["correct"] else "wrong"
                blocks.append(f"**{config}** - {verdict}, extracted `{g['prediction']}`\n\n{_quote(g['text'])}")
            logger.note("\n\n".join(blocks))
