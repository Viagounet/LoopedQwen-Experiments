"""Benchmark plan (sizes, configs, lengths) and its cost; torch-free, shared by both CLIs."""

from __future__ import annotations

import argparse
from typing import Any, Mapping

from .bench_runner import BASELINE_NOCACHE, DEFAULT_CONFIGS, parse_config
from .benchmarks import BENCHMARKS, FORMATS
from .costs import recompute_seconds, sglang_seconds

#: ASSUMED: image start, download (first run) and model load.
STARTUP_SECONDS = 240
#: ASSUMED: one SGLang engine start (load, state pools, CUDA graphs); one engine per config.
ENGINE_SECONDS = 90
#: ASSUMED: seconds per decoding step with the HF cache, whatever the batch size.
CACHED_STEP_SECONDS = 0.06


def add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", default="benchmarks")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-2B-Base")
    parser.add_argument("--benchmarks", nargs="+", choices=sorted(BENCHMARKS), default=list(BENCHMARKS))
    parser.add_argument("--configs", nargs="+", default=list(DEFAULT_CONFIGS), help="baseline-cache, baseline-nocache, START-END:K:ALPHA")
    parser.add_argument("--n", type=int, default=0, help="examples per benchmark (0: 200 / 100 / 100)")
    parser.add_argument("--max-new-tokens", type=int, default=0, help="0: 384, and 64 for HotpotQA")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--format", choices=FORMATS, default="fewshot", help="chat: zero-shot, chat template of GRPO/SFT")
    parser.add_argument("--backend", choices=("hf", "sglang"), default="hf", help="sglang: cached loop, needs the patch")
    parser.add_argument("--gpu", default="L4", help="GPU of the cost estimate (and of the Modal run)")


def make_plan(
    benchmarks: list[str], configs: list[str], n: int = 0, max_new_tokens: int = 0, batch_size: int = 16,
    temperature: float = 0.0, top_p: float = 1.0, seed: int = 0, model_id: str = "Qwen/Qwen3.5-2B-Base",
    backend: str = "hf", prompt_format: str = "fewshot",
) -> dict[str, Any]:
    """Validated, JSON-serialisable description of a run."""
    unknown = set(benchmarks) - set(BENCHMARKS)
    if unknown or not benchmarks:
        raise ValueError(f"unknown or missing benchmarks {sorted(unknown)}; known: {sorted(BENCHMARKS)}")
    if backend not in ("hf", "sglang"):
        raise ValueError(f"unknown backend {backend!r}")
    if prompt_format not in FORMATS:
        raise ValueError(f"unknown format {prompt_format!r}; known: {FORMATS}")
    if backend == "sglang":  # it always caches: the cache-free baseline does not exist there
        configs = [c for c in configs if c != BASELINE_NOCACHE]
    if not configs:
        raise ValueError("no configuration to run")
    for config in configs:
        parse_config(config)
    if n < 0 or max_new_tokens < 0 or batch_size < 1:
        raise ValueError("n and max_new_tokens must be >= 0, batch_size >= 1")
    return {
        "model_id": model_id, "backend": backend, "format": prompt_format, "benchmarks": benchmarks, "configs": configs,
        "sizes": {b: n or BENCHMARKS[b].default_n for b in benchmarks},
        "max_new_tokens": {b: max_new_tokens or BENCHMARKS[b].max_new_tokens for b in benchmarks},
        "batch_size": batch_size, "temperature": temperature, "top_p": top_p, "seed": seed,
    }


def plan_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return make_plan(
        args.benchmarks, args.configs, args.n, args.max_new_tokens, args.batch_size, args.temperature, args.top_p,
        args.seed, args.model_id, args.backend, args.format,
    )


def plan_seconds(plan: Mapping[str, Any], gpu: str) -> list[tuple[str, str, float]]:
    """Upper estimate per (benchmark, config): every answer uses all its tokens."""
    rows = []
    for name in plan["benchmarks"]:
        n, new = plan["sizes"][name], plan["max_new_tokens"][name]
        for spec in plan["configs"]:
            config = parse_config(spec)
            extra = config.loop.num_layers * (config.loop.iterations - 1) if config.loop else 0
            if plan["backend"] == "sglang":
                seconds = sglang_seconds(gpu, n, BENCHMARKS[name].prompt_tokens_estimate, new, extra)
            elif config.cached:
                seconds = -(-n // plan["batch_size"]) * new * CACHED_STEP_SECONDS
            else:
                seconds = recompute_seconds(gpu, n, BENCHMARKS[name].prompt_tokens_estimate, new, extra)
            rows.append((name, config.label, seconds))
    return rows


def total_seconds(plan: Mapping[str, Any], gpu: str) -> float:
    engines = len(plan["configs"]) * ENGINE_SECONDS if plan["backend"] == "sglang" else 0
    return STARTUP_SECONDS + engines + sum(seconds for _, _, seconds in plan_seconds(plan, gpu))


def describe_plan(plan: Mapping[str, Any], gpu: str) -> str:
    lines = [f"Estimated time on {gpu} (assumed throughput, answers at full length):"]
    lines += [f"  {b:<9} {c:<18} n={plan['sizes'][b]:<4} {s / 60:6.1f} min" for b, c, s in plan_seconds(plan, gpu)]
    lines.append(f"  total with start-up: {total_seconds(plan, gpu) / 60:.0f} min")
    return "\n".join(lines)
