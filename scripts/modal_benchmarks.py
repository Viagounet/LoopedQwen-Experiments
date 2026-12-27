"""Benchmarks, SGLang/HF parity and speed runs on Modal (one GPU, budget guard, no retry).

Nothing runs until you invoke it. See the plan and its cost first, for free:

    python scripts/estimate_costs.py

Then, in this order:

    modal run scripts/modal_benchmarks.py::parity
    modal run scripts/modal_benchmarks.py::speed
    modal run scripts/modal_benchmarks.py::bench --backend sglang --batch-size 64

Results land in logs/<date>_<name>/. The remote side writes the same directory to a Modal
volume, committed every 30 s at most while records arrive: after a cancelled run or a lost client,
``python scripts/recover_run.py <run>``. Add ``--detach`` after ``modal run`` to outlive the client.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "src").is_dir():
    sys.path.insert(0, str(REPO_ROOT / "src"))

from looped_qwen.modal_common import claim_attempt, launch, looped_image, spawn_and_wait  # noqa: E402

CACHE_DIR = "/cache"
RUNS_DIR = "/runs"
# Memory is a request, not a limit; Modal bills the larger of the request and the usage.
CPU_CORES, MEMORY_GIB = 4.0, 32.0
DEFAULT_MODEL = "Qwen/Qwen3.5-2B-Base"
DEFAULT_CONFIGS = "baseline-cache,baseline-nocache,12-15:2:0.5,12-15:3:0.5"

# One image for HF and SGLang: both sides of a comparison share torch and transformers.
image = looped_image(modal, REPO_ROOT, CACHE_DIR).add_local_python_source("looped_qwen")
hf_cache = modal.Volume.from_name("looped-qwen-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("looped-qwen-runs", create_if_missing=True)
attempts = modal.Dict.from_name("looped-qwen-attempts", create_if_missing=True)
app = modal.App("looped-qwen-benchmarks", image=image)
remote = app.function(
    gpu="L4", cpu=CPU_CORES, memory=int(MEMORY_GIB * 1024), timeout=30 * 60, retries=0, max_containers=1,
    volumes={CACHE_DIR: hf_cache, RUNS_DIR: runs},
)


def _download(model_id: str) -> str:
    """Local path of a Hub model, or of a checkpoint on the runs volume (``/runs/...``)."""
    if model_id.startswith("/"):
        if not (Path(model_id) / "config.json").is_file():
            raise FileNotFoundError(f"no checkpoint in {model_id}")
        return model_id
    from huggingface_hub import snapshot_download

    path = snapshot_download(model_id)
    hf_cache.commit()
    return path


@remote
def run_bench(run: dict, plan: dict, max_seconds: float, token: str) -> dict:
    claim_attempt(attempts, token)
    from looped_qwen.bench_runner import run_plan
    from looped_qwen.volume_run import VolumeRun

    with VolumeRun(run, RUNS_DIR, plan, runs.commit) as volume_run:
        plan = {**plan, "model_id": _download(plan["model_id"])}
        run_plan(plan, volume_run.logger, max_seconds=max_seconds - volume_run.seconds, on_progress=volume_run.commit)
    return volume_run.packed()


@remote
def run_speed_grid(run: dict, settings: dict, max_seconds: float, token: str) -> dict:
    claim_attempt(attempts, token)
    from looped_qwen.bench_runner import parse_config
    from looped_qwen.speed import Grid, run_speed
    from looped_qwen.volume_run import VolumeRun

    with VolumeRun(run, RUNS_DIR, settings, runs.commit) as volume_run:
        run_speed(
            volume_run.logger, _download(settings["model_id"]), settings["engines"],
            [parse_config(c) for c in settings["configs"]],
            Grid(tuple(settings["batch_sizes"]), tuple(settings["prompt_lengths"]), settings["new_tokens"],
                 settings["repeats"], settings["seed"]),
            max_positions=settings["max_positions"], max_seconds=max_seconds, on_progress=volume_run.commit,
        )
    return volume_run.packed()


@remote
def run_parity(run: dict, settings: dict, token: str) -> dict:
    """SGLang greedy decoding rescored by HF; the unmodified model calibrates the tolerance."""
    claim_attempt(attempts, token)
    from looped_qwen.volume_run import VolumeRun

    with VolumeRun(run, RUNS_DIR, settings, runs.commit) as volume_run:
        _parity(volume_run.logger, settings, volume_run.commit)
    return volume_run.packed()


def _parity(logger, settings: dict, commit) -> None:
    """One model in memory at a time: each engine is shut down before the next, HF comes last."""
    from looped_qwen.benchmarks import BENCHMARKS, load_examples
    from looped_qwen.bench_runner import parse_config
    from looped_qwen.config import LoopConfig
    from looped_qwen.eval import load_model_and_tokenizer
    from looped_qwen.looped import LoopedQwen
    from looped_qwen.parity import compare_logprobs, token_logprobs, verdict
    from looped_qwen.sglang_backend import engine_kwargs, greedy_with_logprobs, open_engine, peak_host_memory_gib
    from transformers import AutoTokenizer

    path = _download(settings["model_id"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    bench = BENCHMARKS["gsm8k"]
    examples = load_examples(bench, settings["n"], settings["seed"])
    prompts = [tokenizer(bench.prompt(e), add_special_tokens=False)["input_ids"] for e in examples]
    configs = [parse_config(c) for c in settings["configs"]]
    decoded = {}
    for config in configs:
        with open_engine(**engine_kwargs(path, config.loop, cuda_graph=settings["cuda_graph"])) as engine:
            decoded[config.label] = greedy_with_logprobs(engine, prompts, settings["new_tokens"])
        logger.log_metrics({"kind": "host_memory", "after": config.label, **peak_host_memory_gib()})
        commit()  # keeps the trace of a run that dies later

    model, _ = load_model_and_tokenizer(path, "bfloat16", "cuda")
    wrapper = LoopedQwen(model, LoopConfig(0, 4, 1, 1.0), collect_stats=False)
    results = {}
    for config in configs:
        rows = []
        for example, row in zip(examples, decoded[config.label]):
            reference = token_logprobs(wrapper, row["token_ids"], config.loop)
            rows.append(compare_logprobs(reference, row["logprobs"], row["prompt_tokens"]))
            logger.log_metrics({"kind": "parity", "config": config.label, "id": example.id, **rows[-1]})
            logger.log_generation({"config": config.label, "id": example.id,
                                   "text": tokenizer.decode(row["token_ids"][row["prompt_tokens"]:])})
        results[config.label] = verdict(rows)
        logger.log_metrics({"kind": "parity_verdict", "config": config.label, **results[config.label]})
    logger.log_metrics({"kind": "host_memory", "after": "hf", **peak_host_memory_gib()})
    lines = ["## SGLang vs HF, mean |log-prob difference|", "", "| config | prefill | decode | ok |", "|---|---|---|---|"]
    lines += [f"| {c} | {v['prefill_mean']:.4f} | {v['decode_mean']:.4f} | {v['ok']} |" for c, v in results.items()]
    logger.note("\n".join(lines))


def _csv(value: str, cast: type = str) -> list:
    return [cast(x) for x in value.split(",") if x.strip()]


def _gpu(function, gpu: str, timeout_minutes: int):
    return function.with_options(gpu=gpu, timeout=timeout_minutes * 60)


@app.local_entrypoint()
def bench(
    name: str = "benchmarks", benchmarks: str = "gsm8k,math,hotpotqa", configs: str = DEFAULT_CONFIGS, n: int = 0,
    max_new_tokens: int = 0, batch_size: int = 16, seed: int = 0, backend: str = "hf", gpu: str = "L4",
    model_id: str = DEFAULT_MODEL, timeout_minutes: int = 60, budget_usd: float = 25.0, format: str = "fewshot",
) -> None:
    from looped_qwen.bench_plan import describe_plan, make_plan, total_seconds

    plan = make_plan(_csv(benchmarks), _csv(configs), n, max_new_tokens, batch_size, seed=seed, model_id=model_id,
                     backend=backend, prompt_format=format)
    print(describe_plan(plan, gpu))
    # Stop between batches early enough to draw the figures before the hard timeout.
    max_seconds = max(60.0, timeout_minutes * 60 - 300.0)
    fn = _gpu(run_bench, gpu, timeout_minutes)
    launch(lambda run: spawn_and_wait(fn, run, plan, max_seconds, uuid.uuid4().hex), name, plan, gpu,
           total_seconds(plan, gpu), timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)


@app.local_entrypoint()
def speed(
    name: str = "speed", engines: str = "hf,train,sglang", configs: str = DEFAULT_CONFIGS, batch_sizes: str = "1,8,32",
    prompt_lengths: str = "128,512,1024", new_tokens: int = 32, repeats: int = 3, seed: int = 0,
    max_positions: int = 150_000, gpu: str = "L4", model_id: str = DEFAULT_MODEL, timeout_minutes: int = 60,
    budget_usd: float = 25.0,
) -> None:
    from looped_qwen.costs import SPEED_RUN_SECONDS

    settings = {
        "model_id": model_id, "engines": _csv(engines), "configs": _csv(configs),
        "batch_sizes": _csv(batch_sizes, int), "prompt_lengths": _csv(prompt_lengths, int),
        "new_tokens": new_tokens, "repeats": repeats, "seed": seed, "max_positions": max_positions,
    }
    max_seconds = max(60.0, timeout_minutes * 60 - 300.0)
    fn = _gpu(run_speed_grid, gpu, timeout_minutes)
    launch(lambda run: spawn_and_wait(fn, run, settings, max_seconds, uuid.uuid4().hex), name, settings, gpu,
           SPEED_RUN_SECONDS, timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)


@app.local_entrypoint()
def parity(
    name: str = "parity", configs: str = "baseline-cache,12-15:2:1.0,12-15:2:0.5,12-15:3:0.5", n: int = 16,
    new_tokens: int = 64, seed: int = 0, cuda_graph: bool = True, gpu: str = "L4", model_id: str = DEFAULT_MODEL,
    timeout_minutes: int = 20, budget_usd: float = 25.0,
) -> None:
    settings = {"model_id": model_id, "configs": _csv(configs), "n": n, "new_tokens": new_tokens, "seed": seed,
                "cuda_graph": cuda_graph}
    fn = _gpu(run_parity, gpu, timeout_minutes)
    launch(lambda run: spawn_and_wait(fn, run, settings, uuid.uuid4().hex), name, settings,
           gpu, 15 * 60, timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)
