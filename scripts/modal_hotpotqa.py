"""Agentic HotpotQA evaluation with BM25 on Modal (one L4, budget guard, no retry).

Nothing runs until you invoke it (see docs/hotpotqa-agentique.md):

    modal run --detach scripts/modal_hotpotqa.py::agent --name hotpotqa-before-k3
    modal run --detach scripts/modal_hotpotqa.py::agent --name hotpotqa-before-control --config baseline-cache

Results land in logs/<date>_<name>/; after a cancelled run or a lost client,
``python scripts/recover_run.py <run>``.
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
CPU_CORES, MEMORY_GIB = 4.0, 32.0
DEFAULT_MODEL = "/runs/2026-12-27_070354_grpo-fenetre-8-11/checkpoints/global_step_50/actor/huggingface"
CONTEXT_LENGTH = 8192
#: ASSUMED, not measured: dataset, index, engine start-up, then 500 questions of about 5 turns.
EXPECTED_SECONDS = 20 * 60.0

image = (
    looped_image(modal, REPO_ROOT, CACHE_DIR)
    .pip_install("tantivy>=0.22,<0.27")
    .add_local_python_source("looped_qwen")
)
hf_cache = modal.Volume.from_name("looped-qwen-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("looped-qwen-runs", create_if_missing=True)
attempts = modal.Dict.from_name("looped-qwen-attempts", create_if_missing=True)
app = modal.App("looped-qwen-hotpotqa", image=image)


@app.function(
    gpu="L4", cpu=CPU_CORES, memory=int(MEMORY_GIB * 1024), timeout=40 * 60, retries=0, max_containers=1,
    volumes={CACHE_DIR: hf_cache, RUNS_DIR: runs},
)
def run_agent_eval(run: dict, settings: dict, max_seconds: float, token: str) -> dict:
    claim_attempt(attempts, token)
    from looped_qwen.volume_run import VolumeRun

    with VolumeRun(run, RUNS_DIR, settings, runs.commit) as volume_run:
        _evaluate(volume_run, settings, max_seconds)
    return volume_run.packed()


def _evaluate(volume_run, settings: dict, max_seconds: float) -> None:
    import gc
    import shutil
    import tempfile
    import time
    from importlib.metadata import version

    from transformers import AutoTokenizer

    from looped_qwen import browsecomp as bc
    from looped_qwen import hotpotqa as hp
    from looped_qwen.bench_runner import parse_config
    from looped_qwen.generate import GenerationSettings
    from looped_qwen.sglang_backend import engine_kwargs, generate_sglang, open_engine, peak_host_memory_gib

    logger = volume_run.logger
    deadline = time.monotonic() + max_seconds - volume_run.seconds

    def timed(phase: str, work):
        started = time.monotonic()
        result = work()
        logger.log_metrics({"kind": "timing", "phase": phase, "seconds": time.monotonic() - started})
        volume_run.commit()
        return result

    path = settings["model_id"]
    if path.startswith("/"):
        if not (Path(path) / "config.json").is_file():
            raise FileNotFoundError(f"no checkpoint in {path}")
        # A local copy of a checkpoint of the runs volume: mapped files would block its commits.
        path = str(shutil.copytree(path, Path(tempfile.mkdtemp()) / "model", copy_function=shutil.copyfile))
    else:
        from huggingface_hub import snapshot_download

        path = snapshot_download(path)

    data = timed("dataset", hp.load_data)
    examples = hp.split_examples(data)[settings["split"]][: settings["n"]]
    # Container disk, not a volume: the index is rebuilt each run and needs open files.
    index_dir = tempfile.mkdtemp(prefix="bm25-")
    index = timed("index", lambda: bc.BM25Index(
        hp.corpus_documents(data.select_columns(["context"])), path=index_dir))
    logger.log_metrics({"kind": "corpus", "documents": index.size, "tantivy": version("tantivy")})
    # The dataset is mapped from the cache volume: release it before committing that volume.
    del data
    gc.collect()
    try:
        hf_cache.commit()
    except Exception as exc:  # only the cache of the next run is at stake
        print(f"warning: cache not committed: {type(exc).__name__}: {exc}", flush=True)

    config = parse_config(settings["config"])
    tokenizer = AutoTokenizer.from_pretrained(path)

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    kwargs = engine_kwargs(path, config.loop, context_length=settings["context_length"], seed=settings["seed"])
    started = time.monotonic()
    with open_engine(**kwargs) as engine:
        logger.log_metrics({"kind": "timing", "phase": "engine_start", "seconds": time.monotonic() - started})

        def generate(prompts, stop_strings, max_new_tokens):
            sampling = GenerationSettings(
                max_new_tokens=max_new_tokens, temperature=0.0, seed=settings["seed"], stop_strings=stop_strings,
                stop_token_ids=bc.end_token_ids(tokenizer),
            )
            iterations = config.loop.iterations if config.loop else 1
            batch = generate_sglang(engine, tokenizer, [encode(p) for p in prompts], sampling, iterations)
            return [bc.TurnOutput(g.text, len(g.token_ids), g.prompt_tokens, g.finish_reason)
                    for g in batch.generations]

        done: list[dict] = []

        def on_done(trajectory) -> None:
            done.append(hp.row_of(trajectory))
            logger.log_generation({"config": config.label, **done[-1]})
            item = {k: done[-1][k] for k in ("id", "n_searches", "new_tokens", "prompt_tokens", "forced")}
            logger.log_metrics({"kind": "item", **item, **done[-1]["scores"]})

        def on_turn(metrics) -> None:
            logger.log_metrics(metrics)
            volume_run.commit()

        started = time.monotonic()
        bc.run_agent(
            examples, generate, index.search, lambda messages: bc.render_chat(tokenizer, messages),
            lambda text: len(encode(text)),
            max_searches=settings["max_searches"], top_k=settings["top_k"], snippet_chars=settings["snippet_chars"],
            max_new_tokens=settings["max_new_tokens"], context_length=settings["context_length"],
            deadline=deadline, on_done=on_done, on_turn=on_turn,
        )
        logger.log_metrics({"kind": "timing", "phase": "agent", "seconds": time.monotonic() - started})

    logger.log_metrics({"kind": "host_memory", **peak_host_memory_gib()})
    summary = hp.summarize(done, len(examples))
    logger.log_metrics({**summary, "config": config.label})
    if not done:
        logger.note("**No trajectory finished** (time limit).")
        return
    partial = "" if summary["complete"] else " (partial)"
    logger.note(f"## Results\n\n{config.label}, n={summary['n']}{partial}\n\n{hp.summary_table(summary)}")
    hp.plot_summary(summary, logger.figure_path("hotpotqa"))


@app.local_entrypoint()
def agent(
    name: str = "hotpotqa", n: int = 500, model_id: str = DEFAULT_MODEL, config: str = "8-11:3:0.5",
    max_searches: int = 4, top_k: int = 3, snippet_chars: int = 700, max_new_tokens: int = 256, gpu: str = "L4",
    budget_usd: float = 70.0, seed: int = 0, timeout_minutes: int = 40, split: str = "eval",
) -> None:
    """The first ``n`` questions of the split (already shuffled); ``eval`` is never trained on."""
    from looped_qwen.bench_runner import parse_config
    from looped_qwen.hotpotqa import SPLITS

    parse_config(config)  # fail here, not on the GPU
    if split not in SPLITS:
        raise SystemExit(f"--split must be one of {SPLITS}, got {split!r}")
    if n < 1:
        raise SystemExit("--n must be >= 1")
    settings = {
        "model_id": model_id, "config": config, "n": n, "max_searches": max_searches, "top_k": top_k,
        "snippet_chars": snippet_chars, "max_new_tokens": max_new_tokens, "context_length": CONTEXT_LENGTH,
        "split": split, "seed": seed,
    }
    # Stop between turns early enough to summarise before the hard timeout.
    max_seconds = max(60.0, timeout_minutes * 60 - 180.0)
    fn = run_agent_eval.with_options(gpu=gpu, timeout=timeout_minutes * 60)
    launch(lambda run: spawn_and_wait(fn, run, settings, max_seconds, uuid.uuid4().hex), name, settings, gpu,
           EXPECTED_SECONDS, timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)
