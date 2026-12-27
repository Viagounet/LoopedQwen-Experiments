"""Agentic GRPO on HotpotQA with LoRA (verl tool agent + patched SGLang + BM25), on one Modal GPU.

Nothing runs until you invoke it (see docs/hotpotqa-agentique.md). The two arms, side by side:

    modal run --detach scripts/modal_hotpotqa_grpo.py --name grpo-hotpotqa-k3
    modal run --detach scripts/modal_hotpotqa_grpo.py --name grpo-hotpotqa-control --loop baseline

The container builds the BM25 index of the pooled paragraphs and the training data, then runs
verl. Evaluate with ``scripts/modal_hotpotqa.py::agent``. If the client is lost:
``python scripts/recover_run.py <run>``.
"""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "src").is_dir():
    sys.path.insert(0, str(REPO_ROOT / "src"))

from looped_qwen import versions  # noqa: E402
from looped_qwen.modal_common import VERL_DIR, claim_attempt, launch, looped_image, spawn_and_wait  # noqa: E402

CACHE_DIR = "/cache"
RUNS_DIR = "/runs"
CONFIG_DIR = "/opt/looped_configs"
CPU_CORES, MEMORY_GIB = 8.0, 64.0
ALLOWED_GPUS = ("A100-80GB", "H100")
DEFAULT_MODEL = "/runs/2026-12-27_070354_grpo-fenetre-8-11/checkpoints/global_step_50/actor/huggingface"
#: ASSUMED: image start, checkpoint copy, dataset, corpus, index, engines, first validation.
STARTUP_SECONDS = 900.0
#: From the BrowseComp pilot (about 106 s per step at K=3, same batch), rounded down for LoRA.
STEP_SECONDS = 100.0
MERGE_TIMEOUT_SECONDS = 600

#: Merges a PEFT adapter into the start checkpoint, on the CPU, in the locked environment.
MERGE_SCRIPT = """
import json, sys, torch, transformers
from peft import PeftModel
base, adapter, out = sys.argv[1:4]
with open(base + "/config.json") as handle:
    cls = getattr(transformers, json.load(handle)["architectures"][0])
model = cls.from_pretrained(base, dtype=torch.bfloat16)
PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(out)
transformers.AutoTokenizer.from_pretrained(base).save_pretrained(out)
"""

image = (
    looped_image(modal, REPO_ROOT, CACHE_DIR)
    .pip_install("tantivy>=0.22,<0.27")
    .add_local_dir(REPO_ROOT / "configs", CONFIG_DIR)
    .add_local_python_source("looped_qwen")
)
hf_cache = modal.Volume.from_name("looped-qwen-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("looped-qwen-runs", create_if_missing=True)
attempts = modal.Dict.from_name("looped-qwen-attempts", create_if_missing=True)
app = modal.App("looped-qwen-hotpotqa-grpo", image=image)


@app.function(
    gpu="A100-80GB", cpu=CPU_CORES, memory=int(MEMORY_GIB * 1024), timeout=165 * 60, retries=0, max_containers=1,
    volumes={CACHE_DIR: hf_cache, RUNS_DIR: runs},
)
def run_grpo(run: dict, settings: dict, max_seconds: float, token: str) -> dict:
    """Run verl in a subprocess; its logs reach the volume at every step, whatever happens next."""
    claim_attempt(attempts, token)
    from looped_qwen.volume_run import VolumeRun

    with VolumeRun(run, RUNS_DIR, settings, runs.commit) as volume_run:
        _train(volume_run, settings, max_seconds)
    # Checkpoints stay on the volume.
    return volume_run.packed(exclude=("checkpoints",))


def _stop(process, seconds: float) -> None:
    """Terminate verl and its process group, then kill what is left."""
    import os
    import signal
    import subprocess

    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _train(volume_run, settings: dict, max_seconds: float) -> None:
    import json
    import os
    import shutil
    import subprocess
    import tempfile

    from looped_qwen.verl_plugin import loop_from_json
    from looped_qwen.verl_run import (
        HOTPOTQA_CONFIG_NAME, HOTPOTQA_TOOL_CONFIG, VerlMirror, build_command, import_verl_logs,
    )

    logger = volume_run.logger
    scratch = Path(tempfile.mkdtemp(prefix="verl-"))
    work = scratch / "verl"
    work.mkdir()
    loop = loop_from_json(settings["loop"]) if settings["loop"] else None

    # A local copy of a checkpoint of the runs volume: mapped files would block its commits.
    model_path = settings["model_id"]
    if model_path.startswith("/"):
        if not (Path(model_path) / "config.json").is_file():
            raise FileNotFoundError(f"no checkpoint in {model_path}")
        model_path = str(shutil.copytree(model_path, scratch / "model", copy_function=shutil.copyfile))

    # Subprocesses do not see Modal's own packages, only the locked environment and ours.
    package_root = str(Path(versions.__file__).resolve().parents[1])
    prepare = (
        "import json, os, sys; from huggingface_hub import snapshot_download; "
        "from looped_qwen.verl_run import prepare_hotpotqa; "
        "train, val, size = prepare_hotpotqa(sys.argv[1], sys.argv[2], int(sys.argv[3])); "
        "model = sys.argv[4] if os.path.isdir(sys.argv[4]) else snapshot_download(sys.argv[4]); "
        "print(json.dumps([str(train), str(val), size, model]))"
    )
    base_env = {**os.environ, "PYTHONPATH": package_root}
    index_dir = str(scratch / "bm25")
    started = time.monotonic()
    prepared = subprocess.run(
        [sys.executable, "-c", prepare, str(scratch / "data"), index_dir, str(settings["val_size"]), model_path],
        env=base_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if prepared.returncode:
        raise RuntimeError(f"prepare_hotpotqa failed:\n{prepared.stdout[-4000:]}")
    train_file, val_file, corpus_size, model_path = json.loads(prepared.stdout.strip().splitlines()[-1])
    logger.log_metrics({"kind": "timing", "phase": "prepare", "seconds": time.monotonic() - started})
    logger.log_metrics({"kind": "corpus", "documents": corpus_size})
    logger.note(f"BM25 corpus: {corpus_size} distinct paragraphs.")
    hf_cache.commit()

    command, env = build_command(
        loop, CONFIG_DIR, scratch, train_file, val_file, settings["steps"], model_path,
        save_model=settings["save_model"], seed=settings["seed"], overrides=settings["overrides"],
        python=sys.executable, config_name=HOTPOTQA_CONFIG_NAME, reward_file="hotpotqa_reward.py",
        tool_config=HOTPOTQA_TOOL_CONFIG, save_freq=settings["save_freq"],
    )
    env["LOOPED_QWEN_BM25_DIR"] = index_dir  # looped_qwen.search_tool.INDEX_ENV, which imports verl
    logger.write_config({**settings, "command": command, "environment": env})
    mirror = VerlMirror(logger, work, scratch / "checkpoints")
    status = "finished"
    with (work / "console.log").open("w", encoding="utf-8") as console:
        process = subprocess.Popen(
            command, env={**base_env, **env}, cwd=VERL_DIR, stdout=console, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        while process.poll() is None:
            if volume_run.seconds > max_seconds:
                status = "stopped at the time limit"
                _stop(process, 60)
                break
            try:
                changed = mirror.sync()
            except Exception as exc:  # logging must not end the training; the next pass resumes
                print(f"warning: logs not copied: {type(exc).__name__}: {exc}", flush=True)
                changed = False
            if changed:
                volume_run.commit()
            else:
                volume_run.progress()
            time.sleep(5)
    except BaseException:
        # Cancelled, with a short grace period: logs first, then a finished checkpoint if any.
        mirror = VerlMirror(logger, work, scratch / "checkpoints")
        mirror.sync_logs(final=True)
        volume_run.commit()
        _stop(process, 5)
        mirror.sync_checkpoints(final=True)
        raise
    finally:
        _stop(process, 5)
    if status == "finished" and process.returncode:
        status = f"failed with exit code {process.returncode}"
    volume_run.status = status
    logger.note(f"verl {status}. Full output: `verl/console.log`.")
    if status != "finished":
        print((work / "console.log").read_text(encoding="utf-8", errors="replace")[-4000:])

    try:
        mirror.sync(final=True)
        volume_run.commit()
        import_verl_logs(logger, work, task="HotpotQA", examples=True)
    except Exception as exc:  # what was copied stays in the run directory
        logger.note(f"**Log import failed:** `{type(exc).__name__}: {exc}`. Raw files are in `verl/`.")

    if settings["save_model"]:
        try:
            _export_merged(logger, model_path, package_root)
        except Exception as exc:  # the adapter stays on the volume and can be merged later
            logger.note(f"**Adapter merge failed:** `{type(exc).__name__}: {exc}`")


def _export_merged(logger, base: str, package_root: str) -> None:
    """Make sure the last checkpoint is a model that loads alone; merge its adapter if it is not."""
    import os
    import subprocess

    from looped_qwen.hotpotqa import checkpoint_kind

    done = [p.parent for p in (logger.dir / "checkpoints").glob("global_step_*/COMPLETE")]
    if not done:
        logger.note("No complete checkpoint: nothing to merge.")
        return
    last = max(done, key=lambda p: int(p.name.rsplit("_", 1)[1]))
    actor = last / "actor"
    kind = checkpoint_kind(actor / "huggingface")
    if kind == "full":
        logger.note(f"`checkpoints/{last.name}/actor/huggingface` is already a full model (adapters merged by verl).")
        return
    adapters = sorted(actor.rglob("adapter_config.json"))
    if not adapters:
        logger.note(f"**No full model and no adapter** in `checkpoints/{last.name}/actor`.")
        return
    out = actor / "merged_hf"
    merged = subprocess.run(
        [sys.executable, "-c", MERGE_SCRIPT, base, str(adapters[0].parent), str(out)],
        env={**os.environ, "PYTHONPATH": package_root}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=MERGE_TIMEOUT_SECONDS,
    )
    if merged.returncode:
        raise RuntimeError(f"merge failed:\n{merged.stdout[-2000:]}")
    logger.note(f"Adapter merged into the start checkpoint: `checkpoints/{last.name}/actor/merged_hf`.")


@app.local_entrypoint()
def main(
    name: str = "grpo-hotpotqa", loop: str = "8-11:3:0.5", steps: int = 72, seed: int = 0, val_size: int = 64,
    save_model: bool = True, save_freq: int = 20, overrides: str = "", gpu: str = "A100-80GB",
    model_id: str = DEFAULT_MODEL, timeout_minutes: int = 165, budget_usd: float = 70.0,
) -> None:
    """``--loop baseline`` trains the unlooped model; ``--overrides`` takes Hydra arguments split on spaces."""
    from looped_qwen.bench_runner import parse_config
    from looped_qwen.verl_plugin import loop_to_json

    if gpu not in ALLOWED_GPUS:
        raise SystemExit(f"--gpu must be one of {ALLOWED_GPUS}, got {gpu!r}")
    config = None if loop == "baseline" else parse_config(loop).loop
    if loop != "baseline" and config is None:
        raise SystemExit("--loop must be 'baseline' or START-END:K:ALPHA")
    settings = {
        "task": "hotpotqa",  # verl_run.report_options
        "model_id": model_id, "loop": loop_to_json(config) if config else None, "steps": steps, "seed": seed,
        "val_size": val_size, "save_model": save_model, "save_freq": save_freq, "overrides": overrides.split(),
        "gpu": gpu, "verl_commit": versions.VERL_COMMIT, "sglang": versions.SGLANG,
    }
    fn = run_grpo.with_options(gpu=gpu, timeout=timeout_minutes * 60)
    # Leave time to import the logs and draw the figures before the hard timeout.
    max_seconds = timeout_minutes * 60 - 240.0
    launch(lambda run: spawn_and_wait(fn, run, settings, max_seconds, uuid.uuid4().hex), name, settings, gpu,
           STARTUP_SECONDS + steps * STEP_SECONDS, timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)
