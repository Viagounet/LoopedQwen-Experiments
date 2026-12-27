"""Agentic GRPO on BrowseComp-Plus (verl tool agent + patched SGLang + BM25), on one Modal GPU.

Nothing runs until you invoke it (see docs/browsecomp-agentique.md):

    modal run scripts/modal_browsecomp_grpo.py --budget-usd 30                 # 2 steps
    modal run --detach scripts/modal_browsecomp_grpo.py --steps 50 --save-model \
        --timeout-minutes 120 --budget-usd 37 --name grpo-browsecomp-pilot

The container builds the BM25 index and the data of the 600 training questions, then runs verl.
Evaluate on the other 230 with ``scripts/modal_browsecomp.py::agent --split eval``. If the client
is lost: ``python scripts/recover_run.py <run>``. The logs hold decrypted questions and answers:
do not publish them.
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
#: ASSUMED, not measured: image start, checkpoint copy, corpus, index, engines, first validation.
STARTUP_SECONDS = 900.0
#: ASSUMED, not measured: 16 questions x 4 trajectories of up to 5 turns, then one update.
STEP_SECONDS = 90.0

image = (
    looped_image(modal, REPO_ROOT, CACHE_DIR)
    .pip_install("tantivy>=0.22,<0.27")
    .add_local_dir(REPO_ROOT / "configs", CONFIG_DIR)
    .add_local_python_source("looped_qwen")
)
hf_cache = modal.Volume.from_name("looped-qwen-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("looped-qwen-runs", create_if_missing=True)
attempts = modal.Dict.from_name("looped-qwen-attempts", create_if_missing=True)
app = modal.App("looped-qwen-browsecomp-grpo", image=image)


@app.function(
    gpu="A100-80GB", cpu=CPU_CORES, memory=int(MEMORY_GIB * 1024), timeout=40 * 60, retries=0, max_containers=1,
    volumes={CACHE_DIR: hf_cache, RUNS_DIR: runs},
)
def run_grpo(run: dict, settings: dict, canary: str, max_seconds: float, token: str) -> dict:
    """Run verl in a subprocess; its logs reach the volume at every step, whatever happens next."""
    claim_attempt(attempts, token)
    from looped_qwen.volume_run import VolumeRun

    with VolumeRun(run, RUNS_DIR, settings, runs.commit) as volume_run:
        _train(volume_run, settings, canary, max_seconds)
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


def _train(volume_run, settings: dict, canary: str, max_seconds: float) -> None:
    import json
    import os
    import shutil
    import subprocess
    import tempfile

    from looped_qwen.verl_plugin import loop_from_json
    from looped_qwen.verl_run import (
        BROWSECOMP_CONFIG_NAME, BROWSECOMP_TOOL_CONFIG, VerlMirror, build_command, import_verl_logs,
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
        "from looped_qwen.verl_run import prepare_browsecomp; "
        "train, val = prepare_browsecomp(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), "
        "os.environ.get('LOOPED_QWEN_CANARY', '')); "
        "model = sys.argv[5] if os.path.isdir(sys.argv[5]) else snapshot_download(sys.argv[5]); "
        "print(json.dumps([str(train), str(val), model]))"
    )
    base_env = {**os.environ, "PYTHONPATH": package_root}
    index_dir = str(scratch / "bm25")
    started = time.monotonic()
    prepared = subprocess.run(
        [sys.executable, "-c", prepare, str(scratch / "data"), index_dir, str(settings["val_size"]),
         str(settings["seed"]), model_path],
        env={**base_env, "LOOPED_QWEN_CANARY": canary}, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )
    if prepared.returncode:
        raise RuntimeError(f"prepare_browsecomp failed:\n{prepared.stdout[-4000:]}")
    train_file, val_file, model_path = json.loads(prepared.stdout.strip().splitlines()[-1])
    logger.log_metrics({"kind": "timing", "phase": "prepare", "seconds": time.monotonic() - started})
    hf_cache.commit()

    command, env = build_command(
        loop, CONFIG_DIR, scratch, train_file, val_file, settings["steps"], model_path,
        save_model=settings["save_model"], seed=settings["seed"], overrides=settings["overrides"], python=sys.executable,
        config_name=BROWSECOMP_CONFIG_NAME, reward_file="browsecomp_reward.py", tool_config=BROWSECOMP_TOOL_CONFIG,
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
        import_verl_logs(logger, work, task="BrowseComp-Plus", examples=False)
    except Exception as exc:  # what was copied stays in the run directory
        logger.note(f"**Log import failed:** `{type(exc).__name__}: {exc}`. Raw files are in `verl/`.")


@app.local_entrypoint()
def main(
    name: str = "grpo-browsecomp-smoke", loop: str = "8-11:3:0.5", steps: int = 2, seed: int = 0, val_size: int = 64,
    save_model: bool = False, overrides: str = "", gpu: str = "A100-80GB", model_id: str = DEFAULT_MODEL,
    timeout_minutes: int = 40, budget_usd: float = 25.0, canary: str = "",
) -> None:
    """``--loop baseline`` trains the unmodified model; ``--overrides`` takes Hydra arguments split on spaces."""
    from looped_qwen.bench_runner import parse_config
    from looped_qwen.verl_plugin import loop_to_json

    if gpu not in ALLOWED_GPUS:
        raise SystemExit(f"--gpu must be one of {ALLOWED_GPUS}, got {gpu!r}")
    config = None if loop == "baseline" else parse_config(loop).loop
    if loop != "baseline" and config is None:
        raise SystemExit("--loop must be 'baseline' or START-END:K:ALPHA")
    settings = {
        "task": "browsecomp-plus",  # verl_run.report_options
        "model_id": model_id, "loop": loop_to_json(config) if config else None, "steps": steps, "seed": seed,
        "val_size": val_size, "save_model": save_model, "overrides": overrides.split(), "gpu": gpu,
        "verl_commit": versions.VERL_COMMIT, "sglang": versions.SGLANG,
        "canary_given": bool(canary),  # the canary itself is not logged
    }
    fn = run_grpo.with_options(gpu=gpu, timeout=timeout_minutes * 60)
    # Leave time to import the logs and draw the figures before the hard timeout.
    max_seconds = timeout_minutes * 60 - 240.0
    launch(lambda run: spawn_and_wait(fn, run, settings, canary, max_seconds, uuid.uuid4().hex), name, settings, gpu,
           STARTUP_SECONDS + steps * STEP_SECONDS, timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)
