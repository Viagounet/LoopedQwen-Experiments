r"""GRPO on GSM8K with verl + the patched SGLang, on one Modal GPU.

Nothing runs until you invoke it. Run the parity check of scripts/modal_benchmarks.py
first: with a wrong rollout, GRPO still runs and silently trains on the wrong policy.

    modal run scripts/modal_verl_grpo.py                                   # 2 steps, looped
    modal run --detach scripts/modal_verl_grpo.py --steps 50 --timeout-minutes 90 --save-model --name grpo-pilot-k2
    modal run --detach scripts/modal_verl_grpo.py --loop baseline --steps 50 --timeout-minutes 90 --save-model \
        --name grpo-pilot-base

Metrics, samples and console reach the volume at every step, the weights at mid-run and at
the end (``--save-model``). If the client is lost: ``python scripts/recover_run.py <run>``.

The image follows verl's own lock file at the commit pinned in looped_qwen/versions.py.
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
ALLOWED_GPUS = ("A100-40GB", "A100-80GB", "H100")

image = (
    looped_image(modal, REPO_ROOT, CACHE_DIR)
    .add_local_dir(REPO_ROOT / "configs", CONFIG_DIR)
    .add_local_python_source("looped_qwen")
)
hf_cache = modal.Volume.from_name("looped-qwen-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("looped-qwen-runs", create_if_missing=True)
attempts = modal.Dict.from_name("looped-qwen-attempts", create_if_missing=True)
app = modal.App("looped-qwen-grpo", image=image)


@app.function(
    gpu="A100-80GB", cpu=CPU_CORES, memory=int(MEMORY_GIB * 1024), timeout=40 * 60, retries=0, max_containers=1,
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
    import subprocess
    import tempfile

    from looped_qwen.verl_plugin import loop_from_json
    from looped_qwen.verl_run import VerlMirror, build_command, import_verl_logs

    logger = volume_run.logger
    # verl keeps its files open, which blocks the volume: it writes here, VerlMirror copies.
    scratch = Path(tempfile.mkdtemp(prefix="verl-"))
    work = scratch / "verl"
    work.mkdir()
    loop = loop_from_json(settings["loop"]) if settings["loop"] else None

    # Subprocesses do not see Modal's own packages, only the locked environment and ours.
    package_root = str(Path(versions.__file__).resolve().parents[1])
    prepare = (
        "import json, sys; from huggingface_hub import snapshot_download; "
        "from looped_qwen.verl_run import write_gsm8k_parquet; "
        "train, val = write_gsm8k_parquet(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])); "
        "print(json.dumps([str(train), str(val), snapshot_download(sys.argv[4])]))"
    )
    base_env = {**os.environ, "PYTHONPATH": package_root}
    prepared = subprocess.run(
        [sys.executable, "-c", prepare, "/tmp/gsm8k", str(settings["val_size"]), str(settings["seed"]), settings["model_id"]],
        env=base_env, check=True, stdout=subprocess.PIPE, text=True,
    )
    train_file, val_file, model_path = json.loads(prepared.stdout.strip().splitlines()[-1])
    hf_cache.commit()

    command, env = build_command(
        loop, CONFIG_DIR, scratch, train_file, val_file, settings["steps"], model_path,
        save_model=settings["save_model"], seed=settings["seed"], overrides=settings["overrides"], python=sys.executable,
    )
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
        # A new mirror, because the signal may have interrupted the other one half-way.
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
    print((work / "console.log").read_text(encoding="utf-8", errors="replace")[-4000:])

    try:
        mirror.sync(final=True)
        volume_run.commit()
        import_verl_logs(logger, work)
    except Exception as exc:  # what was copied stays in the run directory
        logger.note(f"**Log import failed:** `{type(exc).__name__}: {exc}`. Raw files are in `verl/`.")


@app.local_entrypoint()
def main(
    name: str = "grpo-smoke", loop: str = "12-15:2:0.5", steps: int = 2, seed: int = 0, val_size: int = 64,
    save_model: bool = False, overrides: str = "", gpu: str = "A100-80GB", model_id: str = "Qwen/Qwen3.5-2B-Base",
    timeout_minutes: int = 40, budget_usd: float = 25.0,
) -> None:
    """``--loop baseline`` trains the unmodified model; ``--overrides`` takes Hydra arguments split on spaces."""
    from looped_qwen.bench_runner import parse_config
    from looped_qwen.costs import grpo_run_seconds
    from looped_qwen.verl_plugin import loop_to_json

    if gpu not in ALLOWED_GPUS:
        raise SystemExit(f"--gpu must be one of {ALLOWED_GPUS}, got {gpu!r}")
    config = None if loop == "baseline" else parse_config(loop).loop
    if loop != "baseline" and config is None:
        raise SystemExit("--loop must be 'baseline' or START-END:K:ALPHA")
    extra = config.num_layers * (config.iterations - 1) if config else 0
    settings = {
        "model_id": model_id, "loop": loop_to_json(config) if config else None, "steps": steps, "seed": seed,
        "val_size": val_size, "save_model": save_model, "overrides": overrides.split(), "gpu": gpu,
        "verl_commit": versions.VERL_COMMIT, "sglang": versions.SGLANG,
    }
    fn = run_grpo.with_options(gpu=gpu, timeout=timeout_minutes * 60)
    # Leave time to import the logs and draw the figures before the hard timeout.
    max_seconds = timeout_minutes * 60 - 240.0
    launch(lambda run: spawn_and_wait(fn, run, settings, max_seconds, uuid.uuid4().hex), name, settings, gpu,
           grpo_run_seconds(gpu, steps, extra), timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)
