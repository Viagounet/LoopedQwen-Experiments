"""GRPO on GSM8K with verl + the patched SGLang, on one Modal GPU.

Nothing runs until you invoke it. Run the parity check of scripts/modal_benchmarks.py
first: with a wrong rollout, GRPO still runs and silently trains on the wrong policy.

    modal run scripts/modal_verl_grpo.py                                   # 2 steps, looped
    modal run scripts/modal_verl_grpo.py --steps 50 --timeout-minutes 120 --name grpo-pilot-k2
    modal run scripts/modal_verl_grpo.py --loop baseline --steps 50 --timeout-minutes 120 --name grpo-pilot-base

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
from looped_qwen.modal_common import VERL_DIR, claim_attempt, launch, looped_image  # noqa: E402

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
def run_grpo(name: str, settings: dict, max_seconds: float, token: str) -> dict:
    """Run verl in a subprocess, then import its logs, even if it failed or was stopped."""
    import json
    import os
    import subprocess

    from looped_qwen.logging_utils import RunLogger, pack_run_dir
    from looped_qwen.verl_plugin import loop_from_json
    from looped_qwen.verl_run import build_command, import_verl_logs

    claim_attempt(attempts, token)
    start = time.monotonic()
    logger = RunLogger(name, RUNS_DIR, config=settings)
    work = logger.dir / "verl"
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
        loop, CONFIG_DIR, logger.dir, train_file, val_file, settings["steps"], model_path,
        save_model=settings["save_model"], seed=settings["seed"], overrides=settings["overrides"], python=sys.executable,
    )
    logger.write_config({**settings, "command": command, "environment": env})
    status = "finished"
    with (work / "console.log").open("w", encoding="utf-8") as console:
        process = subprocess.Popen(
            command, env={**base_env, **env}, cwd=VERL_DIR, stdout=console, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while process.poll() is None:
            if time.monotonic() - start > max_seconds:
                status = "stopped at the time limit"
                process.terminate()
                try:
                    process.wait(60)
                except subprocess.TimeoutExpired:
                    process.kill()
                break
            time.sleep(10)
    if status == "finished" and process.returncode:
        status = f"failed with exit code {process.returncode}"
    logger.note(f"verl {status}. Full output: `verl/console.log`.")
    print((work / "console.log").read_text(encoding="utf-8", errors="replace")[-4000:])

    try:
        import_verl_logs(logger, work)
    except Exception as exc:  # the raw verl files are still returned
        logger.note(f"**Log import failed:** `{type(exc).__name__}: {exc}`. Raw files are in `verl/`.")
    runs.commit()
    # Samples are already in generations.jsonl; checkpoints stay on the volume.
    files = pack_run_dir(logger.dir, exclude=("checkpoints", "verl/rollouts", "verl/validation"))
    return {"files": files, "seconds": time.monotonic() - start, "status": status}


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
    launch(lambda: fn.remote(name, settings, max_seconds, uuid.uuid4().hex), name, settings, gpu,
           grpo_run_seconds(gpu, steps, extra), timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)
