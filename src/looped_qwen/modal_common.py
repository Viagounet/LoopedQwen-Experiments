"""Image, budget guard and log transfer shared by the Modal entry points.

Torch-free; the ``modal`` module is passed in, so this file imports without it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping

from . import versions
from .costs import CREDITS_NOW_USD, check_budget, container_usd, estimate, spent_usd
from .logging_utils import RunLogger, merge_run_dir

VERL_DIR = "/opt/verl"


def looped_image(modal: Any, repo_root: Path, cache_dir: str) -> Any:
    """verl's locked environment (FSDP + SGLang) with the loop patch, in the image's Python.

    One image for the benchmarks and GRPO: the parity check then covers the exact packages
    GRPO uses. A plain ``pip install sglang==1.0.0 transformers==5.24.1`` cannot resolve
    (SGLang pins 5.19.0); verl's lock file overrides that pin.

    nvcc is required even without flashinfer: SGLang 1.0.0 compiles its own MLP activation on
    first use (``sglang/kernels/jit``) and has no fallback. ``MAX_JOBS`` bounds the parallel
    compilations, whose host memory would otherwise grow with the cores of the machine.
    """
    patch = f"/opt/{versions.SGLANG_PATCH}"
    return (
        modal.Image.from_registry(versions.BASE_IMAGE)
        .apt_install("git", "patch", "build-essential", "ffmpeg", "libnuma1", "wget", "ca-certificates")
        .run_commands(versions.nvcc_command())
        .pip_install(f"uv=={versions.UV}")
        .run_commands(
            f"git init {VERL_DIR} && cd {VERL_DIR} && git fetch --depth 1 {versions.VERL_REPO} {versions.VERL_COMMIT}"
            " && git checkout FETCH_HEAD",
            f"cd {VERL_DIR} && UV_PROJECT_ENVIRONMENT=/usr/local uv sync --frozen --inexact --extra fsdp --extra sglang",
            f"uv pip install --system matplotlib=={versions.MATPLOTLIB}",
            versions.nvcc_check_command(),
        )
        .add_local_file(repo_root / "patches" / versions.SGLANG_PATCH, patch, copy=True)
        .run_commands(versions.patch_command(patch))
        .env({
            "HF_HOME": f"{cache_dir}/hf", "TOKENIZERS_PARALLELISM": "false",
            "CUDA_HOME": versions.CUDA_HOME, "MAX_JOBS": "4",
        })
    )


def claim_attempt(attempts: Any, token: str) -> None:
    """First step of every remote function: refuse to run the same launch more than twice.

    ``retries=0`` covers exceptions only. When a container dies (killed, out of memory,
    preempted), the Modal client resubmits the input, up to 8 attempts
    (``MAX_INTERNAL_FAILURE_COUNT`` in ``modal/retries.py``, no setting), each with a fresh
    timeout. ``attempts`` is a ``modal.Dict`` shared by the containers; the exception below is
    a user error, so it ends the call.
    """
    # One restart is allowed: preemption is routine on Modal and killed the first
    # parity attempt on 2026-12-26. A third container means a real crash loop.
    if attempts.put(f"{token}#1", True, skip_if_exists=True):
        return
    if attempts.put(f"{token}#2", True, skip_if_exists=True):
        return
    raise RuntimeError(
        "the container of this launch already died twice (crash, out of memory or preemption); "
        "not starting again: read the Modal logs of the first attempts"
    )


def spawn_and_wait(function: Any, run: Mapping[str, Any], *args: Any) -> Mapping[str, Any]:
    """``function.remote(run, *args)``, but the call does not belong to this client.

    ``.remote()`` is a synchronous call tied to the caller. A spawned one goes on without its
    client, provided the app does too: ``modal run --detach``.
    """
    call = function.spawn(run, *args)
    print(f"run {run['name']}, call {getattr(call, 'object_id', '?')}\n"
          f"if this client dies: python scripts/recover_run.py {run['name']}", flush=True)
    return call.get()


def launch(
    call: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    name: str,
    config: Mapping[str, Any],
    gpu: str,
    expected_seconds: float,
    timeout_minutes: int,
    cpu_cores: float,
    memory_gib: float,
    logs_root: str = "logs",
    budget_usd: float = CREDITS_NOW_USD,
) -> RunLogger:
    """Check the budget, record the ceiling, run ``call`` and merge the files it returns.

    ``call`` receives the run (directory name, resources, ceiling), for ``VolumeRun`` to use
    the same name on the volume, and returns ``{"files": packed run, "seconds": container time,
    "status": ...}``. The local directory exists before the launch: if the call dies, its
    ceiling still counts as spent.
    """
    if not 1 <= timeout_minutes <= 240:
        raise SystemExit("--timeout-minutes must be in [1, 240]")
    cost = estimate(gpu, expected_seconds, timeout_minutes * 60, cpu_cores, memory_gib)
    print(cost.describe())
    if expected_seconds > timeout_minutes * 60:
        print("warning: the estimate exceeds the timeout; the run will stop early and be marked partial")
    try:
        check_budget([cost.ceiling_usd], spent_usd(logs_root), budget_usd)
    except ValueError as exc:
        raise SystemExit(f"budget: {exc}") from exc

    logger = RunLogger(name, logs_root, config=config)
    record = {
        "where": "modal", "gpu": gpu, "cpu_cores": cpu_cores, "memory_gib": memory_gib,
        "expected_usd": cost.expected_usd, "ceiling_usd": cost.ceiling_usd, "timeout_s": cost.timeout_s,
    }
    logger.write_cost({**record, "status": "launched", "actual_usd": None})
    start = time.monotonic()
    try:
        result = call({"name": logger.dir.name, **record})
    except BaseException as exc:
        # Ctrl-C or a lost connection says nothing about the container, which may still run.
        lost = not isinstance(exc, Exception) or "Connection" in type(exc).__name__
        status = "client lost" if lost else "failed"
        logger.write_cost({**record, "status": f"{status}: {type(exc).__name__}", "actual_usd": None})
        logger.note(f"**Remote call: {status}**, `{type(exc).__name__}: {exc}`. What the run wrote is on the "
                    f"volume: `python scripts/recover_run.py {logger.dir.name}`.")
        raise
    merge_run_dir(result["files"], logger.dir, keep=("config.json", "cost.json"))
    logger.write_cost({
        **record, "status": result.get("status", "finished"), "container_seconds": result["seconds"],
        "client_seconds": time.monotonic() - start,
        "actual_usd": container_usd(gpu, result["seconds"], cpu_cores, memory_gib),
        "note": "computed from the time inside the function; image build and container start are "
                "not included, the Modal dashboard is authoritative",
    })
    print(f"logs: {logger.dir}")
    return logger
