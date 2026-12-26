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
    """
    patch = f"/opt/{versions.SGLANG_PATCH}"
    return (
        modal.Image.debian_slim(python_version=versions.PYTHON)
        .apt_install("git", "patch", "build-essential", "ffmpeg", "libnuma1")
        .pip_install(f"uv=={versions.UV}")
        .run_commands(
            f"git init {VERL_DIR} && cd {VERL_DIR} && git fetch --depth 1 {versions.VERL_REPO} {versions.VERL_COMMIT}"
            " && git checkout FETCH_HEAD",
            f"cd {VERL_DIR} && UV_PROJECT_ENVIRONMENT=/usr/local uv sync --frozen --inexact --extra fsdp --extra sglang",
            f"uv pip install --system matplotlib=={versions.MATPLOTLIB}",
        )
        .add_local_file(repo_root / "patches" / versions.SGLANG_PATCH, patch, copy=True)
        .run_commands(versions.patch_command(patch))
        .env({"HF_HOME": f"{cache_dir}/hf", "TOKENIZERS_PARALLELISM": "false"})
    )


def launch(
    call: Callable[[], Mapping[str, Any]],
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

    ``call`` returns ``{"files": packed run, "seconds": container time}``. The run directory
    exists before the launch: if the call dies, its ceiling still counts as spent.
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
        result = call()
    except BaseException as exc:
        logger.write_cost({**record, "status": f"failed: {type(exc).__name__}", "actual_usd": None})
        logger.note(f"**Remote call failed:** `{type(exc).__name__}: {exc}`. Partial logs may be on the Modal volume.")
        raise
    merge_run_dir(result["files"], logger.dir, keep=("config.json", "cost.json"))
    logger.write_cost({
        **record, "status": "finished", "container_seconds": result["seconds"],
        "client_seconds": time.monotonic() - start,
        "actual_usd": container_usd(gpu, result["seconds"], cpu_cores, memory_gib),
        "note": "computed from the time inside the function; image build and container start are "
                "not included, the Modal dashboard is authoritative",
    })
    print(f"logs: {logger.dir}")
    return logger
