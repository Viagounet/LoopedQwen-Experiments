"""Run the looped-Qwen perplexity grid on Modal (single GPU, budget-conscious).

Nothing runs until you invoke it explicitly:

    modal run scripts/modal_eval.py                          # L4, built-in text
    modal run scripts/modal_eval.py --gpu A10G --text-file sample.txt --max-chunks 8

Cost controls: one container, one GPU (L4 by default, A10G optional), hard timeout,
no retries, model weights cached in a Modal Volume so re-runs skip the download.
The Qwen3.5-2B-Base weights are public: no HF token / secret is needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # so add_local_python_source can find looped_qwen

APP_NAME = "looped-qwen-eval"
ALLOWED_GPUS = ("L4", "A10G")
DEFAULT_TIMEOUT_MIN = 30
CACHE_DIR = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4", "transformers", "accelerate")
    .env({"HF_HOME": f"{CACHE_DIR}/hf"})
    .add_local_python_source("looped_qwen")  # reuse the package code as-is
)
hf_cache = modal.Volume.from_name("looped-qwen-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


@app.function(gpu="L4", timeout=DEFAULT_TIMEOUT_MIN * 60, retries=0, volumes={CACHE_DIR: hf_cache})
def run_eval(
    model_id: str,
    text: str | None,
    windows: list[str],
    iterations: list[int],
    alphas: list[float],
    max_length: int,
    max_chunks: int | None,
) -> dict:
    """Load the model on the GPU and run baseline + grid; returns the JSON report."""
    import torch

    from looped_qwen.eval import DEFAULT_TEXT, load_model_and_tokenizer, run_grid

    model, tokenizer = load_model_and_tokenizer(model_id, "bfloat16", "cuda")
    hf_cache.commit()  # persist downloaded weights for the next run
    report = run_grid(
        model, tokenizer, text or DEFAULT_TEXT, windows, iterations, alphas,
        max_length=max_length, max_chunks=max_chunks,
    )
    report["model_id"] = model_id
    report["gpu"] = torch.cuda.get_device_name(0)
    report["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return report


def _csv(value: str, cast: type) -> list:
    return [cast(x) for x in value.split(",") if x.strip()]


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3.5-2B-Base",
    text_file: str = "",
    windows: str = "8-11,12-15",
    iterations: str = "1,2,3",
    alphas: str = "0.3,0.5,0.7,1.0",
    max_length: int = 1024,
    max_chunks: int = 4,
    gpu: str = "L4",
    timeout_minutes: int = DEFAULT_TIMEOUT_MIN,
    output: str = "results/modal_perplexity.json",
) -> None:
    from looped_qwen.grid import build_grid, format_table  # torch-free: runs on the local client

    if gpu not in ALLOWED_GPUS:
        raise SystemExit(f"--gpu must be one of {ALLOWED_GPUS} (budget guard), got {gpu!r}")
    if not 1 <= timeout_minutes <= 60:
        raise SystemExit("--timeout-minutes must be in [1, 60] (budget guard)")
    win, its, als = _csv(windows, str), _csv(iterations, int), _csv(alphas, float)
    build_grid(win, its, als)  # validate locally before paying for a GPU

    text = Path(text_file).read_text(encoding="utf-8") if text_file else None
    fn = run_eval.with_options(gpu=gpu, timeout=timeout_minutes * 60)
    report = fn.remote(model_id, text, win, its, als, max_length, max_chunks or None)

    print(format_table(report))
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nGPU={report['gpu']} peak_mem={report['peak_memory_gb']:.1f} GB -> {out}")
