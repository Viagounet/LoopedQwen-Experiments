r"""SFT of the looped window on GSM8K solutions, on one Modal GPU (see docs/sft-fenetre.md).

Nothing runs until you invoke it. Run the two arms with the same options:

    modal run --detach scripts/modal_sft.py --loop 12-15:2:0.5 --name sft-k2
    modal run --detach scripts/modal_sft.py --loop baseline --window 12-15 --name sft-base

``--data-format chat`` (default) trains on the chat prompt of GRPO; ``fewshot`` on the raw
prompt of the GSM8K benchmark.

Metrics reach the volume during the run; the full HF checkpoint ends in
``checkpoints/final`` with a ``COMPLETE`` marker. If the client is lost:
``python scripts/recover_run.py <run>``.
"""

from __future__ import annotations

import sys
import uuid
from dataclasses import asdict
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "src").is_dir():
    sys.path.insert(0, str(REPO_ROOT / "src"))

from looped_qwen import versions  # noqa: E402
from looped_qwen.modal_common import claim_attempt, launch, looped_image, spawn_and_wait  # noqa: E402

CACHE_DIR = "/cache"
RUNS_DIR = "/runs"
CPU_CORES, MEMORY_GIB = 4.0, 32.0
ALLOWED_GPUS = ("A100-40GB", "A100-80GB", "H100")

image = looped_image(modal, REPO_ROOT, CACHE_DIR).add_local_python_source("looped_qwen")
hf_cache = modal.Volume.from_name("looped-qwen-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("looped-qwen-runs", create_if_missing=True)
attempts = modal.Dict.from_name("looped-qwen-attempts", create_if_missing=True)
app = modal.App("looped-qwen-sft", image=image)


@app.function(
    gpu="A100-80GB", cpu=CPU_CORES, memory=int(MEMORY_GIB * 1024), timeout=45 * 60, retries=0, max_containers=2,
    volumes={CACHE_DIR: hf_cache, RUNS_DIR: runs},
)
def run_sft(run: dict, settings: dict, max_seconds: float, token: str) -> dict:
    claim_attempt(attempts, token)
    from looped_qwen.volume_run import VolumeRun

    with VolumeRun(run, RUNS_DIR, settings, runs.commit) as volume_run:
        _train(volume_run, settings, max_seconds)
    # Checkpoints stay on the volume.
    return volume_run.packed(exclude=("checkpoints",))


def _train(volume_run, settings: dict, max_seconds: float) -> None:
    import tempfile

    import torch
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from looped_qwen import figures
    from looped_qwen.logging_utils import read_jsonl
    from looped_qwen.sft import (
        SFTConfig, fingerprint, resolve_arm, save_checkpoint, select_examples, train_sft,
    )
    from looped_qwen.verl_run import DATA_SOURCE

    logger = volume_run.logger
    config = SFTConfig(**settings["sft"])
    loop, window = resolve_arm(settings["loop"], settings["window"])
    source = snapshot_download(settings["model_id"])
    tokenizer = AutoTokenizer.from_pretrained(source)
    # Same split and shuffle as verl_run.write_gsm8k_parquet.
    records = list(load_dataset(DATA_SOURCE, "main", split="train").shuffle(seed=config.seed))
    hf_cache.commit()
    train, held_out, overlong = select_examples(tokenizer, records, config)
    data = {"train_fingerprint": fingerprint(train), "held_out_fingerprint": fingerprint(held_out),
            "train_examples": len(train), "held_out_examples": len(held_out), "overlong_dropped": overlong,
            "eos_token": tokenizer.eos_token}
    logger.write_config({**settings, "data": data})
    logger.note(f"Data: {data}")
    logger.log_generation({"phase": "data", "step": 0, "text": tokenizer.decode(train[0].ids),
                           "prompt_tokens": train[0].prompt_length})

    # The class verl trains: the saved checkpoint keeps the layout of the original.
    model = AutoModelForImageTextToText.from_pretrained(source, dtype=torch.bfloat16).to("cuda")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    # A save that SGLang could not load must fail now, not after the training.
    with tempfile.TemporaryDirectory(prefix="sft-check-") as check:
        save_checkpoint(model, source, Path(check) / "out", Path(check) / "build", 0)
    done = train_sft(
        model, loop, window, train, held_out, config, logger, pad_id,
        out_of_time=lambda: volume_run.seconds > max_seconds, on_step=volume_run.progress,
    )
    if done == config.steps:
        name = "final"
    else:  # never under `final`: the two arms must have done the same number of steps
        name, volume_run.status = f"partial_step_{done}", "stopped at the time limit"
    volume_run.commit()
    target = logger.dir / "checkpoints" / name
    excluded = save_checkpoint(model, source, target, Path(tempfile.mkdtemp(prefix="sft-")) / name, done)
    if excluded:
        logger.note(f"Checkpoint without the {len(excluded)} `mtp.*` tensors of the source (multi-token "
                    "prediction head: not loaded by transformers, skipped by SGLang).")
    logger.note(f"Checkpoint after {done}/{config.steps} steps: `/runs/{logger.dir.name}/checkpoints/{name}`.")
    volume_run.commit()

    metrics = read_jsonl(logger.dir / "metrics.jsonl")
    steps = [r for r in metrics if r["kind"] == "sft_step"]
    if steps:
        curves = {"loss": "loss", "lr": "learning rate", "grad_norm": "gradient norm",
                  "tokens_per_second": "tokens/s"}
        curves.update({k: k for k in sorted(steps[-1]) if k.startswith("iter")})
        figures.plot_training_curves(steps, logger.figure_path("training_curves"), curves, "SFT on GSM8K")
    values = [f"step {r['step']}: {r['val_loss']:.4f}" for r in metrics if r["kind"] == "sft_val"]
    logger.note("Held-out loss per response token: " + ", ".join(values))


@app.local_entrypoint()
def main(
    loop: str = "12-15:2:0.5", window: str = "", name: str = "", train_all: bool = False, steps: int = 110,
    batch_size: int = 16, micro_batch_size: int = 16, max_length: int = 768, lr: float = 1e-5,
    warmup_steps: int = 10, seed: int = 0, val_size: int = 64, gpu: str = "A100-80GB",
    model_id: str = "Qwen/Qwen3.5-2B-Base", timeout_minutes: int = 45, budget_usd: float = 25.0,
    data_format: str = "chat",
) -> None:
    """``--loop baseline --window START-END`` is the control of the looped arm with that window."""
    from looped_qwen.costs import sft_run_seconds
    from looped_qwen.sft import SFTConfig, resolve_arm

    if gpu not in ALLOWED_GPUS:
        raise SystemExit(f"--gpu must be one of {ALLOWED_GPUS}, got {gpu!r}")
    try:
        config, bounds = resolve_arm(loop, window)
        sft = SFTConfig(
            steps=steps, batch_size=batch_size, micro_batch_size=min(micro_batch_size, batch_size),
            max_length=max_length, lr=lr, warmup_steps=min(warmup_steps, steps - 1), seed=seed, val_size=val_size,
            train_all=train_all, data_format=data_format,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    settings = {
        "model_id": model_id, "loop": loop, "window": f"{bounds[0]}-{bounds[1]}", "sft": asdict(sft), "gpu": gpu,
        "transformers": versions.TRANSFORMERS, "torch": versions.TORCH,
    }
    extra = config.num_layers * (config.iterations - 1) if config else 0
    fn = run_sft.with_options(gpu=gpu, timeout=timeout_minutes * 60)
    # Leave time to save the checkpoint (several GB) before the hard timeout.
    max_seconds = timeout_minutes * 60 - 420.0
    name = name or ("sft-base" if config is None else "sft-loop")
    launch(lambda run: spawn_and_wait(fn, run, settings, max_seconds, uuid.uuid4().hex), name, settings, gpu,
           sft_run_seconds(steps, batch_size, extra), timeout_minutes, CPU_CORES, MEMORY_GIB, budget_usd=budget_usd)
