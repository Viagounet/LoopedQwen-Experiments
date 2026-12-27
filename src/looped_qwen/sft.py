"""SFT of the looped window on GSM8K solutions (protocol of Xie et al. 2026, first stage).

Both arms (looped and unmodified control) share the data, its order, the trainable layers and
the optimizer: only the forward differs. Torch is imported inside the functions, so the Modal
client can import this module without it.

Precision: the forward and backward are bf16, but each trainable parameter also has an fp32
master copy which the optimizer updates. AdamW steps of 1e-5 are below the spacing of bf16
weights and would otherwise be rounded away.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from .benchmarks import Example, extract_gsm8k, prompt_gsm8k
from .config import LoopConfig
from .logging_utils import RunLogger
from .verl_run import gsm8k_row

PathLike = Union[str, Path]
IGNORE = -100
_CALCULATOR = re.compile(r"<<[^<>]*>>")
_WEIGHT_FILES = ("*.safetensors", "*.bin", "*.safetensors.index.json", "*.bin.index.json")
DATA_FORMATS = ("chat", "fewshot")


@dataclass(frozen=True)
class SFTConfig:
    steps: int = 110
    batch_size: int = 16
    micro_batch_size: int = 16  # halved on out of memory; the update stays that of the whole batch
    max_length: int = 768
    lr: float = 1e-5
    warmup_steps: int = 10
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 0
    val_size: int = 64
    train_all: bool = False
    gradient_checkpointing: bool = True
    data_format: str = "chat"  # prompt and target layout, see ``encode_example``

    def __post_init__(self) -> None:
        for name in ("steps", "batch_size", "micro_batch_size", "max_length"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not 0 <= self.warmup_steps < self.steps:
            raise ValueError(f"warmup_steps must be in [0, steps), got {self.warmup_steps} for {self.steps} steps")
        if self.lr <= 0 or self.val_size < 0:
            raise ValueError("lr must be > 0 and val_size >= 0")
        if self.data_format not in DATA_FORMATS:
            raise ValueError(f"data_format must be one of {DATA_FORMATS}, got {self.data_format!r}")


# --- arm ------------------------------------------------------------------------------------


def resolve_arm(loop: str, window: str = "") -> tuple[Optional[LoopConfig], tuple[int, int]]:
    """``(loop, (first, last))`` of one arm; ``loop`` is ``baseline`` or ``START-END:K:ALPHA``.

    The control must name its window: a default would silently train other layers than the
    looped arm.
    """
    from .bench_runner import parse_config

    if loop == "baseline":
        if not window:
            raise ValueError("--loop baseline needs --window START-END, the window of the looped arm")
        first, last = _window(window)
        return None, (first, last)
    config = parse_config(loop).loop
    if config is None or config.iterations < 2:
        raise ValueError(f"--loop must be 'baseline' or START-END:K:ALPHA with K >= 2, got {loop!r}")
    bounds = (config.start_layer, config.end_layer - 1)
    if window and _window(window) != bounds:
        raise ValueError(f"--window {window} differs from the window of --loop {loop}")
    return config, bounds


def _window(window: str) -> tuple[int, int]:
    config = LoopConfig.from_window(window, iterations=1, alpha=1.0)
    return config.start_layer, config.end_layer - 1


# --- data -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Encoded:
    index: int  # position in the shuffled train split
    ids: list[int]
    prompt_length: int  # tokens without a loss


def clean_solution(solution: str) -> str:
    """GSM8K solution without its ``<<48/2=24>>`` calculator annotations."""
    return _CALCULATOR.sub("", solution).strip()


def encode_example(
    tokenizer: Any, question: str, solution: str, index: int, data_format: str = "chat"
) -> Encoded:
    """Prompt (no loss), then target and EOS.

    ``chat``: prompt exactly as GRPO sends it (same row, same chat template), then the clean
    solution. ``fewshot``: raw prompt of the GSM8K benchmark, then the answer laid out like
    its three examples.
    """
    if data_format == "chat":
        row = gsm8k_row(question, solution, "train", index)
        text = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        target = clean_solution(solution)
    elif data_format == "fewshot":
        gold = extract_gsm8k(solution)
        if gold is None:
            raise ValueError(f"gsm8k train row {index} has no '####' answer")
        text = prompt_gsm8k(Example(id=f"gsm8k-{index}", question=question.strip(), answer=gold))
        body = clean_solution(solution).partition("####")[0].strip()
        target = f" {body}\n#### {gold}"  # the prompt ends at "Answer:"
    else:
        raise ValueError(f"data_format must be one of {DATA_FORMATS}, got {data_format!r}")
    # Both are tokenized as the benchmark runner tokenizes its prompts.
    prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    answer = tokenizer(target, add_special_tokens=False)["input_ids"]
    return Encoded(index, [*prompt, *answer, tokenizer.eos_token_id], len(prompt))


def select_examples(
    tokenizer: Any, records: Sequence[Mapping[str, str]], config: SFTConfig
) -> tuple[list[Encoded], list[Encoded], int]:
    """``(train, held out, overlong)`` from the train split already shuffled like GRPO's.

    The first ``val_size`` records are GRPO's validation items and are never trained on.
    Overlong examples are dropped, not truncated: a cut solution loses its answer. The
    order depends on the seed only, so both arms get the same batches.
    """
    held_out, train, overlong = [], [], 0
    order = list(range(config.val_size, len(records)))
    random.Random(config.seed).shuffle(order)
    needed = config.steps * config.batch_size
    for index in [*range(config.val_size), *order]:
        if index >= config.val_size and len(train) >= needed:
            break
        record = records[index]
        example = encode_example(tokenizer, record["question"], record["answer"], index, config.data_format)
        if len(example.ids) > config.max_length:
            overlong += 1
        elif index < config.val_size:
            held_out.append(example)
        else:
            train.append(example)
    if len(train) < needed:
        raise ValueError(f"only {len(train)} usable examples for {needed}: lower --steps or raise --max-length")
    return train, held_out, overlong


def fingerprint(examples: Sequence[Encoded]) -> str:
    """Short hash of the tokens in order: equal for two arms that saw the same data."""
    digest = hashlib.sha256()
    for example in examples:
        digest.update(json.dumps([example.ids, example.prompt_length]).encode())
    return digest.hexdigest()[:16]


def collate(examples: Sequence[Encoded], pad_id: int, device: Any = "cpu") -> tuple[Any, Any, Any]:
    """Right-padded ``(input_ids, attention_mask, labels)``; labels ignore prompt and padding."""
    import torch

    length = max(len(e.ids) for e in examples)
    ids = torch.full((len(examples), length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, IGNORE)
    for row, example in enumerate(examples):
        size = len(example.ids)
        ids[row, :size] = torch.tensor(example.ids)
        mask[row, :size] = 1
        labels[row, example.prompt_length : size] = ids[row, example.prompt_length : size]
    return ids.to(device), mask.to(device), labels.to(device)


def loss_tokens(examples: Sequence[Encoded]) -> int:
    return sum(len(e.ids) - e.prompt_length for e in examples)


# --- parameters -----------------------------------------------------------------------------


def freeze(model: Any, parts: Any, window: tuple[int, int], train_all: bool = False) -> dict[str, Any]:
    """Make only the window layers trainable (``train_all``: text model and head).

    Returns the trainable parameters by name. The vision tower is always frozen.
    """
    first, last = window
    if last >= len(parts.layers):
        raise ValueError(f"window {first}-{last} exceeds the {len(parts.layers)} layers")
    modules = [parts.text_model, parts.lm_head] if train_all else list(parts.layers[first : last + 1])
    wanted = {id(p) for module in modules for p in module.parameters()}
    trainable = {}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(id(parameter) in wanted)
        if parameter.requires_grad:
            trainable[name] = parameter
    return trainable


class MasterAdamW:
    """AdamW on fp32 copies of the trainable parameters, written back after each step."""

    def __init__(self, parameters: Sequence[Any], lr: float, weight_decay: float) -> None:
        import torch

        self.model = list(parameters)
        self.master = [p.detach().float().clone() for p in self.model]
        self.optimizer = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay)

    def step(self, lr: float, max_grad_norm: float) -> float:
        """One update from the gradients of the model; returns their norm before clipping."""
        import torch

        for parameter, master in zip(self.model, self.master):
            master.grad = None if parameter.grad is None else parameter.grad.float()
            parameter.grad = None
        norm = torch.nn.utils.clip_grad_norm_(self.master, max_grad_norm, error_if_nonfinite=True)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        with torch.no_grad():
            for parameter, master in zip(self.model, self.master):
                parameter.copy_(master)
        return float(norm)


def learning_rate(step: int, config: SFTConfig) -> float:
    """Linear warmup, then cosine towards 0; ``step`` counts from 0."""
    if step < config.warmup_steps:
        return config.lr * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / (config.steps - config.warmup_steps)
    return config.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# --- training -------------------------------------------------------------------------------


def response_nll(wrapper: Any, loop: Optional[LoopConfig], batch: tuple[Any, Any, Any], rows: int = 512) -> Any:
    """Summed next-token NLL over the labelled tokens.

    Logits are computed for those positions only, ``rows`` at a time and recomputed in the
    backward pass: full logits (248k tokens) would not fit.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    ids, mask, labels = batch
    hidden = wrapper.hidden_states(ids, mask, config=loop, baseline=loop is None)
    targets = labels[:, 1:]
    keep = targets != IGNORE
    hidden, targets = hidden[:, :-1][keep], targets[keep]

    def chunk(h: Any, t: Any) -> Any:
        return torch.nn.functional.cross_entropy(wrapper.lm_head(h).float(), t, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.numel(), rows):
        h, t = hidden[start : start + rows], targets[start : start + rows]
        total = total + (checkpoint(chunk, h, t, use_reentrant=False) if torch.is_grad_enabled() else chunk(h, t))
    return total


def _evaluate(wrapper: Any, loop: Optional[LoopConfig], examples: Sequence[Encoded], size: int, pad_id: int,
              device: Any) -> float:
    import torch

    wrapper.model.eval()
    with torch.no_grad():
        total = sum(
            float(response_nll(wrapper, loop, collate(examples[i : i + size], pad_id, device)))
            for i in range(0, len(examples), size)
        )
    wrapper.model.train()
    return total / loss_tokens(examples)


def train_sft(
    model: Any,
    loop: Optional[LoopConfig],
    window: tuple[int, int],
    train: Sequence[Encoded],
    held_out: Sequence[Encoded],
    config: SFTConfig,
    logger: RunLogger,
    pad_id: int,
    out_of_time: Callable[[], bool] = lambda: False,
    on_step: Callable[[], Any] = lambda: None,
) -> int:
    """Train ``model`` in place; returns the number of steps done. Every step is logged at once."""
    import torch

    from .looped import LoopedQwen

    torch.manual_seed(config.seed)
    wrapper = LoopedQwen(model, loop or LoopConfig(0, 4, 1, 1.0))
    if loop is None:
        wrapper.collect_stats = False
    trainable = freeze(model, wrapper.parts, window, config.train_all)
    optimizer = MasterAdamW(list(trainable.values()), config.lr, config.weight_decay)
    device = next(iter(trainable.values())).device
    cuda = device.type == "cuda"
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()  # transformers checkpoints only in training mode; Qwen3.5 has no dropout
    counted = sum(p.numel() for p in trainable.values())
    logger.note(f"Trainable: {counted:,} parameters in {len(trainable)} tensors "
                f"({'text model and head' if config.train_all else f'layers {window[0]}-{window[1]}'}).")

    def validate(step: int) -> None:
        if held_out:
            value = _evaluate(wrapper, loop, held_out, config.micro_batch_size, pad_id, device)
            logger.log_metrics({"kind": "sft_val", "step": step, "val_loss": value})

    validate(0)
    micro, done = config.micro_batch_size, 0
    for step in range(config.steps):
        if out_of_time():
            break
        batch = train[step * config.batch_size : (step + 1) * config.batch_size]
        tokens = loss_tokens(batch)
        start = time.monotonic()
        while True:
            model.zero_grad(set_to_none=True)
            total, stats, oom = 0.0, {}, False
            try:
                for i in range(0, len(batch), micro):
                    part = batch[i : i + micro]
                    nll = response_nll(wrapper, loop, collate(part, pad_id, device))
                    (nll / tokens).backward()
                    total += float(nll.detach())
                    for s in wrapper.last_stats:  # per iteration, weighted by the micro-batch
                        for key in ("update_rel", "rms_out"):
                            name = f"iter{s.iteration}_{key}"
                            stats[name] = stats.get(name, 0.0) + getattr(s, key) * len(part) / len(batch)
                    del nll
            except torch.cuda.OutOfMemoryError:
                if micro == 1:
                    raise
                oom = True
            if not oom:
                break
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()  # outside the except block, which keeps the graph alive
            micro //= 2
            logger.note(f"Out of memory at step {step + 1}: micro-batch reduced to {micro}.")
        if not math.isfinite(total):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        lr = learning_rate(step, config)
        norm = optimizer.step(lr, config.max_grad_norm)
        seconds = time.monotonic() - start
        done = step + 1
        record = {
            "kind": "sft_step", "step": done, "loss": total / tokens, "lr": lr, "grad_norm": norm,
            "tokens_per_second": sum(len(e.ids) for e in batch) / max(seconds, 1e-9), "seconds": seconds,
            "loss_tokens": tokens, "micro_batch_size": micro, **stats,
        }
        if cuda:
            record["peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        logger.log_metrics(record)
        if done == 1 or done % 10 == 0:
            print(f"step {done}: loss={record['loss']:.4f}, {record['tokens_per_second']:.0f} tok/s", flush=True)
        on_step()
    if done:
        validate(done)
    model.eval()
    return done


# --- checkpoint -----------------------------------------------------------------------------


def checkpoint_keys(directory: PathLike) -> set[str]:
    """Tensor names of the safetensors files of a checkpoint, read from their headers."""
    keys: set[str] = set()
    for path in Path(directory).glob("*.safetensors"):
        with path.open("rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            keys.update(k for k in json.loads(handle.read(size)) if k != "__metadata__")
    return keys


def save_checkpoint(model: Any, source: PathLike, target: PathLike, scratch: PathLike, step: int) -> list[str]:
    """A complete HF checkpoint in ``target``; ``COMPLETE`` is written last.

    Tokenizer and processor files come from ``source``. The files are built in ``scratch``
    (the container's disk), so no file stays open on the volume while it is committed.

    Returns the source tensors left out on purpose: the multi-token prediction head
    (``mtp.*``), which transformers does not load and SGLang skips.
    """
    source, target, scratch = Path(source), Path(target), Path(scratch)
    shutil.copytree(source, scratch, ignore=shutil.ignore_patterns(*_WEIGHT_FILES), dirs_exist_ok=True,
                    copy_function=shutil.copyfile)
    model.save_pretrained(scratch)
    before, after = checkpoint_keys(source), checkpoint_keys(scratch)
    shutil.copytree(scratch, target, copy_function=shutil.copyfile, dirs_exist_ok=True)
    # A renamed tensor would load as random weights in SGLang. The head is tied to the
    # embeddings, so a checkpoint may or may not list it.
    differing = (before ^ after) - {"lm_head.weight"}
    # Only the whole head may be absent: a partly saved or renamed one is still a mismatch.
    excluded = set() if any(k.startswith("mtp.") for k in after) else {k for k in before if k.startswith("mtp.")}
    differing -= excluded
    if differing:  # the files stay, for inspection, but are not marked usable
        raise RuntimeError(f"saved tensor names differ from the source: {sorted(differing)[:8]}")
    (target / "COMPLETE").write_text(f"{step}\n", encoding="utf-8")
    return sorted(excluded)
