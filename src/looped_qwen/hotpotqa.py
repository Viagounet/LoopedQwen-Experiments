"""Agentic HotpotQA: split, pooled paragraph corpus, reward, scores and summary.

Torch-free; ``datasets`` and ``matplotlib`` are imported only where needed. The agent loop, the
prompt, the BM25 index and the snippets are those of :mod:`looped_qwen.browsecomp`.
See ``docs/hotpotqa-agentique.md``.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from . import browsecomp as bc
from .benchmarks import bootstrap_interval, score_qa, wilson_interval

DATASET, DATASET_CONFIG, DATASET_SPLIT = "hotpotqa/hotpot_qa", "distractor", "train"

#: All of the official *train* split: ``EVAL_QUESTIONS`` held out, then the training pool,
#: whose first ``VAL_QUESTIONS`` are verl's validation and not trained on.
EVAL_QUESTIONS = 500
TRAIN_POOL = 8192
VAL_QUESTIONS = 64
SPLIT_SEED = 0
SPLITS = ("eval", "train")

#: The reward has no exact-match term, no retrieval term and no search penalty.
REWARD_FORMAT_WEIGHT = 0.1


# --- data -----------------------------------------------------------------------------------


def load_data() -> Any:
    from datasets import load_dataset

    return load_dataset(DATASET, DATASET_CONFIG, split=DATASET_SPLIT)


def split_indices(
    ids: Sequence[str], eval_n: int = EVAL_QUESTIONS, pool_n: int = TRAIN_POOL, seed: int = SPLIT_SEED
) -> tuple[list[int], list[int]]:
    """Disjoint ``(eval, pool)`` row numbers in shuffled order, independent of the order of the rows."""
    if eval_n + pool_n > len(ids):
        raise ValueError(f"{eval_n} + {pool_n} questions asked of {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("question ids are not unique")
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    random.Random(seed).shuffle(order)
    return order[:eval_n], order[eval_n:eval_n + pool_n]


def example_of(row: Mapping[str, Any]) -> dict[str, str]:
    return {"id": str(row["id"]), "question": str(row["question"]).strip(), "answer": str(row["answer"])}


def split_examples(
    data: Any, eval_n: int = EVAL_QUESTIONS, pool_n: int = TRAIN_POOL, val_n: int = VAL_QUESTIONS
) -> dict[str, list[dict[str, str]]]:
    """``eval``, ``val`` and ``train`` examples of a dataset (or of a list of rows)."""
    if not 0 < val_n < pool_n:
        raise ValueError(f"val_n must be in (0, {pool_n}), got {val_n}")
    ids = [str(i) for i in (data["id"] if hasattr(data, "column_names") else [r["id"] for r in data])]
    held_out, pool = split_indices(ids, eval_n, pool_n)

    def take(indices: Sequence[int]) -> list[dict[str, str]]:
        return [example_of(data[i]) for i in indices]

    return {"eval": take(held_out), "val": take(pool[:val_n]), "train": take(pool[val_n:])}


def corpus_documents(rows: Iterable[Mapping[str, Any]]) -> Iterator[tuple[str, str]]:
    """``(docid, text)`` of every distinct paragraph of the rows' contexts.

    Two paragraphs are the same when their titles match (case and spacing aside) and their texts
    are identical. Nothing says which paragraphs support an answer.
    """
    seen: set[bytes] = set()
    for row in rows:
        context = row["context"]
        for title, sentences in zip(context["title"], context["sentences"], strict=True):
            body = "".join(sentences).strip()
            key = hashlib.sha1(f"{' '.join(title.casefold().split())}\0{body}".encode()).digest()
            if key in seen:
                continue
            seen.add(key)
            yield str(len(seen) - 1), f"{title.strip()}. {body}"


# --- scores ---------------------------------------------------------------------------------


def reward(f1: float, format: float) -> float:
    """Token-overlap F1, plus a bonus for an answer marked ``Final answer:``."""
    return f1 + REWARD_FORMAT_WEIGHT * format


def score_trajectory(t: bc.Trajectory) -> dict[str, float]:
    """``correct`` is the exact match; it and the ``answer_in_*`` diagnostics are not rewarded."""
    scores = score_qa(t.answer, t.gold)
    formatted = float(t.formatted)
    return {
        "correct": scores["correct"], "f1": scores["f1"], "format": formatted,
        "answer_in_snippets": bc.contains_answer(t.snippets, t.gold),
        "answer_in_docs": bc.contains_answer(t.documents, t.gold),
        "reward": reward(scores["f1"], formatted),
    }


def row_of(t: bc.Trajectory) -> dict[str, Any]:
    return {**bc.row_of(t), "scores": score_trajectory(t)}


def summarize(rows: Sequence[Mapping[str, Any]], expected: int) -> dict[str, Any]:
    """:func:`~looped_qwen.browsecomp.summarize`, with intervals on forced rate and searches too."""
    summary = bc.summarize(rows, expected)
    n = summary["n"]
    if not n:
        return summary
    forced = sum(r["forced"] is not None for r in rows)
    summary["forced_rate_low"], summary["forced_rate_high"] = wilson_interval(forced, n)
    searches = [r["n_searches"] for r in rows]
    summary["mean_n_searches_low"], summary["mean_n_searches_high"] = bootstrap_interval(searches)
    return summary


#: Summary key and label, in the order of the tables and figures.
METRICS = (
    ("correct", "exact match"), ("f1", "token F1"), ("format", "own 'Final answer:'"),
    ("forced_rate", "forced answers"), ("answer_in_snippets", "answer in snippets"),
    ("answer_in_docs", "answer in retrieved docs"), ("reward", "reward (F1 + 0.1 format)"),
    ("mean_n_searches", "searches per question"),
)


def summary_table(summary: Mapping[str, Any]) -> str:
    lines = ["| metric | value | 95% CI |", "|---|---|---|"]
    for key, label in METRICS:
        lines.append(f"| {label} | {summary[key]:.3f} | [{summary[f'{key}_low']:.3f}, {summary[f'{key}_high']:.3f}] |")
    return "\n".join(lines)


def plot_summary(summary: Mapping[str, Any], path: Any) -> None:
    bc.plot_summary(summary, path, title="HotpotQA, BM25 agent")


# --- checkpoints ----------------------------------------------------------------------------


def checkpoint_kind(directory: Any) -> str:
    """``full`` (model weights), ``adapter`` (LoRA only) or ``missing``."""
    directory = Path(directory)
    weights = [
        p for pattern in ("*.safetensors", "pytorch_model*.bin") for p in directory.glob(pattern)
        if not p.name.startswith("adapter_")
    ]
    if weights and (directory / "config.json").is_file():
        return "full"
    config = directory / "adapter_config.json"
    if config.is_file() and json.loads(config.read_text(encoding="utf-8")):
        return "adapter"
    return "missing"
