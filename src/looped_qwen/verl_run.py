"""Launch arguments of the verl GRPO run, its GSM8K data, and its logs in our format."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

from .benchmarks import GSM8K_SHOTS, extract_gsm8k
from .browsecomp import (
    BM25Index, corpus_documents, download_corpus, initial_messages, load_question_rows, readable_examples, split_rows,
)
from .config import LoopConfig
from .hotpotqa import VAL_QUESTIONS as HOTPOTQA_VAL_QUESTIONS
from .hotpotqa import corpus_documents as hotpotqa_documents
from .hotpotqa import load_data, split_examples
from .logging_utils import RunLogger, append_bytes, read_jsonl
from .verl_plugin import LOOP_ENV, loop_to_json, sglang_text_config_override

PathLike = Union[str, Path]
CONFIG_NAME = "verl_grpo_gsm8k"
DATA_SOURCE = "openai/gsm8k"
BROWSECOMP_CONFIG_NAME = "verl_grpo_browsecomp"
BROWSECOMP_TOOL_CONFIG = "browsecomp_search_tool.yaml"
BROWSECOMP_DATA_SOURCE = "browsecomp-plus"
#: Four searches and one answer: ``multi_turn.max_assistant_turns`` of the config, minus one.
BROWSECOMP_MAX_SEARCHES = 4
HOTPOTQA_CONFIG_NAME = "verl_grpo_hotpotqa"
HOTPOTQA_TOOL_CONFIG = "hotpotqa_search_tool.yaml"
HOTPOTQA_DATA_SOURCE = "hotpotqa"
HOTPOTQA_MAX_SEARCHES = 4

#: Phases of a step, in verl's timer names. The rule-based reward is computed inside `gen`
#: (its mean time per sample is `timing_s/agent_loop/compute_score/mean`).
PHASES = {
    "timing_s/gen": "rollout (reward included)",
    "timing_s/reward": "reward model",
    "timing_s/old_log_prob": "old log-probs",
    "timing_s/ref": "reference log-probs",
    "timing_s/adv": "advantages",
    "timing_s/update_actor": "actor update",
    "timing_s/update_weights": "weight sync",
}
CURVES = {
    "critic/rewards/mean": "mean reward",
    "response_length/mean": "response length (tokens)",
    "response_length/clip_ratio": "responses cut at the limit",
    "actor/pg_loss": "policy loss",
    "actor/grad_norm": "gradient norm",
    "actor/ppo_kl": "approximate KL to the previous policy",
    "training/rollout_probs_diff_mean": "|p(SGLang) - p(HF)| mean",
    "training/rollout_actor_probs_pearson_corr": "SGLang / HF probability correlation",
    "timing_s/step": "seconds per step",
}


# --- data -----------------------------------------------------------------------------------


def gsm8k_row(question: str, solution: str, split: str, index: int) -> dict[str, Any]:
    """One verl example; same few-shot header as the benchmark, sent as a user message."""
    gold = extract_gsm8k(solution)
    if gold is None:
        raise ValueError(f"gsm8k {split} row {index} has no '####' answer")
    content = (
        f"{GSM8K_SHOTS}Question: {question.strip()}\n\n"
        "Answer this last question only, in the same format, ending with one line '#### <number>'."
    )
    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": content}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": gold},
        "extra_info": {"split": split, "index": index},
    }


def write_gsm8k_parquet(directory: PathLike, val_size: int, seed: int = 0) -> tuple[Path, Path]:
    """Full train split, and ``val_size`` items held out of *train* (the test split stays unseen)."""
    from datasets import Dataset, load_dataset

    data = load_dataset(DATA_SOURCE, "main", split="train").shuffle(seed=seed)
    rows = [gsm8k_row(r["question"], r["answer"], "train", i) for i, r in enumerate(data)]
    if not 0 < val_size < len(rows):
        raise ValueError(f"val_size must be in (0, {len(rows)})")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = directory / "train.parquet", directory / "val.parquet"
    for path, part in zip(paths, (rows[val_size:], rows[:val_size])):
        Dataset.from_list(part).to_parquet(str(path))
    return paths


def browsecomp_row(example: Mapping[str, str], split: str, index: int) -> dict[str, Any]:
    """One verl example of the agentic task: the messages of the evaluation, the gold for the tool."""
    return {
        "data_source": BROWSECOMP_DATA_SOURCE,
        "agent_name": "tool_agent",
        "prompt": initial_messages(example["question"], BROWSECOMP_MAX_SEARCHES),
        "ability": "agentic_search",
        "reward_model": {"style": "rule", "ground_truth": example["answer"]},
        "extra_info": {
            "split": split, "index": index, "id": example["id"], "need_tools_kwargs": True,
            "tools_kwargs": {"search": {"create_kwargs": {"ground_truth": example["answer"]}}},
        },
    }


def write_browsecomp_parquet(
    directory: PathLike, rows: Sequence[Mapping[str, Any]], val_size: int, seed: int = 0, canary: str = ""
) -> tuple[Path, Path]:
    """Training questions of the fixed split, ``val_size`` of them held out for verl's validation.

    ``rows`` are all the questions: the evaluation side is dropped here and never written. The
    files hold decrypted text: keep them on the container's disk.
    """
    from datasets import Dataset

    examples = readable_examples(split_rows(rows)[0], canary)
    if not 0 < val_size < len(examples):
        raise ValueError(f"val_size must be in (0, {len(examples)})")
    random.Random(seed).shuffle(examples)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = directory / "train.parquet", directory / "val.parquet"
    for path, split, part in zip(paths, ("train", "val"), (examples[val_size:], examples[:val_size])):
        Dataset.from_list([browsecomp_row(e, split, i) for i, e in enumerate(part)]).to_parquet(str(path))
    return paths


def prepare_browsecomp(
    data_dir: PathLike, index_dir: PathLike, val_size: int, seed: int = 0, canary: str = ""
) -> tuple[Path, Path]:
    """Parquet files and on-disk BM25 index of the agentic run, before verl starts.

    The corpus goes to the Hub cache (``HF_HOME``); ``index_dir`` is for the container's disk.
    """
    paths = write_browsecomp_parquet(data_dir, load_question_rows(), val_size, seed, canary)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    BM25Index(corpus_documents(download_corpus()), path=str(index_dir))
    return paths


def hotpotqa_row(example: Mapping[str, str], split: str, index: int) -> dict[str, Any]:
    """One verl example of agentic HotpotQA: same messages and tool as BrowseComp's."""
    return {
        "data_source": HOTPOTQA_DATA_SOURCE,
        "agent_name": "tool_agent",
        "prompt": initial_messages(example["question"], HOTPOTQA_MAX_SEARCHES),
        "ability": "agentic_search",
        "reward_model": {"style": "rule", "ground_truth": example["answer"]},
        "extra_info": {
            "split": split, "index": index, "id": example["id"], "need_tools_kwargs": True,
            "tools_kwargs": {"search": {"create_kwargs": {"ground_truth": example["answer"]}}},
        },
    }


def write_hotpotqa_parquet(directory: PathLike, data: Any, val_size: int = HOTPOTQA_VAL_QUESTIONS) -> tuple[Path, Path]:
    """Training pool of the fixed split, its first ``val_size`` questions kept for validation.

    The evaluation questions are never written.
    """
    from datasets import Dataset

    examples = split_examples(data, val_n=val_size)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = directory / "train.parquet", directory / "val.parquet"
    for path, split in zip(paths, ("train", "val")):
        Dataset.from_list([hotpotqa_row(e, split, i) for i, e in enumerate(examples[split])]).to_parquet(str(path))
    return paths


def prepare_hotpotqa(
    data_dir: PathLike, index_dir: PathLike, val_size: int = HOTPOTQA_VAL_QUESTIONS
) -> tuple[Path, Path, int]:
    """Parquet files, on-disk BM25 index and its number of paragraphs, before verl starts."""
    data = load_data()
    train, val = write_hotpotqa_parquet(data_dir, data, val_size)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    index = BM25Index(hotpotqa_documents(data.select_columns(["context"])), path=str(index_dir))
    return train, val, index.size


# --- launch ---------------------------------------------------------------------------------


def _quoted(value: str) -> str:
    """Hydra single-quoted string, so that JSON braces are not parsed as a dict."""
    if "'" in value or "\\" in value:
        raise ValueError(f"cannot quote {value!r} for Hydra")
    return f"'{value}'"


def build_command(
    loop: Optional[LoopConfig],
    config_dir: PathLike,
    run_dir: PathLike,
    train_file: PathLike,
    val_file: PathLike,
    steps: int,
    model_path: str = "Qwen/Qwen3.5-2B-Base",
    save_model: bool = False,
    seed: int = 0,
    overrides: Sequence[str] = (),
    python: str = "python",
    config_name: str = CONFIG_NAME,
    reward_file: str = "grpo.py",
    tool_config: Optional[str] = None,
    save_freq: Optional[int] = None,
) -> tuple[list[str], dict[str, str]]:
    """Command and extra environment; ``loop=None`` trains the unmodified model.

    The defaults are the GSM8K run. ``tool_config`` names a tool file of ``config_dir``.

    verl writes under ``run_dir``. ``save_model`` keeps the weights at mid-run and at the end,
    or every ``save_freq`` steps and at the end if it is given.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if save_freq is not None and save_freq < 1:
        raise ValueError("save_freq must be >= 1")
    if loop is not None and loop.iterations < 2:
        raise ValueError("use loop=None for the unmodified model")
    package = Path(__file__).resolve().parent
    run_dir = Path(run_dir)
    arguments = [
        f"actor_rollout_ref.model.path={_quoted(model_path)}",
        f"data.train_files={_quoted(str(train_file))}",
        f"data.val_files={_quoted(str(val_file))}",
        f"reward.custom_reward_function.path={_quoted(str(package / reward_file))}",
        f"data.seed={seed}",
        f"trainer.total_training_steps={steps}",
        f"trainer.rollout_data_dir={_quoted(str(run_dir / 'verl' / 'rollouts'))}",
        f"trainer.validation_data_dir={_quoted(str(run_dir / 'verl' / 'validation'))}",
        f"trainer.default_local_dir={_quoted(str(run_dir / 'checkpoints'))}",
    ]
    if tool_config:
        path = Path(config_dir).resolve() / tool_config
        arguments.append(f"actor_rollout_ref.rollout.multi_turn.tool_config_path={_quoted(str(path))}")
    env = {
        "VERL_FILE_LOGGER_PATH": str(run_dir / "verl" / "metrics.jsonl"),
        "PYTHONPATH": str(package.parent),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",  # the console is a file, block-buffered otherwise
    }
    if save_model:
        # verl always saves the last step too: 25 and 50 for 50 steps.
        arguments.append(f"trainer.save_freq={save_freq or (steps + 1) // 2}")
    if loop is not None:
        arguments += [
            "actor_rollout_ref.model.external_lib=looped_qwen.verl_external",
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.json_model_override_args="
            + _quoted(json.dumps(sglang_text_config_override(loop))),
        ]
        env[LOOP_ENV] = loop_to_json(loop)
    command = [
        python, "-m", "verl.trainer.main_ppo", "--config-path", str(Path(config_dir).resolve()),
        "--config-name", config_name, *arguments, *overrides,
    ]
    return command, env


# --- logs -----------------------------------------------------------------------------------


def _flatten(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """verl's file logger writes ``{"step": n, "data": {...}}``; validation shares a step."""
    by_step: dict[int, dict[str, Any]] = {}
    for record in records:
        by_step.setdefault(int(record["step"]), {}).update(record["data"])
    return [{"step": step, **data} for step, data in sorted(by_step.items())]


def _mirror(source: Path, target: Path, whole_lines: bool) -> None:
    """Append to ``target`` what ``source`` gained. The size of ``target`` is the only state,
    so an interrupted copy resumes where it stopped."""
    if not source.exists():
        return
    done = target.stat().st_size if target.exists() else 0
    with source.open("rb") as handle:
        handle.seek(done)
        data = handle.read()
    if whole_lines:
        data = data[: data.rfind(b"\n") + 1]
    if data:
        append_bytes(target, data)


class VerlMirror:
    """Copies verl's files into the run directory while verl is running.

    verl keeps ``metrics.jsonl`` and its console open for the whole run, which blocks the
    reload of a Modal volume: it writes to ``source`` on the container's disk, and ``sync``
    appends complete records to the run directory. What was already copied is read back from
    the run directory, so a new instance continues where another one was interrupted.
    """

    def __init__(self, logger: RunLogger, source: PathLike, checkpoints: Optional[PathLike] = None) -> None:
        self.logger, self.source = logger, Path(source)
        self.checkpoints = None if checkpoints is None else Path(checkpoints)
        self.target = logger.dir / "verl"
        self.target.mkdir(exist_ok=True)
        logged = logger.dir / "metrics.jsonl"
        self._steps = sum(r.get("kind") == "grpo_step" for r in read_jsonl(logged, partial=True))
        rows = read_jsonl(logger.dir / "generations.jsonl", partial=True)
        self._samples = {(r.get("phase"), r.get("step")) for r in rows}
        self._sizes: dict[Path, int] = {}
        self._failed: set[str] = set()

    def sync_logs(self, final: bool = False) -> int:
        """Copy the console, the metrics and the samples; returns the number of new steps.

        A sample file is imported once its size is stable between two calls: verl writes it
        in the background. ``final`` (verl has ended) imports it as it is.
        """
        _mirror(self.source / "console.log", self.target / "console.log", whole_lines=False)
        metrics = self.target / "metrics.jsonl"
        _mirror(self.source / "metrics.jsonl", metrics, whole_lines=True)
        for phase in ("rollouts", "validation"):
            for path in self._sample_files(phase):
                key = (phase, int(path.stem))
                size = path.stat().st_size
                if key in self._samples or not size:
                    continue
                if not final and self._sizes.get(path) != size:
                    self._sizes[path] = size
                    continue
                self.logger.log_generations({"phase": phase, **row} for row in read_jsonl(path, partial=True))
                self._samples.add(key)
        records = read_jsonl(metrics, partial=True)[self._steps:] if metrics.exists() else []
        for record in records:
            self.logger.log_metrics({"kind": "grpo_step", "step": int(record["step"]), **record["data"]})
            self._steps += 1
            print(_step_line(record), flush=True)  # also in `modal app logs`
        return len(records)

    def _sample_files(self, phase: str) -> list[Path]:
        return sorted((self.source / phase).glob("*.jsonl"), key=lambda p: int(p.stem))

    def sync_checkpoints(self, final: bool = False) -> list[int]:
        """Copy the checkpoints verl has finished; ``COMPLETE`` is written last in each.

        A failed copy is noted and tried again only by the ``final`` call.
        """
        tracker = None if self.checkpoints is None else self.checkpoints / "latest_checkpointed_iteration.txt"
        if tracker is None or not tracker.exists() or not tracker.read_text().strip():
            return []
        latest, copied = int(tracker.read_text()), []
        for source in sorted(self.checkpoints.glob("global_step_*"), key=lambda p: int(p.name.rsplit("_", 1)[1])):
            step = int(source.name.rsplit("_", 1)[1])
            target = self.logger.dir / "checkpoints" / source.name
            if step > latest or (target / "COMPLETE").exists() or (source.name in self._failed and not final):
                continue
            try:
                shutil.copytree(source, target, copy_function=shutil.copyfile, dirs_exist_ok=True)
            except OSError as exc:
                self._failed.add(source.name)
                self.logger.note(f"**Checkpoint of step {step} not copied:** `{type(exc).__name__}: {exc}`")
                continue
            (target / "COMPLETE").write_text(f"{step}\n")
            self.logger.note(f"Checkpoint of step {step}: `checkpoints/{source.name}/actor/huggingface`.")
            copied.append(step)
        return copied

    def sync(self, final: bool = False) -> bool:
        """Everything, logs first; True when there is a new step or checkpoint to commit."""
        steps = self.sync_logs(final)
        return bool(self.sync_checkpoints(final)) or steps > 0


def _step_line(record: Mapping[str, Any]) -> str:
    data = record["data"]
    shown = {k: data[k] for k in ("critic/rewards/mean", "timing_s/step") if data.get(k) is not None}
    return f"step {record['step']}: " + ", ".join(f"{k}={float(v):.4g}" for k, v in shown.items())


def import_verl_logs(
    logger: RunLogger, verl_dir: PathLike, task: str = "GSM8K", examples: bool = True
) -> list[dict[str, Any]]:
    """Import what a finished or interrupted verl run left in ``verl_dir``, then draw the figures.

    Records already imported during the run are not repeated. ``examples=False`` keeps samples
    and gold answers out of the notes (they stay in ``generations.jsonl``).
    """
    VerlMirror(logger, verl_dir).sync_logs(final=True)
    metrics = logger.dir / "verl" / "metrics.jsonl"
    steps = _flatten(read_jsonl(metrics, partial=True)) if metrics.exists() else []
    if not steps:
        logger.note("verl logged no training step: no result.")
        return []
    samples = read_jsonl(logger.dir / "generations.jsonl", partial=True)
    rollouts = [row for row in samples if row.get("phase") == "rollouts"] if examples else []
    _report(logger, steps, rollouts, task)
    return steps


def report_options(run_dir: PathLike) -> dict[str, Any]:
    """Options of :func:`import_verl_logs` for a run directory, from the ``task`` of its config."""
    path = Path(run_dir) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if config.get("task") == BROWSECOMP_DATA_SOURCE:
        return {"task": "BrowseComp-Plus", "examples": False}
    if config.get("task") == HOTPOTQA_DATA_SOURCE:
        return {"task": "HotpotQA", "examples": True}  # a public dataset
    return {}


def _report(logger: RunLogger, steps: list[dict[str, Any]], rollouts: list[dict[str, Any]], task: str) -> None:
    from . import figures

    trained = [s for s in steps if s.get("timing_s/step") is not None]
    figures.plot_training_curves(steps, logger.figure_path("training_curves"), CURVES, f"GRPO on {task}")
    validation = {k: k for s in steps for k in s if k.startswith("val-core/")}
    if validation:
        figures.plot_training_curves(
            steps, logger.figure_path("validation"), dict(sorted(validation.items())[:6]), f"Held-out {task}"
        )
    if any(s.get(k) for s in trained for k in PHASES):
        figures.plot_step_phases(trained, logger.figure_path("step_phases"), PHASES, "Time per GRPO step, by phase")
        logger.note(phase_table(trained))
    if rollouts:
        logger.note(_rollout_examples(rollouts))


def phase_table(steps: Sequence[Mapping[str, Any]]) -> str:
    """Mean seconds per phase; the first step (compilation, caches) is left out when possible."""
    kept = steps[1:] if len(steps) > 1 else steps
    total = sum(float(s["timing_s/step"]) for s in kept) / len(kept)
    lines = [
        f"## Time per GRPO step (mean of {len(kept)} steps{', first one excluded' if len(steps) > 1 else ''})", "",
        "| phase | seconds | share |", "|---|---|---|",
    ]
    accounted = 0.0
    for key, label in PHASES.items():
        if not any(s.get(key) is not None for s in kept):
            continue
        seconds = sum(float(s.get(key) or 0.0) for s in kept) / len(kept)
        accounted += seconds
        lines.append(f"| {label} | {seconds:.2f} | {seconds / total:.0%} |")
    lines.append(f"| other | {total - accounted:.2f} | {(total - accounted) / total:.0%} |")
    lines.append(f"| **step** | {total:.2f} | 100% |")
    return "\n".join(lines)


def _rollout_examples(rollouts: Sequence[Mapping[str, Any]], limit: int = 700) -> str:
    """Best and worst sample of the first and last steps, picked by score."""
    blocks = ["## Rollout examples\n\nPicked by rule: highest and lowest score of the first and last steps."]
    first, last = rollouts[0]["step"], rollouts[-1]["step"]
    for step in dict.fromkeys((first, last)):
        ranked = sorted((r for r in rollouts if r["step"] == step), key=lambda r: r["score"])
        for name, row in (("lowest", ranked[0]), ("highest", ranked[-1])):
            text = str(row["output"]).strip()[:limit] or "(empty)"
            quoted = "\n".join("> " + line for line in text.splitlines())
            blocks.append(f"### Step {step}, {name} score: {row['score']:.2f} (gold `{row['gts']}`)\n\n{quoted}")
    return "\n\n".join(blocks)
