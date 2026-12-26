"""Launch arguments of the verl GRPO run, its GSM8K data, and its logs in our format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

from .benchmarks import GSM8K_SHOTS, extract_gsm8k
from .config import LoopConfig
from .logging_utils import RunLogger, read_jsonl
from .verl_plugin import LOOP_ENV, loop_to_json, sglang_text_config_override

PathLike = Union[str, Path]
CONFIG_NAME = "verl_grpo_gsm8k"
DATA_SOURCE = "openai/gsm8k"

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
) -> tuple[list[str], dict[str, str]]:
    """Command and extra environment; ``loop=None`` trains the unmodified model."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if loop is not None and loop.iterations < 2:
        raise ValueError("use loop=None for the unmodified model")
    package = Path(__file__).resolve().parent
    run_dir = Path(run_dir)
    arguments = [
        f"actor_rollout_ref.model.path={_quoted(model_path)}",
        f"data.train_files={_quoted(str(train_file))}",
        f"data.val_files={_quoted(str(val_file))}",
        f"reward.custom_reward_function.path={_quoted(str(package / 'grpo.py'))}",
        f"data.seed={seed}",
        f"trainer.total_training_steps={steps}",
        f"trainer.rollout_data_dir={_quoted(str(run_dir / 'verl' / 'rollouts'))}",
        f"trainer.validation_data_dir={_quoted(str(run_dir / 'verl' / 'validation'))}",
        f"trainer.default_local_dir={_quoted(str(run_dir / 'checkpoints'))}",
    ]
    env = {
        "VERL_FILE_LOGGER_PATH": str(run_dir / "verl" / "metrics.jsonl"),
        "PYTHONPATH": str(package.parent),
        "TOKENIZERS_PARALLELISM": "false",
    }
    if save_model:
        arguments.append(f"trainer.save_freq={steps}")
    if loop is not None:
        arguments += [
            "actor_rollout_ref.model.external_lib=looped_qwen.verl_external",
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.json_model_override_args="
            + _quoted(json.dumps(sglang_text_config_override(loop))),
        ]
        env[LOOP_ENV] = loop_to_json(loop)
    command = [
        python, "-m", "verl.trainer.main_ppo", "--config-path", str(Path(config_dir).resolve()),
        "--config-name", CONFIG_NAME, *arguments, *overrides,
    ]
    return command, env


# --- logs -----------------------------------------------------------------------------------


def _flatten(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """verl's file logger writes ``{"step": n, "data": {...}}``; validation shares a step."""
    by_step: dict[int, dict[str, Any]] = {}
    for record in records:
        by_step.setdefault(int(record["step"]), {}).update(record["data"])
    return [{"step": step, **data} for step, data in sorted(by_step.items())]


def import_verl_logs(logger: RunLogger, verl_dir: PathLike) -> list[dict[str, Any]]:
    """Copy verl's metrics and samples into the run files, then draw the figures.

    Tolerates a run stopped by its timeout: whatever was written is imported.
    """
    verl_dir = Path(verl_dir)
    metrics_path = verl_dir / "metrics.jsonl"
    steps = _flatten(read_jsonl(metrics_path)) if metrics_path.exists() else []
    for record in steps:
        logger.log_metrics({"kind": "grpo_step", **record})
    samples: dict[str, list[dict[str, Any]]] = {}
    for phase in ("rollouts", "validation"):
        for path in sorted((verl_dir / phase).glob("*.jsonl"), key=lambda p: int(p.stem)):
            for row in read_jsonl(path):
                samples.setdefault(phase, []).append(row)
                logger.log_generation({"phase": phase, **row})
    if not steps:
        logger.note("verl logged no training step: no result.")
        return []
    _report(logger, steps, samples.get("rollouts", []))
    return steps


def _report(logger: RunLogger, steps: list[dict[str, Any]], rollouts: list[dict[str, Any]]) -> None:
    from . import figures

    trained = [s for s in steps if s.get("timing_s/step") is not None]
    figures.plot_training_curves(steps, logger.figure_path("training_curves"), CURVES, "GRPO on GSM8K")
    validation = {k: k for s in steps for k in s if k.startswith("val-core/")}
    if validation:
        figures.plot_training_curves(
            steps, logger.figure_path("validation"), dict(sorted(validation.items())[:6]), "Held-out GSM8K"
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
