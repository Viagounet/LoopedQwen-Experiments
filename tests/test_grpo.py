"""GRPO: reward, reference formulas, verl command and configuration, import of verl's logs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch

from looped_qwen import LoopConfig
from looped_qwen.grpo import compute_score, group_advantages, grpo_loss
from looped_qwen.logging_utils import RunLogger, read_jsonl
from looped_qwen.verl_plugin import LOOP_ENV, loop_from_json
from looped_qwen.verl_run import CONFIG_NAME, build_command, gsm8k_row, import_verl_logs

ROOT = Path(__file__).resolve().parents[1]
LOOP = LoopConfig(12, 4, 2, 0.5)


@pytest.mark.parametrize(
    "answer, score",
    [
        ("work\n#### 1,200", 1.1),
        ("work\n#### 7", 0.1),
        ("1200", 0.0),
        ("#### 1200\n#### 7", 0.0),  # listing guesses earns nothing
        ("#### 1200 ####", 0.0),
        ("#### x", 0.0),
    ],
)
def test_reward(answer, score) -> None:
    assert compute_score("openai/gsm8k", answer, "1200")["score"] == pytest.approx(score)


def test_advantages() -> None:
    adv = group_advantages(torch.tensor([1.0, 0.0, 1.0, 0.0, 3.0, 3.0, 3.0, 3.0]), 4)
    assert adv[:4].sum().abs() < 1e-6 and adv[0] > 0 > adv[1]
    assert torch.equal(adv[4:], torch.zeros(4))
    with pytest.raises(ValueError):
        group_advantages(torch.zeros(5), 4)


def test_loss_gradient_clipping_and_mask() -> None:
    old = torch.zeros(2, 3)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    advantages = torch.tensor([1.0, -1.0])
    new = torch.zeros(2, 3, requires_grad=True)
    grpo_loss(new, old, advantages, mask).backward()
    assert new.grad[0, 0] < 0 < new.grad[1, 0]  # the good sample becomes more likely
    assert new.grad[0, 2] == 0
    far = torch.full((2, 3), 1.0, requires_grad=True)  # ratio e > 1.2: clipped for the good sample
    grpo_loss(far, old, advantages, mask).backward()
    assert far.grad[0].abs().sum() == 0 and far.grad[1, 0] > 0
    assert grpo_loss(old, old, torch.zeros(2), mask, ref_logprobs=old, kl_coef=1.0) == 0


def test_prompt_row() -> None:
    row = gsm8k_row("How many? ", "x\n#### 1,000", "train", 7)
    assert row["reward_model"]["ground_truth"] == "1000"
    assert "Question: How many?\n" in row["prompt"][0]["content"]
    with pytest.raises(ValueError, match="row 7"):
        gsm8k_row("q", "no answer", "train", 7)


# --- command and configuration ----------------------------------------------------------------


def test_actor_and_rollout_get_the_same_loop(tmp_path) -> None:
    command, env = build_command(LOOP, "configs", tmp_path, "t.parquet", "v.parquet", 2, save_model=True, seed=5)
    arguments = dict(a.split("=", 1) for a in command if "=" in a)
    raw = arguments["+actor_rollout_ref.rollout.engine_kwargs.sglang.json_model_override_args"]
    text = json.loads(raw.strip("'"))["text_config"]
    actor = loop_from_json(env[LOOP_ENV])
    assert (actor.window, actor.alphas) == (LOOP.window, LOOP.alphas)
    assert arguments["data.seed"] == "5"
    assert (text["loop_start"], text["loop_end"], text["loop_alphas"]) == (12, 16, list(actor.alphas))
    assert arguments["actor_rollout_ref.model.external_lib"] == "looped_qwen.verl_external"
    assert Path(arguments["reward.custom_reward_function.path"].strip("'")).is_file()
    assert arguments["trainer.save_freq"] == "1"


@pytest.mark.parametrize("steps, saved", [(50, [25, 50]), (49, [25, 49]), (3, [2, 3]), (1, [1])])
def test_weights_are_saved_at_mid_run_and_at_the_end(tmp_path, steps, saved) -> None:
    command, _ = build_command(None, "configs", tmp_path, "t", "v", steps, save_model=True)
    frequency = int(next(a for a in command if a.startswith("trainer.save_freq=")).split("=")[1])
    # The condition of verl's training loop (trainer/ppo/v1/trainer_base.py).
    assert [s for s in range(1, steps + 1) if s == steps or s % frequency == 0] == saved
    command, _ = build_command(None, "configs", tmp_path, "t", "v", steps)
    assert not any("save_freq" in a for a in command)


def test_baseline_command_has_no_trace_of_the_loop(tmp_path) -> None:
    command, env = build_command(None, "configs", tmp_path, "t", "v", 2)
    assert LOOP_ENV not in env and not any("external_lib" in a or "override" in a for a in command)
    with pytest.raises(ValueError):
        build_command(LoopConfig(12, 4, 1, 1.0), "configs", tmp_path, "t", "v", 2)
    with pytest.raises(ValueError, match="quote"):
        build_command(None, "configs", tmp_path, "it's", "v", 2)


def _yaml_keys(path: Path) -> set[str]:
    """Dotted keys of a plain block-style YAML file (PyYAML is not a dependency)."""
    keys, stack = set(), []
    for line in path.read_text().splitlines():
        match = re.match(r"""^( *)["']?([A-Za-z_][\w-]*)["']?:(?: |$)""", line)
        if match is None:
            continue
        indent = len(match[1])
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, match[2]))
        keys.add(".".join(name for _, name in stack))
    return keys


def test_every_configured_key_exists_in_verl(tmp_path) -> None:
    generated = ROOT / ".vendor_src/verl/verl/trainer/config/_generated_ppo_trainer.yaml"
    if not generated.exists():
        pytest.skip("needs the verl checkout in .vendor_src/verl")
    known = _yaml_keys(generated)
    ours = _yaml_keys(ROOT / "configs" / f"{CONFIG_NAME}.yaml")
    command, _ = build_command(LOOP, "configs", tmp_path, "t", "v", 2, save_model=True)
    ours |= {a.split("=")[0] for a in command if "=" in a and not a.startswith("+")}
    # Free-form dictionaries in verl: options of SGLang and of the chat template.
    free = ("hydra", "defaults", "actor_rollout_ref.rollout.engine_kwargs.sglang", "data.apply_chat_template_kwargs.")
    unknown = {k for k in ours - known if not k.startswith(free)}
    assert len(ours) > 50 and unknown == set()


# --- logs ---------------------------------------------------------------------------------------


def write_verl_logs(directory: Path, steps: int = 3) -> None:
    """Files in the format of verl's file logger and rollout dumps."""
    (directory / "rollouts").mkdir(parents=True)
    with (directory / "metrics.jsonl").open("w") as handle:
        handle.write(json.dumps({"step": 0, "data": {"val-core/openai/gsm8k/acc/mean@1": 0.2}}) + "\n")
        for step in range(1, steps + 1):
            data = {
                "critic/rewards/mean": 0.2 + 0.05 * step, "actor/pg_loss": -0.01 * step, "timing_s/step": 100.0,
                "timing_s/gen": 60.0, "timing_s/old_log_prob": 5.0, "timing_s/update_actor": 20.0,
                "timing_s/update_weights": 10.0, "training/rollout_probs_diff_mean": 0.01,
            }
            handle.write(json.dumps({"step": step, "data": data}) + "\n")
    for step in range(1, steps + 1):
        rows = [{"input": "q", "output": f"answer {i}", "gts": "3", "score": i / 10, "step": step} for i in range(3)]
        (directory / "rollouts" / f"{step}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_verl_logs_are_imported(tmp_path) -> None:
    write_verl_logs(tmp_path / "verl", steps=12)
    logger = RunLogger("grpo", tmp_path)
    steps = import_verl_logs(logger, tmp_path / "verl")
    assert [s["step"] for s in steps] == list(range(13))
    assert len(read_jsonl(logger.dir / "generations.jsonl")) == 36
    assert {p.stem for p in logger.figures_dir.glob("*.png")} == {"training_curves", "validation", "step_phases"}
    notes = (logger.dir / "notes.md").read_text()
    assert "| rollout (reward included) | 60.00 | 60% |" in notes and "| other | 5.00 | 5% |" in notes
    assert "Step 12, highest score: 0.20" in notes


def test_a_run_without_steps_is_reported(tmp_path) -> None:
    logger = RunLogger("grpo", tmp_path)
    assert import_verl_logs(logger, tmp_path / "missing") == []
    assert "no result" in (logger.dir / "notes.md").read_text()
