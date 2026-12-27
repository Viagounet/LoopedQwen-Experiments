"""Benchmark runs end to end on fakes: logs, summaries, figures, partial runs, plan."""

from __future__ import annotations

import pytest
import torch

from fake_generation import FakeTokenizer, batch_of
from fake_qwen import FakeForCausalLM
from looped_qwen.bench_plan import make_plan, plan_seconds, total_seconds
from looped_qwen.bench_runner import parse_config, run_benchmarks
from looped_qwen.benchmarks import Example
from looped_qwen.logging_utils import RunLogger, read_jsonl

BASE, LOOPED = parse_config("baseline-nocache"), parse_config("12-15:2:0.5")


def _load(bench, n, seed):
    return [Example(f"{bench.name}-{i}", f"question {i}", str(i)) for i in range(n)]


def _answers(right_for):
    """Engine whose answer to example ``i`` is right when ``right_for(config, i)``."""

    def generate(prompts, settings, config):
        texts = [f"#### {i if right_for(config.label, i) else 999}" for i, _ in enumerate(prompts)]
        return batch_of(texts, seconds=0.5)

    return generate


def test_run_writes_everything(tmp_path) -> None:
    logger = RunLogger("bench", tmp_path)
    generate = _answers(lambda label, i: i < (3 if label == BASE.label else 2))
    summaries = run_benchmarks(
        None, FakeTokenizer(), logger, ["gsm8k", "hotpotqa"], [BASE, LOOPED], sizes={"gsm8k": 4, "hotpotqa": 4},
        load=_load, generate=generate,
    )
    accuracy = {(s["benchmark"], s["config"]): s["accuracy"] for s in summaries}
    assert accuracy["gsm8k", BASE.label] == 0.75 and accuracy["gsm8k", LOOPED.label] == 0.5
    assert all(s["complete"] for s in summaries)
    assert summaries[0]["ms_per_token"] == pytest.approx(1000 * 0.5 / 16)
    assert len(read_jsonl(logger.dir / "generations.jsonl")) == 16
    metrics = read_jsonl(logger.dir / "metrics.jsonl")
    paired = [m for m in metrics if m["kind"] == "paired" and m["benchmark"] == "gsm8k"]
    assert [(p["config"], p["diff"], p["n"]) for p in paired] == [(LOOPED.label, -0.25, 4)]
    figures = {p.stem for p in logger.figures_dir.glob("*.png")}
    assert figures >= {"accuracy", "latency_per_token", "format_rate", "f1", "answer_length", "paired_difference"}
    notes = (logger.dir / "notes.md").read_text()
    assert "| gsm8k | baseline-nocache | 4 | 0.750 |" in notes and "Qualitative examples" in notes


def test_real_generators_run_on_the_tiny_model(tmp_path) -> None:
    torch.manual_seed(0)
    logger = RunLogger("tiny", tmp_path)
    configs = [BASE, parse_config("4-7:2:0.5"), parse_config("4-7:3:1.0/0.5/0.5")]
    summaries = run_benchmarks(
        FakeForCausalLM(), FakeTokenizer(), logger, ["gsm8k"], configs, sizes={"gsm8k": 3},
        max_new_tokens={"gsm8k": 5}, batch_size=2, load=_load,
    )
    assert [s["n"] for s in summaries] == [3, 3, 3]
    iterations = [m for m in read_jsonl(logger.dir / "metrics.jsonl") if m["kind"] == "iteration"]
    assert {m["iteration"] for m in iterations} == {1, 2, 3}
    assert logger.figure_path("iteration_norms").exists()


def test_time_limit_gives_a_partial_run_not_an_error(tmp_path) -> None:
    logger = RunLogger("late", tmp_path)
    summaries = run_benchmarks(
        None, FakeTokenizer(), logger, ["gsm8k"], [BASE], sizes={"gsm8k": 2}, load=_load,
        generate=_answers(lambda *_: True), max_seconds=-1,
    )
    assert summaries == []
    assert "Not run (time limit reached)" in (logger.dir / "notes.md").read_text()


@pytest.mark.parametrize("prompt_format", ["fewshot", "chat"])
def test_format_reaches_generation_and_notes(tmp_path, prompt_format) -> None:
    seen = []

    def generate(prompts, settings, config):
        seen.append(settings)
        return batch_of(["Varland"] * len(prompts))

    logger = RunLogger("format", tmp_path)
    run_benchmarks(None, FakeTokenizer(), logger, ["hotpotqa"], [BASE], sizes={"hotpotqa": 2}, load=_load,
                   generate=generate, prompt_format=prompt_format)
    chat = prompt_format == "chat"
    assert seen[0].stop_strings == (() if chat else ("\n",))
    assert seen[0].stop_token_ids == ((31, 30) if chat else (31,))
    notes = (logger.dir / "notes.md").read_text()
    assert f"**{prompt_format}**" in notes and ("<think></think>" in notes) == chat


def test_plan_records_the_format() -> None:
    assert make_plan(["gsm8k"], ["baseline-cache"])["format"] == "fewshot"
    assert make_plan(["gsm8k"], ["baseline-cache"], prompt_format="chat")["format"] == "chat"
    with pytest.raises(ValueError, match="unknown format"):
        make_plan(["gsm8k"], ["baseline-cache"], prompt_format="raw")


@pytest.mark.parametrize("spec",["12-15", "12-15:2", "13-16:2:0.5", "12-15:2:0.5/0.5/0.5", "baseline"])
def test_bad_configs_are_refused(spec) -> None:
    with pytest.raises(ValueError):
        parse_config(spec)


def test_plan() -> None:
    plan = make_plan(["gsm8k"], ["baseline-cache", "baseline-nocache", "12-15:2:0.5"], n=10)
    seconds = {label: s for _, label, s in plan_seconds(plan, "L4")}
    assert seconds[LOOPED.label] == pytest.approx(seconds["baseline-nocache"] * 28 / 24)
    cached = make_plan(["gsm8k"], ["baseline-cache", "baseline-nocache", "12-15:2:0.5"], n=10, backend="sglang")
    assert cached["configs"] == ["baseline-cache", "12-15:2:0.5"]
    assert total_seconds(cached, "L4") < total_seconds(plan, "L4")
    with pytest.raises(ValueError):
        make_plan(["nope"], ["baseline-cache"])
