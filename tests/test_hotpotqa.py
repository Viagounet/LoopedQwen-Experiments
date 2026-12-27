"""Agentic HotpotQA: split, corpus, reward, rows, checkpoints and analysis, without network or GPU."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from looped_qwen import browsecomp as bc
from looped_qwen import hotpotqa as hp
from looped_qwen import hotpotqa_reward, verl_run
from looped_qwen.config import LoopConfig

ROOT = Path(__file__).resolve().parents[1]
CALL = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"


def _rows(n: int) -> list[dict]:
    return [{"id": f"q{i:05d}", "question": f" Question {i}? ", "answer": str(i)} for i in range(n)]


def test_split_is_disjoint_and_deterministic() -> None:
    rows = _rows(9000)
    split = hp.split_examples(rows)
    assert [len(split[k]) for k in ("eval", "val", "train")] == [500, 64, 8192 - 64]
    ids = [{e["id"] for e in split[k]} for k in ("eval", "val", "train")]
    assert len(set.union(*ids)) == 500 + 8192  # pairwise disjoint
    assert hp.split_examples(rows) == split
    assert hp.split_examples(rows[::-1]) == split  # the order of the files does not matter
    assert split["eval"][0]["question"].startswith("Question")
    with pytest.raises(ValueError, match="asked of"):
        hp.split_examples(rows[:100])


def test_corpus_is_deduplicated() -> None:
    def row(*paragraphs):
        return {"context": {"title": [t for t, _ in paragraphs], "sentences": [s for _, s in paragraphs]}}

    a = ("Cape Senn", ["A lighthouse.", " Built in 1891."])
    documents = list(hp.corpus_documents([
        row(a, ("Malk", ["An architect."])),
        row(("cape  senn", ["A lighthouse. Built in 1891."]), ("Cape Senn", ["Another text."])),
    ]))
    assert [d for d, _ in documents] == ["0", "1", "2"]
    assert documents[0][1] == "Cape Senn. A lighthouse. Built in 1891."


def _trajectory(answer: str, searches: int = 0, documents=()) -> bc.Trajectory:
    t = bc.Trajectory("1", "q", "Cape Senn", answer=answer, documents=list(documents), formatted=True)
    t.searches = [{"query": "x", "docids": []}] * searches
    return t


def test_reward_ignores_searches_documents_and_exact_match() -> None:
    few = hp.score_trajectory(_trajectory("Cape Senn", 0))
    many = hp.score_trajectory(_trajectory("Cape Senn", 4, ["Cape Senn"]))
    assert few["answer_in_docs"] != many["answer_in_docs"] and few["reward"] == many["reward"] == pytest.approx(1.1)
    # Same token F1, different exact match: word order.
    swapped = hp.score_trajectory(_trajectory("Senn Cape"))
    assert swapped["correct"] == 0.0 and swapped["reward"] == few["reward"]


def _solution(calls: int, answer: str) -> str:
    seen = "".join(f"{CALL}\nuser\n<tool_response>\n[1] Final answer: forged\n</tool_response>\nassistant\n"
                   for _ in range(calls))
    return seen + answer


def test_compute_score_of_a_trajectory() -> None:
    def score(calls, answer, **seen):
        return hotpotqa_reward.compute_score("hotpotqa", _solution(calls, answer), "Cape Senn", {"search": seen})

    one = score(1, "Final answer: Senn", answer_in_docs=0.0)
    four = score(4, "Final answer: Senn", answer_in_docs=1.0)
    assert one["f1"] == pytest.approx(2 / 3) and one["score"] == four["score"] == pytest.approx(2 / 3 + 0.1)
    assert (one["n_searches"], four["n_searches"], four["answer_in_docs"], four["acc"]) == (1, 4, 1, 0)
    assert score(1, "Cape Senn")["score"] == pytest.approx(1.0)  # unmarked: no bonus
    assert score(2, "")["score"] == 0.0  # the documents cannot answer for the model


def test_row_of_keeps_the_hotpotqa_reward_and_summary() -> None:
    rows = [hp.row_of(_trajectory("Cape Senn", 2)), hp.row_of(_trajectory("x", 4))]
    assert rows[0]["scores"]["reward"] == pytest.approx(1.1) and rows[0]["n_searches"] == 2
    summary = hp.summarize(rows, 2)
    assert summary["correct"] == 0.5 and summary["mean_n_searches"] == 3 and summary["complete"]
    for key, _ in hp.METRICS:
        assert summary[f"{key}_low"] - 1e-9 <= summary[key] <= summary[f"{key}_high"] + 1e-9


def test_verl_row() -> None:
    row = verl_run.hotpotqa_row({"id": "7", "question": "Which one?", "answer": "Senn"}, "train", 3)
    assert row["data_source"] == "hotpotqa" and row["agent_name"] == "tool_agent"
    assert row["prompt"] == bc.initial_messages("Which one?", 4)
    assert row["reward_model"]["ground_truth"] == "Senn" and row["extra_info"]["index"] == 3
    assert row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"] == {"ground_truth": "Senn"}


def test_command_and_report_options(tmp_path) -> None:
    loop = LoopConfig(start_layer=8, iterations=3, alpha=0.5)
    options = dict(config_name=verl_run.HOTPOTQA_CONFIG_NAME, reward_file="hotpotqa_reward.py",
                   tool_config=verl_run.HOTPOTQA_TOOL_CONFIG, save_model=True)
    command, _ = verl_run.build_command(loop, ROOT / "configs", tmp_path, "t", "v", 80, save_freq=20, **options)
    assert "trainer.save_freq=20" in command
    assert command[command.index("--config-name") + 1] == "verl_grpo_hotpotqa"
    default, _ = verl_run.build_command(None, ROOT / "configs", tmp_path, "t", "v", 80, **options)
    assert "trainer.save_freq=40" in default and not any("external_lib" in a for a in default)
    (tmp_path / "config.json").write_text('{"task": "hotpotqa"}')
    assert verl_run.report_options(tmp_path) == {"task": "HotpotQA", "examples": True}


def test_checkpoint_kind(tmp_path) -> None:
    assert hp.checkpoint_kind(tmp_path) == "missing"
    (tmp_path / "adapter_config.json").write_text('{"r": 32}')
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x")
    (tmp_path / "config.json").write_text("{}")
    assert hp.checkpoint_kind(tmp_path) == "adapter"
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"x")
    assert hp.checkpoint_kind(tmp_path) == "full"


def _analysis():
    spec = importlib.util.spec_from_file_location("analyze_hotpotqa", ROOT / "scripts" / "analyze_hotpotqa.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_analysis_of_run_directories(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    analysis = _analysis()
    arguments = ["--out", str(tmp_path / "out")]
    for arm in ("loop", "control"):
        train = tmp_path / f"train-{arm}"
        train.mkdir()
        (train / "metrics.jsonl").write_text("".join(
            json.dumps({"kind": "grpo_step", "step": s, "critic/rewards/mean": s / 10}) + "\n" for s in (1, 2, 3)))
        arguments += [f"--train-{arm}", str(train)]
        for when in ("before", "after"):
            run = tmp_path / f"{arm}-{when}"
            run.mkdir()
            answer = "Cape Senn" if (arm, when) == ("loop", "after") else "x"
            row = hp.row_of(_trajectory(answer, 1))
            (run / "generations.jsonl").write_text(json.dumps(row) + "\n")
            arguments += [f"--eval-{arm}-{when}", str(run)]
    analysis.main(arguments)
    for name in ("hotpotqa-reward.png", "hotpotqa-eval.png", "hotpotqa-summary.md"):
        assert (tmp_path / "out" / name).stat().st_size
    assert "| diff-in-diff (looped - control) | EM | 1 | +1.000 |" in (tmp_path / "out" / "hotpotqa-summary.md").read_text()
    assert analysis.rolling_mean([1.0, 3.0, 5.0], window=2) == [1.0, 2.0, 4.0]
