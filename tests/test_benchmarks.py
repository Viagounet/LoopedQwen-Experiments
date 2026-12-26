"""Answer extraction, scoring, dataset rows and statistics."""

from __future__ import annotations

import pytest

from looped_qwen import benchmarks as b
from looped_qwen.benchmarks import BENCHMARKS, Example


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so 84 + 75.\n#### 159", "159"),
        ("#### $1,200.00", "1200"),
        ("#### -3.50 dollars", "-3.5"),
        ("#### 12.", "12"),
        ("####7\n#### 8", "7"),
        ("The answer is 159", None),
        ("#### unknown", None),
    ],
)
def test_extract_gsm8k(text, expected) -> None:
    assert b.extract_gsm8k(text) == expected


def test_score_number() -> None:
    assert b.score_exact_number("1200", "1,200") == {"correct": 1.0, "format": 1.0}
    assert b.score_exact_number("12", "1,200") == {"correct": 0.0, "format": 1.0}
    assert b.score_exact_number(None, "3") == {"correct": 0.0, "format": 0.0}


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"first \boxed{1}, then \boxed{\frac{1}{2}}.", r"\frac{1}{2}"),
        (r"\boxed{\text{(A)}}", r"\text{(A)}"),
        (r"cut \boxed{\frac{1}{2}", None),
        ("no box", None),
    ],
)
def test_extract_boxed(text, expected) -> None:
    assert b.extract_boxed(text) == expected


@pytest.mark.parametrize(
    "prediction, gold, correct",
    [
        (r"\dfrac12", r"\frac{1}{2}", True),
        ("1/2", r"\frac{1}{2}", True),
        ("x = 5", "5", True),
        ("5.0", "5", True),
        ("10,000", "10000", True),
        (r"\left( 1, 2 \right)", "(1,2)", True),
        (r"90^\circ", "90", True),
        (r"\text{even}", "even", True),
        (r"50\%", "50", True),
        ("(1,2)", "(2,1)", False),
        ("0.5", r"\frac{1}{2}", False),  # known limit of string matching
    ],
)
def test_score_math(prediction, gold, correct) -> None:
    assert b.score_math(prediction, gold)["correct"] == float(correct)


def test_qa_extraction_and_scores() -> None:
    assert b.extract_short_answer("\n Answer: The Eiffel Tower\nnext") == "The Eiffel Tower"
    assert b.extract_short_answer(" \n ") is None
    assert b.score_qa("The Eiffel Tower.", "eiffel tower") == {"correct": 1.0, "f1": 1.0, "format": 1.0}
    assert b.score_qa("tower of London", "Eiffel tower")["f1"] == pytest.approx(2 * 1 / 5)
    assert b.score_qa("yes it is", "yes")["f1"] == 0.0  # HotpotQA rule for yes/no answers
    assert b.score_qa(None, "yes") == {"correct": 0.0, "f1": 0.0, "format": 0.0}


def test_dataset_rows_are_parsed() -> None:
    gsm = BENCHMARKS["gsm8k"].parse({"question": " Q? ", "answer": "work\n#### 1,000"}, 3)
    assert (gsm.id, gsm.question, gsm.answer) == ("gsm8k-3", "Q?", "1000")
    with pytest.raises(ValueError, match="row 4"):
        BENCHMARKS["gsm8k"].parse({"question": "Q", "answer": "none"}, 4)
    row = {"problem": "P", "solution": r"so $\boxed 5$.", "type": "Algebra", "level": "Level 1"}
    assert BENCHMARKS["math"].parse(row, 0).answer == "5"
    hotpot = BENCHMARKS["hotpotqa"].parse(
        {"id": "x", "question": "Q", "answer": "A", "type": "bridge",
         "context": {"title": ["T1", "T2"], "sentences": [["a.", " b."], ["c."]]}}, 0,
    )
    assert hotpot.context == "[T1] a. b.\n[T2] c."


def test_own_few_shot_answers_are_in_the_expected_format() -> None:
    assert [b.extract_gsm8k(shot) for shot in b.GSM8K_SHOTS.strip().split("\n\n")] == ["159", "14", "300"]
    assert [b.extract_boxed(shot) for shot in b.MATH_SHOTS.strip().split("\n\n")] == ["6", r"\frac{1}{4}", "30"]


def test_prompts_end_where_the_model_must_answer() -> None:
    example = Example("i", "How many?", "3", context="[T] text")
    for name, bench in BENCHMARKS.items():
        prompt = bench.prompt(example)
        assert prompt.endswith("Solution:" if name == "math" else "Answer:")
        assert "How many?" in prompt and not any(prompt.endswith(s) for s in bench.stop)
    assert "[T] text" in BENCHMARKS["hotpotqa"].prompt(example)


def test_sampling_is_seeded_and_capped() -> None:
    first = b.sample_indices(1000, 20, seed=1)
    assert first == b.sample_indices(1000, 20, seed=1) == sorted(set(first))
    assert first != b.sample_indices(1000, 20, seed=2)
    assert b.sample_indices(5, 20, seed=0) == [0, 1, 2, 3, 4]


def test_intervals() -> None:
    low, high = b.wilson_interval(50, 100)
    assert (low, high) == (pytest.approx(0.4038, abs=1e-3), pytest.approx(0.5962, abs=1e-3))
    assert b.wilson_interval(0, 10)[0] == 0.0
    assert b.bootstrap_interval([1.0] * 5) == (1.0, 1.0)
    diff, low, high = b.paired_difference({"a": 1.0, "b": 1.0}, {"b": 1.0, "a": 0.0})
    assert diff == 0.5 and low <= diff <= high
    with pytest.raises(ValueError, match="same example ids"):
        b.paired_difference({"a": 1.0}, {"b": 1.0})
