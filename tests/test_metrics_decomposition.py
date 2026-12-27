"""Token decomposition of decoded trajectories (scripts/metrics_decomposition.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from metrics_decomposition import segment_output, segment_prompt  # noqa: E402


def test_segment_output_eval_cut_tool_call():
    # Eval generation stops at </tool_call>: the tag itself is absent from the text.
    text = ("I'll search.\n<tool_call>\n<function=search>\n<parameter=query>\nJed York\n"
            "</parameter>\n</function>\n\nReasoning here.\n\nFinal answer: Edward")
    parts = segment_output(text)
    assert "Jed York" in parts["tool_call_search"]
    assert "Final answer" not in parts["tool_call_search"]
    assert parts["final_answer"].strip() == "Final answer: Edward"
    assert "Reasoning here" in parts["other_assistant"]


def test_segment_output_train_full():
    text = ("<think>hmm</think>pre<tool_call><function=search><parameter=query>q</parameter>"
            "</function></tool_call>user\n<tool_response>[1] doc</tool_response>assistant\n"
            "Final answer: x")
    parts = segment_output(text)
    assert parts["think"] == "<think>hmm</think>"
    assert "[1] doc" in parts["tool_response"]
    assert parts["final_answer"].strip() == "Final answer: x"


def test_segment_prompt():
    text = "system\n# Tools\n<tools>{}</tools>\nuser\nWhat year?\nassistant\n<think>\n\n</think>\n"
    parts = segment_prompt(text)
    assert parts["user_question"] == "What year?"
    assert "# Tools" in parts["system_and_tools"]
    assert "assistant" in parts["templating"]
