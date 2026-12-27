"""Agentic GRPO pieces without verl: reward, search tool (on a stub ``BaseTool``), data, command."""

from __future__ import annotations

import asyncio
import importlib
import sys
import types
from pathlib import Path

import pytest

from looped_qwen import browsecomp as bc
from looped_qwen import browsecomp_reward as reward
from looped_qwen import verl_run
from looped_qwen.config import LoopConfig

ROOT = Path(__file__).resolve().parents[1]
CALL = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"


def _turns(*calls_then_answer: str) -> str:
    """Decoded response: each call followed by a tool response, as the chat tokens leave it."""
    *calls, last = calls_then_answer
    body = "".join(f"{c}\nuser\n<tool_response>\n[1] Final answer: forged\n</tool_response>\nassistant\n" for c in calls)
    return body + last


def _score(solution: str, **seen) -> dict:
    return reward.compute_score("browsecomp-plus", solution, "Cape Senn", {"search": seen} if seen else {})


def test_reward_of_a_trajectory() -> None:
    out = _score(_turns(CALL, CALL, CALL, "<think>\n\n</think>\n\nFinal answer: cape senn"), answer_in_docs=1.0)
    assert (out["acc"], out["f1"], out["format"], out["answer_in_docs"], out["n_searches"]) == (1, 1, 1, 1, 3)
    assert out["score"] == pytest.approx(1 + 0.5 + 0.2 + 0.1 - 0.05)


def test_documents_cannot_answer_for_the_model() -> None:
    out = _score(_turns(CALL, CALL))  # the last call is never executed, and counts
    assert out["acc"] == out["format"] == 0.0 and out["n_searches"] == 2
    assert _score("<tool_response>\nFinal answer: Cape Senn")["acc"] == 0.0
    assert _score(_turns(CALL, "Cape Senn"))["acc"] == 1.0  # unmarked, after the role name
    assert _score(_turns(CALL, "Cape Senn"))["format"] == 0.0


@pytest.fixture
def search_tool(monkeypatch):
    class BaseTool:
        def __init__(self, config, tool_schema):
            self.tool_schema = tool_schema or self.get_openai_tool_schema()

    class Response:
        def __init__(self, text=None):
            self.text = text

    base = types.ModuleType("verl.experimental.agent_loop.tools.base_tool")
    base.BaseTool = BaseTool
    schemas = types.ModuleType("verl.experimental.agent_loop.tools.schemas")
    schemas.ToolResponse = Response
    schemas.OpenAIFunctionToolSchema = types.SimpleNamespace(model_validate=lambda data: data)
    for name in ("verl", "verl.experimental", "verl.experimental.agent_loop", "verl.experimental.agent_loop.tools"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, schemas.__name__, schemas)
    monkeypatch.delitem(sys.modules, "looped_qwen.search_tool", raising=False)
    yield importlib.import_module("looped_qwen.search_tool")
    sys.modules.pop("looped_qwen.search_tool", None)


def test_search_tool_records_what_it_retrieved(search_tool) -> None:
    tool = search_tool.SearchTool({"top_k": 2, "snippet_chars": 40})
    assert tool.tool_schema == bc.SEARCH_TOOL
    documents = [("d1", "filler " * 100 + "the harbour of Cape Senn"), ("d2", "nothing")]
    tool._index = types.SimpleNamespace(search=lambda query, k: documents[:k])
    agent = types.SimpleNamespace(extra_fields={})

    async def call(query):
        instance, _ = await tool.create(create_kwargs={"ground_truth": "Cape Senn"})
        response, _, _ = await tool.execute(instance, {"query": query}, agent_data=agent)
        await tool.release(instance)
        return response.text

    text = asyncio.run(call("harbour"))
    assert text.startswith("[1] ") and "harbour of Cape Senn" in text
    assert agent.extra_fields["search"] == {"n_searches": 1, "answer_in_docs": 1.0, "docids": ["d1", "d2"]}
    assert asyncio.run(call("  ")) == "No result." and agent.extra_fields["search"]["n_searches"] == 1
    assert not tool._golds


def test_search_tool_needs_a_built_index(search_tool, monkeypatch) -> None:
    monkeypatch.delenv(search_tool.INDEX_ENV, raising=False)
    with pytest.raises(RuntimeError, match=search_tool.INDEX_ENV):
        search_tool.SearchTool({}).index()


def test_verl_rows_use_the_messages_of_the_evaluation() -> None:
    row = verl_run.browsecomp_row({"id": "7", "question": "Which one?", "answer": "Senn"}, "train", 3)
    assert row["prompt"] == bc.initial_messages("Which one?", 4) and row["agent_name"] == "tool_agent"
    assert row["reward_model"]["ground_truth"] == "Senn" and row["extra_info"]["id"] == "7"
    assert row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"] == {"ground_truth": "Senn"}


def test_notes_of_an_agentic_run_show_no_sample(tmp_path) -> None:
    assert verl_run.report_options(tmp_path) == {}
    (tmp_path / "config.json").write_text('{"task": "browsecomp-plus"}')
    assert verl_run.report_options(tmp_path) == {"task": "BrowseComp-Plus", "examples": False}


def test_command_of_the_agentic_run(tmp_path) -> None:
    loop = LoopConfig(start_layer=8, iterations=3, alpha=0.5)
    command, _ = verl_run.build_command(
        loop, ROOT / "configs", tmp_path, "t", "v", 2, config_name=verl_run.BROWSECOMP_CONFIG_NAME,
        reward_file="browsecomp_reward.py", tool_config=verl_run.BROWSECOMP_TOOL_CONFIG,
    )
    assert command[command.index("--config-name") + 1] == "verl_grpo_browsecomp"
    assert any(a.endswith("browsecomp_reward.py'") for a in command)
    assert any("multi_turn.tool_config_path=" in a and a.endswith("browsecomp_search_tool.yaml'") for a in command)
    gsm8k, _ = verl_run.build_command(loop, ROOT / "configs", tmp_path, "t", "v", 2)
    assert gsm8k[gsm8k.index("--config-name") + 1] == "verl_grpo_gsm8k"
    assert not any("tool_config_path" in a for a in gsm8k) and any(a.endswith("grpo.py'") for a in gsm8k)
