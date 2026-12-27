"""BM25 ``search`` tool of the verl rollout (``multi_turn.tool_config_path``).

A ``BaseTool`` rather than a ``@function_tool``: verl gives function tools no per-trajectory state,
and ``answer_in_docs`` needs both the gold answer (``tools_kwargs``) and a place to record what was
retrieved (``agent_data.extra_fields``, which reaches ``compute_score`` as ``extra_info``).
The index is built before verl starts, in the directory named by ``INDEX_ENV``.
"""

from __future__ import annotations

import asyncio
import os
import threading
from typing import Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.tools.base_tool import BaseTool
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from looped_qwen import browsecomp as bc

INDEX_ENV = "LOOPED_QWEN_BM25_DIR"


class SearchTool(BaseTool):
    """One instance per agent-loop worker, shared by its concurrent trajectories.

    The index is opened at the first search: verl also instantiates the tools to read their
    schemas, in processes that never search.
    """

    def __init__(self, config: dict, tool_schema: Optional[OpenAIFunctionToolSchema] = None) -> None:
        super().__init__(config, tool_schema)
        self.top_k = int(config.get("top_k", 3))
        self.snippet_chars = int(config.get("snippet_chars", 700))
        self._index: Optional[bc.BM25Index] = None
        self._lock = threading.Lock()
        self._golds: dict[str, str] = {}

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema.model_validate(bc.SEARCH_TOOL)  # the one of the evaluation

    async def create(self, instance_id: Optional[str] = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        """verl creates and releases an instance around every call."""
        instance_id = instance_id or uuid4().hex
        self._golds[instance_id] = str((kwargs.get("create_kwargs") or {}).get("ground_truth") or "")
        return instance_id, ToolResponse()

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self._golds.pop(instance_id, None)

    def index(self) -> bc.BM25Index:
        with self._lock:
            if self._index is None:
                path = os.environ.get(INDEX_ENV)
                if not path:
                    raise RuntimeError(f"{INDEX_ENV} is not set: build the BM25 index before starting verl")
                self._index = bc.BM25Index.open(path)
            return self._index

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs: Any):
        query = parameters.get("query")
        query = " ".join(query.split()) if isinstance(query, str) else ""
        if not query:
            return ToolResponse(text=bc.format_results([])), 0.0, {}
        hits = await asyncio.to_thread(lambda: self.index().search(query, self.top_k))
        state = kwargs["agent_data"].extra_fields.setdefault(
            "search", {"n_searches": 0, "answer_in_docs": 0.0, "docids": []}
        )
        state["n_searches"] += 1
        state["docids"] += [docid for docid, _ in hits]
        found = bc.contains_answer([text for _, text in hits], self._golds.get(instance_id, ""))
        state["answer_in_docs"] = max(state["answer_in_docs"], found)
        snippets = [bc.make_snippet(text, self.snippet_chars, query) for _, text in hits]
        return ToolResponse(text=bc.format_results(snippets)), 0.0, {}
