"""verl reward of the agentic BrowseComp-Plus GRPO (``reward.custom_reward_function``).

verl loads this file by path, hence the absolute imports. ``solution_str`` is the whole decoded
response: every model turn and, between them, the tool responses. What the search tool saw is in
``extra_info["search"]`` (verl merges the trajectory's ``extra_fields`` into ``extra_info``).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from looped_qwen import browsecomp as bc
from looped_qwen.benchmarks import score_qa


def final_turn(solution_str: str) -> str:
    """What the model wrote after the last tool response; "" if that response is unfinished.

    Documents may contain "Final answer:", so nothing before that point is read.
    """
    tail = solution_str.rsplit("</tool_response>", 1)[-1]
    if "<tool_response>" in tail:
        return ""
    return re.sub(r"\A\s*assistant[ \t]*\n", "", tail)  # role name left once chat tokens are skipped


def compute_score(
    data_source: str, solution_str: str, ground_truth: str, extra_info: Optional[Mapping[str, Any]] = None, **_: Any
) -> dict[str, float]:
    """:func:`~looped_qwen.browsecomp.dense_reward` of one trajectory, with its terms.

    Every tool call written counts as a search, including one in the last turn that verl no longer
    executes. ``format`` cannot require a closed turn as the evaluation does: verl does not say why
    the last turn ended.
    """
    action = bc.parse_action(final_turn(solution_str))
    answered = action.kind == "answer"
    scores = score_qa(action.content if answered else None, str(ground_truth))
    formatted = float(answered and action.marked)
    seen = (extra_info or {}).get("search") or {}
    in_docs = float(seen.get("answer_in_docs") or 0.0)
    n_searches = max(solution_str.count("<tool_call>"), int(seen.get("n_searches") or 0))
    reward = bc.dense_reward(scores["correct"], scores["f1"], in_docs, formatted, n_searches)
    return {
        "score": reward, "acc": scores["correct"], "f1": scores["f1"], "format": formatted,
        "answer_in_docs": in_docs, "n_searches": float(n_searches),
    }
