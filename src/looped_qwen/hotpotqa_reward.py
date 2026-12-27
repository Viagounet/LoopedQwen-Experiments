"""verl reward of the agentic HotpotQA GRPO (``reward.custom_reward_function``).

verl loads this file by path, hence the absolute imports. Same reading of the response as
``browsecomp_reward``; the score is token F1 plus a format bonus, nothing else. Exact match,
``answer_in_docs`` and the number of searches are diagnostics only.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from looped_qwen import browsecomp as bc
from looped_qwen import hotpotqa as hp
from looped_qwen.benchmarks import score_qa
from looped_qwen.browsecomp_reward import final_turn


def compute_score(
    data_source: str, solution_str: str, ground_truth: str, extra_info: Optional[Mapping[str, Any]] = None, **_: Any
) -> dict[str, float]:
    action = bc.parse_action(final_turn(solution_str))
    answered = action.kind == "answer"
    scores = score_qa(action.content if answered else None, str(ground_truth))
    formatted = float(answered and action.marked)
    seen = (extra_info or {}).get("search") or {}
    return {
        "score": hp.reward(scores["f1"], formatted), "acc": scores["correct"], "f1": scores["f1"], "format": formatted,
        "answer_in_docs": float(seen.get("answer_in_docs") or 0.0),
        "n_searches": float(max(solution_str.count("<tool_call>"), int(seen.get("n_searches") or 0))),
    }
