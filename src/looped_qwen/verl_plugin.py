"""Loops the Qwen3.5 text model inside the verl actor and reference, without forking verl.

verl imports ``actor_rollout_ref.model.external_lib`` in every process that builds the
HF model, before building it. Importing this module replaces ``Qwen3_5TextModel.forward``
by a looped one, configured by the ``LOOPED_QWEN_LOOP`` environment variable (JSON):

    {"start_layer": 12, "num_layers": 4, "alphas": [0.5, 0.5]}

The model keeps its 24 physical layers, so the window weights are tied by construction:
one parameter, whose gradient sums the contribution of every pass. verl then syncs the
usual 24-layer names, which the patched SGLang copies to its virtual layers.
"""

from __future__ import annotations

import functools
import json
import os
from typing import Any, Mapping, Optional

from .config import LoopConfig

LOOP_ENV = "LOOPED_QWEN_LOOP"
_MARK = "_looped_qwen_config"


def loop_from_json(raw: str) -> LoopConfig:
    data = json.loads(raw)
    unknown = set(data) - {"start_layer", "num_layers", "alphas"}
    if unknown:
        raise ValueError(f"unknown loop keys: {sorted(unknown)}")
    alphas = tuple(float(a) for a in data["alphas"])
    return LoopConfig(
        start_layer=data["start_layer"], num_layers=data.get("num_layers", 4), iterations=len(alphas), alpha=alphas
    )


def loop_to_json(loop: LoopConfig) -> str:
    return json.dumps({"start_layer": loop.start_layer, "num_layers": loop.num_layers, "alphas": list(loop.alphas)})


def sglang_text_config_override(loop: LoopConfig, physical_layers: int = 24) -> dict[str, Any]:
    """``json_model_override_args`` for the patched SGLang (see ``patches/``)."""
    if loop.end_layer > physical_layers:
        raise ValueError(f"window {loop.label()} exceeds the {physical_layers} checkpoint layers")
    return {
        "text_config": {
            "num_hidden_layers": physical_layers + loop.num_layers * (loop.iterations - 1),
            "loop_physical_layers": physical_layers,
            "loop_start": loop.start_layer,
            "loop_end": loop.end_layer,
            "loop_alphas": list(loop.alphas),
        }
    }


def install_looped_forward(text_model_cls: type, loop: LoopConfig) -> None:
    """Make every instance of ``text_model_cls`` run ``loop``; same config twice is a no-op."""
    from .looped import LoopedQwen

    installed: Optional[LoopConfig] = getattr(text_model_cls, _MARK, None)
    if installed is not None:
        if installed != loop:
            raise RuntimeError(f"{text_model_cls.__name__} already loops {installed.label()}, not {loop.label()}")
        return
    original = text_model_cls.forward

    @functools.wraps(original)
    def looped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
            raise NotImplementedError("the looped HF forward has no cache: generate with the patched SGLang")
        kwargs["use_cache"] = False  # the outer HF classes pass the config default, True
        wrapper = LoopedQwen(self, loop, collect_stats=False, require_lm_head=False)
        with wrapper._installed(loop) as run:
            output = original(self, *args, **kwargs)
        if not run.completed:
            raise RuntimeError("the text model forward did not go through the looped window")
        return output

    text_model_cls.forward = looped_forward
    setattr(text_model_cls, _MARK, loop)


def install_from_env(environ: Mapping[str, str] = os.environ) -> LoopConfig:
    raw = environ.get(LOOP_ENV)
    if not raw:
        # Silently training an unlooped actor against a looped rollout would be worse.
        raise RuntimeError(f"{__name__} was imported without {LOOP_ENV}")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    loop = loop_from_json(raw)
    install_looped_forward(Qwen3_5TextModel, loop)
    print(f"[looped_qwen] Qwen3_5TextModel loops {loop.label()}", flush=True)
    return loop
