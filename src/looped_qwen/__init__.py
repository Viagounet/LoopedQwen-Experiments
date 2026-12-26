"""Training-free looped (recurrent-depth) forward for Qwen3.5 text models.

Torch-dependent names are imported lazily, so ``looped_qwen.config`` and
``looped_qwen.grid`` can be used on a machine without torch (e.g. the Modal client).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .config import QWEN35_PATTERN_PERIOD, LoopConfig

_LAZY = {
    "IterationStats": "looped",
    "LoopedOutput": "looped",
    "LoopedQwen": "looped",
    "ModelStructureError": "hf_parts",
    "TextModelParts": "hf_parts",
    "resolve_text_parts": "hf_parts",
}

__all__ = ["QWEN35_PATTERN_PERIOD", "LoopConfig", *_LAZY]
__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
