"""Defensive lookup of the text-model components inside a Hugging Face Qwen3.5 model.

Depending on the class, the text decoder lives at different attribute paths:

* ``Qwen3_5ForConditionalGeneration`` -> ``model.model.language_model``
* ``Qwen3_5Model`` (multimodal backbone) -> ``model.language_model``
* ``Qwen3_5ForCausalLM`` -> ``model.model``
* ``Qwen3_5TextModel`` -> the object itself
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from torch import nn

TEXT_MODEL_PATHS: tuple[str, ...] = ("model.language_model", "language_model", "model", "")
LM_HEAD_PATHS: tuple[str, ...] = ("lm_head",)


class ModelStructureError(RuntimeError):
    """Raised when the HF model does not have the structure the wrapper relies on."""


@dataclass(frozen=True)
class TextModelParts:
    """References (not copies) to the components reused by the looped forward."""

    text_model: nn.Module
    text_model_path: str
    layers: nn.ModuleList
    lm_head: Optional[nn.Module]
    layer_types: Optional[tuple[str, ...]]


def _get_path(root: nn.Module, path: str) -> Optional[object]:
    obj: object = root
    for name in filter(None, path.split(".")):
        obj = getattr(obj, name, None)
        if obj is None:
            return None
    return obj


def _looks_like_text_model(obj: object) -> bool:
    return isinstance(obj, nn.Module) and isinstance(getattr(obj, "layers", None), nn.ModuleList)


def _layer_types(text_model: nn.Module, layers: nn.ModuleList) -> Optional[tuple[str, ...]]:
    config = getattr(text_model, "config", None)
    types = getattr(config, "layer_types", None)
    if types is not None and len(types) >= len(layers):
        return tuple(str(t) for t in types[: len(layers)])
    per_layer = [getattr(layer, "layer_type", None) for layer in layers]
    if all(t is not None for t in per_layer):
        return tuple(str(t) for t in per_layer)
    return None


def resolve_text_parts(
    model: nn.Module,
    text_model_paths: Sequence[str] = TEXT_MODEL_PATHS,
    require_lm_head: bool = True,
) -> TextModelParts:
    """Locate the text decoder, its layer list and the LM head; raise explicit errors."""
    text_model: Optional[nn.Module] = None
    found_path = ""
    for path in text_model_paths:
        candidate = _get_path(model, path)
        if _looks_like_text_model(candidate):
            text_model, found_path = candidate, path  # type: ignore[assignment]
            break
    if text_model is None:
        tried = ", ".join(repr(p or "<root>") for p in text_model_paths)
        raise ModelStructureError(
            f"Could not find a text decoder with an nn.ModuleList `.layers` in "
            f"{type(model).__name__}; tried attribute paths: {tried}. "
            "Is this a Qwen3.5 (qwen3_5) model from a recent transformers release?"
        )

    lm_head: Optional[nn.Module] = None
    for path in LM_HEAD_PATHS:
        candidate = _get_path(model, path)
        if isinstance(candidate, nn.Module):
            lm_head = candidate
            break
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        out = model.get_output_embeddings()
        lm_head = out if isinstance(out, nn.Module) else None
    if lm_head is None and require_lm_head:
        raise ModelStructureError(
            f"{type(model).__name__} has no `lm_head` / output embeddings. Load the model with "
            "a *ForCausalLM / *ForConditionalGeneration class (e.g. AutoModelForCausalLM), "
            "not the bare backbone."
        )

    layers: nn.ModuleList = text_model.layers  # type: ignore[assignment]
    return TextModelParts(
        text_model=text_model,
        text_model_path=found_path,
        layers=layers,
        lm_head=lm_head,
        layer_types=_layer_types(text_model, layers),
    )
