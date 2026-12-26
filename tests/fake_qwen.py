"""Tiny CPU stand-ins for HF Qwen3.5 classes, mimicking the structure the wrapper relies on.

The fake text model reproduces the shape of the HF forward: embeddings, shared position
embeddings, a different mask object per layer type, a loop over ``self.layers`` that reads
``layer.layer_type``, a final norm, and an output with ``last_hidden_state``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import torch
from torch import nn

LINEAR_MASK = "linear_attn_mask"
CAUSAL_MASK = "causal_mask"


def qwen35_layer_types(num_layers: int) -> list[str]:
    return ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]


class FakeDecoderLayer(nn.Module):
    """Causal, stateful-looking layer. The 'linear_attention' variant rebuilds a running
    state from zero on every call (like Gated DeltaNet without a cache)."""

    def __init__(self, hidden: int, layer_type: str, return_tuple: bool = False) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.return_tuple = return_tuple
        self.proj = nn.Linear(hidden, hidden)
        self.calls = 0
        self.seen_masks: list[Any] = []
        self.seen_cache: list[Any] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> Any:
        self.calls += 1
        self.seen_masks.append(attention_mask)
        self.seen_cache.append(past_key_values)
        expected = LINEAR_MASK if self.layer_type == "linear_attention" else CAUSAL_MASK
        assert attention_mask == expected, f"{self.layer_type} layer got mask {attention_mask!r}"
        steps = torch.arange(1, hidden_states.shape[1] + 1, dtype=hidden_states.dtype).view(1, -1, 1)
        mixed = hidden_states.cumsum(dim=1) / steps  # causal prefix mean, recomputed from scratch
        if self.layer_type == "full_attention":
            mixed = mixed + position_embeddings
        out = hidden_states + torch.tanh(self.proj(mixed))
        return (out, None) if self.return_tuple else out


class FakeTextModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, num_layers: int = 12, return_tuple: bool = False) -> None:
        super().__init__()
        self.config = SimpleNamespace(layer_types=qwen35_layer_types(num_layers), num_hidden_layers=num_layers)
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            FakeDecoderLayer(hidden, t, return_tuple) for t in self.config.layer_types
        )
        self.norm = nn.LayerNorm(hidden)
        self.pos = nn.Parameter(torch.randn(1, 64, hidden) * 0.1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        pos = self.pos[:, : input_ids.shape[1]]
        for layer in self.layers[: self.config.num_hidden_layers]:
            mask = LINEAR_MASK if layer.layer_type == "linear_attention" else CAUSAL_MASK
            out = layer(h, position_embeddings=pos, attention_mask=mask, past_key_values=past_key_values,
                        use_cache=use_cache)
            h = out[0] if isinstance(out, tuple) else out
        return SimpleNamespace(last_hidden_state=self.norm(h))


class FakeForCausalLM(nn.Module):
    """Mimics Qwen3_5ForCausalLM: ``.model`` is the text model, tied ``.lm_head``."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.model = FakeTextModel(**kwargs)
        vocab, hidden = self.model.embed_tokens.weight.shape
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight


class FakeMultimodalBackbone(nn.Module):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.visual = nn.Linear(4, 4)
        self.language_model = FakeTextModel(**kwargs)


class FakeForConditionalGeneration(nn.Module):
    """Mimics Qwen3_5ForConditionalGeneration: ``.model.language_model`` + ``.lm_head``."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.model = FakeMultimodalBackbone(**kwargs)
        vocab, hidden = self.model.language_model.embed_tokens.weight.shape
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class ListIteratingTextModel(FakeTextModel):
    """Bad model: iterates a frozen Python list, so swapping ModuleList entries has no effect."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._frozen = list(self.layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, **kwargs: Any) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        pos = self.pos[:, : input_ids.shape[1]]
        for layer in self._frozen:
            mask = LINEAR_MASK if layer.layer_type == "linear_attention" else CAUSAL_MASK
            h = layer(h, position_embeddings=pos, attention_mask=mask)
        return SimpleNamespace(last_hidden_state=self.norm(h))


def reference_looped_hidden(
    text_model: FakeTextModel, input_ids: torch.Tensor, start: int, num: int, alphas: tuple[float, ...]
) -> torch.Tensor:
    """Independent, explicit implementation of the damped looped forward for the fake model."""
    h = text_model.embed_tokens(input_ids)
    pos = text_model.pos[:, : input_ids.shape[1]]

    def run(layer: FakeDecoderLayer, x: torch.Tensor) -> torch.Tensor:
        mask = LINEAR_MASK if layer.layer_type == "linear_attention" else CAUSAL_MASK
        out = layer(x, position_embeddings=pos, attention_mask=mask)
        return out[0] if isinstance(out, tuple) else out

    layers = list(text_model.layers)
    for layer in layers[:start]:
        h = run(layer, h)
    for a in alphas:
        f = h
        for layer in layers[start : start + num]:
            f = run(layer, f)
        h = f if a == 1.0 else h + a * (f - h)
    for layer in layers[start + num :]:
        h = run(layer, h)
    return text_model.norm(h)
