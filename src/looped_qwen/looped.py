"""Training-free looped forward for Hugging Face Qwen3.5 text models (phase 1, no cache).

Mechanism
---------
For the duration of one forward call, the layers of the looped window are replaced in
the text model's ``layers`` ``nn.ModuleList`` by thin proxies that hold references to
the original layers (no weight copy). The HF text model then runs its own forward
(embeddings, rotary/M-RoPE position embeddings, causal mask for full attention,
linear-attention mask for Gated DeltaNet, final norm), so that preamble is never
re-implemented here. The proxies:

1. record the positional/keyword arguments HF passes to each window layer (masks,
   position embeddings, ...), which differ per layer type;
2. let the first pass go through normally;
3. at the last window layer, apply the damped update and re-run the window layers
   ``K - 1`` more times with the recorded per-layer arguments.

Everything runs with ``use_cache=False`` and ``past_key_values=None``: each layer call
recomputes its Gated DeltaNet recurrent/conv state from zero over the full sequence,
so every loop iteration has its own state by construction. Incremental generation
with a per-iteration cache is phase 2 and is rejected explicitly here.

The original model is restored in a ``finally`` block after every call.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import torch
from torch import nn

from .config import LoopConfig
from .hf_parts import ModelStructureError, TextModelParts, resolve_text_parts

# transformers 5.24 passes the cache to the layers as `cache` (formerly `past_key_values`).
_CACHE_KWARGS = ("cache", "past_key_values", "past_key_value", "cache_params")


@dataclass(frozen=True)
class IterationStats:
    """Diagnostics for one loop iteration (averaged over the whole batch/sequence)."""

    iteration: int
    alpha: float
    update_rel: float  # ||F(h) - h|| / ||h||: how far one window pass moves the state
    rms_out: float  # RMS of the state after the damped update (explosion detector)


@dataclass
class LoopedOutput:
    """Output of :meth:`LoopedQwen.forward`."""

    logits: torch.Tensor
    hidden_states: torch.Tensor
    stats: list[IterationStats] = field(default_factory=list)


def _extract_hidden(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise ModelStructureError(
        f"Unexpected decoder layer output type {type(out).__name__}; expected a tensor "
        "or a tuple whose first element is the hidden states."
    )


def _repack_hidden(out: Any, hidden: torch.Tensor) -> Any:
    if isinstance(out, torch.Tensor):
        return hidden
    if isinstance(out, tuple):
        return (hidden,) + tuple(out[1:])
    if isinstance(out, list):
        return [hidden] + list(out[1:])
    raise ModelStructureError(f"Cannot repack decoder layer output of type {type(out).__name__}")


def _last_hidden_state(out: Any) -> torch.Tensor:
    hidden = getattr(out, "last_hidden_state", None)
    if isinstance(hidden, torch.Tensor):
        return hidden
    return _extract_hidden(out)


def _reject_cache(kwargs: dict[str, Any]) -> None:
    for key in _CACHE_KWARGS:
        if kwargs.get(key) is not None:
            raise NotImplementedError(
                f"Decoder layer received `{key}`: cached/incremental decoding of a looped "
                "model needs one cache slot per (layer, iteration) and is phase 2. "
                "Phase 1 only supports full-sequence forwards with use_cache=False."
            )


class _LoopRun:
    """Per-forward state shared by the proxies of one looped window."""

    def __init__(self, config: LoopConfig, originals: list[nn.Module], collect_stats: bool) -> None:
        self.config = config
        self.originals = originals
        self.collect_stats = collect_stats
        self.h0: Optional[torch.Tensor] = None
        self.calls: list[Optional[tuple[tuple[Any, ...], dict[str, Any]]]] = [None] * len(originals)
        self.completed = False
        self.stats: list[IterationStats] = []

    def blend(self, h: torch.Tensor, f: torch.Tensor, alpha: float, iteration: int) -> torch.Tensor:
        """Damped update ``h + alpha * (f - h)``; returns ``f`` itself when alpha == 1."""
        if alpha == 1.0:
            new = f  # exact: avoids h + (f - h) rounding, keeps the K=1/alpha=1 invariant bitwise
        else:
            new = torch.lerp(h.float(), f.float(), alpha).to(f.dtype)
        if self.collect_stats:
            hf = h.float()
            self.stats.append(
                IterationStats(
                    iteration=iteration,
                    alpha=alpha,
                    update_rel=((f.float() - hf).norm() / hf.norm().clamp_min(1e-12)).item(),
                    rms_out=new.float().pow(2).mean().sqrt().item(),
                )
            )
        return new

    def finish(self, first_pass_out: torch.Tensor) -> torch.Tensor:
        """Apply iteration 1's update, then run iterations 2..K over the window."""
        if self.completed:
            raise RuntimeError("Looped window executed twice in a single forward call.")
        assert self.h0 is not None
        alphas = self.config.alphas
        h = self.blend(self.h0, first_pass_out, alphas[0], 1)
        for k in range(1, self.config.iterations):
            x = h
            for pos, layer in enumerate(self.originals):
                recorded = self.calls[pos]
                assert recorded is not None
                args, kwargs = recorded
                x = _extract_hidden(layer(x, *args, **kwargs))
            h = self.blend(h, x, alphas[k], k + 1)
        self.completed = True
        self.h0 = None  # release memory early
        return h


class _LoopProxy(nn.Module):
    """Stands in for one window layer during a looped forward; delegates attributes."""

    def __init__(self, inner: nn.Module, position: int, run: _LoopRun) -> None:
        super().__init__()
        self.inner = inner  # same module object: parameters are shared, not copied
        self._position = position
        self._last = position == len(run.originals) - 1
        self._run = run

    def __getattr__(self, name: str) -> Any:
        # HF reads attributes such as `layer_type` / `attention_type` on each layer.
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in ("_modules", "inner"):
                raise
            return getattr(self._modules["inner"], name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            hidden, rest = args[0], tuple(args[1:])
        elif "hidden_states" in kwargs:
            kwargs = dict(kwargs)
            hidden, rest = kwargs.pop("hidden_states"), ()
        else:
            raise ModelStructureError("Decoder layer called without hidden states.")
        _reject_cache(kwargs)

        run = self._run
        if self._position == 0:
            run.h0 = hidden
        elif run.h0 is None:
            raise ModelStructureError(
                "Looped window layers were not called in order; the text model's forward "
                "does not iterate `layers` sequentially as expected."
            )
        run.calls[self._position] = (rest, dict(kwargs))
        out = self.inner(hidden, *rest, **kwargs)
        if not self._last:
            return out
        return _repack_hidden(out, run.finish(_extract_hidden(out)))


class LoopedQwen:
    """Wrap a loaded HF Qwen3.5 model and run its text stack with a looped layer window.

    The wrapped model is used in place: embeddings, decoder layers, final norm and
    ``lm_head`` are the original modules. ``LoopConfig(start, 4, iterations=1, alpha=1.0)``
    reproduces the original forward exactly.
    """

    def __init__(
        self, model: nn.Module, config: LoopConfig, collect_stats: bool = True, require_lm_head: bool = True
    ) -> None:
        self.model = model
        self.parts: TextModelParts = resolve_text_parts(model, require_lm_head=require_lm_head)
        self.collect_stats = collect_stats
        self.config = self.validate_config(config)
        self.last_stats: list[IterationStats] = []

    @property
    def num_layers(self) -> int:
        return len(self.parts.layers)

    def validate_config(self, config: LoopConfig) -> LoopConfig:
        """Check the window against this model (bounds and hybrid layer motif)."""
        if config.end_layer > self.num_layers:
            raise ValueError(
                f"Window {config.start_layer}-{config.end_layer - 1} exceeds the model's "
                f"{self.num_layers} text decoder layers."
            )
        types = self.parts.layer_types
        if config.pattern_period is not None and types is not None:
            window_types = types[config.start_layer : config.end_layer]
            motif = types[: config.num_layers]
            if window_types != motif:
                raise ValueError(
                    f"Window layer types {window_types} do not match the model motif {motif}; "
                    "the looped block must be whole hybrid motifs (e.g. 3 x linear_attention "
                    "+ 1 x full_attention)."
                )
        return config

    def set_config(self, config: LoopConfig) -> None:
        self.config = self.validate_config(config)

    @contextmanager
    def _installed(self, config: LoopConfig) -> Iterator[_LoopRun]:
        layers = self.parts.layers
        originals = [layers[i] for i in config.window]
        if any(isinstance(layer, _LoopProxy) for layer in originals):
            raise RuntimeError("Loop proxies already installed (re-entrant or concurrent forward?).")
        run = _LoopRun(config, originals, self.collect_stats)
        try:
            for pos, idx in enumerate(config.window):
                layers[idx] = _LoopProxy(originals[pos], pos, run)
            yield run
        finally:
            for pos, idx in enumerate(config.window):
                layers[idx] = originals[pos]

    def _run_text_model(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor], **kwargs: Any
    ) -> torch.Tensor:
        for key in ("use_cache",) + _CACHE_KWARGS:
            if kwargs.get(key):
                raise NotImplementedError(f"`{key}` is not supported in phase 1 (use_cache=False only).")
            kwargs.pop(key, None)
        out = self.parts.text_model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs
        )
        return _last_hidden_state(out)

    def hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        config: Optional[LoopConfig] = None,
        baseline: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Final (normed) hidden states of the text model, looped unless ``baseline``."""
        if baseline:
            self.last_stats = []
            return self._run_text_model(input_ids, attention_mask, **kwargs)
        cfg = self.validate_config(config) if config is not None else self.config
        with self._installed(cfg) as run:
            hidden = self._run_text_model(input_ids, attention_mask, **kwargs)
        if not run.completed:
            raise ModelStructureError(
                "The text model forward did not go through the looped window; it probably "
                "does not iterate over its `layers` ModuleList. The loop was NOT applied."
            )
        self.last_stats = list(run.stats)
        return hidden

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        head = self.parts.lm_head
        if head is None:
            raise ModelStructureError("Model has no lm_head.")
        return head(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        config: Optional[LoopConfig] = None,
        baseline: bool = False,
        **kwargs: Any,
    ) -> LoopedOutput:
        """Full-vocabulary logits. For long sequences prefer ``hidden_states`` + chunked loss."""
        hidden = self.hidden_states(input_ids, attention_mask, config=config, baseline=baseline, **kwargs)
        return LoopedOutput(logits=self.lm_head(hidden), hidden_states=hidden, stats=list(self.last_stats))

    __call__ = forward
