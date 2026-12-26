"""Keep the copied layers of an unrolled model tied during training.

Only for the unrolled-checkpoint route; the recommended route (``verl_plugin``) runs the
physical layers several times and needs none of this. Two ways:

* :func:`tie_layers`: the copies share the ``nn.Parameter`` objects. Exact, but must run
  before FSDP, and FSDP does not support a parameter shared across two wrapped units: use
  one root unit (no per-layer wrapping).
* :func:`sync_copy_gradients`: the copies stay separate parameters and receive the same
  gradient after backward. Works with per-layer wrapping, because the copies have the same
  shapes and so the same local shards. Call it after backward and before clipping.
"""

from __future__ import annotations

from typing import Iterator, Literal, Sequence

import torch
from torch import nn


def copy_groups(mapping: Sequence[int]) -> list[list[int]]:
    """Virtual layers sharing a physical layer, from ``unroll.layer_map``."""
    groups: dict[int, list[int]] = {}
    for virtual, physical in enumerate(mapping):
        groups.setdefault(physical, []).append(virtual)
    return [group for group in groups.values() if len(group) > 1]


def _parameter_sets(layers: Sequence[nn.Module], mapping: Sequence[int]) -> Iterator[tuple[str, list[nn.Parameter]]]:
    if len(layers) != len(mapping):
        raise ValueError(f"{len(layers)} layers for a map of {len(mapping)}")
    for group in copy_groups(mapping):
        named = [dict(layers[i].named_parameters()) for i in group]
        if any(n.keys() != named[0].keys() for n in named):
            raise ValueError(f"layers {group} do not have the same parameters")
        for name in named[0]:
            yield f"{group[0]}.{name}", [n[name] for n in named]


def tie_layers(layers: Sequence[nn.Module], mapping: Sequence[int]) -> int:
    """Make each copy use the first layer's parameters; returns how many were replaced."""
    replaced = 0
    for group in copy_groups(mapping):
        first = dict(layers[group[0]].named_parameters())
        for index in group[1:]:
            for name, parameter in list(layers[index].named_parameters()):
                if not torch.equal(parameter, first[name]):
                    raise ValueError(f"layer {index} differs from layer {group[0]} on {name}: refusing to tie")
                owner, _, leaf = name.rpartition(".")
                setattr(layers[index].get_submodule(owner), leaf, first[name])
                replaced += 1
    return replaced


@torch.no_grad()
def sync_copy_gradients(
    layers: Sequence[nn.Module], mapping: Sequence[int], reduce: Literal["sum", "mean"] = "sum"
) -> None:
    """Give every copy the combined gradient; ``sum`` is the gradient of a shared parameter."""
    if reduce not in ("sum", "mean"):
        raise ValueError(f"reduce must be 'sum' or 'mean', got {reduce!r}")
    for name, parameters in _parameter_sets(layers, mapping):
        grads = [p.grad for p in parameters]
        if all(g is None for g in grads):
            continue
        if any(g is None for g in grads):
            raise RuntimeError(f"only some copies of {name} have a gradient")
        total = torch.stack(grads).sum(dim=0)
        if reduce == "mean":
            total = total / len(grads)
        for parameter in parameters:
            parameter.grad.copy_(total)


@torch.no_grad()
def max_copy_drift(layers: Sequence[nn.Module], mapping: Sequence[int]) -> float:
    """Largest absolute difference between copies; must stay 0 when they are tied."""
    drift = 0.0
    for _, parameters in _parameter_sets(layers, mapping):
        for other in parameters[1:]:
            drift = max(drift, (parameters[0] - other).abs().max().item())
    return drift
