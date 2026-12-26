"""Behavioural tests of the looped forward on a tiny fake Qwen3.5 (CPU, no download)."""

from __future__ import annotations

import pytest
import torch

from fake_qwen import (
    CAUSAL_MASK,
    LINEAR_MASK,
    FakeForCausalLM,
    FakeForConditionalGeneration,
    ListIteratingTextModel,
    reference_looped_hidden,
)
from looped_qwen import LoopConfig, LoopedQwen, ModelStructureError, resolve_text_parts


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _ids(seq: int = 10, batch: int = 2) -> torch.Tensor:
    return torch.randint(0, 32, (batch, seq))


def _baseline_logits(model: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    parts = resolve_text_parts(model)
    return parts.lm_head(parts.text_model(input_ids=ids).last_hidden_state)


def _reset_calls(model: torch.nn.Module) -> None:
    for layer in resolve_text_parts(model).layers:
        layer.calls = 0
        layer.seen_masks.clear()
        layer.seen_cache.clear()


# --- invariant: K=1, alpha=1 is exactly the original forward ---------------------------------


@pytest.mark.parametrize("model_cls", [FakeForCausalLM, FakeForConditionalGeneration])
@pytest.mark.parametrize("return_tuple", [False, True])
@pytest.mark.parametrize("start", [0, 4, 8])
def test_identity_config_matches_original_exactly(model_cls, return_tuple, start) -> None:
    model = model_cls(return_tuple=return_tuple)
    ids = _ids()
    with torch.no_grad():
        expected = _baseline_logits(model, ids)
        wrapper = LoopedQwen(model, LoopConfig(start_layer=start, iterations=1, alpha=1.0))
        out = wrapper(ids)
        baseline_out = wrapper(ids, baseline=True)
    assert torch.equal(out.logits, expected)
    assert torch.equal(baseline_out.logits, expected)


def test_identity_config_is_bitwise_in_bfloat16() -> None:
    model = FakeForCausalLM().to(torch.bfloat16)
    ids = _ids()
    with torch.no_grad():
        expected = _baseline_logits(model, ids)
        out = LoopedQwen(model, LoopConfig(start_layer=4, iterations=1, alpha=1.0))(ids)
    assert torch.equal(out.logits, expected)


# --- damped update ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "iterations,alpha",
    [(2, 0.5), (3, 0.3), (1, 0.5), (3, 1.0), (3, (1.0, 0.5, 0.7))],
)
def test_damped_update_matches_reference(iterations, alpha) -> None:
    model = FakeForCausalLM()
    ids = _ids()
    cfg = LoopConfig(start_layer=4, iterations=iterations, alpha=alpha)
    with torch.no_grad():
        expected = reference_looped_hidden(model.model, ids, 4, 4, cfg.alphas)
        hidden = LoopedQwen(model, cfg).hidden_states(ids)
    torch.testing.assert_close(hidden, expected, rtol=1e-5, atol=1e-6)


def test_looping_changes_output_and_alpha_matters() -> None:
    model = FakeForCausalLM()
    ids = _ids()
    wrapper = LoopedQwen(model, LoopConfig(start_layer=4))
    with torch.no_grad():
        base = wrapper.hidden_states(ids, baseline=True)
        h_a05 = wrapper.hidden_states(ids, config=LoopConfig(start_layer=4, iterations=2, alpha=0.5))
        h_a10 = wrapper.hidden_states(ids, config=LoopConfig(start_layer=4, iterations=2, alpha=1.0))
    assert not torch.allclose(base, h_a05)
    assert not torch.allclose(h_a05, h_a10)


def test_stats_are_collected_per_iteration() -> None:
    model = FakeForCausalLM()
    wrapper = LoopedQwen(model, LoopConfig(start_layer=4, iterations=3, alpha=(1.0, 0.5, 0.5)))
    with torch.no_grad():
        out = wrapper(_ids())
    assert [s.iteration for s in out.stats] == [1, 2, 3]
    assert [s.alpha for s in out.stats] == [1.0, 0.5, 0.5]
    assert all(s.update_rel > 0 and s.rms_out > 0 for s in out.stats)


# --- call counts and per-layer arguments ------------------------------------------------------


@pytest.mark.parametrize("iterations", [1, 2, 3])
def test_call_counts_looped_vs_non_looped(iterations) -> None:
    model = FakeForCausalLM(num_layers=12)
    cfg = LoopConfig(start_layer=4, iterations=iterations, alpha=0.5)
    wrapper = LoopedQwen(model, cfg)
    _reset_calls(model)
    with torch.no_grad():
        wrapper(_ids())
    calls = [layer.calls for layer in model.model.layers]
    assert calls == [1] * 4 + [iterations] * 4 + [1] * 4


def test_each_iteration_gets_its_own_layer_type_mask_and_no_cache() -> None:
    model = FakeForCausalLM(num_layers=8)
    wrapper = LoopedQwen(model, LoopConfig(start_layer=4, iterations=3, alpha=0.5))
    _reset_calls(model)
    with torch.no_grad():
        wrapper(_ids())
    for layer in model.model.layers[4:8]:
        expected = LINEAR_MASK if layer.layer_type == "linear_attention" else CAUSAL_MASK
        assert layer.seen_masks == [expected] * 3
        assert layer.seen_cache == [None] * 3


def test_model_restored_after_forward_and_after_error() -> None:
    model = FakeForCausalLM()
    originals = list(model.model.layers)
    keys = set(model.state_dict())
    wrapper = LoopedQwen(model, LoopConfig(start_layer=4, iterations=2))
    with torch.no_grad():
        wrapper(_ids())
    assert list(model.model.layers) == originals
    assert set(model.state_dict()) == keys

    with pytest.raises(NotImplementedError):
        wrapper(_ids(), past_key_values=object())
    assert list(model.model.layers) == originals


def test_no_weight_copy() -> None:
    model = FakeForCausalLM()
    n_params = sum(p.numel() for p in model.parameters())
    wrapper = LoopedQwen(model, LoopConfig(start_layer=4, iterations=3))
    assert wrapper.parts.layers is model.model.layers
    assert wrapper.parts.lm_head is model.lm_head
    with torch.no_grad():
        wrapper(_ids())
    assert sum(p.numel() for p in model.parameters()) == n_params


def test_use_cache_is_rejected() -> None:
    wrapper = LoopedQwen(FakeForCausalLM(), LoopConfig(start_layer=4))
    with pytest.raises(NotImplementedError):
        wrapper(_ids(), use_cache=True)


def test_detects_when_loop_is_not_applied() -> None:
    model = FakeForCausalLM()
    model.model = ListIteratingTextModel()
    wrapper = LoopedQwen(model, LoopConfig(start_layer=4, iterations=2))
    with pytest.raises(ModelStructureError, match="NOT applied"):
        with torch.no_grad():
            wrapper(_ids())


# --- structure resolution ---------------------------------------------------------------------


def test_resolves_text_model_paths() -> None:
    assert resolve_text_parts(FakeForCausalLM()).text_model_path == "model"
    assert resolve_text_parts(FakeForConditionalGeneration()).text_model_path == "model.language_model"
    text_only = FakeForCausalLM().model
    assert resolve_text_parts(text_only, require_lm_head=False).text_model_path == ""


def test_missing_structure_raises_explicit_errors() -> None:
    with pytest.raises(ModelStructureError, match="tried attribute paths"):
        resolve_text_parts(torch.nn.Linear(2, 2))
    with pytest.raises(ModelStructureError, match="lm_head"):
        resolve_text_parts(FakeForCausalLM().model)
