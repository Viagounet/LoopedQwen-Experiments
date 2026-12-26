"""Validation of LoopConfig and of a config against a (fake) model."""

from __future__ import annotations

import pytest

from fake_qwen import FakeForCausalLM
from looped_qwen import LoopConfig, LoopedQwen


def test_defaults_and_properties() -> None:
    cfg = LoopConfig(start_layer=12)
    assert cfg.num_layers == 4 and cfg.iterations == 2 and cfg.alpha == 0.5
    assert list(cfg.window) == [12, 13, 14, 15]
    assert cfg.end_layer == 16
    assert cfg.alphas == (0.5, 0.5)
    assert not cfg.is_identity
    assert LoopConfig(start_layer=0, iterations=1, alpha=1.0).is_identity
    assert cfg.label() == "L12-15_K2_a0.5"


def test_per_iteration_alpha() -> None:
    cfg = LoopConfig(start_layer=8, iterations=3, alpha=[1.0, 0.5, 0.25])
    assert cfg.alpha == (1.0, 0.5, 0.25)
    assert cfg.alphas == (1.0, 0.5, 0.25)
    assert cfg.label() == "L8-11_K3_a1/0.5/0.25"


def test_from_window() -> None:
    cfg = LoopConfig.from_window("12-15", iterations=3, alpha=0.7)
    assert (cfg.start_layer, cfg.num_layers, cfg.iterations, cfg.alpha) == (12, 4, 3, 0.7)
    with pytest.raises(ValueError):
        LoopConfig.from_window("12:15", iterations=2, alpha=0.5)
    with pytest.raises(ValueError):
        LoopConfig.from_window("15-12", iterations=2, alpha=0.5)


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"start_layer": -4}, ValueError),
        ({"start_layer": 13}, ValueError),  # not aligned on the 4-layer motif
        ({"start_layer": 12, "num_layers": 3}, ValueError),
        ({"start_layer": 12, "num_layers": 0}, ValueError),
        ({"start_layer": 12, "iterations": 0}, ValueError),
        ({"start_layer": 12, "alpha": 0.0}, ValueError),
        ({"start_layer": 12, "alpha": 1.5}, ValueError),
        ({"start_layer": 12, "iterations": 2, "alpha": (0.5,)}, ValueError),
        ({"start_layer": 12, "alpha": "0.5"}, TypeError),
        ({"start_layer": 12, "alpha": (0.5, None)}, TypeError),
        ({"start_layer": True}, ValueError),
        ({"start_layer": 12, "iterations": 2.0}, ValueError),
        ({"start_layer": 12, "pattern_period": 0}, ValueError),
    ],
)
def test_invalid_configs(kwargs, exc) -> None:
    with pytest.raises(exc):
        LoopConfig(**kwargs)


def test_alignment_check_can_be_disabled() -> None:
    cfg = LoopConfig(start_layer=13, num_layers=3, pattern_period=None)
    assert list(cfg.window) == [13, 14, 15]


def test_window_must_fit_in_model() -> None:
    model = FakeForCausalLM(num_layers=8)
    with pytest.raises(ValueError, match="exceeds"):
        LoopedQwen(model, LoopConfig(start_layer=8))


def test_window_must_match_model_motif() -> None:
    model = FakeForCausalLM(num_layers=12)
    # Break the motif inside the window: 4-7 becomes linear, full, linear, full.
    model.model.config.layer_types[5] = "full_attention"
    with pytest.raises(ValueError, match="motif"):
        LoopedQwen(model, LoopConfig(start_layer=4))


def test_set_config_validates() -> None:
    wrapper = LoopedQwen(FakeForCausalLM(num_layers=8), LoopConfig(start_layer=4))
    with pytest.raises(ValueError):
        wrapper.set_config(LoopConfig(start_layer=8))
    wrapper.set_config(LoopConfig(start_layer=0, iterations=3))
    assert wrapper.config.start_layer == 0
