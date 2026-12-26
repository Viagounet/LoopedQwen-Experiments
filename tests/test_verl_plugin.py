"""Looped forward installed on the text model class, alone and under FSDP2 (as in verl)."""

from __future__ import annotations

import copy

import pytest
import torch

from fake_qwen import FakeForCausalLM, FakeTextModel, reference_looped_hidden
from looped_qwen import LoopConfig
from looped_qwen.verl_plugin import (
    LOOP_ENV,
    install_from_env,
    install_looped_forward,
    loop_from_json,
    loop_to_json,
    sglang_text_config_override,
)

LOOP = LoopConfig(4, 4, iterations=2, alpha=(0.5, 0.5))


@pytest.fixture
def looped_cls():
    """A throwaway subclass, so the patch never leaks into other tests."""

    class LoopedTextModel(FakeTextModel):
        pass

    install_looped_forward(LoopedTextModel, LOOP)
    return LoopedTextModel


def _looped_and_plain(cls):
    torch.manual_seed(0)
    plain = FakeForCausalLM()
    looped = copy.deepcopy(plain)
    looped.model.__class__ = cls
    return looped, plain


def _loss(hidden: torch.Tensor) -> torch.Tensor:
    return (hidden * torch.linspace(-1, 1, hidden.shape[-1])).pow(2).mean()


def _reference_grads(plain, ids):
    _loss(reference_looped_hidden(plain.model, ids, 4, 4, LOOP.alphas)).backward()
    return {n: p.grad for n, p in plain.model.named_parameters()}


def test_installed_forward_matches_reference_with_shared_gradients(looped_cls) -> None:
    looped, plain = _looped_and_plain(looped_cls)
    ids = torch.randint(0, 32, (2, 9))
    hidden = looped.model(input_ids=ids, use_cache=True).last_hidden_state  # HF passes the config default
    torch.testing.assert_close(hidden, reference_looped_hidden(plain.model, ids, 4, 4, LOOP.alphas))
    _loss(hidden).backward()
    expected = _reference_grads(plain, ids)
    for name, parameter in looped.model.named_parameters():
        torch.testing.assert_close(parameter.grad, expected[name], msg=name)
    assert len(looped.model.layers) == 12  # still the physical layers


def test_install_is_idempotent_but_refuses_another_loop(looped_cls) -> None:
    forward = looped_cls.forward
    install_looped_forward(looped_cls, LOOP)
    assert looped_cls.forward is forward
    with pytest.raises(RuntimeError, match="already loops"):
        install_looped_forward(looped_cls, LoopConfig(8, 4, iterations=2, alpha=(0.5, 0.5)))


def test_cached_forward_is_rejected(looped_cls) -> None:
    looped, _ = _looped_and_plain(looped_cls)
    with pytest.raises(NotImplementedError):
        looped.model(input_ids=torch.zeros(1, 3, dtype=torch.long), past_key_values=object())


def test_loop_json_round_trip_and_validation() -> None:
    assert loop_from_json(loop_to_json(LOOP)) == LOOP
    with pytest.raises(ValueError, match="unknown loop keys"):
        loop_from_json('{"start_layer": 12, "alphas": [0.5], "k": 2}')


def test_missing_environment_is_an_error() -> None:
    with pytest.raises(RuntimeError, match=LOOP_ENV):
        install_from_env({})


def test_sglang_override_counts_virtual_layers() -> None:
    override = sglang_text_config_override(LoopConfig(12, 4, iterations=3, alpha=0.5))["text_config"]
    assert override["num_hidden_layers"] == 24 + 2 * 4
    assert (override["loop_start"], override["loop_end"]) == (12, 16)
    assert override["loop_alphas"] == [0.5] * 3


@pytest.fixture
def process_group(tmp_path):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.mark.parametrize("reshard", [True, False])
def test_fsdp2_wrapped_layers_give_the_same_gradients(looped_cls, process_group, reshard) -> None:
    """verl wraps each decoder layer: a window layer then runs K times in one FSDP unit."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    looped, plain = _looped_and_plain(looped_cls)
    mesh = init_device_mesh("cpu", (1,))
    for layer in looped.model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
    fully_shard(looped, mesh=mesh, reshard_after_forward=reshard)
    looped.forward = lambda input_ids: looped.model(input_ids=input_ids).last_hidden_state

    ids = torch.randint(0, 32, (2, 9))
    expected = _reference_grads(plain, ids)
    for _ in range(2):  # a second step catches state left over by the repeated calls
        looped.zero_grad()
        _loss(looped(ids)).backward()
        for name, parameter in looped.model.named_parameters():
            torch.testing.assert_close(parameter.grad.full_tensor(), expected[name], msg=name)
