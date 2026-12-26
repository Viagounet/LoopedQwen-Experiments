"""Unrolled checkpoint (alpha = 1) and weight tying, on a synthetic safetensors checkpoint."""

from __future__ import annotations

import json
import struct

import pytest
import torch

from fake_qwen import FakeTextModel, qwen35_layer_types, reference_looped_hidden
from looped_qwen import LoopConfig
from looped_qwen.tying import max_copy_drift, sync_copy_gradients, tie_layers
from looped_qwen.unroll import INDEX_NAME, layer_map, read_header, unroll_checkpoint, unroll_key

LOOP = LoopConfig(4, 4, iterations=2, alpha=1.0)
PREFIX = "model.language_model."


def _write_shard(path, tensors) -> None:
    header, blobs, offset = {}, [], 0
    for name, tensor in tensors.items():
        raw = tensor.detach().numpy().tobytes()
        header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    raw_header = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + b"".join(blobs))


def _read_shard(path) -> dict[str, torch.Tensor]:
    with path.open("rb") as handle:
        header, start = read_header(handle)
    data = path.read_bytes()
    result = {}
    for name, info in header.items():
        begin, end = info["data_offsets"]
        flat = torch.frombuffer(bytearray(data[start + begin : start + end]), dtype=torch.float32)
        result[name] = flat.reshape(info["shape"])
    return result


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = FakeTextModel()
    tensors = {PREFIX + k: v for k, v in model.state_dict().items()}
    tensors["model.visual.blocks.5.w"] = torch.ones(3)  # must not be taken for a text layer
    source = tmp_path / "source"
    source.mkdir()
    names = list(tensors)
    shards = {"model-1.safetensors": names[::2], "model-2.safetensors": names[1::2]}
    for filename, keys in shards.items():
        _write_shard(source / filename, {k: tensors[k] for k in keys})
    weight_map = {k: f for f, keys in shards.items() for k in keys}
    (source / INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}))
    config = {"text_config": {"num_hidden_layers": 12, "layer_types": qwen35_layer_types(12)}}
    (source / "config.json").write_text(json.dumps(config))
    (source / "tokenizer.json").write_text("{}")
    return model, source


def test_unrolled_checkpoint_equals_the_loop(checkpoint, tmp_path) -> None:
    model, source = checkpoint
    target = tmp_path / "unrolled"
    report = unroll_checkpoint(source, target, LOOP)
    config = json.loads((target / "config.json").read_text())["text_config"]
    assert config["num_hidden_layers"] == 16 and config["layer_types"] == qwen35_layer_types(16)
    assert [row["physical"] for row in report["layers"]] == [*range(8), *range(4, 12)]
    assert (target / "tokenizer.json").exists()

    tensors = {}
    for shard in sorted(target.glob("*.safetensors")):
        tensors.update(_read_shard(shard))
    assert set(json.loads((target / INDEX_NAME).read_text())["weight_map"]) == set(tensors)
    assert torch.equal(tensors.pop("model.visual.blocks.5.w"), torch.ones(3))
    deep = FakeTextModel(num_layers=16)
    deep.load_state_dict({k.removeprefix(PREFIX): v for k, v in tensors.items()})  # strict: no key missing

    ids = torch.randint(0, 32, (2, 9))
    expected = reference_looped_hidden(model, ids, 4, 4, LOOP.alphas)
    assert torch.equal(deep(input_ids=ids).last_hidden_state, expected)
    assert not torch.allclose(model(input_ids=ids).last_hidden_state, expected)


def test_damping_and_bad_targets_are_refused(checkpoint, tmp_path) -> None:
    _, source = checkpoint
    with pytest.raises(ValueError, match="only represents alpha=1"):
        unroll_checkpoint(source, tmp_path / "damped", LoopConfig(4, 4, 2, 0.5))
    assert not (tmp_path / "damped").exists()
    with pytest.raises(ValueError, match="differ"):
        unroll_checkpoint(source, source, LOOP)
    (tmp_path / "used").mkdir()
    with pytest.raises(FileExistsError):
        unroll_checkpoint(source, tmp_path / "used", LOOP)


def test_layer_map_and_keys() -> None:
    mapping = layer_map(24, LoopConfig(12, 4, 3, 1.0))
    assert mapping == [*range(16), *range(12, 16), *range(12, 16), *range(16, 24)]
    assert unroll_key("model.layers.12.a", mapping) == [f"model.layers.{i}.a" for i in (12, 16, 20)]
    assert unroll_key("model.language_model.layers.16.a", mapping) == ["model.language_model.layers.24.a"]
    assert unroll_key("mtp.layers.12.a", mapping) == ["mtp.layers.12.a"]


@pytest.fixture
def deep_and_shallow():
    torch.manual_seed(1)
    shallow, deep = FakeTextModel(), FakeTextModel(num_layers=16)
    mapping = layer_map(12, LOOP)
    state = {k: v for k, v in shallow.state_dict().items() if not k.startswith("layers.")}
    for virtual, physical in enumerate(mapping):
        for k, v in shallow.layers[physical].state_dict().items():
            state[f"layers.{virtual}.{k}"] = v
    deep.load_state_dict(state)
    ids = torch.randint(0, 32, (2, 9))
    reference_looped_hidden(shallow, ids, 4, 4, LOOP.alphas).pow(2).mean().backward()
    return deep, shallow, mapping, ids


@pytest.mark.parametrize("tie", [True, False])
def test_both_ways_of_tying_give_the_shared_gradient(deep_and_shallow, tie) -> None:
    deep, shallow, mapping, ids = deep_and_shallow
    if tie:
        assert tie_layers(deep.layers, mapping) == 8  # 4 copied layers, weight and bias
        assert deep.layers[8].proj.weight is deep.layers[4].proj.weight
    deep(input_ids=ids).last_hidden_state.pow(2).mean().backward()
    if not tie:
        sync_copy_gradients(deep.layers, mapping)
    for virtual, physical in enumerate(mapping):
        torch.testing.assert_close(deep.layers[virtual].proj.weight.grad, shallow.layers[physical].proj.weight.grad)
    torch.optim.SGD(deep.parameters(), lr=0.1).step()
    assert max_copy_drift(deep.layers, mapping) == 0.0


def test_diverged_copies_are_not_tied(deep_and_shallow) -> None:
    deep, _, mapping, _ = deep_and_shallow
    with torch.no_grad():
        deep.layers[8].proj.weight.add_(1.0)
    assert max_copy_drift(deep.layers, mapping) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="refusing to tie"):
        tie_layers(deep.layers, mapping)
