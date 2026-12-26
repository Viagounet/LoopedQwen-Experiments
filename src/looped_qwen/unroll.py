"""Unrolled checkpoint: the looped window written out as extra layers (alpha = 1 only).

A 24-layer checkpoint with window 12-15 and K=2 becomes a 28-layer one where layers
16-19 copy 12-15 and the old layer 16 is renumbered 20. Any engine that knows Qwen3.5 can
load it. It equals the loop only for ``alpha = 1``: the damped update mixes the window's
input back in between two passes, which no stack of the original layers expresses.

Tensors are copied as raw bytes from the safetensors files, so nothing here needs torch,
safetensors or transformers, and every dtype is preserved exactly.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Union

from .config import LoopConfig

PathLike = Union[str, Path]
INDEX_NAME = "model.safetensors.index.json"
REPORT_NAME = "unroll_report.json"
_MAX_HEADER_BYTES = 100_000_000
_CHUNK = 16 * 1024 * 1024

# Text decoder layers only: "model.visual.blocks.N" and "mtp.layers.N" stay untouched.
_LAYER_KEY = re.compile(r"^((?:model\.)?(?:language_model\.)?layers\.)(\d+)(\..+)$")


def layer_map(num_layers: int, loop: LoopConfig) -> list[int]:
    """Physical layer behind each virtual layer, e.g. ``0..15, 12..15, 16..23``."""
    if any(alpha != 1.0 for alpha in loop.alphas):
        raise ValueError(
            f"alphas={loop.alphas}: an unrolled checkpoint only represents alpha=1; use the patched SGLang for damping"
        )
    if loop.end_layer > num_layers:
        raise ValueError(f"window {loop.label()} exceeds the model's {num_layers} layers")
    return [*range(loop.end_layer), *list(loop.window) * (loop.iterations - 1), *range(loop.end_layer, num_layers)]


def unroll_key(key: str, mapping: list[int]) -> list[str]:
    """New names of a checkpoint tensor (several for a window layer)."""
    match = _LAYER_KEY.match(key)
    if match is None:
        return [key]
    prefix, layer, suffix = match.groups()
    names = [f"{prefix}{virtual}{suffix}" for virtual, physical in enumerate(mapping) if physical == int(layer)]
    if not names:
        raise ValueError(f"{key} is outside the configured number of layers")
    return names


def unroll_config(config: Mapping[str, Any], loop: LoopConfig) -> tuple[dict[str, Any], list[int]]:
    """Config with more layers and matching ``layer_types``; also returns the layer map."""
    new = json.loads(json.dumps(config))
    text = new["text_config"] if isinstance(new.get("text_config"), dict) else new
    if "num_hidden_layers" not in text:
        raise ValueError("config has no num_hidden_layers")
    count = text["num_hidden_layers"]
    mapping = layer_map(count, loop)
    interval = text.get("full_attention_interval", 4)
    types = text.get("layer_types") or [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(count)
    ]
    if len(types) != count:
        raise ValueError(f"layer_types has {len(types)} entries for {count} layers")
    unrolled = [types[i] for i in mapping]
    # SGLang ignores layer_types and derives them from the index: both must agree.
    if unrolled != ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(len(mapping))]:
        raise ValueError("the unrolled layer types break the periodic motif SGLang derives from the layer index")
    text["num_hidden_layers"] = len(mapping)
    text["layer_types"] = unrolled
    return new, mapping


def read_header(handle: BinaryIO) -> tuple[dict[str, Any], int]:
    """Parsed safetensors header and the file offset where tensor data starts."""
    raw = handle.read(8)
    if len(raw) != 8:
        raise ValueError("not a safetensors file (too short)")
    (length,) = struct.unpack("<Q", raw)
    if length > _MAX_HEADER_BYTES:
        raise ValueError(f"safetensors header of {length} bytes is implausible")
    return json.loads(handle.read(length)), 8 + length


def _copy_range(source: BinaryIO, start: int, size: int, target: BinaryIO) -> None:
    source.seek(start)
    while size:
        chunk = source.read(min(_CHUNK, size))
        if not chunk:
            raise ValueError("safetensors file is truncated")
        target.write(chunk)
        size -= len(chunk)


def _unroll_shard(source: Path, target: Path, mapping: list[int]) -> tuple[dict[str, str], int]:
    """Write one shard; returns ``{new key: old key}`` and its number of data bytes."""
    with source.open("rb") as reader:
        header, data_start = read_header(reader)
        metadata = header.pop("__metadata__", None)
        origin: dict[str, str] = {}
        new_header: dict[str, Any] = {} if metadata is None else {"__metadata__": metadata}
        plan: list[tuple[int, int]] = []
        offset = 0
        for key, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            begin, end = info["data_offsets"]
            for name in unroll_key(key, mapping):
                if name in origin:
                    raise ValueError(f"two source tensors map to {name}")
                origin[name] = key
                new_header[name] = {**info, "data_offsets": [offset, offset + end - begin]}
                plan.append((data_start + begin, end - begin))
                offset += end - begin
        raw = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
        raw += b" " * (-len(raw) % 8)  # the format aligns tensor data on 8 bytes
        with target.open("xb") as writer:
            writer.write(struct.pack("<Q", len(raw)))
            writer.write(raw)
            for begin, size in plan:
                _copy_range(reader, begin, size, writer)
    return origin, offset


def _check_layers(origin: Mapping[str, str], mapping: list[int]) -> None:
    """Every virtual layer must hold exactly the tensors of its physical layer."""
    source: dict[int, set[str]] = {}
    built: dict[int, dict[str, str]] = {}
    for new, old in origin.items():
        new_match, old_match = _LAYER_KEY.match(new), _LAYER_KEY.match(old)
        if new_match and old_match:
            source.setdefault(int(old_match[2]), set()).add(old)
            built.setdefault(int(new_match[2]), {})[new] = old
    for virtual, physical in enumerate(mapping):
        if not source.get(physical):
            raise ValueError(f"checkpoint has no tensor for layer {physical}")
        if set(built.get(virtual, {}).values()) != source[physical]:
            raise ValueError(f"virtual layer {virtual} does not match physical layer {physical}")


def unroll_checkpoint(source: PathLike, target: PathLike, loop: LoopConfig) -> dict[str, Any]:
    """Write the unrolled checkpoint to the new directory ``target``; returns the report."""
    source, target = Path(source), Path(target)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    new_config, mapping = unroll_config(config, loop)
    shards = sorted(source.glob("*.safetensors"))
    index_path = source / INDEX_NAME
    if index_path.exists():
        # The index decides: a directory may hold unrelated safetensors files.
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = [source / name for name in sorted(set(weight_map.values()))]
        if any(Path(shard.name).name != str(shard.relative_to(source)) or not shard.is_file() for shard in shards):
            raise ValueError(f"{INDEX_NAME} references missing or nested shards")
    if not shards:
        raise ValueError(f"no .safetensors file in {source}")
    if target.resolve() == source.resolve():
        raise ValueError("target must differ from source")
    target.mkdir(parents=True, exist_ok=False)

    origin: dict[str, str] = {}
    new_map: dict[str, str] = {}
    total = 0
    for shard in shards:
        shard_origin, size = _unroll_shard(shard, target / shard.name, mapping)
        repeated = origin.keys() & shard_origin.keys()
        if repeated:
            raise ValueError(f"tensors present in several shards: {sorted(repeated)[:3]}")
        origin.update(shard_origin)
        new_map.update({name: shard.name for name in shard_origin})
        total += size
    _check_layers(origin, mapping)
    if index_path.exists():
        missing = set(weight_map) - set(origin.values())
        if missing:
            raise ValueError(f"index lists tensors absent from the shards: {sorted(missing)[:3]}")
        index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))}
        (target / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    (target / "config.json").write_text(json.dumps(new_config, indent=2) + "\n", encoding="utf-8")
    copied = []
    for path in sorted(source.iterdir()):
        if path.is_file() and path.suffix not in (".safetensors", ".bin", ".pt", ".pth") and not (target / path.name).exists():
            shutil.copyfile(path, target / path.name)
            copied.append(path.name)

    report = {
        "source": str(source),
        "window": f"{loop.start_layer}-{loop.end_layer - 1}",
        "iterations": loop.iterations,
        "alpha": 1.0,
        "weights": "independent copies: a deeper model once trained, unless they are tied",
        "source_layers": config.get("text_config", config)["num_hidden_layers"],
        "unrolled_layers": len(mapping),
        "layers": [
            {"virtual": virtual, "physical": physical, "is_copy": physical in mapping[:virtual]}
            for virtual, physical in enumerate(mapping)
        ],
        "source_tensors": len(set(origin.values())),
        "written_tensors": len(origin),
        "total_bytes": total,
        "copied_files": copied,
    }
    (target / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
