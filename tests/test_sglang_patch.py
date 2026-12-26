"""The SGLang patch: applies to v1.0.0, and its schedule agrees with our own layer map.

The model code itself needs a GPU build of SGLang and is not executed here.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from looped_qwen import LoopConfig, versions
from looped_qwen.unroll import layer_map, unroll_key
from looped_qwen.verl_plugin import sglang_text_config_override

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / versions.SGLANG_PATCH
VENDOR = ROOT / ".vendor_src" / "sglang-v1"
TOUCHED = ("srt/configs/qwen3_5.py", "srt/models/qwen3_5.py")


def _new_file_source(name: str) -> str:
    section = PATCH.read_text().split(f"+++ b/python/sglang/{name}\n")[1].split("\ndiff --git")[0]
    return "\n".join(line[1:] for line in section.splitlines() if line.startswith("+")) + "\n"


@pytest.fixture
def loop_module(monkeypatch):
    """The patch's own ``qwen3_5_loop.py``, with a dataclass in place of ``msgspec.Struct``."""

    class Struct:
        def __init_subclass__(cls, **_) -> None:
            dataclasses.dataclass(cls)

    monkeypatch.setitem(sys.modules, "msgspec", types.SimpleNamespace(Struct=Struct))
    module = types.ModuleType("qwen3_5_loop")
    monkeypatch.setitem(sys.modules, module.__name__, module)  # dataclasses looks it up
    exec(compile(_new_file_source("srt/configs/qwen3_5_loop.py"), "qwen3_5_loop.py", "exec"), module.__dict__)
    return module


def _schedule(module, loop: LoopConfig, **changes):
    text = sglang_text_config_override(loop)["text_config"]
    arguments = {
        "start": text["loop_start"], "end": text["loop_end"], "alphas": text["loop_alphas"],
        "num_physical_layers": text["loop_physical_layers"], "num_hidden_layers": text["num_hidden_layers"],
        "full_attention_interval": 4,
    }
    return module.build_loop_schedule(**{**arguments, **changes})


@pytest.mark.parametrize("iterations", [2, 3])
def test_schedule_matches_the_layer_map(loop_module, iterations) -> None:
    schedule = _schedule(loop_module, LoopConfig(12, 4, iterations, 0.5))
    mapping = layer_map(24, LoopConfig(12, 4, iterations, 1.0))
    for physical in range(24):
        virtual = tuple(v for v, p in enumerate(mapping) if p == physical)
        assert schedule.virtual_layers(physical) == virtual
        assert [virtual_type(v) for v in virtual] == [virtual_type(physical)] * len(virtual)
    ends = {v: schedule.alpha_after(v) for v in range(len(mapping)) if schedule.alpha_after(v) is not None}
    assert ends == {15 + 4 * k: 0.5 for k in range(iterations)}
    assert schedule.is_damped


def virtual_type(index: int) -> str:
    return "full" if (index + 1) % 4 == 0 else "linear"


def test_weights_are_expanded_like_the_unrolled_checkpoint(loop_module) -> None:
    schedule = _schedule(loop_module, LoopConfig(12, 4, 2, 0.5))
    mapping = layer_map(24, LoopConfig(12, 4, 2, 1.0))
    names = [f"model.language_model.layers.{i}.mlp.up_proj.weight" for i in range(24)]
    names += ["model.visual.blocks.13.w", "mtp.layers.0.w", "lm_head.weight", "model.language_model.norm.weight"]
    expanded = list(schedule.expand_weights((n, n) for n in names))
    assert [new for new, _ in expanded] == [new for n in names for new in unroll_key(n, mapping)]
    assert len(dict(expanded)) == len(expanded) == len(names) + 4


def test_bad_schedules_are_refused(loop_module) -> None:
    loop = LoopConfig(12, 4, 2, 0.5)
    assert _schedule(loop_module, loop, alphas=()) is None
    for changes in ({"start": 13}, {"alphas": (0.5, 1.5)}, {"num_hidden_layers": 24}, {"num_physical_layers": None}):
        with pytest.raises(ValueError):
            _schedule(loop_module, loop, **changes)


def test_patch_applies_to_the_released_files(tmp_path) -> None:
    """Runs the very command of the Modal image on pristine v1.0.0 files."""
    if not (VENDOR / ".git").exists():
        pytest.skip("needs the SGLang v1.0.0 checkout in .vendor_src/sglang-v1")
    site = tmp_path / "site"
    for name in TOUCHED:
        source = subprocess.run(
            ["git", "-C", str(VENDOR), "show", f"HEAD:python/sglang/{name}"], check=True, capture_output=True, timeout=60
        ).stdout
        path = site / "sglang" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)
    command = versions.patch_command(str(PATCH), python=f"printf %s '{site}' ; true")
    first = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
    assert first.returncode == 0, first.stdout + first.stderr
    for name in (*TOUCHED, "srt/configs/qwen3_5_loop.py"):
        path = site / "sglang" / name
        compile(path.read_text(), str(path), "exec")
    assert re.search(r"self\.loop\.expand_weights", (site / "sglang" / TOUCHED[1]).read_text())
    assert subprocess.run(["bash", "-c", command], capture_output=True).returncode != 0  # never applied twice
