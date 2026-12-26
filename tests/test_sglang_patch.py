"""The SGLang patch: applies to v1.0.0, and its schedule agrees with our own layer map.

The model code needs a GPU build of SGLang: here its names and attributes are resolved
statically, and only ``_build_loop`` is executed.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import difflib
import os
import re
import subprocess
import symtable
import sys
import types
from pathlib import Path

import pytest
import torch

from looped_qwen import LoopConfig, versions
from looped_qwen.unroll import layer_map, unroll_key
from looped_qwen.verl_plugin import sglang_text_config_override

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / versions.SGLANG_PATCH
VENDOR = ROOT / ".vendor_src" / "sglang-v1"
CONFIG_FILE = "srt/configs/qwen3_5.py"
MODEL_FILE = "srt/models/qwen3_5.py"
LOOP_FILE = "srt/configs/qwen3_5_loop.py"
TOUCHED = (CONFIG_FILE, MODEL_FILE)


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
    exec(compile(_new_file_source(LOOP_FILE), "qwen3_5_loop.py", "exec"), module.__dict__)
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


def _released(name: str) -> str:
    """A pristine v1.0.0 file. The checkout is partial: a file it lacks skips, without a download."""
    if not (VENDOR / ".git").exists():
        pytest.skip("needs the SGLang v1.0.0 checkout in .vendor_src/sglang-v1")
    shown = subprocess.run(
        ["git", "-C", str(VENDOR), "show", f"HEAD:python/sglang/{name}"],
        capture_output=True, text=True, timeout=60, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )
    if shown.returncode:
        pytest.skip(f"{name} is not in the local SGLang checkout: {shown.stderr.strip()}")
    return shown.stdout


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    """Pristine v1.0.0 files, patched by the very command of the Modal image."""
    site = tmp_path_factory.mktemp("site")
    for name in TOUCHED:
        path = site / "sglang" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_released(name))
    command = versions.patch_command(str(PATCH), python=f"printf %s '{site}' ; true")
    first = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
    assert first.returncode == 0, first.stdout + first.stderr
    sources = {name: (site / "sglang" / name).read_text() for name in (*TOUCHED, LOOP_FILE)}
    return types.SimpleNamespace(sources=sources, command=command)


def test_patch_applies_to_the_released_files(patched) -> None:
    for name, source in patched.sources.items():
        compile(source, name, "exec")
    assert re.search(r"self\.loop\.expand_weights", patched.sources[MODEL_FILE])
    assert subprocess.run(["bash", "-c", patched.command], capture_output=True).returncode != 0  # never applied twice


# Static checks. Without them, a misspelt helper only fails on a paid GPU, once the model is loaded.


def _scopes(table):
    yield table
    for child in table.get_children():
        yield from _scopes(child)


def _module_names(source: str) -> set[str]:
    """Names bound at module level, conditional branches included."""
    top = symtable.symtable(source, "module", "exec")
    names = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    for scope in _scopes(top):
        names |= {s.get_name() for s in scope.get_symbols() if s.is_declared_global() and s.is_assigned()}
    return names


def _undefined_names(source: str) -> set[str]:
    """Global names read anywhere in the module that neither it nor Python defines."""
    known = _module_names(source) | set(dir(builtins)) | {"__file__"}
    top = symtable.symtable(source, "module", "exec")
    return {
        s.get_name() for scope in _scopes(top) for s in scope.get_symbols()
        if s.is_referenced() and (scope is top or s.is_global()) and s.get_name() not in known
    }


def _added_nodes(before: str, after: str) -> list[ast.AST]:
    """Syntax nodes that start on a line added by the patch."""
    matcher = difflib.SequenceMatcher(None, before.splitlines(), after.splitlines(), autojunk=False)
    added = {n + 1 for tag, _, _, lo, hi in matcher.get_opcodes() if tag != "equal" for n in range(lo, hi)}
    return [node for node in ast.walk(ast.parse(after)) if getattr(node, "lineno", None) in added]


def _attributes(nodes, context=(ast.Load, ast.Store)) -> dict[str, set[str]]:
    """Attribute names by owner expression, e.g. ``{"self.loop": {"start"}}``."""
    found: dict[str, set[str]] = {}
    for node in nodes:
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, context):
            found.setdefault(ast.unparse(node.value), set()).add(node.attr)
    return found


def _members(source: str) -> set[str]:
    """Methods and annotated fields of the classes in ``source``."""
    body = [item for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ClassDef) for item in node.body]
    return {item.name for item in body if isinstance(item, ast.FunctionDef)} | {
        item.target.id for item in body if isinstance(item, ast.AnnAssign)
    }


def test_undefined_names_are_detected() -> None:
    """The failure of 2026-12-26: a helper SGLang does not define, called inside a method."""
    source = "def _qwen3_5_is_moe(c): ...\nclass M:\n    def f(self, c):\n        return HELPER(c)\n"
    assert _undefined_names(source.replace("HELPER", "_qwen3_5_is_dense")) == {"_qwen3_5_is_dense"}
    assert _undefined_names(source.replace("HELPER", "_qwen3_5_is_moe")) == set()


def test_every_name_in_the_patched_files_is_defined(patched) -> None:
    undefined = {name: _undefined_names(source) for name, source in patched.sources.items()}
    assert undefined == {name: set() for name in patched.sources}


def test_sglang_imports_added_by_the_patch_resolve(patched) -> None:
    checked = []
    for name, source in patched.sources.items():
        for node in _added_nodes("" if name == LOOP_FILE else _released(name), source):
            if isinstance(node, ast.Import):
                assert not any(alias.name.startswith("sglang") for alias in node.names), "use from-imports"
            if isinstance(node, ast.ImportFrom) and node.module.startswith("sglang."):
                target = node.module.removeprefix("sglang.").replace(".", "/") + ".py"
                exported = _module_names(patched.sources.get(target) or _released(target))
                assert {alias.name for alias in node.names} <= exported, ast.unparse(node)
                checked.append(target)
    assert checked == [LOOP_FILE]


def test_attributes_used_by_the_patch_exist(patched) -> None:
    model = patched.sources[MODEL_FILE]
    upstream = _attributes(ast.walk(ast.parse(_released(MODEL_FILE))))
    stored = _attributes(ast.walk(ast.parse(model)), ast.Store)["self"]
    own = upstream["self"] | stored | _members(model)
    # full_attention_interval comes from the checkpoint: SGLang's config class only reads it.
    config = set().union(*(
        _attributes(ast.walk(ast.parse(source)))["self"]
        for source in (patched.sources[CONFIG_FILE], _released("srt/configs/qwen3_next.py"))
    ))
    schedule, tensor = _members(patched.sources[LOOP_FILE]), set(dir(torch.Tensor))
    owners = {
        "config": config, "self": own, "self.model": own, "self.pp_group": upstream["self.pp_group"],
        "self.loop": schedule, "self.model.loop": schedule, "damped_loop": schedule,
        "torch": set(dir(torch)), "loop_state": tensor, "output": tensor,
        "torch.lerp(loop_state.float(), output.float(), alpha)": tensor,
    }
    used = _attributes(_added_nodes(_released(MODEL_FILE), model))
    used.pop("residual_batch")  # next test
    assert used.keys() <= owners.keys(), "new owner: state above where its attributes come from"
    assert {owner: names - owners[owner] for owner, names in used.items() if names - owners[owner]} == {}


def test_residual_helpers_used_by_the_patch_exist(patched) -> None:
    """``snapshot`` and ``set_written`` come from an SGLang module the patch does not touch."""
    used = _attributes(_added_nodes(_released(MODEL_FILE), patched.sources[MODEL_FILE]))["residual_batch"]
    assert used == {"snapshot", "set_written"}
    assert used <= _module_names(_released("srt/layers/layer_boundary/residual/batch.py"))


def test_build_loop_refuses_moe_and_pipeline_only_with_a_loop(patched, loop_module) -> None:
    """Runs the patch's ``_build_loop`` with SGLang's own ``_qwen3_5_is_moe``."""
    nodes = [
        node for node in ast.walk(ast.parse(patched.sources[MODEL_FILE]))
        if (isinstance(node, ast.FunctionDef) and node.name in ("_build_loop", "_qwen3_5_is_moe"))
        or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_QWEN3_5_MOE_TEXT_MODEL_TYPES")
    ]
    assert len(nodes) == 3
    config_class = type("Qwen3_5TextConfig", (types.SimpleNamespace,), {})
    scope = {**vars(loop_module), "Qwen3_5TextConfig": config_class}
    exec(compile(ast.Module(nodes, type_ignores=[]), MODEL_FILE, "exec"), scope)

    def build(model_type: str = "qwen3_5_text", world_size: int = 1, **changes):
        text = {**sglang_text_config_override(LoopConfig(12, 4, 2, 0.5))["text_config"], **changes}
        config = config_class(**text, model_type=model_type, full_attention_interval=4)
        model = types.SimpleNamespace(pp_group=types.SimpleNamespace(world_size=world_size))
        return scope["_build_loop"](model, config)

    assert tuple(build().alphas) == (0.5, 0.5)
    for refused in ({"model_type": "qwen3_5_moe_text"}, {"world_size": 2}):
        with pytest.raises(NotImplementedError):
            build(**refused)
        assert build(**refused, loop_alphas=()) is None
