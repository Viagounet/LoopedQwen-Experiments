"""Costs, budget guard, and the Modal scripts driven with a stub ``modal`` (nothing is launched)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from looped_qwen import costs, versions
from looped_qwen.campaign import BENCH, campaign, describe_campaign
from looped_qwen.modal_common import claim_attempt, launch
from test_grpo import write_verl_logs

ROOT = Path(__file__).resolve().parents[1]


def test_prices_and_recompute_estimate() -> None:
    hour = costs.container_usd("L4", 3600, cpu_cores=0, memory_gib=0)
    assert hour == pytest.approx(0.7416)
    one = costs.recompute_seconds("L4", 1, 10, 1, flops=2 * costs.TEXT_PARAMS)
    assert one == pytest.approx(10.0)  # ten positions at one position per second
    assert costs.recompute_seconds("L4", 1, 10, 3, 24, flops=2 * costs.TEXT_PARAMS) == pytest.approx(2 * (10 + 11 + 12))


def test_campaign_fits_both_budgets() -> None:
    runs = campaign()
    first = sum(r.cost.ceiling_usd for r in runs if r.tier == 1)
    assert first <= costs.CREDITS_NOW_USD
    assert sum(r.cost.ceiling_usd for r in runs) <= costs.BUDGET_TOTAL_USD
    for run in runs:
        assert run.cost.seconds < run.cost.timeout_s, run.name
    print("\n" + describe_campaign())


def _launch(root, call, **options):
    return launch(call, "run", {"a": 1}, "L4", 60, 30, 4.0, 16.0, logs_root=str(root), **options)


def test_launch_records_actual_cost(tmp_path) -> None:
    logger = _launch(tmp_path, lambda: {"files": {"metrics.jsonl": b"{}\n", "config.json": b"{}"}, "seconds": 100.0})
    cost = json.loads((logger.dir / "cost.json").read_text())
    assert cost["status"] == "finished" and cost["actual_usd"] == pytest.approx(costs.container_usd("L4", 100.0))
    assert json.loads((logger.dir / "config.json").read_text()) == {"a": 1}
    assert costs.spent_usd(tmp_path) == pytest.approx(cost["actual_usd"])


def test_a_failed_launch_counts_its_ceiling(tmp_path) -> None:
    def fail():
        raise TimeoutError("late")

    with pytest.raises(TimeoutError):
        _launch(tmp_path, fail)
    assert costs.spent_usd(tmp_path) == pytest.approx(costs.container_usd("L4", 1800))


def test_budget_guard_blocks_before_calling(tmp_path) -> None:
    calls = []
    with pytest.raises(SystemExit, match="budget"):
        _launch(tmp_path, lambda: calls.append(1), budget_usd=0.1)
    with pytest.raises(SystemExit, match="budget"):
        _launch(tmp_path, lambda: calls.append(1), budget_usd=60.0)  # above the total budget
    assert calls == [] and list(tmp_path.iterdir()) == []


# --- scripts --------------------------------------------------------------------------------------


class Chain:
    """Accepts any chained call (images, volumes) and records it."""

    def __init__(self) -> None:
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return self

        return record


class Function:
    def __init__(self, fn) -> None:
        self.fn, self.options, self.launched = fn, None, []

    def with_options(self, **options):
        self.options = options
        return self

    def remote(self, *args):
        self.launched.append(args)
        return {"files": {"notes.md": b"# remote\n"}, "seconds": 60.0, "status": "finished"}


class App:
    def __init__(self, name, image=None) -> None:
        self.image = image

    def function(self, **options):
        def register(fn):
            function = Function(fn)
            function.registered = options
            return function

        return register

    def local_entrypoint(self):
        return lambda fn: fn


@pytest.fixture
def load_script(monkeypatch, tmp_path):
    stub = types.ModuleType("modal")
    stub.Image, stub.Volume, stub.Dict, stub.App = Chain(), Chain(), Chain(), App
    monkeypatch.setitem(sys.modules, "modal", stub)
    monkeypatch.chdir(tmp_path)  # logs/ lands here

    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


def _only_run(tmp_path) -> dict:
    (run,) = (tmp_path / "logs").iterdir()
    return json.loads((run / "cost.json").read_text())


@pytest.mark.parametrize(
    "script, entrypoint, function, arguments",
    [
        ("modal_benchmarks", "bench", "run_bench", {"backend": "sglang", "batch_size": 64}),
        ("modal_benchmarks", "speed", "run_speed_grid", {}),
        ("modal_benchmarks", "parity", "run_parity", {}),
        ("modal_eval", "main", "run_eval", {}),
        ("modal_verl_grpo", "main", "run_grpo", {}),
        ("modal_verl_grpo", "main", "run_grpo", {"loop": "baseline"}),
    ],
)
def test_entrypoints_go_through_the_budget_guard(load_script, tmp_path, script, entrypoint, function, arguments) -> None:
    module = load_script(script)
    getattr(module, entrypoint)(**arguments)
    remote = getattr(module, function)
    assert len(remote.launched) == 1
    json.dumps(remote.launched[0])  # Modal must be able to serialise the arguments
    cost = _only_run(tmp_path)
    assert cost["status"] == "finished" and remote.options["timeout"] == cost["timeout_s"]
    with pytest.raises(SystemExit, match="budget"):
        getattr(module, entrypoint)(budget_usd=0.01, **arguments)
    assert len(remote.launched) == 1


def test_sglang_images_use_the_locked_environment(load_script) -> None:
    calls = load_script("modal_verl_grpo").image.calls
    commands = [c for name, args, _ in calls if name == "run_commands" for c in args]
    assert any("uv sync --frozen" in c for c in commands) and any(c.startswith("patch ") for c in commands)
    assert calls[-1][0] == "add_local_python_source"  # Modal wants runtime mounts last


@pytest.mark.parametrize("script", ["modal_benchmarks", "modal_verl_grpo"])
def test_sglang_images_can_compile_kernels(load_script, script) -> None:
    calls = load_script(script).image.calls
    commands = [c for name, args, _ in calls if name == "run_commands" for c in args]
    order = [next(i for i, c in enumerate(commands) if t in c) for t in ("cuda-nvcc-13-0", "uv sync", "bin/nvcc -std")]
    assert order == sorted(order)  # the check needs ninja, which the locked environment installs
    assert ("from_registry", (versions.BASE_IMAGE,), {}) in calls
    (env,) = [args[0] for name, args, _ in calls if name == "env"]
    assert env["CUDA_HOME"] == versions.CUDA_HOME and int(env["MAX_JOBS"]) <= 4


def test_cuda_toolkit_matches_the_locked_torch() -> None:
    lock = ROOT / ".vendor_src/verl/uv.lock"
    if not lock.exists():
        pytest.skip("needs the verl checkout in .vendor_src/verl")
    assert f'version = "{versions.TORCH}+cu{versions.CUDA.replace(".", "")}"' in lock.read_text()


def test_toolchain_commands_are_valid_shell() -> None:
    for command in (versions.nvcc_command(), versions.nvcc_check_command()):
        subprocess.run(["bash", "-n", "-c", command], check=True)
    write_source = versions.nvcc_check_command().split("&& ")[1].split(" > ")[0]
    printed = subprocess.run(["bash", "-c", write_source], check=True, capture_output=True, text=True).stdout
    assert printed.splitlines() == ["#include <cuda_runtime.h>", "__global__ void f(int* x) { *x = 1; }"]


def test_a_launch_runs_at_most_twice() -> None:  # one restart allowed: Modal preemption
    class Attempts(dict):  # modal.Dict.put: False when the key exists
        def put(self, key, value, *, skip_if_exists):
            assert skip_if_exists
            return key not in self and self.setdefault(key, value)

    attempts = Attempts()
    claim_attempt(attempts, "a")
    claim_attempt(attempts, "b")
    claim_attempt(attempts, "a")  # preemption restart
    with pytest.raises(RuntimeError, match="already died"):
        claim_attempt(attempts, "a")


@pytest.mark.parametrize(
    "script, functions",
    [
        ("modal_benchmarks", ["run_bench", "run_speed_grid", "run_parity"]),
        ("modal_eval", ["run_eval"]),
        ("modal_verl_grpo", ["run_grpo"]),
    ],
)
def test_every_remote_function_claims_its_attempt_first(load_script, monkeypatch, tmp_path, script, functions) -> None:
    module = load_script(script)

    def refuse(attempts, token):
        raise RuntimeError(f"claimed {token}")

    monkeypatch.setattr(module, "claim_attempt", refuse)
    for name in functions:
        function = getattr(module, name)
        assert function.registered["retries"] == 0 and function.registered["max_containers"] == 1
        others = [None] * (function.fn.__code__.co_argcount - 1)
        with pytest.raises(RuntimeError, match="claimed token"):
            function.fn(*others, "token")
    assert list(tmp_path.iterdir()) == []


def test_parity_resources_match_the_plan(load_script, tmp_path) -> None:
    module = load_script("modal_benchmarks")
    assert BENCH == {"cpu_cores": module.CPU_CORES, "memory_gib": module.MEMORY_GIB}
    assert module.run_parity.registered["memory"] == 32 * 1024
    module.parity()
    planned = next(r for r in campaign() if r.name == "parity")
    cost = _only_run(tmp_path)
    assert cost["timeout_s"] == planned.cost.timeout_s == 20 * 60
    assert cost["ceiling_usd"] == pytest.approx(planned.cost.ceiling_usd)


@pytest.mark.parametrize("exit_code", [0, 3])
def test_grpo_function_keeps_the_logs_even_after_a_crash(load_script, monkeypatch, tmp_path, exit_code) -> None:
    """The remote function itself, with a small script in place of verl."""
    import looped_qwen.verl_run as verl_run

    module = load_script("modal_verl_grpo")
    monkeypatch.setattr(module, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(module, "VERL_DIR", str(tmp_path))
    clock = types.SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: time.sleep(0.02))
    monkeypatch.setattr(module, "time", clock)
    prepared = types.SimpleNamespace(stdout='log line\n["t.parquet", "v.parquet", "/model"]\n')
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: prepared)

    def fake_command(loop, config_dir, run_dir, train, val, steps, model, **_):
        assert (train, val, model, loop.iterations) == ("t.parquet", "v.parquet", "/model", 2)
        write_verl_logs(tmp_path / "source")
        code = f"import shutil, sys; shutil.copytree({str(tmp_path / 'source')!r}, {str(run_dir / 'verl')!r}, dirs_exist_ok=True); sys.exit({exit_code})"
        return [sys.executable, "-c", code], {}

    monkeypatch.setattr(verl_run, "build_command", fake_command)
    settings = {
        "loop": '{"start_layer": 12, "num_layers": 4, "alphas": [0.5, 0.5]}', "val_size": 4, "seed": 0,
        "model_id": "m", "steps": 3, "save_model": False, "overrides": [],
    }
    result = module.run_grpo.fn("smoke", settings, 60.0, "token")
    assert result["status"] == ("finished" if exit_code == 0 else "failed with exit code 3")
    assert {"figures/training_curves.png", "verl/console.log", "verl/metrics.jsonl"} <= set(result["files"])
    assert not any(name.startswith("verl/rollouts") for name in result["files"])
    assert result["files"]["generations.jsonl"].count(b"\n") == 9


def test_clients_need_neither_torch_nor_matplotlib() -> None:
    code = (
        "import sys; sys.modules['torch'] = sys.modules['matplotlib'] = None; "
        "import looped_qwen.modal_common, looped_qwen.campaign, looped_qwen.verl_run, looped_qwen.grpo"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(ROOT / "src")})
