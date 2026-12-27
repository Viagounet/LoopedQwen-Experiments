"""Costs, budget guard, and the Modal scripts driven with a stub ``modal`` (nothing is launched)."""

from __future__ import annotations

import importlib.util
import json
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from looped_qwen import costs, versions
from looped_qwen.campaign import BENCH, campaign, describe_campaign
from looped_qwen.modal_common import claim_attempt, launch
from looped_qwen.volume_run import Cancelled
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
    runs = []

    def call(run):
        runs.append(run)
        return {"files": {"metrics.jsonl": b"{}\n", "config.json": b"{}"}, "seconds": 100.0}

    logger = _launch(tmp_path, call)
    cost = json.loads((logger.dir / "cost.json").read_text())
    assert runs[0]["name"] == logger.dir.name and runs[0]["ceiling_usd"] == cost["ceiling_usd"]
    assert cost["status"] == "finished" and cost["actual_usd"] == pytest.approx(costs.container_usd("L4", 100.0))
    assert json.loads((logger.dir / "config.json").read_text()) == {"a": 1}
    assert costs.spent_usd(tmp_path) == pytest.approx(cost["actual_usd"])


@pytest.mark.parametrize(
    "error, status",
    [(TimeoutError, "failed: TimeoutError"), (KeyboardInterrupt, "client lost: KeyboardInterrupt"),
     (ConnectionError, "client lost: ConnectionError")],
)
def test_a_failed_launch_counts_its_ceiling(tmp_path, error, status) -> None:
    def fail(run):
        raise error("late")

    with pytest.raises(error):
        _launch(tmp_path, fail)
    assert costs.spent_usd(tmp_path) == pytest.approx(costs.container_usd("L4", 1800))
    (run,) = tmp_path.iterdir()
    assert json.loads((run / "cost.json").read_text())["status"] == status
    assert f"recover_run.py {run.name}" in (run / "notes.md").read_text()


def test_budget_guard_blocks_before_calling(tmp_path) -> None:
    calls = []
    with pytest.raises(SystemExit, match="budget"):
        _launch(tmp_path, calls.append, budget_usd=0.1)
    with pytest.raises(SystemExit, match="budget"):
        _launch(tmp_path, calls.append, budget_usd=80.0)  # above the total budget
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

    def spawn(self, *args):  # no `remote`: it would tie the run to the client
        self.launched.append(args)
        result = {"files": {"notes.md": b"# remote\n"}, "seconds": 60.0, "status": "finished"}
        return types.SimpleNamespace(object_id="fc-1", get=lambda: result)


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
        ("modal_sft", "main", "run_sft", {}),
        ("modal_sft", "main", "run_sft", {"loop": "baseline", "window": "12-15"}),
        ("modal_browsecomp", "agent", "run_agent_eval", {"split": "eval", "n": 230}),
        ("modal_browsecomp_grpo", "main", "run_grpo", {}),
        ("modal_hotpotqa", "agent", "run_agent_eval", {}),
        ("modal_hotpotqa_grpo", "main", "run_grpo", {}),
        ("modal_hotpotqa_grpo", "main", "run_grpo", {"loop": "baseline"}),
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


@pytest.mark.parametrize("arguments, expected", [({}, "chat"), ({"data_format": "fewshot"}, "fewshot")])
def test_sft_data_format_reaches_the_remote_settings(load_script, arguments, expected) -> None:
    module = load_script("modal_sft")
    module.main(**arguments)
    (launched,) = module.run_sft.launched
    assert launched[1]["sft"]["data_format"] == expected
    with pytest.raises(SystemExit, match="data_format"):
        module.main(data_format="raw")
    assert len(module.run_sft.launched) == 1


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
        ("modal_sft", ["run_sft"]),
        ("modal_browsecomp_grpo", ["run_grpo"]),
        ("modal_hotpotqa", ["run_agent_eval"]),
        ("modal_hotpotqa_grpo", ["run_grpo"]),
    ],
)
def test_every_remote_function_claims_its_attempt_first(load_script, monkeypatch, tmp_path, script, functions) -> None:
    module = load_script(script)

    def refuse(attempts, token):
        raise RuntimeError(f"claimed {token}")

    monkeypatch.setattr(module, "claim_attempt", refuse)
    for name in functions:
        function = getattr(module, name)
        containers = 2 if script == "modal_sft" else 1  # the two SFT arms may run side by side
        assert function.registered["retries"] == 0 and function.registered["max_containers"] == containers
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


GRPO_SETTINGS = {
    "loop": '{"start_layer": 12, "num_layers": 4, "alphas": [0.5, 0.5]}', "val_size": 4, "seed": 0,
    "model_id": "m", "steps": 3, "save_model": True, "overrides": [],
}
RUN = {"name": "2026-01-02_030405_smoke", "gpu": "A100-80GB", "cpu_cores": 8.0, "memory_gib": 64.0}


@pytest.fixture
def fake_verl(load_script, monkeypatch, tmp_path):
    """The GRPO script with a small program in place of verl: logs, a checkpoint, then ``ending``."""
    import looped_qwen.verl_run as verl_run

    def load(ending, on_sleep=lambda: None):
        module = load_script("modal_verl_grpo")
        monkeypatch.setattr(module, "RUNS_DIR", str(tmp_path / "runs"))
        monkeypatch.setattr(module, "VERL_DIR", str(tmp_path))

        def sleep(_):
            time.sleep(0.02)
            on_sleep()

        monkeypatch.setattr(module, "time", types.SimpleNamespace(sleep=sleep))
        prepared = types.SimpleNamespace(stdout='log line\n["t.parquet", "v.parquet", "/model"]\n')
        monkeypatch.setattr(subprocess, "run", lambda *_, **__: prepared)

        def fake_command(loop, config_dir, run_dir, train, val, steps, model, **_):
            assert (train, val, model, loop.iterations) == ("t.parquet", "v.parquet", "/model", 2)
            assert tmp_path / "runs" not in Path(run_dir).parents  # verl never writes to the volume itself
            source = tmp_path / "source"
            write_verl_logs(source / "verl")
            (source / "checkpoints" / "global_step_2").mkdir(parents=True)
            (source / "checkpoints" / "global_step_2" / "w.bin").write_bytes(b"weights")
            (source / "checkpoints" / "latest_checkpointed_iteration.txt").write_text("2")
            code = (
                "import shutil, sys, time; print('console', flush=True); "
                f"shutil.copytree({str(source)!r}, {str(run_dir)!r}, dirs_exist_ok=True); {ending}"
            )
            return [sys.executable, "-c", code], {}

        monkeypatch.setattr(verl_run, "build_command", fake_command)
        return module

    return load


@pytest.mark.parametrize("exit_code", [0, 3])
def test_grpo_function_keeps_the_logs_even_after_a_crash(fake_verl, tmp_path, exit_code) -> None:
    module = fake_verl(f"sys.exit({exit_code})")
    result = module.run_grpo.fn(RUN, GRPO_SETTINGS, 60.0, "token")
    assert result["status"] == ("finished" if exit_code == 0 else "failed with exit code 3")
    assert {"figures/training_curves.png", "verl/console.log", "verl/metrics.jsonl"} <= set(result["files"])
    assert not any(name.startswith(("verl/rollouts", "checkpoints")) for name in result["files"])
    assert result["files"]["generations.jsonl"].count(b"\n") == 9
    assert (tmp_path / "runs" / RUN["name"] / "checkpoints" / "global_step_2" / "w.bin").read_bytes() == b"weights"


def test_a_cancelled_grpo_run_keeps_its_steps_and_checkpoint(fake_verl, tmp_path) -> None:
    """Modal cancels with SIGUSR1 while verl is still training."""
    run = tmp_path / "runs" / RUN["name"]
    seen = []

    def cancel_after_the_last_step():
        if len((run / "metrics.jsonl").read_bytes().splitlines()) == 4 and not seen:
            seen.append(json.loads((run / "cost.json").read_text()))
            signal.raise_signal(signal.SIGUSR1)

    module = fake_verl("time.sleep(120)", cancel_after_the_last_step)
    start = time.monotonic()
    with pytest.raises(Cancelled):
        module.run_grpo.fn(RUN, GRPO_SETTINGS, 100.0, "token")
    assert time.monotonic() - start < 60  # verl was stopped, not awaited
    assert seen[0]["status"] == "running" and seen[0]["last_step"] == 3  # already on the volume before the signal
    cost = json.loads((run / "cost.json").read_text())
    assert cost["status"] == "cancelled" and cost["last_step"] == 3 and cost["actual_usd"] > 0
    assert cost["last_metrics"]["critic/rewards/mean"] == pytest.approx(0.35)
    assert len((run / "generations.jsonl").read_bytes().splitlines()) == 9
    assert (run / "verl" / "console.log").read_text() == "console\n"
    assert (run / "checkpoints" / "global_step_2" / "COMPLETE").exists()


def test_a_grpo_run_stopped_by_its_time_limit_is_reported(fake_verl, tmp_path) -> None:
    result = fake_verl("time.sleep(120)").run_grpo.fn(RUN, GRPO_SETTINGS, 1.5, "token")
    assert result["status"] == "stopped at the time limit"
    assert json.loads(result["files"]["cost.json"])["status"] == "stopped at the time limit"


def test_clients_need_neither_torch_nor_matplotlib() -> None:
    code = (
        "import sys; sys.modules['torch'] = sys.modules['matplotlib'] = None; "
        "import looped_qwen.modal_common, looped_qwen.campaign, looped_qwen.verl_run, looped_qwen.grpo, looped_qwen.sft"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(ROOT / "src")})
