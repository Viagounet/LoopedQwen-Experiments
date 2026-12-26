"""Logs that survive the client and the container: per-step writes, resumption, signals, recovery."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from looped_qwen import costs
from looped_qwen.logging_utils import RunLogger, read_jsonl
from looped_qwen.recover import RUNNING, list_runs, merge_cost, recover_run
from looped_qwen.verl_run import VerlMirror
from looped_qwen.volume_run import SIGNALS, Cancelled, VolumeRun
from test_grpo import write_verl_logs

ROOT = Path(__file__).resolve().parents[1]
RUN = {"name": "2026-01-02_030405_pilot", "gpu": "L4", "cpu_cores": 4.0, "memory_gib": 16.0, "ceiling_usd": 1.0}


class Volume:
    """A mounted directory, and what a client sees of it: the last committed state."""

    def __init__(self, tmp_path: Path) -> None:
        self.mounted, self.committed = tmp_path / "mounted", tmp_path / "committed"
        self.mounted.mkdir()
        self.committed.mkdir()
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1
        shutil.rmtree(self.committed)
        shutil.copytree(self.mounted, self.committed)

    def listdir(self, path, recursive=False):
        base = self.committed / path.strip("/")
        for p in sorted(base.rglob("*") if recursive else base.iterdir()):
            kind = types.SimpleNamespace(name="DIRECTORY" if p.is_dir() else "FILE")
            yield types.SimpleNamespace(path=str(p.relative_to(self.committed)), type=kind, size=p.stat().st_size)

    def read_file(self, path):
        yield (self.committed / path).read_bytes()


@pytest.fixture
def volume(tmp_path) -> Volume:
    return Volume(tmp_path)


def _start(volume: Volume, **options) -> VolumeRun:
    return VolumeRun(RUN, volume.mounted, {"a": 1}, volume.commit, **options)


def _cost(root: Path, name: str = RUN["name"]) -> dict:
    return json.loads((root / name / "cost.json").read_text())


def _verl_step(source: Path, step: int, end: str = "\n") -> None:
    source.mkdir(parents=True, exist_ok=True)
    with (source / "metrics.jsonl").open("a") as handle:
        handle.write(json.dumps({"step": step, "data": {"critic/rewards/mean": step / 10}}) + end)


# --- writes and commits -----------------------------------------------------------------------


def test_every_record_is_visible_from_outside_at_once(volume) -> None:
    with _start(volume, commit_seconds=0) as run:
        assert _cost(volume.committed)["status"] == "running"
        for step in range(1, 4):
            run.logger.log_metrics({"loss": 0.5}, step=step)
            seen = read_jsonl(volume.committed / RUN["name"] / "metrics.jsonl")
            assert [r["step"] for r in seen] == list(range(1, step + 1))
            assert _cost(volume.committed)["last_step"] == step
            assert _cost(volume.committed)["actual_usd"] is None  # the ceiling still counts
    cost = _cost(volume.committed)
    assert cost["status"] == "finished" and cost["ceiling_usd"] == 1.0
    assert cost["actual_usd"] == pytest.approx(costs.container_usd("L4", cost["container_seconds"]))
    assert run.packed()["status"] == "finished"


def test_commits_are_throttled_but_the_last_one_is_not(volume) -> None:
    with _start(volume, commit_seconds=3600) as run:
        for step in range(20):
            run.logger.log_metrics({}, step=step)
        assert volume.commits == 1
    assert len(read_jsonl(volume.committed / RUN["name"] / "metrics.jsonl")) == 20


def test_a_failed_commit_does_not_stop_the_run(volume, capsys) -> None:
    def busy():
        raise RuntimeError("there are open files preventing the operation")

    with VolumeRun(RUN, volume.mounted, {}, busy, commit_seconds=0) as run:
        run.logger.log_metrics({"x": 1})
    assert "not committed" in capsys.readouterr().out
    assert len(read_jsonl(run.logger.dir / "metrics.jsonl")) == 1


def test_a_restart_gets_its_own_directory_and_counts_both_attempts(volume) -> None:
    first = _start(volume)
    first.logger.write_cost({"status": "running", "container_seconds": 100.0})
    second = _start(volume)
    assert second.logger.dir.name == RUN["name"] + "-2"
    assert second.packed()["seconds"] >= 100.0


# --- verl -------------------------------------------------------------------------------------


def test_verl_steps_are_copied_as_they_come(tmp_path) -> None:
    logger, source = RunLogger("grpo", tmp_path / "volume"), tmp_path / "scratch"
    mirror = VerlMirror(logger, source)
    assert mirror.sync_logs() == 0  # nothing yet
    for step in range(1, 4):
        _verl_step(source, step)
        assert mirror.sync_logs() == 1 and mirror.sync_logs() == 0
        assert [r["step"] for r in read_jsonl(logger.dir / "metrics.jsonl")] == list(range(1, step + 1))
    assert logger.last_metrics["critic/rewards/mean"] == 0.3
    _verl_step(source, 4, end="")  # verl is still writing this line
    assert mirror.sync_logs() == 0
    with (source / "metrics.jsonl").open("a") as handle:
        handle.write("\n")
    assert mirror.sync_logs() == 1
    assert (logger.dir / "verl" / "metrics.jsonl").read_bytes() == (source / "metrics.jsonl").read_bytes()


def test_samples_wait_until_their_file_is_stable(tmp_path) -> None:
    logger, source = RunLogger("grpo", tmp_path / "volume"), tmp_path / "scratch"
    (source / "rollouts").mkdir(parents=True)
    path, row = source / "rollouts" / "1.jsonl", json.dumps({"output": "é", "score": 1.0, "step": 1}) + "\n"
    mirror = VerlMirror(logger, source)
    path.write_text(row)
    mirror.sync_logs()
    path.write_text(row * 2)  # it grew: not finished
    mirror.sync_logs()
    assert read_jsonl(logger.dir / "generations.jsonl") == []
    mirror.sync_logs()
    mirror.sync_logs(final=True)
    assert len(read_jsonl(logger.dir / "generations.jsonl")) == 2


def test_a_new_mirror_resumes_without_repeating(tmp_path) -> None:
    write_verl_logs(tmp_path / "scratch", steps=5)
    logger = RunLogger("grpo", tmp_path / "volume")
    # A first mirror was interrupted in the middle of the raw copy, after importing two records.
    VerlMirror(logger, tmp_path / "scratch")
    raw = (tmp_path / "scratch" / "metrics.jsonl").read_bytes()
    (logger.dir / "verl" / "metrics.jsonl").write_bytes(raw[: len(raw) // 2])
    for record in read_jsonl(tmp_path / "scratch" / "metrics.jsonl")[:2]:
        logger.log_metrics({"kind": "grpo_step", "step": record["step"], **record["data"]})
    logger.log_generations({"phase": "rollouts", **r} for r in read_jsonl(tmp_path / "scratch" / "rollouts" / "1.jsonl"))

    VerlMirror(logger, tmp_path / "scratch").sync_logs(final=True)
    assert (logger.dir / "verl" / "metrics.jsonl").read_bytes() == raw
    assert [r["step"] for r in read_jsonl(logger.dir / "metrics.jsonl")] == list(range(6))
    assert len(read_jsonl(logger.dir / "generations.jsonl")) == 15


def test_only_finished_checkpoints_are_copied(tmp_path) -> None:
    logger, checkpoints = RunLogger("grpo", tmp_path / "volume"), tmp_path / "checkpoints"
    mirror = VerlMirror(logger, tmp_path / "scratch", checkpoints)
    weights = checkpoints / "global_step_25" / "actor" / "huggingface" / "model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"half")
    assert mirror.sync_checkpoints() == []  # verl writes its tracker last
    weights.write_bytes(b"weights")
    (checkpoints / "latest_checkpointed_iteration.txt").write_text("25")
    (checkpoints / "global_step_50").mkdir()  # being written
    assert mirror.sync_checkpoints() == [25] and mirror.sync_checkpoints() == []
    target = logger.dir / "checkpoints"
    assert (target / weights.relative_to(checkpoints)).read_bytes() == b"weights"
    assert (target / "global_step_25" / "COMPLETE").exists() and not (target / "global_step_50").exists()


# --- cancellation -----------------------------------------------------------------------------


@pytest.mark.parametrize("signum", SIGNALS)
def test_a_signal_commits_the_marker_before_unwinding(volume, signum) -> None:
    before = [signal.getsignal(s) for s in SIGNALS]
    with pytest.raises((Cancelled, KeyboardInterrupt)):
        with _start(volume, commit_seconds=3600) as run:
            run.logger.log_metrics({"reward": 0.7}, step=12)
            try:
                signal.raise_signal(signum)
            finally:  # e.g. an engine shutting down, which may outlast the grace period
                cost = _cost(volume.committed)
                signal.raise_signal(signum)  # a repeated signal does not interrupt it
    assert cost["status"] == "cancelled" and cost["last_step"] == 12 and cost["last_metrics"]["reward"] == 0.7
    assert _cost(volume.committed)["status"] == "cancelled"
    assert (volume.committed / RUN["name"] / "notes.md").read_text().count("**Cancelled**") == 1
    assert [signal.getsignal(s) for s in SIGNALS] == before


def test_the_handler_of_modal_still_decides_the_exception(volume) -> None:
    class InputCancellation(BaseException):
        pass

    def modal_handler(signum, frame):
        raise InputCancellation

    previous = signal.signal(signal.SIGUSR1, modal_handler)
    try:
        with pytest.raises(InputCancellation), _start(volume):
            signal.raise_signal(signal.SIGUSR1)
        assert signal.getsignal(signal.SIGUSR1) is modal_handler
    finally:
        signal.signal(signal.SIGUSR1, previous)
    assert _cost(volume.committed)["status"] == "cancelled"


def test_an_error_is_not_a_cancellation(volume) -> None:
    with pytest.raises(ValueError), _start(volume):
        raise ValueError("bad")
    assert _cost(volume.committed)["status"] == "failed: ValueError"


def test_a_killed_process_leaves_its_records(tmp_path) -> None:
    """SIGKILL cannot be handled: what was logged is there, with the status of the last commit."""
    code = (
        "import sys, time; from looped_qwen.volume_run import VolumeRun\n"
        f"with VolumeRun({RUN!r}, sys.argv[1], {{}}, lambda: None, commit_seconds=0) as run:\n"
        "    run.logger.log_metrics({'loss': 1.0}, step=7); print('ready', flush=True); time.sleep(60)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)], env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdout=subprocess.PIPE, text=True,
    )
    assert process.stdout.readline() == "ready\n"
    process.kill()
    process.wait()
    process.stdout.close()
    assert read_jsonl(tmp_path / RUN["name"] / "metrics.jsonl") == [{"step": 7, "loss": 1.0}]
    assert _cost(tmp_path)["status"] == "running" and _cost(tmp_path)["last_step"] == 7


# --- recovery ---------------------------------------------------------------------------------


def _local_run(tmp_path) -> Path:
    logger = RunLogger("pilot", tmp_path / "logs", config={"side": "local"}, dir_name=RUN["name"])
    logger.write_cost({**{k: v for k, v in RUN.items() if k != "name"}, "status": "launched", "actual_usd": None})
    return logger.dir


def test_a_cancelled_grpo_run_is_recovered(volume, tmp_path) -> None:
    local = _local_run(tmp_path)
    write_verl_logs(tmp_path / "scratch", steps=3)
    with pytest.raises(Cancelled):
        with _start(volume) as run:
            VerlMirror(run.logger, tmp_path / "scratch").sync_logs(final=True)
            (run.logger.dir / "checkpoints").mkdir()
            (run.logger.dir / "checkpoints" / "w.bin").write_bytes(b"big")
            signal.raise_signal(signal.SIGTERM)

    assert recover_run(volume, RUN["name"], tmp_path / "logs") == [local]
    assert [r["step"] for r in read_jsonl(local / "metrics.jsonl")] == [0, 1, 2, 3]
    assert len(read_jsonl(local / "generations.jsonl")) == 9
    assert json.loads((local / "config.json").read_text()) == {"side": "local"}
    assert "**Cancelled**" in (local / "notes.md").read_text()
    assert (local / "figures" / "training_curves.png").exists()  # drawn here, the run had no time to
    assert not (local / "checkpoints").exists()
    cost = _cost(tmp_path / "logs")
    assert cost["status"] == "cancelled" and cost["last_step"] == 3
    assert costs.spent_usd(tmp_path / "logs") == pytest.approx(cost["actual_usd"]) and cost["actual_usd"] < 1.0

    before = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
    recover_run(volume, RUN["name"], tmp_path / "logs")  # repeating it changes nothing
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == before
    recover_run(volume, RUN["name"], tmp_path / "logs", checkpoints=True)
    assert (local / "checkpoints" / "w.bin").read_bytes() == b"big"


def test_a_run_can_be_followed_while_it_goes_on(volume, tmp_path) -> None:
    local = _local_run(tmp_path)
    with _start(volume, commit_seconds=0) as run:
        for step in (1, 2):
            run.logger.log_metrics({}, step=step)
            recover_run(volume, RUN["name"], tmp_path / "logs")
            assert len(read_jsonl(local / "metrics.jsonl")) == step
            assert _cost(tmp_path / "logs")["status"] == RUNNING
            assert costs.spent_usd(tmp_path / "logs") == 1.0  # no final status: the ceiling
    recover_run(volume, RUN["name"], tmp_path / "logs")
    assert _cost(tmp_path / "logs")["status"] == "finished"


def test_an_old_run_with_another_name_and_raw_verl_files(volume, tmp_path) -> None:
    """The pilot of 2026-12-26: raw verl files, no imported record, names that differ."""
    local = _local_run(tmp_path)
    (local / "notes.md").write_text("# pilot\n\nwritten by hand\n")
    old = RunLogger("pilot", volume.mounted, dir_name="2026-01-02_030500_pilot")
    write_verl_logs(old.dir / "verl", steps=2)
    volume.commit()
    with pytest.raises(SystemExit, match="2026-01-02_030500_pilot"):
        recover_run(volume, RUN["name"], tmp_path / "logs")
    assert list_runs(volume) == [old.dir.name]
    recover_run(volume, old.dir.name, tmp_path / "logs", into=RUN["name"])
    assert [r["step"] for r in read_jsonl(local / "metrics.jsonl")] == [0, 1, 2]
    assert len(read_jsonl(local / "generations.jsonl")) == 6
    assert "written by hand" in (local / "notes.md").read_text()
    assert _cost(tmp_path / "logs")["status"] == "launched"


def test_restarts_are_recovered_next_to_the_first_attempt(volume, tmp_path) -> None:
    for _ in range(2):
        with _start(volume):
            pass
    other = RunLogger("x", volume.mounted, dir_name=RUN["name"] + "-other")
    volume.commit()
    targets = recover_run(volume, RUN["name"], tmp_path / "logs")
    assert [t.name for t in targets] == [RUN["name"], RUN["name"] + "-2"] and other.dir.name not in targets


def test_the_client_wins_when_it_saw_the_end() -> None:
    local = {"status": "finished", "actual_usd": 0.5}
    assert merge_cost(local, {"status": "cancelled", "actual_usd": 0.1}) == local
    assert merge_cost({"status": "launched"}, {"status": "not_recorded"}) == {"status": "launched"}


def test_recovery_needs_no_torch() -> None:
    code = "import sys; sys.modules['torch'] = None; import looped_qwen.recover, looped_qwen.volume_run"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(ROOT / "src")})
    start = time.monotonic()
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "recover_run.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--into" in out.stdout and time.monotonic() - start < 30
