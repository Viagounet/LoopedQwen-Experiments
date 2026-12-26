"""Run directories: files, JSON conversion, transfer from a remote function."""

from __future__ import annotations

import json
from datetime import datetime

import pytest
import torch

from looped_qwen import LoopConfig
from looped_qwen.logging_utils import RunLogger, merge_run_dir, pack_run_dir, read_jsonl, unpack_run_dir

STAMP = datetime(2026, 1, 2, 3, 4, 5)


def test_run_directory_layout(tmp_path) -> None:
    logger = RunLogger("gsm8k k=2", tmp_path, config={"loop": LoopConfig(12, 4, 2, 0.5)}, timestamp=STAMP)
    assert logger.dir.name == "2026-01-02_030405_gsm8k-k-2"
    logger.log_metrics({"loss": torch.tensor(0.5), "bad": float("nan")}, step=3)
    logger.log_generation({"text": "é\n"})
    logger.note("done")
    assert json.loads((logger.dir / "config.json").read_text())["loop"]["start_layer"] == 12
    assert read_jsonl(logger.dir / "metrics.jsonl") == [{"step": 3, "loss": 0.5, "bad": None}]
    assert read_jsonl(logger.dir / "generations.jsonl") == [{"text": "é\n"}]
    assert (logger.dir / "notes.md").read_text().endswith("\ndone\n")
    assert json.loads((logger.dir / "cost.json").read_text()) == {"status": "not_recorded"}
    assert logger.figures_dir.is_dir()


def test_a_directory_is_never_reused(tmp_path) -> None:
    dirs = {RunLogger("x", tmp_path, timestamp=STAMP).dir for _ in range(3)}
    assert len(dirs) == 3
    with pytest.raises(ValueError, match="usable"):
        RunLogger("///", tmp_path)


def test_pack_exclude_merge_and_unpack(tmp_path) -> None:
    logger = RunLogger("remote", tmp_path / "remote", config={"side": "remote"}, timestamp=STAMP)
    (logger.dir / "checkpoints").mkdir()
    (logger.dir / "checkpoints" / "w.bin").write_bytes(b"big")
    logger.figure_path("a").write_bytes(b"png")
    files = pack_run_dir(logger.dir, exclude=("checkpoints",))
    assert "figures/a.png" in files and not any(name.startswith("checkpoints") for name in files)

    local = RunLogger("local", tmp_path / "local", config={"side": "local"}, timestamp=STAMP)
    merge_run_dir(files, local.dir, keep=("config.json",))
    assert (local.dir / "figures" / "a.png").read_bytes() == b"png"
    assert json.loads((local.dir / "config.json").read_text()) == {"side": "local"}

    target = unpack_run_dir(files, "copy", tmp_path)
    assert pack_run_dir(target) == files
    with pytest.raises(FileExistsError):
        unpack_run_dir(files, "copy", tmp_path)


@pytest.mark.parametrize("path", ["../evil", "/etc/evil", "a/../../evil"])
def test_paths_cannot_escape(tmp_path, path) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        unpack_run_dir({path: b""}, "run", tmp_path)
    with pytest.raises(ValueError, match="unsafe"):
        merge_run_dir({path: b""}, tmp_path)
    with pytest.raises(ValueError, match="invalid run"):
        unpack_run_dir({}, "../run", tmp_path)
