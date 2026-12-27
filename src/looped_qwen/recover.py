"""Bring a run back from the Modal volume into ``logs/``, whatever happened to its client.

Torch-free; the volume is passed in (``listdir`` and ``read_file`` of ``modal.Volume``).
Safe to repeat, also during the run: files are refreshed, never shortened.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Optional, Union

from .logging_utils import RunLogger

RUNNING = "running at its last commit"


def list_runs(volume: Any) -> list[str]:
    return sorted(e.path.strip("/") for e in volume.listdir("/") if e.type.name == "DIRECTORY")


def merge_cost(local: Mapping[str, Any], remote: Mapping[str, Any]) -> dict[str, Any]:
    """The remote status wins, unless the client saw the end of the run.

    Without a final status the actual cost stays unknown, so the budget guard keeps
    counting the ceiling: the container may still be running, or was killed outright.
    """
    status = remote.get("status", "not_recorded")
    if status == "not_recorded" or local.get("actual_usd") is not None:
        return dict(local or remote)
    merged = {**local, **{k: v for k, v in remote.items() if v is not None}}
    if status == "running":
        merged.update(status=RUNNING, actual_usd=None)
    return merged


def _download(volume: Any, remote_path: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with partial.open("wb") as handle:
        for chunk in volume.read_file(remote_path):
            handle.write(chunk)
    os.replace(partial, target)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _recover_one(volume: Any, name: str, target: Path, checkpoints: bool) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(name, recursive=True):
        if entry.type.name != "FILE":
            continue
        relative = PurePosixPath(entry.path.strip("/")).relative_to(name)
        if ".." in relative.parts:
            raise ValueError(f"unsafe path on the volume: {entry.path!r}")
        if relative.parts[0] == "checkpoints" and not checkpoints:
            continue
        local = target / relative
        if str(relative) == "cost.json":
            remote_copy = target / ".cost.remote.json"
            _download(volume, entry.path, remote_copy)
            cost = merge_cost(_read_json(local), _read_json(remote_copy))
            remote_copy.unlink()
            local.write_text(json.dumps(cost, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        elif str(relative) == "config.json" and local.exists():
            continue
        elif str(relative) == "notes.md" and local.exists():
            # Local notes may have been written by hand: when they diverge, keep both files.
            remote_copy = target / "notes.remote.md"
            _download(volume, entry.path, remote_copy)
            # The first line is a title, which differs between the two sides.
            ours, theirs = (p.read_bytes().partition(b"\n")[2] for p in (local, remote_copy))
            if ours.startswith(theirs):
                remote_copy.unlink()
            elif theirs.startswith(ours):
                os.replace(remote_copy, local)
        elif not local.exists() or local.stat().st_size < entry.size:
            _download(volume, entry.path, local)


def recover_run(
    volume: Any, name: str, logs_root: Union[str, Path] = "logs", into: Optional[str] = None, checkpoints: bool = False
) -> list[Path]:
    """Download ``name`` and its restarts (``name-2``) after a preemption; returns the local directories.

    ``into`` names an existing local run: before 2026-12-26 at night the two sides did not share the
    directory name. GRPO metrics that were never imported are imported, and missing figures drawn.
    """
    available = list_runs(volume)
    found = [r for r in available if re.fullmatch(re.escape(name) + r"(-\d+)?", r)] if name in available else []
    if not found:
        raise SystemExit(f"no run {name!r} on the volume; available:\n  " + "\n  ".join(available or ["(none)"]))
    targets = []
    for run in found:
        target = Path(logs_root) / ((into or name) + run[len(name):])
        _recover_one(volume, run, target, checkpoints)
        logger = RunLogger.open(target)
        if (target / "verl").is_dir() and not any(logger.figures_dir.glob("*.png")):
            from .verl_run import import_verl_logs, report_options

            for filename in ("metrics.jsonl", "generations.jsonl"):
                (target / filename).touch()
            import_verl_logs(logger, target / "verl", **report_options(target))
        targets.append(target)
    return targets
