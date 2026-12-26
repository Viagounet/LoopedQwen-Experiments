"""Run directories: ``logs/<date>_<name>/`` with config, metrics, generations, cost, notes.

Torch-free, so the Modal client can use it. Every write is synced and its file closed at
once: a run killed by its timeout keeps everything logged so far. On a Modal volume, the
writes must also be committed (``volume_run.VolumeRun``).
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

PathLike = Union[str, Path]


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses, tensors, numpy values and paths; NaN/inf become None."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, range)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):  # torch tensors, numpy arrays and scalars
        return to_jsonable(value.tolist())
    return str(value)


def _slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")
    if not slug:
        raise ValueError(f"run name {name!r} has no usable character")
    return slug


def append_bytes(path: PathLike, data: bytes) -> None:
    """Append, sync to disk and close, so that nothing waits in a buffer."""
    with Path(path).open("ab", buffering=0) as handle:
        view = memoryview(data)
        while view:
            view = view[handle.write(view):]
        os.fsync(handle.fileno())


class RunLogger:
    """Owns one run directory; never reuses an existing one.

    ``dir_name`` fixes the directory name (the remote side of a run takes the client's).
    ``on_write`` is called after each appended record; ``last_metrics`` is the latest one.
    """

    def __init__(
        self,
        name: str,
        root: PathLike = "logs",
        config: Optional[Mapping[str, Any]] = None,
        timestamp: Optional[datetime] = None,
        dir_name: Optional[str] = None,
    ) -> None:
        self.on_write: Callable[[], None] = lambda: None
        self.last_metrics: Optional[dict[str, Any]] = None
        stamp = (timestamp or datetime.now()).strftime("%Y-%m-%d_%H%M%S")
        base = f"{stamp}_{_slug(name)}" if dir_name is None else _slug(dir_name)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        attempt = 1
        while True:
            self.dir = root / (base if attempt == 1 else f"{base}-{attempt}")
            try:
                self.dir.mkdir()
                break
            except FileExistsError:
                attempt += 1
        self.figures_dir = self.dir / "figures"
        self.figures_dir.mkdir()
        for filename in ("metrics.jsonl", "generations.jsonl"):
            (self.dir / filename).touch()
        self.write_config(config or {})
        self.write_cost({"status": "not_recorded"})
        (self.dir / "notes.md").write_text(f"# {name}\n", encoding="utf-8")

    @classmethod
    def open(cls, run_dir: PathLike) -> "RunLogger":
        """Continue an existing run directory, e.g. one downloaded from the volume."""
        logger = cls.__new__(cls)
        logger.on_write, logger.last_metrics = lambda: None, None
        logger.dir = Path(run_dir)
        logger.figures_dir = logger.dir / "figures"
        logger.figures_dir.mkdir(exist_ok=True)
        return logger

    def _write_json(self, filename: str, data: Any) -> None:
        text = json.dumps(to_jsonable(data), indent=2, ensure_ascii=False, allow_nan=False)
        temporary = self.dir / f".{filename}.tmp"  # a reader never sees half a file
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, self.dir / filename)

    def _append_jsonl(self, filename: str, records: Iterable[Mapping[str, Any]]) -> None:
        lines = [json.dumps(to_jsonable(r), ensure_ascii=False, allow_nan=False) + "\n" for r in records]
        append_bytes(self.dir / filename, "".join(lines).encode("utf-8"))
        self.on_write()

    def write_config(self, config: Mapping[str, Any]) -> None:
        self._write_json("config.json", config)

    def write_cost(self, cost: Mapping[str, Any]) -> None:
        self._write_json("cost.json", cost)

    def log_metrics(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        record = dict(metrics) if step is None else {"step": step, **metrics}
        self.last_metrics = record
        self._append_jsonl("metrics.jsonl", [record])

    def log_generation(self, record: Mapping[str, Any]) -> None:
        self.log_generations([record])

    def log_generations(self, records: Iterable[Mapping[str, Any]]) -> None:
        """Several samples in one write."""
        self._append_jsonl("generations.jsonl", records)

    def note(self, markdown: str) -> None:
        append_bytes(self.dir / "notes.md", ("\n" + markdown.rstrip() + "\n").encode("utf-8"))

    def figure_path(self, name: str) -> Path:
        return self.figures_dir / (name if name.endswith(".png") else f"{name}.png")


def read_jsonl(path: PathLike, partial: bool = False) -> list[dict[str, Any]]:
    """``partial`` drops an unterminated last line, left by a writer that was killed."""
    data = Path(path).read_bytes()
    if partial:
        data = data[: data.rfind(b"\n") + 1]
    return [json.loads(line) for line in data.split(b"\n") if line.strip()]


def pack_run_dir(run_dir: PathLike, exclude: Sequence[str] = ()) -> dict[str, bytes]:
    """Run directory as ``{relative posix path: bytes}``, to return from a remote function.

    ``exclude`` lists subdirectories to leave out, e.g. checkpoints.
    """
    run_dir = Path(run_dir)
    packed = {}
    for path in sorted(run_dir.rglob("*")):
        relative = path.relative_to(run_dir).as_posix()
        if path.is_file() and not any(relative.startswith(f"{name}/") for name in exclude):
            packed[relative] = path.read_bytes()
    return packed


def _check_relative(files: Mapping[str, bytes]) -> None:
    for relative in files:
        parts = PurePosixPath(relative)
        if parts.is_absolute() or ".." in parts.parts:
            raise ValueError(f"unsafe path in packed run: {relative!r}")


def merge_run_dir(files: Mapping[str, bytes], target: PathLike, keep: Sequence[str] = ()) -> None:
    """Write packed files into an existing run directory, except the names in ``keep``."""
    _check_relative(files)
    for relative, content in files.items():
        if relative in keep:
            continue
        path = Path(target) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def unpack_run_dir(files: Mapping[str, bytes], run_name: str, root: PathLike = "logs") -> Path:
    """Write a packed run under ``root/run_name``; refuses to overwrite or escape it."""
    if PurePosixPath(run_name).name != run_name or run_name in ("", ".", ".."):
        raise ValueError(f"invalid run directory name {run_name!r}")
    _check_relative(files)
    target = Path(root) / run_name
    target.mkdir(parents=True, exist_ok=False)
    merge_run_dir(files, target)
    (target / "figures").mkdir(exist_ok=True)
    return target
