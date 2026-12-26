"""Run directories: ``logs/<date>_<name>/`` with config, metrics, generations, cost, notes.

Torch-free, so the Modal client can use it. Every write is flushed immediately: a run
killed by its timeout keeps everything logged so far.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Optional, Sequence, Union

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


class RunLogger:
    """Owns one run directory; never reuses an existing one."""

    def __init__(
        self,
        name: str,
        root: PathLike = "logs",
        config: Optional[Mapping[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        stamp = (timestamp or datetime.now()).strftime("%Y-%m-%d_%H%M%S")
        base = f"{stamp}_{_slug(name)}"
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

    def _write_json(self, filename: str, data: Any) -> None:
        text = json.dumps(to_jsonable(data), indent=2, ensure_ascii=False, allow_nan=False)
        (self.dir / filename).write_text(text + "\n", encoding="utf-8")

    def _append_jsonl(self, filename: str, record: Mapping[str, Any]) -> None:
        line = json.dumps(to_jsonable(record), ensure_ascii=False, allow_nan=False)
        with (self.dir / filename).open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def write_config(self, config: Mapping[str, Any]) -> None:
        self._write_json("config.json", config)

    def write_cost(self, cost: Mapping[str, Any]) -> None:
        self._write_json("cost.json", cost)

    def log_metrics(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        record = dict(metrics) if step is None else {"step": step, **metrics}
        self._append_jsonl("metrics.jsonl", record)

    def log_generation(self, record: Mapping[str, Any]) -> None:
        self._append_jsonl("generations.jsonl", record)

    def note(self, markdown: str) -> None:
        with (self.dir / "notes.md").open("a", encoding="utf-8") as handle:
            handle.write("\n" + markdown.rstrip() + "\n")

    def figure_path(self, name: str) -> Path:
        return self.figures_dir / (name if name.endswith(".png") else f"{name}.png")


def read_jsonl(path: PathLike) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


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
