"""Remote side of a run: a log directory on a Modal volume that survives its container.

Torch-free and Modal-free: the volume's ``commit`` is passed in. Two rules follow from how
volumes work: a write is visible outside the container only once committed, and a commit
reloads the volume, which fails while one of its files is open. So nothing here keeps a
file open, and long-lived writers (verl) write elsewhere (``verl_run.VerlMirror``).
"""

from __future__ import annotations

import json
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from .costs import container_usd
from .logging_utils import RunLogger, pack_run_dir

#: Modal cancels an input with SIGUSR1 and announces a preemption with SIGINT.
SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)


class Cancelled(BaseException):
    """Raised by a signal that has no handler of its own; not an ``Exception``, like Modal's."""


class VolumeRun:
    """Context manager around the body of a remote function.

    ``run`` is the description given by ``modal_common.launch``: directory name, resources
    and ceiling. ``cost.json`` always holds the current status, the elapsed time and the
    last metrics. A record is committed at most ``commit_seconds`` after the previous commit,
    or with the next record.
    """

    def __init__(
        self,
        run: Mapping[str, Any],
        root: Union[str, Path],
        config: Mapping[str, Any],
        commit: Callable[[], Any],
        commit_seconds: float = 30.0,
    ) -> None:
        self.start = time.monotonic()
        self.record = {k: v for k, v in run.items() if k != "name"}
        self.logger = RunLogger(run["name"], root, config=config, dir_name=run["name"])
        self.logger.on_write = self.progress
        self.earlier_seconds = 0.0
        first = Path(root) / run["name"] / "cost.json"
        if self.logger.dir != first.parent and first.exists():  # restart after a preemption
            self.earlier_seconds = json.loads(first.read_text(encoding="utf-8")).get("container_seconds") or 0.0
        self.status = "running"
        self.commit_seconds = commit_seconds
        self._commit = commit
        self._last_commit = -float("inf")
        self._previous: dict[int, Any] = {}

    @property
    def seconds(self) -> float:
        return time.monotonic() - self.start

    # --- persistence ------------------------------------------------------------------------

    def _write_status(self) -> None:
        seconds, actual = self.seconds, None
        if self.status != "running" and "gpu" in self.record:
            actual = container_usd(self.record["gpu"], seconds, self.record["cpu_cores"], self.record["memory_gib"])
        last = self.logger.last_metrics
        self.logger.write_cost({
            **self.record, "status": self.status, "container_seconds": seconds, "actual_usd": actual,
            "last_step": (last or {}).get("step"), "last_metrics": last,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })

    def commit(self) -> bool:
        """Write the status and commit. A failed commit is retried by the next one, not raised."""
        self._last_commit = time.monotonic()
        try:
            self._write_status()
            self._commit()
        except Exception as exc:
            print(f"warning: volume not committed: {type(exc).__name__}: {exc}", flush=True)
            return False
        return True

    def progress(self) -> None:
        """Commit if the last one is old enough; cheap enough to call after every record."""
        if self.status == "running" and time.monotonic() - self._last_commit >= self.commit_seconds:
            self.commit()

    # --- end of the run ---------------------------------------------------------------------

    def _cancel(self, reason: str) -> None:
        self.status = "cancelled"
        last = self.logger.last_metrics
        step = "none" if last is None else last.get("step", last.get("kind"))
        self.logger.note(f"**Cancelled** by {reason} after {self.seconds:.0f} s. Last metrics: {step} (`cost.json`).")
        self.commit()

    def _on_signal(self, signum: int, frame: Any) -> None:
        """Commit the marker before anything unwinds: shutting an engine down can use up the grace period."""
        if self.status == "cancelled":
            return  # a repeated signal must not interrupt the clean-up
        name = signal.Signals(signum).name
        self._cancel(name)
        previous = self._previous.get(signum)
        if callable(previous):
            previous(signum, frame)  # Modal's handler raises its own exception
        raise Cancelled(name)

    def __enter__(self) -> "VolumeRun":
        if threading.current_thread() is threading.main_thread():
            for signum in SIGNALS:
                self._previous[signum] = signal.signal(signum, self._on_signal)
        self.commit()
        return self

    def __exit__(self, kind: Optional[type], exc: Optional[BaseException], traceback: Any) -> None:
        try:
            if exc is None:
                self.status = "finished" if self.status == "running" else self.status
            elif self.status != "cancelled":
                if isinstance(exc, Exception):
                    self.status = f"failed: {type(exc).__name__}"
                    self.logger.note(f"**Failed:** `{type(exc).__name__}: {exc}`")
                else:
                    self._cancel(type(exc).__name__)
            self.commit()
        finally:
            for signum, previous in self._previous.items():
                signal.signal(signum, signal.SIG_DFL if previous is None else previous)

    def packed(self, exclude: Sequence[str] = ()) -> dict[str, Any]:
        """Return value for the client: a convenience, the volume holds the same files."""
        seconds = self.seconds + self.earlier_seconds
        return {"files": pack_run_dir(self.logger.dir, exclude=exclude), "seconds": seconds, "status": self.status}
