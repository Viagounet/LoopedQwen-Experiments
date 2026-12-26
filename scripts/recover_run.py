"""Copy a run from the Modal volume into logs/, during or after the run, even cancelled.

Starts no container; only reads the volume. The client needs no torch, only matplotlib for
the figures of a run that ended before drawing them.

    python scripts/recover_run.py --list
    python scripts/recover_run.py 2026-12-27_101500_grpo-pilot-k2
    python scripts/recover_run.py <run on the volume> --into <run in logs/>    # names differ
    python scripts/recover_run.py <run> --checkpoints                          # several GB
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from looped_qwen.recover import list_runs, recover_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", help="directory name on the volume")
    parser.add_argument("--list", action="store_true", help="list the runs of the volume")
    parser.add_argument("--into", help="name of the existing directory in logs/, when it differs")
    parser.add_argument("--checkpoints", action="store_true", help="also download the model weights")
    parser.add_argument("--logs-root", default=str(REPO_ROOT / "logs"))
    parser.add_argument("--volume", default="looped-qwen-runs")
    args = parser.parse_args()
    if not args.list and not args.run:
        parser.error("give a run name, or --list")

    import modal

    volume = modal.Volume.from_name(args.volume)
    if args.list:
        print("\n".join(list_runs(volume)))
        return
    for target in recover_run(volume, args.run, args.logs_root, args.into, args.checkpoints):
        cost = json.loads((target / "cost.json").read_text(encoding="utf-8")) if (target / "cost.json").exists() else {}
        print(f"{target}: {cost.get('status', 'no status')}, last step {cost.get('last_step')}")


if __name__ == "__main__":
    main()
