"""Print the planned Modal runs with their estimated cost and ceiling. Launches nothing.

    python scripts/estimate_costs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen.campaign import describe_campaign  # noqa: E402

if __name__ == "__main__":
    print(describe_campaign())
