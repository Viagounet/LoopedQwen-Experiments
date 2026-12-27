"""Compare the looped and control HotpotQA GRPO runs, locally on CPU.

    python scripts/analyze_hotpotqa.py \
        --train-loop logs/<k3 run> --train-control logs/<control run> \
        --eval-loop-before logs/<run> --eval-loop-after logs/<run> \
        --eval-control-before logs/<run> --eval-control-after logs/<run>

Every run directory is optional: what cannot be computed is left out. Writes
``hotpotqa-reward.png``, ``hotpotqa-eval.png`` and ``hotpotqa-summary.md`` in ``--out``.
Paired comparisons use the questions present in every run they compare.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from looped_qwen import hotpotqa as hp  # noqa: E402
from looped_qwen.benchmarks import paired_difference  # noqa: E402
from looped_qwen.logging_utils import read_jsonl  # noqa: E402

ARMS = ("loop", "control")
ARM_LABELS = {"loop": "looped K=3", "control": "control"}
#: Arm by hue, before/after by lightness and hatching.
COLORS = {("loop", "before"): "#84b9f3", ("loop", "after"): "#257de0",
          ("control", "before"): "#f9bd9b", ("control", "after"): "#f47230"}
INK, MUTED = "#191919", "#666666"
PAIRED_METRICS = (("correct", "EM"), ("f1", "F1"), ("reward", "reward"), ("n_searches", "searches"))
ROLLING = 10


def reward_curve(run_dir: Path) -> list[tuple[int, float]]:
    """``(step, mean reward)`` of the training steps; a later record of a step wins."""
    points = {
        int(r["step"]): float(r["critic/rewards/mean"])
        for r in read_jsonl(Path(run_dir) / "metrics.jsonl", partial=True)
        if r.get("kind") == "grpo_step" and r.get("critic/rewards/mean") is not None
    }
    return sorted(points.items())


def rolling_mean(values: Sequence[float], window: int = ROLLING) -> list[float]:
    """Trailing mean; the first values average what exists."""
    return [sum(values[max(0, i + 1 - window):i + 1]) / min(window, i + 1) for i in range(len(values))]


def eval_rows(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Scored questions of an evaluation run, by id."""
    rows = read_jsonl(Path(run_dir) / "generations.jsonl", partial=True)
    return {str(r["id"]): r for r in rows if "scores" in r}


def _values(rows: Mapping[str, Mapping[str, Any]], metric: str, ids: Sequence[str]) -> dict[str, float]:
    return {i: float(rows[i]["n_searches"] if metric == "n_searches" else rows[i]["scores"][metric]) for i in ids}


def comparisons(evals: Mapping[tuple[str, str], Mapping[str, Any]]) -> list[tuple[str, str, int, float, float, float]]:
    """``(comparison, metric, n, difference, low, high)``, paired by question."""
    wanted = [(f"{ARM_LABELS[a]}: after - before", [(a, "after"), (a, "before")]) for a in ARMS]
    wanted.append(("looped - control, after", [("loop", "after"), ("control", "after")]))
    wanted.append(("diff-in-diff (looped - control)",
                   [("loop", "after"), ("loop", "before"), ("control", "after"), ("control", "before")]))
    out = []
    for label, keys in wanted:
        if not all(k in evals for k in keys):
            continue
        ids = sorted(set.intersection(*(set(evals[k]) for k in keys)))
        if not ids:
            continue
        for metric, name in PAIRED_METRICS:
            values = [_values(evals[k], metric, ids) for k in keys]
            if len(values) == 4:  # difference of the two within-arm differences
                first = {i: values[0][i] - values[1][i] for i in ids}
                second = {i: values[2][i] - values[3][i] for i in ids}
            else:
                first, second = values
            out.append((label, name, len(ids), *paired_difference(first, second)))
    return out


def _clean(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_rewards(curves: Mapping[str, Sequence[tuple[int, float]]], path: Path) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    for arm, points in curves.items():
        steps, values = [s for s, _ in points], [v for _, v in points]
        color = COLORS[arm, "after"]
        ax.plot(steps, values, color=color, linewidth=0.8, alpha=0.35)
        ax.plot(steps, rolling_mean(values), color=color, linewidth=2,
                label=f"{ARM_LABELS[arm]} (mean of {ROLLING} steps; thin: raw)")
    _clean(ax)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("mean training reward (F1 + 0.1 format)")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("HotpotQA agentic GRPO: training reward", fontsize=10, color=INK)
    fig.savefig(path, dpi=150, facecolor="white")


def plot_eval(summaries: Mapping[tuple[str, str], Mapping[str, Any]], path: Path) -> None:
    from matplotlib.figure import Figure

    rates = [(k, label) for k, label in hp.METRICS if k != "mean_n_searches"]
    fig = Figure(figsize=(12, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[len(rates), 1.4])
    keys = [k for k in COLORS if k in summaries]
    width = 0.8 / len(keys)
    for ax, metrics in ((left, rates), (right, [("mean_n_searches", "searches per question")])):
        for j, key in enumerate(keys):
            s = summaries[key]
            xs = [i - 0.4 + width * (j + 0.5) for i in range(len(metrics))]
            values = [s[m] for m, _ in metrics]
            errors = [[max(0.0, s[m] - s[f"{m}_low"]) for m, _ in metrics],
                      [max(0.0, s[f"{m}_high"] - s[m]) for m, _ in metrics]]
            ax.bar(xs, values, width=width * 0.9, color=COLORS[key], hatch="///" if key[1] == "before" else None,
                   edgecolor="white", linewidth=0, label=f"{ARM_LABELS[key[0]]}, {key[1]}")
            ax.errorbar(xs, values, yerr=errors, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        ax.set_xticks(range(len(metrics)), [label for _, label in metrics], rotation=25, ha="right", fontsize=8)
        _clean(ax)
    left.legend(frameon=False, fontsize=8, ncols=len(keys))
    left.set_ylim(0, 1.15)
    counts = sorted({s["n"] for s in summaries.values()})
    fig.suptitle(f"HotpotQA held-out questions (n={', '.join(map(str, counts))}), 95% intervals", fontsize=10)
    fig.savefig(path, dpi=150, facecolor="white")


def report(curves: Mapping[str, Sequence[tuple[int, float]]], summaries: Mapping, rows: Sequence) -> str:
    lines = ["# HotpotQA agentic GRPO: looped K=3 against control", ""]
    if curves:
        lines += [f"## Training reward (mean of the last {ROLLING} steps)", "", "| arm | steps | reward |",
                  "|---|---|---|"]
        lines += [f"| {ARM_LABELS[a]} | {p[-1][0]} | {rolling_mean([v for _, v in p])[-1]:.3f} |"
                  for a, p in curves.items()]
        lines.append("")
    if summaries:
        keys = [k for k in COLORS if k in summaries]
        lines += ["## Evaluation", "",
                  "| metric | " + " | ".join(f"{ARM_LABELS[a]}, {w}" for a, w in keys) + " |",
                  "|---|" + "---|" * len(keys),
                  "| n | " + " | ".join(str(summaries[k]["n"]) for k in keys) + " |"]
        for metric, label in hp.METRICS:
            cells = [f"{s[metric]:.3f} [{s[f'{metric}_low']:.3f}, {s[f'{metric}_high']:.3f}]"
                     for s in (summaries[k] for k in keys)]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    if rows:
        lines += ["## Paired differences (bootstrap 95% intervals)", "",
                  "| comparison | metric | n | difference | 95% CI |", "|---|---|---|---|---|"]
        lines += [f"| {c} | {m} | {n} | {d:+.3f} | [{low:+.3f}, {high:+.3f}] |" for c, m, n, d, low, high in rows]
        lines += ["", "The intervals cover the sampling of questions only, not that of training seeds (one per arm)."]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arm in ARMS:
        parser.add_argument(f"--train-{arm}", type=Path)
        for when in ("before", "after"):
            parser.add_argument(f"--eval-{arm}-{when}", type=Path)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "logs" / "comparison")
    args = vars(parser.parse_args(argv))

    curves, evals = {}, {}
    for arm in ARMS:
        if args[f"train_{arm}"]:
            points = reward_curve(args[f"train_{arm}"])
            if not points:
                raise SystemExit(f"no training step in {args[f'train_{arm}']}")
            curves[arm] = points
        for when in ("before", "after"):
            path = args[f"eval_{arm}_{when}"]
            if path:
                evals[arm, when] = eval_rows(path)
                if not evals[arm, when]:
                    raise SystemExit(f"no scored question in {path}")
    if not curves and not evals:
        parser.error("no run directory given")

    out: Path = args["out"]
    out.mkdir(parents=True, exist_ok=True)
    summaries = {k: hp.summarize(list(rows.values()), len(rows)) for k, rows in evals.items()}
    if curves:
        plot_rewards(curves, out / "hotpotqa-reward.png")
    if summaries:
        plot_eval(summaries, out / "hotpotqa-eval.png")
    text = report(curves, summaries, comparisons(evals))
    (out / "hotpotqa-summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
