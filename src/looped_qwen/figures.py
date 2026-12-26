"""Matplotlib figures shared by the benchmark and GRPO runs (static PNG, light background).

Each function writes one file and returns its path. One axis per measure: quantities with
different scales get separate panels. A series keeps its color in every figure of a run.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

PathLike = Union[str, Path]

# Colorblind-checked order; never cycled.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def series_colors(names: Sequence[str]) -> dict[str, str]:
    """Color of each series, by position in the run's full list of series."""
    if len(names) > len(SERIES_COLORS):
        raise ValueError(f"at most {len(SERIES_COLORS)} series per figure, got {len(names)}: split the run")
    return dict(zip(names, SERIES_COLORS))


def _style(ax: Axes, grid_axis: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: Figure, path: PathLike, title: str) -> Path:
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    return path


def _unique(rows: Sequence[Mapping[str, Any]], key: str) -> list[str]:
    return list(dict.fromkeys(str(row[key]) for row in rows))


def _panels(count: int, height: float, width: float = 4.2) -> tuple[Figure, list[Axes]]:
    fig = Figure(figsize=(max(6.0, width * count), height), layout="constrained")
    axes = fig.subplots(1, count, squeeze=False)[0]
    return fig, list(axes)


def plot_metric_bars(
    summaries: Sequence[Mapping[str, Any]],
    path: PathLike,
    metric: str,
    title: str,
    xlabel: str,
    fmt: str = "{:.2f}",
    low: Optional[str] = None,
    high: Optional[str] = None,
    limits: Optional[tuple[float, float]] = None,
) -> Path:
    """One panel per benchmark, one bar per config, optional interval columns."""
    if not summaries:
        raise ValueError("no summary to plot")
    benchmarks, configs = _unique(summaries, "benchmark"), _unique(summaries, "config")
    colors = series_colors(configs)
    fig, axes = _panels(len(benchmarks), height=1.4 + 0.5 * len(configs))
    for ax, benchmark in zip(axes, benchmarks):
        rows = {str(r["config"]): r for r in summaries if r["benchmark"] == benchmark}
        ends = []
        for y, config in enumerate(configs):
            row = rows.get(config)
            if row is None or row.get(metric) is None:
                ax.text(0, y, " not run", va="center", color=MUTED, fontsize=9)
                continue
            value = end = float(row[metric])
            ax.barh(y, value, height=0.55, color=colors[config])
            if low and high:
                end = float(row[high])
                ax.errorbar(
                    value, y, xerr=[[max(0.0, value - float(row[low]))], [max(0.0, end - value)]],
                    color=TEXT, elinewidth=1.2, capsize=3,
                )
            label = fmt.format(value) + ("" if row.get("complete", True) else " (partial)")
            ax.annotate(label, (end, y), xytext=(5, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
            ends.append(end)
        ax.set_yticks(range(len(configs)), configs if ax is axes[0] else [""] * len(configs))
        ax.set_ylim(len(configs) - 0.5, -0.5)
        ax.set_xlim(*(limits or (0, 1.25 * max(ends, default=1.0) or 1.0)))
        sizes = sorted({int(r["n"]) for r in rows.values() if r.get("n")})
        ax.set_title(f"{benchmark}" + (f" (n={'/'.join(map(str, sizes))})" if sizes else ""), color=TEXT, fontsize=10)
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
        _style(ax, "x")
    return _save(fig, path, title)


def plot_accuracy(summaries: Sequence[Mapping[str, Any]], path: PathLike) -> Path:
    return plot_metric_bars(
        summaries, path, "accuracy", "Accuracy by configuration (95% Wilson interval)", "accuracy",
        low="ci_low", high="ci_high", limits=(0, 1.15),
    )


def plot_paired_differences(rows: Sequence[Mapping[str, Any]], path: PathLike, reference: str) -> Path:
    """Forest plot of per-example accuracy differences against ``reference``."""
    if not rows:
        raise ValueError("no comparison to plot")
    labels = [f"{r['benchmark']} - {r['config']}" for r in rows]
    fig = Figure(figsize=(7.5, 1.4 + 0.4 * len(rows)), layout="constrained")
    ax = fig.subplots()
    ax.axvline(0, color=MUTED, linewidth=1)
    for y, row in enumerate(rows):
        ax.plot([row["diff_low"], row["diff_high"]], [y, y], color=SERIES_COLORS[0], linewidth=2)
        ax.plot(row["diff"], y, "o", color=SERIES_COLORS[0], markersize=8)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(f"accuracy difference vs {reference} (same examples, 95% bootstrap)", color=MUTED, fontsize=9)
    _style(ax, "x")
    return _save(fig, path, "Paired effect on accuracy")


def plot_length_ecdf(generations: Sequence[Mapping[str, Any]], path: PathLike) -> Path:
    """Cumulative distribution of answer lengths, one panel per benchmark."""
    if not generations:
        raise ValueError("no generation to plot")
    benchmarks, configs = _unique(generations, "benchmark"), _unique(generations, "config")
    colors = series_colors(configs)
    fig, axes = _panels(len(benchmarks), height=3.6)
    for ax, benchmark in zip(axes, benchmarks):
        for config in configs:
            lengths = sorted(
                int(g["new_tokens"]) for g in generations if g["benchmark"] == benchmark and g["config"] == config
            )
            if lengths:
                share = [(i + 1) / len(lengths) for i in range(len(lengths))]
                ax.step([0, *lengths], [0.0, *share], where="post", color=colors[config], linewidth=2, label=config)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(left=0)
        ax.set_title(benchmark, color=TEXT, fontsize=10)
        ax.set_xlabel("new tokens", color=MUTED, fontsize=9)
        _style(ax, "both")
    axes[0].set_ylabel("share of answers at or below", color=MUTED, fontsize=9)
    handles = {label: h for ax in axes for h, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4, frameon=False, fontsize=9, labelcolor=TEXT)
    return _save(fig, path, "Answer length")


def plot_iteration_stats(records: Sequence[Mapping[str, Any]], path: PathLike) -> Path:
    """State norm and update size per loop iteration, averaged over the records.

    ``records`` are ``IterationStats`` fields plus a ``config`` label.
    """
    if not records:
        raise ValueError("no iteration statistics to plot")
    configs = _unique(records, "config")
    colors = series_colors(configs)
    fig, axes = _panels(2, height=3.6)
    panels = (("rms_out", "RMS of the state after the update"), ("update_rel", "relative update ||F(h)-h|| / ||h||"))
    last = max(int(r["iteration"]) for r in records)
    for ax, (key, label) in zip(axes, panels):
        top = 0.0
        for config in configs:
            values: dict[int, list[float]] = defaultdict(list)
            for record in records:
                if record["config"] == config and record.get(key) is not None:
                    values[int(record["iteration"])].append(float(record[key]))
            xs = sorted(values)
            means = [sum(values[x]) / len(values[x]) for x in xs]
            top = max([top, *means])
            ax.plot(xs, means, "o-", color=colors[config], linewidth=2, markersize=7, label=config)
        ax.set_xticks(range(1, last + 1))
        ax.set_xlim(0.7, last + 0.3)
        ax.set_ylim(0, 1.08 * top or 1.0)
        ax.set_title(label, color=TEXT, fontsize=10)
        ax.set_xlabel("loop iteration", color=MUTED, fontsize=9)
        _style(ax, "y")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, fontsize=9, labelcolor=TEXT)
    return _save(fig, path, "Activation norms across loop iterations")


def plot_cells(rows: Sequence[Mapping[str, Any]], path: PathLike, metric: str, title: str, unit: str) -> Path:
    """Speed metric against batch size: one panel per prompt length, one line per series."""
    if not rows:
        raise ValueError("no cell to plot")
    names = _unique(rows, "series")
    colors = series_colors(names)
    lengths = sorted({int(r["prompt_tokens"]) for r in rows})
    sizes = sorted({int(r["batch_size"]) for r in rows})
    fig, axes = _panels(len(lengths), height=3.8, width=3.6)
    values = [float(r[metric]) for r in rows if r.get(metric) is not None]
    top = 1.08 * max(values, default=0.0) or 1.0
    for ax, length in zip(axes, lengths):
        for name in names:
            points = sorted(
                (sizes.index(int(r["batch_size"])), float(r[metric]))
                for r in rows
                if r["series"] == name and r["prompt_tokens"] == length and r.get(metric) is not None
            )
            if points:
                ax.plot(*zip(*points), "o-", color=colors[name], linewidth=2, markersize=8,
                        markeredgecolor="white", label=name)
        ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
        ax.set_xlim(-0.3, len(sizes) - 0.7)
        ax.set_ylim(0, top)
        ax.set_title(f"{length} input tokens", color=TEXT, fontsize=10)
        ax.set_xlabel("batch size", color=MUTED, fontsize=9)
        _style(ax, "y")
    axes[0].set_ylabel(unit, color=MUTED, fontsize=9)
    handles = {label: h for ax in axes for h, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=2, frameon=False, fontsize=9,
               labelcolor=TEXT)
    return _save(fig, path, title)


def plot_step_phases(
    records: Sequence[Mapping[str, Any]], path: PathLike, phases: Mapping[str, str], title: str
) -> Path:
    """Stacked bars: seconds of each phase (``{key: label}``) per training step."""
    present = [key for key in phases if any(r.get(key) for r in records)]
    if not present:
        raise ValueError("no phase timing to plot")
    colors = series_colors(list(phases))  # by position in the full list: stable across runs
    fig = Figure(figsize=(min(14.0, max(6.5, 1.5 + 0.22 * len(records))), 4.0), layout="constrained")
    ax = fig.subplots()
    steps = [int(r["step"]) for r in records]
    bottom = [0.0] * len(records)
    for key in present:
        heights = [float(r.get(key) or 0.0) for r in records]
        ax.bar(steps, heights, bottom=bottom, width=0.7, color=colors[key], edgecolor="white", linewidth=1,
               label=phases[key])
        bottom = [b + h for b, h in zip(bottom, heights)]
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("step", color=MUTED, fontsize=9)
    ax.set_ylabel("seconds", color=MUTED, fontsize=9)
    _style(ax, "y")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, fontsize=9,
               labelcolor=TEXT)
    return _save(fig, path, title)


def plot_training_curves(
    records: Sequence[Mapping[str, Any]], path: PathLike, metrics: Mapping[str, str], title: str = "Training"
) -> Optional[Path]:
    """One small panel per metric present in ``records`` (``{key: panel title}``); None if none is."""
    present = [key for key in metrics if any(r.get(key) is not None for r in records)]
    if not present:
        return None
    columns = min(3, len(present))
    rows = -(-len(present) // columns)
    fig = Figure(figsize=(4.0 * columns, 0.5 + 2.4 * rows), layout="constrained")
    axes = list(fig.subplots(rows, columns, squeeze=False).flat)
    for ax, key in zip(axes, present):
        points = [(r["step"], float(r[key])) for r in records if r.get(key) is not None]
        ax.plot(*zip(*points), color=SERIES_COLORS[0], linewidth=2, marker="o" if len(points) < 15 else None, markersize=5)
        ax.set_title(metrics[key], color=TEXT, fontsize=10)
        ax.set_xlabel("step", color=MUTED, fontsize=9)
        _style(ax, "y")
    for ax in axes[len(present):]:
        ax.set_visible(False)
    return _save(fig, path, title)
