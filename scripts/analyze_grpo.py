"""CPU analysis of the GRPO runs (looped K=2 against the unmodified model) from ``logs/`` only.

    .venv/bin/python scripts/analyze_grpo.py   # writes logs/comparison/analyse-grpo.json + figures

Both runs drew the same 32 questions at each step, so every training comparison is paired by
question; benchmark comparisons are paired by item. Needs numpy and matplotlib only.
"""

from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looped_qwen.benchmarks import normalize_math  # noqa: E402

LOGS = ROOT / "logs"
OUT = LOGS / "comparison"
TRAIN = {"base": "2026-12-27_000937_grpo-baseline", "loop": "2026-12-26_234954_grpo-pilot-k2"}
BENCH = ["2026-12-26_215020_bench-sglang", "2026-12-27_005827_bench-grpo-looped", "2026-12-27_005827_bench-grpo-baseline"]
CONDS = ["base-0", "K2-0", "K3-0", "base-G", "K2-G"]  # 0: before GRPO, G: after
RNG = np.random.default_rng(0)
BLOCKS = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50)]


# --- helpers --------------------------------------------------------------------------------


def boot(values, resamples=10000):
    """Mean and 95% percentile bootstrap interval; rows are the independent units."""
    x = np.asarray(values, float)
    means = np.concatenate([x[RNG.integers(0, len(x), (1000, len(x)))].mean(1) for _ in range(resamples // 1000)])
    return [round(float(v), 4) for v in (x.mean(), *np.percentile(means, [2.5, 97.5]))]


def boot_two(late, early):
    """Difference of two independent means (different questions), 95% bootstrap interval."""
    a, b = np.asarray(late, float), np.asarray(early, float)
    d = [a[RNG.integers(0, len(a), len(a))].mean() - b[RNG.integers(0, len(b), len(b))].mean() for _ in range(5000)]
    return [round(float(v), 4) for v in (a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5]))]


NUM = r"\d[\d,]*(?:\.\d+)?|\.\d+"
EQUATION = re.compile(rf"(?<![\w.)/*+\-])((?:{NUM})(?:\s*[-+*/]\s*(?:{NUM}))+)\s*=\s*(-?(?:{NUM}))(?!\d|[.,]\d|\s*%|\s*[-+*/]\s*[\d(])")


def equations(text):
    """(number of checkable ``a op b [op c] = d`` equations, number that are false, 1% tolerance)."""
    t = re.sub(r"\\[()\[\]]", " ", text)  # LaTeX math delimiters, so that \(2 \times 3 = 6\) is checked
    t = re.sub(r"\\times|\\cdot|×", "*", t)
    t = re.sub(r"\\div|÷", "/", t).replace("−", "-").replace("$", "").replace("\\", "")
    total = wrong = 0
    for match in EQUATION.finditer(t):
        if t[:match.start()].rstrip()[-1:] in tuple("+-*/(="):  # tail of a longer expression
            continue
        left, right = match.groups()
        expr = left.replace(",", "")
        if not re.fullmatch(r"[\d.\s+*/-]+", expr) or re.search(r"\*\s*\*|/\s*/|(?<!\d)0\d", expr):
            continue
        try:
            value, stated = float(eval(expr, {"__builtins__": {}})), float(right.replace(",", ""))  # digits/operators only
        except (SyntaxError, ZeroDivisionError, ValueError, OverflowError):
            continue
        total += 1
        wrong += abs(value - stated) > max(0.011, 0.01 * abs(value))
    return total, wrong


def mcnemar(gained, lost):
    """Exact two-sided McNemar test (binomial on the discordant pairs)."""
    n, k = gained + lost, min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def trend(x, y):
    """Least-squares slope, its standard error and a normal-approximation p-value (n = 1 600)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    slope = (xc * (y - y.mean())).sum() / (xc ** 2).sum()
    resid = y - y.mean() - slope * xc
    se = math.sqrt((resid ** 2).sum() / (len(x) - 2) / (xc ** 2).sum())
    return slope, se, math.erfc(abs(slope / se) / math.sqrt(2))


def shingles(text, n=3):
    w = text.split()
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def failure(row):
    """Outcome of one rollout: correct, wrong number, no marker, several/unreadable markers."""
    if row["score"] > 0.5:
        return "correct"
    if row["score"] > 0.05:
        return "wrong number"
    return "no marker" if "####" not in row["output"] else "bad marker"


STYLE = {
    "latex": lambda t: "\\(" in t or "\\[" in t or "\\frac" in t or "\\times" in t,
    "markdown": lambda t: "**" in t or "\n- " in t or "\n---" in t,
    "algebra 'Let'": lambda t: bool(re.search(r"\bLet\b", t)),
    "no working": lambda t: len(t.split("####")[0].split()) < 5,
    "self-correction": lambda t: bool(re.search(r"\b(wait|re-?read|let'?s re|actually|hmm)\b", t, re.I)),
}


# --- training -------------------------------------------------------------------------------


def load_rollouts(run):
    rows = collections.defaultdict(list)
    with (LOGS / run / "generations.jsonl").open() as handle:
        for line in handle:
            d = json.loads(line)
            if d["phase"] == "rollouts":
                question = d["input"].split("Question: ")[-1].split("\n\nAnswer this last")[0].strip()
                rows[(d["step"], question)].append({"output": d["output"], "score": d["score"]})
    return rows


def group_stats(rows):
    """Per-question statistics over its 8 samples."""
    acc = np.array([r["score"] > 0.5 for r in rows], float)
    fmt = np.array([r["score"] > 0.05 for r in rows], float)
    words = np.array([len(r["output"].split()) for r in rows], float)
    sh = [shingles(r["output"]) for r in rows]
    pairs = [jaccard(sh[i], sh[j]) for i in range(len(rows)) for j in range(i)]
    finals = [m[-1].replace(",", "").rstrip(".") if (m := re.findall(rf"####\s*\$?\s?({NUM})", r["output"])) else None for r in rows]
    votes = collections.Counter(f for f in finals if f)
    majority = votes.most_common(1)[0][0] if votes else None
    winners = [a for f, a in zip(finals, acc) if f == majority and f is not None]
    eq = np.array([equations(r["output"]) for r in rows])
    fails = collections.Counter(failure(r) for r in rows)
    mixed = 0 < acc.mean() < 1
    return {
        "acc": acc.mean(), "format": fmt.mean(), "reward": (acc + 0.1 * fmt).mean(), "words": words.mean(),
        "similarity": np.mean(pairs), "answers": len(votes), "majority": float(max(winners, default=0)),
        "any": float(acc.max()), "eq": eq[:, 0].sum(), "eq_wrong": eq[:, 1].sum(),
        "flat": float(acc.std() == 0 and fmt.std() == 0), "format_only": float(acc.std() == 0 and fmt.std() > 0),
        "signal": float(mixed), "len_ratio": words[acc == 0].mean() / words[acc == 1].mean() if mixed else np.nan,
        "wrong": float((1 - acc).sum()), "wrong_with_eq_error": float(((acc == 0) & (eq[:, 1] > 0)).sum()),
        **{f"fail:{k}": fails[k] / len(rows) for k in ("correct", "wrong number", "no marker", "bad marker")},
        **{f"style:{k}": np.mean([f(r["output"]) for r in rows]) for k, f in STYLE.items()},
    }


def training(report):
    rolls = {k: load_rollouts(v) for k, v in TRAIN.items()}
    keys = sorted(rolls["base"])
    assert keys == sorted(rolls["loop"]) and len(keys) == 1600, "runs are not paired"
    G = {k: [group_stats(rolls[k][key]) for key in keys] for k in rolls}
    step = np.array([k[0] for k in keys])
    col = lambda k, name: np.array([g[name] for g in G[k]], float)  # noqa: E731
    names = [n for n in G["base"][0]]
    out = report["training"] = {"blocks": {}, "paired_loop_minus_base": {}, "last10_minus_first10": {}, "trend_per_10_steps": {}}
    for k in G:
        out["blocks"][k] = {
            n: [round(float(np.nanmean(col(k, n)[(step >= a) & (step <= b)])), 4) for a, b in BLOCKS] for n in names
        }
        out["blocks"][k]["equation error rate"] = [
            round(float(col(k, "eq_wrong")[m].sum() / col(k, "eq")[m].sum()), 4) for a, b in BLOCKS for m in [(step >= a) & (step <= b)]
        ]
        out["blocks"][k]["wrong answers with a false equation"] = [
            round(float(col(k, "wrong_with_eq_error")[m].sum() / col(k, "wrong")[m].sum()), 4) for a, b in BLOCKS for m in [(step >= a) & (step <= b)]
        ]
    masks = {"all": step > 0, **{f"{a}-{b}": (step >= a) & (step <= b) for a, b in BLOCKS}, "31-50": step >= 31}
    for n in ("acc", "format", "reward", "words", "similarity", "majority", "any", "signal"):
        diff = col("loop", n) - col("base", n)
        out["paired_loop_minus_base"][n] = {m: boot(diff[mask]) for m, mask in masks.items()}
        early, late = step <= 10, step >= 41
        out["last10_minus_first10"][n] = {
            **{k: boot_two(col(k, n)[late], col(k, n)[early]) for k in G}, "loop-base": boot_two(diff[late], diff[early])
        }
        out["trend_per_10_steps"][n] = {}
        for name, y in (("base", col("base", n)), ("loop", col("loop", n)), ("loop-base", diff)):
            slope, se, pvalue = trend(step, y)
            out["trend_per_10_steps"][n][name] = [round(10 * slope, 4), round(10 * 1.96 * se, 4), float(f"{pvalue:.2g}")]
    acc_step = {k: np.array([col(k, "acc")[step == s].mean() for s in range(1, 51)]) for k in G}
    q = np.corrcoef(col("base", "acc"), col("loop", "acc"))[0, 1]
    out["correlation_between_runs"] = {"step accuracy": float(np.corrcoef(acc_step["base"], acc_step["loop"])[0, 1]), "question accuracy": float(q)}
    # Detrended: what is left is question difficulty, common to both runs.
    t = np.arange(1, 51)
    res = {k: v - np.polyval(np.polyfit(t, v, 1), t) for k, v in acc_step.items()}
    out["correlation_between_runs"]["step accuracy, detrended"] = float(np.corrcoef(res["base"], res["loop"])[0, 1])
    out["accuracy among well-formed answers"] = {}
    for a, b in ((1, 10), (31, 50), (41, 50)):
        m = (step >= a) & (step <= b)
        out["accuracy among well-formed answers"][f"{a}-{b}"] = {k: round(float(col(k, "acc")[m].sum() / col(k, "format")[m].sum()), 4) for k in G}
        ok = m & (col("base", "format") > 0) & (col("loop", "format") > 0)
        ratio = {k: col(k, "acc")[ok] / col(k, "format")[ok] for k in G}
        out["accuracy among well-formed answers"][f"{a}-{b}"]["paired loop-base"] = boot(ratio["loop"] - ratio["base"])
    # Does a style pay? Styled against plain samples of the same question (normalised GRPO advantage).
    out["style"] = {"share by step": {}, "advantage styled - plain": {}}
    for name in ("latex", "markdown"):
        for k in G:
            share = col(k, f"style:{name}")
            out["style"]["share by step"][f"{name}, {k}"] = {s: round(float(share[step == s].mean()), 3) for s in (1, 2, 3, 5, 10, 15, 20, 30, 40, 50)}
            for a, b in ((1, 10), (11, 20), (21, 50)):
                gaps = []
                for key in keys:
                    if a <= key[0] <= b:
                        r = np.array([x["score"] for x in rolls[k][key]])
                        m = np.array([STYLE[name](x["output"]) for x in rolls[k][key]])
                        if m.any() and not m.all():
                            z = (r - r.mean()) / (r.std(ddof=1) + 1e-6)
                            gaps.append(z[m].mean() - z[~m].mean())
                out["style"]["advantage styled - plain"][f"{name}, {k}, {a}-{b}"] = {"questions": len(gaps), "mean": boot(gaps)}
        early = step <= 3
        out["style"][f"{name}, loop-base, steps 1-3"] = boot((col("loop", f"style:{name}") - col("base", f"style:{name}"))[early])
    metrics = {}
    for k, run in TRAIN.items():
        rows = [json.loads(line) for line in (LOGS / run / "metrics.jsonl").open()]
        rows = sorted((r for r in rows if r["step"] > 0), key=lambda r: r["step"])
        metrics[k] = {n: np.array([r[n] for r in rows], float) for n in (
            "critic/rewards/mean", "actor/entropy", "response_length/mean", "response_length/clip_ratio", "actor/grad_norm",
            "actor/ppo_kl", "actor/pg_clipfrac", "actor/pg_loss", "training/rollout_probs_diff_mean", "timing_s/step",
            "timing_s/gen", "timing_s/update_actor")}
    out["verl_metrics_blocks"] = {
        k: {n: [float(f"{v[a - 1:b].mean():.4g}") for a, b in BLOCKS] for n, v in m.items()} for k, m in metrics.items()
    }
    out["grad_norm_above_clip"] = {k: int((m["actor/grad_norm"] > 1).sum()) for k, m in metrics.items()}
    return step, G, col, metrics, acc_step


# --- benchmarks -----------------------------------------------------------------------------


def lenient_math(prediction, gold):
    """Repo rule plus unit suffixes, ``\\frac{a}b``, ``x = `` and numeric equality."""
    if prediction is None:
        return 0.0

    def clean(s):
        s = re.sub(r"\\text\s*\{[^{}]*\}", "", s, flags=re.S)
        s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s.replace("\\!", ""))
        s = re.sub(r"\\frac\{([^{}]*(?:\{[^{}]*\})?[^{}]*)\}\s*(\d)", r"\\frac{\1}{\2}", s)
        return normalize_math(s)

    def number(s):
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", s)
        try:
            return (-1 if m[1] else 1) * int(m[2]) / int(m[3]) if m else float(s)
        except (ValueError, ZeroDivisionError):
            return None

    a, b = clean(prediction), clean(gold)
    x, y = number(a), number(b)
    return float(a == b or (x is not None and y is not None and abs(x - y) < 1e-9))


def benchmarks(report):
    table = {}
    for run in BENCH:
        for line in (LOGS / run / "generations.jsonl").open():
            d = json.loads(line)
            cond = {"baseline-cache": "base", "L12-15_K2_a0.5": "K2", "L12-15_K3_a0.5": "K3"}[d["config"]]
            d["scores"]["lenient"] = lenient_math(d["prediction"], d["gold"]) if d["benchmark"] == "math" else d["scores"]["correct"]
            table[d["benchmark"], cond + ("-G" if "grpo" in run else "-0"), d["id"]] = d
    out = report["benchmarks"] = {}
    contrasts = {
        "loop effect, before": ("K2-0", "base-0"), "loop effect, after": ("K2-G", "base-G"),
        "GRPO effect, baseline": ("base-G", "base-0"), "GRPO effect, looped": ("K2-G", "K2-0"),
        "K3 against baseline": ("K3-0", "base-0"), "K3 against K2": ("K3-0", "K2-0"), "looped+GRPO against original": ("K2-G", "base-0"),
    }
    vectors = {}
    for b in ("gsm8k", "math", "hotpotqa"):
        ids = sorted({k[2] for k in table if k[0] == b})
        X = {c: [table[b, c, i] for i in ids] for c in CONDS}
        o = out[b] = {"conditions": {}, "contrasts": {}, "text": {}}
        S = {n: {c: np.array([d["scores"].get(n, np.nan) for d in X[c]], float) for c in CONDS} for n in ("correct", "lenient", "f1", "format")}
        vectors[b] = S
        for c in CONDS:
            eq = np.array([equations(d["text"]) for d in X[c]])
            bad = S["correct"][c] == 0
            o["conditions"][c] = {
                "correct": S["correct"][c].mean(), "lenient": S["lenient"][c].mean(), "f1": S["f1"][c].mean(), "format": S["format"][c].mean(),
                "correct if formatted": S["correct"][c][S["format"][c] == 1].mean(),
                "f1 if formatted": S["f1"][c][S["format"][c] == 1].mean(),
                "tokens": np.mean([d["new_tokens"] for d in X[c]]), "at token limit": sum(d["finish_reason"] == "length" for d in X[c]),
                "equations": int(eq[:, 0].sum()), "equation error rate": eq[:, 1].sum() / max(1, eq[:, 0].sum()),
                "wrong answers": int(bad.sum()), "wrong with a false equation": int((bad & (eq[:, 1] > 0)).sum()),
            }
        for name, (a, r) in contrasts.items():
            gained = int(((S["correct"][a] == 1) & (S["correct"][r] == 0)).sum())
            lost = int(((S["correct"][a] == 0) & (S["correct"][r] == 1)).sum())
            o["contrasts"][name] = {
                "gained": gained, "lost": lost, "diff": boot(S["correct"][a] - S["correct"][r]),
                "mcnemar_p": mcnemar(gained, lost),
                "lenient_diff": boot(S["lenient"][a] - S["lenient"][r]),
                "f1_diff": boot(S["f1"][a] - S["f1"][r]) if b == "hotpotqa" else None,
                "format_diff": boot(S["format"][a] - S["format"][r]),
            }
        did = (S["correct"]["K2-G"] - S["correct"]["K2-0"]) - (S["correct"]["base-G"] - S["correct"]["base-0"])
        o["interaction (GRPO gain looped - GRPO gain baseline)"] = boot(did)
        d = S["correct"]["K2-G"] - S["correct"]["base-G"]
        o["power, loop effect after"] = {
            "sd of paired difference": d.std(), "detectable at 80% power": 2.8 * d.std() / np.sqrt(len(d)), "n to detect 3 points": int((2.8 * d.std() / 0.03) ** 2),
        }
        broke = (S["correct"]["base-0"] == 1) & (S["correct"]["K2-0"] == 0)
        o["broken by the loop, before GRPO"] = {
            "n": int(broke.sum()), "still wrong in K2-G": int((S["correct"]["K2-G"][broke] == 0).sum()), "wrong in base-G": int((S["correct"]["base-G"][broke] == 0).sum()),
        }
        if b == "hotpotqa":
            tokens = np.array([d["prompt_tokens"] for d in X["base-0"]])
            long = tokens > np.median(tokens)
            o["empty answers by prompt length"] = {"median prompt tokens": float(np.median(tokens)), **{
                c: {"short": int((S["format"][c][~long] == 0).sum()), "long": int((S["format"][c][long] == 0).sum())} for c in CONDS}}
        o["power, loop effect after"]["discordant share"] = float((d != 0).mean())
        sh = {c: [shingles(x["text"].strip(), 1 if b == "hotpotqa" else 3) for x in X[c]] for c in CONDS}
        for a, r in (("K2-0", "base-0"), ("K2-G", "base-G"), ("base-G", "base-0"), ("K2-G", "K2-0"), ("K3-0", "base-0"), ("K2-G", "base-0")):
            o["text"][f"{a} / {r}"] = {
                "identical": np.mean([x["text"].strip() == y["text"].strip() for x, y in zip(X[a], X[r])]),
                "similarity": np.mean([jaccard(x, y) for x, y in zip(sh[a], sh[r])]),
                "same answer": np.mean([x["prediction"] == y["prediction"] for x, y in zip(X[a], X[r])]),
            }
        if b == "math":
            level = np.array([int(d["category"][-1]) for d in X["base-0"]])
            o["by level"] = {f"{lo}-{hi}": {"n": int(m.sum()), **{c: S["lenient"][c][m].mean() for c in CONDS}}
                             for lo, hi in ((1, 2), (3, 3), (4, 5)) for m in [(level >= lo) & (level <= hi)]}
        if b == "hotpotqa":
            kind = np.array([d["category"] for d in X["base-0"]])
            o["by type"] = {k: {"n": int((kind == k).sum()), **{c: S["correct"][c][kind == k].mean() for c in CONDS}} for k in sorted(set(kind))}
            o["empty answers"] = {c: [i for i, d in zip(ids, X[c]) if d["prediction"] is None] for c in CONDS}
            both = {c: S["format"][c] == 1 for c in CONDS}
            for a, r in (("K2-0", "base-0"), ("K2-G", "base-G"), ("K3-0", "base-0")):
                m = both[a] & both[r]
                o[f"both answered, {a} - {r}"] = {"n": int(m.sum()), "em": boot((S["correct"][a] - S["correct"][r])[m]), "f1": boot((S["f1"][a] - S["f1"][r])[m])}
    pooled = lambda a, r: np.concatenate([vectors[b]["correct"][a] - vectors[b]["correct"][r] for b in vectors])  # noqa: E731
    out["pooled (400 items)"] = {n: boot(pooled(*c)) for n, c in contrasts.items()}
    return table


# --- figures --------------------------------------------------------------------------------

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def figures(report, step, col, metrics, acc_step):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(1, 51)
    smooth = lambda v: np.array([v[max(0, i - 2):i + 3].mean() for i in range(50)])  # noqa: E731
    per_step = lambda n: {k: np.array([np.nanmean(col(k, n)[step == s]) for s in t]) for k in TRAIN}  # noqa: E731
    metric = lambda n: {k: metrics[k][n] for k in TRAIN}  # noqa: E731
    panels = [
        ("Exactitude des rollouts", acc_step), ("Taux de format valide", per_step("format")), ("Entropie (nats/token)", metric("actor/entropy")),
        ("Longueur moyenne (tokens)", metric("response_length/mean")), ("Part coupée à 384 tokens", metric("response_length/clip_ratio")),
        ("Norme du gradient (clip à 1)", metric("actor/grad_norm")), ("Similarité entre les 8 réponses", per_step("similarity")),
        ("Part de questions avec signal d'exactitude", per_step("signal")), ("Part de réponses en LaTeX", per_step("style:latex")),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9.2), sharex=True)
    for ax, (title, data) in zip(axes.flat, panels):
        style(ax, title)
        for k, color, label in (("base", BLUE, "témoin"), ("loop", ORANGE, "loopé K=2")):
            v = data[k]
            ax.plot(t, v, color=color, lw=0.8, alpha=0.3)
            ax.plot(t, smooth(v), color=color, lw=2, label=label)
    for ax in axes[-1]:
        ax.set_xlabel("step GRPO", fontsize=9, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("GRPO : mêmes questions à chaque step, moyenne mobile sur 5 steps", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "analyse-courbes.png", dpi=130)

    paired = report["training"]["paired_loop_minus_base"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    names = [f"{a}-{b}" for a, b in BLOCKS]
    for ax, (n, title, scale) in zip(axes, (("acc", "Exactitude (points)", 100), ("format", "Format valide (points)", 100), ("words", "Longueur (mots)", 1))):
        style(ax, title)
        v = np.array([paired[n][m] for m in names]) * scale
        ax.axhline(0, color="#c2c2c2", lw=1)
        ax.errorbar(range(5), v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=8, lw=2, color=ORANGE)
        ax.set_xticks(range(5), names)
        ax.set_xlabel("steps", fontsize=9, color=MUTED)
    fig.suptitle("Écart loopé − témoin, apparié par question (IC 95 %, 320 questions par bloc)", x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "analyse-ecart-apparie.png", dpi=130)

    rows = [("Effet du loop avant GRPO", "loop effect, before"), ("Effet du loop après GRPO", "loop effect, after"),
            ("Effet du GRPO, témoin", "GRPO effect, baseline"), ("Effet du GRPO, loopé", "GRPO effect, looped")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, sharex=True)
    for ax, (b, title) in zip(axes, (("gsm8k", "GSM8K (n=200)"), ("math", "MATH (n=100)"), ("hotpotqa", "HotpotQA, exact match (n=100)"))):
        style(ax, title)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.axvline(0, color="#c2c2c2", lw=1)
        for y, (_, key) in enumerate(rows):
            m, lo, hi = np.array(report["benchmarks"][b]["contrasts"][key]["diff"]) * 100
            ax.errorbar(m, -y, xerr=[[m - lo], [hi - m]], fmt="o", ms=8, lw=2, color=BLUE)
            ax.text(m, -y + 0.2, f"{m:+.1f}", ha="center", fontsize=9, color=INK)
        ax.set_ylim(-3.6, 0.7)
        ax.set_xlabel("points d'accuracy", fontsize=9, color=MUTED)
    axes[0].set_yticks([0, -1, -2, -3], [r[0] for r in rows])
    fig.suptitle("Benchmarks : différences appariées et IC 95 %", x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "analyse-benchmarks-apparies.png", dpi=130)


def main():
    report = {}
    step, _, col, metrics, acc_step = training(report)
    benchmarks(report)
    report["costs_usd"] = {
        p.parent.name: (c["actual_usd"] if c.get("actual_usd") is not None else c.get("ceiling_usd"))
        for p in sorted(LOGS.glob("*/cost.json")) for c in [json.loads(p.read_text())]
    }
    report["costs_usd"]["total"] = sum(v or 0 for v in report["costs_usd"].values())
    text = json.dumps(report, indent=1, ensure_ascii=False, default=float)
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text)
    (OUT / "analyse-grpo.json").write_text(text + "\n", encoding="utf-8")
    figures(report, step, col, metrics, acc_step)


if __name__ == "__main__":
    main()
