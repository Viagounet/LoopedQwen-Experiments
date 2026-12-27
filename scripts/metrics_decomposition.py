"""Token / timing / memory decomposition of agentic runs, from existing logs only.

User requirement (2026-12-27): decomposed token counts (system prompt, user prompt,
tool calls by type, templating, reasoning, final answers), granular timing
(prefill/decode, per turn, per step phases) and memory (peak VRAM, RAM), for
benchmarks and training. Runs already launched cannot be re-instrumented, so this
recovers what the verl/SGLang logs contain and names what is missing:

- Train (verl): generations.jsonl holds the rendered prompt (``input``) and the whole
  decoded trajectory (``output``); metrics.jsonl holds per-step phase timings
  (gen / old_log_prob / update_actor / update_weights / save_checkpoint), lengths,
  turns, throughput and actor peak VRAM/RAM. Prefill vs decode inside ``gen`` and
  per-turn timing are NOT logged by verl: reported as missing.
- Eval (agent loop): generations.jsonl holds structured messages, searches,
  new_tokens and prompt_tokens per trajectory; metrics.jsonl holds per-turn
  generate/search seconds and host RAM peak. VRAM is not logged (SGLang cap only).

Token counts use the Qwen tokenizer when ``--tokenizer`` points at a
``tokenizer.json`` (needs the ``tokenizers`` package); otherwise a chars/4
estimate, labelled as such. Segment boundaries in decoded text are approximate:
special tokens are decoded to their literal form, so templating counts include
the role words and markup visible in the text.

Usage:
    python scripts/metrics_decomposition.py logs/<run> [logs/<run> ...] \
        --tokenizer /tmp/qwen-tokenizer.json --out logs/comparison
Writes <out>/metrics-decomposition.json, .md and one figure per run.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

Count = Callable[[str], int]


def make_counter(tokenizer_path: Optional[str]) -> tuple[Count, str]:
    if tokenizer_path:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tokenizer_path)
        return (lambda text: len(tok.encode(text).ids)), f"Qwen tokenizer ({tokenizer_path})"
    return (lambda text: round(len(text) / 4)), "chars/4 estimate (no tokenizer given)"


# --- segmentation of a decoded trajectory ---------------------------------------------------

_SEGMENTS = [
    ("think", re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)),
    # Eval outputs are cut at the stop string, so </tool_call> may be missing: end at </function>.
    ("tool_call_search", re.compile(r"<tool_call>\s*<function=search>.*?(?:</function>\s*(?:</tool_call>)?|\Z)", re.DOTALL)),
    ("tool_call_other", re.compile(r"<tool_call>.*?(?:</function>\s*(?:</tool_call>)?|</tool_call>|\Z)", re.DOTALL)),
    ("tool_response", re.compile(r"<tool_response>.*?(?:</tool_response>|\Z)", re.DOTALL)),
]
_FINAL = re.compile(r"(?im)^[^\S\n]*final answer\s*\**\s*:.*$")


def segment_output(text: str) -> dict[str, str]:
    """Split a decoded trajectory into think / tool calls / tool responses / final / other."""
    parts: dict[str, list[str]] = {}
    pos = 0
    while pos < len(text):
        best = None
        for name, pattern in _SEGMENTS:
            match = pattern.search(text, pos)
            if match and (best is None or match.start() < best[1].start()):
                best = (name, match)
        if best is None:
            parts.setdefault("other_assistant", []).append(text[pos:])
            break
        name, match = best
        if match.start() > pos:
            parts.setdefault("other_assistant", []).append(text[pos:match.start()])
        parts.setdefault(name, []).append(match.group())
        pos = match.end()
    # The final answer line lives inside other_assistant; pull the last one out.
    other = "".join(parts.get("other_assistant", []))
    finals = list(_FINAL.finditer(other))
    if finals:
        last = finals[-1]
        parts["final_answer"] = [last.group()]
        parts["other_assistant"] = [other[:last.start()] + other[last.end():]]
    return {k: "".join(v) for k, v in parts.items() if "".join(v).strip()}


def segment_prompt(text: str) -> dict[str, str]:
    """Rendered verl prompt: system+tools schema, user question, templating residue."""
    user = re.search(r"(?m)^user\n(.*?)\nassistant\n", text, re.DOTALL)
    if not user:
        return {"prompt_all": text}
    system = text[:user.start()]
    templating = text[user.start():user.start() + len("user\n")] + "\nassistant\n" + text[user.end():]
    return {"system_and_tools": system, "user_question": user.group(1), "templating": templating}


def _stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "total": 0.0, "n": 0}
    return {"mean": statistics.fmean(values), "total": float(sum(values)), "n": len(values)}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


# --- per-run extraction ---------------------------------------------------------------------


def decompose_train(run: Path, count: Count) -> dict[str, Any]:
    generations = [r for r in _read_jsonl(run / "generations.jsonl") if r.get("phase") == "rollouts"]
    # A restarted container appends a second copy of early steps: keep the last per (step, uid).
    dedup: dict[tuple, dict] = {}
    for row in generations:
        dedup[(row.get("step"), row.get("uid"))] = row
    generations = list(dedup.values())

    token_keys = ["system_and_tools", "user_question", "templating", "think", "tool_call_search",
                  "tool_call_other", "tool_response", "final_answer", "other_assistant"]
    per_key: dict[str, list[float]] = {k: [] for k in token_keys}
    searches, fake_responses = [], 0
    for row in generations:
        segments = {**segment_prompt(str(row.get("input", ""))), **segment_output(str(row.get("output", "")))}
        for key in token_keys:
            per_key[key].append(count(segments.get(key, "")))
        searches.append(str(row.get("output", "")).count("<function=search>"))
        fake_responses += str(row.get("output", "")).count('"passage')

    metrics = _read_jsonl(run / "metrics.jsonl")
    steps: dict[int, dict] = {}
    for row in metrics:
        if row.get("kind") == "grpo_step" and row.get("step"):
            steps[int(row["step"])] = row  # last wins after a restart
    phases = ["timing_s/gen", "timing_s/old_log_prob", "timing_s/adv", "timing_s/update_actor",
              "timing_s/update_weights", "timing_s/save_checkpoint", "timing_s/step"]
    timing = {p: _stats([float(s[p]) for s in steps.values() if s.get(p) is not None]) for p in phases}
    memory = {
        "actor_vram_allocated_gb_peak": max((float(s["actor/perf/max_memory_allocated_gb"])
                                             for s in steps.values()
                                             if s.get("actor/perf/max_memory_allocated_gb")), default=None),
        "actor_vram_reserved_gb_peak": max((float(s["actor/perf/max_memory_reserved_gb"])
                                            for s in steps.values()
                                            if s.get("actor/perf/max_memory_reserved_gb")), default=None),
        "actor_ram_gb_peak": max((float(s["actor/perf/cpu_memory_used_gb"]) for s in steps.values()
                                  if s.get("actor/perf/cpu_memory_used_gb")), default=None),
    }
    return {
        "run": run.name, "kind": "train", "trajectories": len(generations), "steps_logged": len(steps),
        "tokens_per_trajectory": {k: _stats(v) for k, v in per_key.items()},
        "searches_per_trajectory": _stats(searches),
        "hallucinated_tool_response_markers": fake_responses,
        "prompt_length_mean": _stats([float(s["prompt_length/mean"]) for s in steps.values()
                                      if s.get("prompt_length/mean")]),
        "response_length_mean": _stats([float(s["response_length/mean"]) for s in steps.values()
                                        if s.get("response_length/mean")]),
        "turns_mean": _stats([float(s["num_turns/mean"]) for s in steps.values() if s.get("num_turns/mean")]),
        "throughput_tokens_s": _stats([float(s["perf/throughput"]) for s in steps.values()
                                       if s.get("perf/throughput")]),
        "timing_s_per_step": timing, "memory": memory,
        "missing": ["prefill vs decode split inside rollout generation (verl logs gen as one phase)",
                    "per-turn timing in training rollouts",
                    "SGLang rollout VRAM peak (only the gpu_memory_utilization cap and actor peaks are logged)",
                    "search tool latency inside gen (included, not separated)"],
    }


def decompose_eval(run: Path, count: Count) -> dict[str, Any]:
    generations = _read_jsonl(run / "generations.jsonl")
    token_keys = ["system_prompt", "user_question", "tool_call_search", "tool_response_snippets",
                  "final_answer", "other_assistant"]
    per_key: dict[str, list[float]] = {k: [] for k in token_keys}
    for row in generations:
        messages = row.get("messages") or []
        system = next((str(m.get("content", "")) for m in messages if m.get("role") == "system"), "")
        user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
        snippets = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
        segments = segment_output(str(row.get("text", "")))
        values = {
            "system_prompt": count(system), "user_question": count(user),
            "tool_call_search": count(segments.get("tool_call_search", "")),
            "tool_response_snippets": count(snippets),
            "final_answer": count(segments.get("final_answer", "")),
            "other_assistant": count(segments.get("other_assistant", "") + segments.get("think", "")),
        }
        for key in token_keys:
            per_key[key].append(values[key])
    metrics = _read_jsonl(run / "metrics.jsonl")
    turns = [r for r in metrics if r.get("kind") == "turn"]
    host = [r for r in metrics if r.get("kind") == "host_memory"]
    phases = [r for r in metrics if r.get("kind") == "timing"]
    return {
        "run": run.name, "kind": "eval", "trajectories": len(generations),
        "tokens_per_trajectory": {k: _stats(v) for k, v in per_key.items()},
        "new_tokens": _stats([float(r["new_tokens"]) for r in generations if r.get("new_tokens") is not None]),
        "prompt_tokens_last_turn": _stats([float(r["prompt_tokens"]) for r in generations
                                           if r.get("prompt_tokens") is not None]),
        "searches_per_trajectory": _stats([float(r["n_searches"]) for r in generations
                                           if r.get("n_searches") is not None]),
        "turn_timing_s": {
            "generate_total": sum(float(r.get("generate_seconds") or 0) for r in turns),
            "search_total": sum(float(r.get("search_seconds") or 0) for r in turns),
            "turns": len(turns),
        },
        "phase_timing_s": {str(r.get("phase")): float(r.get("seconds") or 0) for r in phases},
        "memory": {"host_ram_peak_gib": host[-1] if host else None},
        "missing": ["prefill vs decode split (SGLang batch generation timed as one block per turn)",
                    "VRAM peak during eval (only the engine memory cap is known)",
                    "templating tokens are inside prompt_tokens, not separated per message"],
    }


def decompose(run: Path, count: Count) -> dict[str, Any]:
    generations = _read_jsonl(run / "generations.jsonl")
    if any(r.get("phase") == "rollouts" for r in generations):
        return decompose_train(run, count)
    return decompose_eval(run, count)


# --- report ---------------------------------------------------------------------------------


def plot_run(result: Mapping[str, Any], path: Path) -> None:
    from matplotlib.figure import Figure

    tokens = result["tokens_per_trajectory"]
    labels = [k for k, v in tokens.items() if v["mean"] > 0.5]
    fig = Figure(figsize=(7.5, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.barh(labels, [tokens[k]["mean"] for k in labels], color="#257de0")
    for i, k in enumerate(labels):
        ax.annotate(f"{tokens[k]['mean']:.0f}", (tokens[k]["mean"], i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.set_xlabel("mean tokens per trajectory")
    ax.set_title(f"{result['run']} ({result['kind']}, n={result['trajectories']})", fontsize=10)
    ax.invert_yaxis()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=150, facecolor="white")


def markdown(results: Sequence[Mapping[str, Any]], counter_name: str) -> str:
    lines = ["# Décomposition tokens / temps / mémoire", "", f"Comptage : {counter_name}.", ""]
    for r in results:
        lines += [f"## {r['run']} ({r['kind']}, {r['trajectories']} trajectoires)", "",
                  "| segment | tokens/trajectoire (moy.) | total |", "|---|---|---|"]
        for key, value in r["tokens_per_trajectory"].items():
            lines.append(f"| {key} | {value['mean']:.1f} | {value['total']:.0f} |")
        lines += ["", f"Recherches/trajectoire : {r['searches_per_trajectory']['mean']:.2f}."]
        if r["kind"] == "train":
            lines += ["", "| phase (s/step, moy.) | valeur |", "|---|---|"]
            for key, value in r["timing_s_per_step"].items():
                if value["n"]:
                    lines.append(f"| {key} | {value['mean']:.2f} |")
            lines += ["", f"Mémoire pic : VRAM actor allouée {r['memory']['actor_vram_allocated_gb_peak']} Go, "
                          f"réservée {r['memory']['actor_vram_reserved_gb_peak']} Go, "
                          f"RAM actor {r['memory']['actor_ram_gb_peak']} Go.",
                      f"Throughput moyen : {r['throughput_tokens_s']['mean']:.0f} tokens/s."]
        else:
            lines += ["", f"Temps génération total {r['turn_timing_s']['generate_total']:.1f} s, "
                          f"recherche {r['turn_timing_s']['search_total']:.2f} s, "
                          f"{r['turn_timing_s']['turns']} tours.",
                      f"Phases : {r['phase_timing_s']}.",
                      f"RAM hôte pic : {r['memory']['host_ram_peak_gib']}."]
        lines += ["", "Non récupérable des logs existants :"] + [f"- {m}" for m in r["missing"]] + [""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run directories under logs/")
    parser.add_argument("--tokenizer", default=None, help="path to tokenizer.json")
    parser.add_argument("--out", default="logs/comparison")
    args = parser.parse_args()
    count, counter_name = make_counter(args.tokenizer)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = [decompose(Path(run), count) for run in args.runs]
    (out / "metrics-decomposition.json").write_text(
        json.dumps({"counter": counter_name, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "metrics-decomposition.md").write_text(markdown(results, counter_name), encoding="utf-8")
    for result in results:
        plot_run(result, out / f"tokens-{result['run']}.png")
    print(markdown(results, counter_name))


if __name__ == "__main__":
    main()
