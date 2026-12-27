"""CPU inference benchmark: looped vs baseline Qwen3.5-2B (real measurements).

Measures, on this machine, bf16 weights:
- prefill time for a fixed prompt (baseline with cache path, looped K=2/K=3 no-cache)
- decode tok/s: baseline uses KV cache (generate), looped recomputes the full
  sequence per token (use_cache=False by construction in the HF wrapper) —
  that asymmetry is the point of the measurement, it is reported as such.
- peak RSS.

Usage: python scripts/bench_cpu.py [--new-tokens 16] [--prompt-tokens 128]
Writes logs/<date>_bench-cpu/{config,metrics,notes} + figures/cpu.png
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_qwen import LoopConfig, LoopedQwen

MODEL = "Qwen/Qwen3.5-2B-Base"
PROMPT = ("The history of the steam engine begins in the first century AD, but it was only "
          "in the eighteenth century that engineers turned it into a practical machine. ")


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-tokens", type=int, default=16)
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--int8", action="store_true", help="dynamic int8 quantization of Linear layers")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(MODEL)
    text = PROMPT * 20
    ids = tok(text, return_tensors="pt").input_ids[:, : args.prompt_tokens]
    print(f"prompt tokens: {ids.shape[1]}, threads: {args.threads}")

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    if args.int8:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {n_params/1e9:.2f}B params in {load_s:.1f}s, RSS {rss_gib():.2f} GiB")

    results = {"model": MODEL, "params_b": n_params / 1e9, "load_s": load_s,
               "prompt_tokens": int(ids.shape[1]), "new_tokens": args.new_tokens,
               "threads": args.threads, "configs": {}}

    # Warmup (first forward pays lazy init), then baseline prefill + cached decode.
    with torch.inference_mode():
        model(ids[:, :8], use_cache=True)
        import statistics
        ts=[]
        for _ in range(3):
            t0 = time.time(); out = model(ids, use_cache=True); ts.append(time.time()-t0)
        prefill = statistics.median(ts)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        t0 = time.time()
        for _ in range(args.new_tokens):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        gen = time.time() - t0
    results["configs"]["baseline-cache"] = {
        "prefill_s": prefill, "prefill_tok_s": ids.shape[1] / prefill,
        "decode_tok_s": args.new_tokens / gen, "gen_s": gen, "rss_gib": rss_gib()}
    print("baseline-cache", results["configs"]["baseline-cache"])

    # Looped K=2, K=3 (window 8-11, alpha 0.5): no cache, full recompute per token.
    for k in (2, 3):
        looped = LoopedQwen(model, LoopConfig(start_layer=8, num_layers=4, iterations=k, alpha=0.5))
        with torch.inference_mode():
            import statistics
            ts=[]
            for _ in range(3):
                t0 = time.time(); looped(ids); ts.append(time.time()-t0)
            prefill = statistics.median(ts)
            cur = ids.clone(); t0 = time.time()
            for _ in range(args.new_tokens):
                logits = looped(cur).logits[:, -1]
                cur = torch.cat([cur, logits.argmax(-1, keepdim=True)], dim=1)
            gen = time.time() - t0
        results["configs"][f"loop-8-11-K{k}"] = {
            "prefill_s": prefill, "prefill_tok_s": ids.shape[1] / prefill,
            "decode_tok_s": args.new_tokens / gen, "gen_s": gen, "rss_gib": rss_gib()}
        print(f"loop-8-11-K{k}", results["configs"][f"loop-8-11-K{k}"])

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run = Path("logs") / f"{stamp}_bench-cpu"
    (run / "figures").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {"model": MODEL, "dtype": "int8-dynamic" if args.int8 else "bfloat16", "window": "8-11", "alpha": 0.5,
         "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens,
         "threads": args.threads}, indent=1))
    (run / "metrics.jsonl").write_text(json.dumps(results) + "\n")
    lines = ["# Bench CPU loopé vs baseline", "",
             f"Machine : VM 4 vCPU (partagés), ~6 Gio RAM. Modèle {MODEL} bf16, "
             f"{results['params_b']:.2f}B params, chargement {load_s:.0f} s, "
             f"prompt {args.prompt_tokens} tokens, {args.new_tokens} tokens générés, "
             f"{args.threads} threads.", "",
             "| config | prefill tok/s | decode tok/s | RSS pic Gio |",
             "|---|---|---|---|"]
    for name, c in results["configs"].items():
        lines.append(f"| {name} | {c['prefill_tok_s']:.1f} | {c['decode_tok_s']:.2f} | {c['rss_gib']:.2f} |")
    lines += ["", "Le loopé HF n'a pas de cache (use_cache=False par construction) : "
              "chaque token recalcule toute la séquence. Le baseline utilise le KV cache. "
              "Le cache par itération n'existe que dans SGLang patché (GPU)."]
    (run / "notes.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results["configs"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].bar(names, [results["configs"][n]["prefill_tok_s"] for n in names], color="#2563eb")
    axes[0].set_ylabel("tok/s"); axes[0].set_title("Prefill CPU (128 tokens)")
    axes[1].bar(names, [results["configs"][n]["decode_tok_s"] for n in names], color="#dc2626")
    axes[1].set_ylabel("tok/s"); axes[1].set_title("Decode CPU (loopé = sans cache)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(run / "figures" / "cpu.png", dpi=150)
    print("run:", run)


if __name__ == "__main__":
    main()
