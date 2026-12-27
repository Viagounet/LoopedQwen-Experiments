# Bench CPU loopé vs baseline

Machine : VM 4 vCPU (partagés), ~6 Gio RAM. Modèle Qwen/Qwen3.5-2B-Base bf16, 1.88B params, chargement 4 s, prompt 128 tokens, 8 tokens générés, 4 threads.

| config | prefill tok/s | decode tok/s | RSS pic Gio |
|---|---|---|---|
| baseline-cache | 30.2 | 1.57 | 4.21 |
| loop-8-11-K2 | 30.5 | 0.23 | 4.21 |
| loop-8-11-K3 | 29.0 | 0.16 | 4.21 |

Le loopé HF n'a pas de cache (use_cache=False par construction) : chaque token recalcule toute la séquence. Le baseline utilise le KV cache. Le cache par itération n'existe que dans SGLang patché (GPU).
