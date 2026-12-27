# Looped Qwen3.5 dans llama.cpp

Inférence CPU du Qwen3.5-2B-Base en *looped transformer* : la fenêtre de
couches 8–11 (3× Gated DeltaNet + 1× Gated Attention) est réappliquée K fois,
avec mise à jour amortie après chaque passage :

```
h <- h + alpha * (F(h) - h)     alpha = 0,5 par défaut, appliqué dès la 1re passe
```

Chaque passe supplémentaire a son propre état KV et DeltaNet : des couches
virtuelles sont ajoutées après les couches physiques, poids partagés
(`layer_reuse`), état séparé par slot virtuel. C'est ce qui manquait au
wrapper Hugging Face, qui recalculait toute la séquence à chaque token
(decode loopé 0,23 tok/s en K=2 contre 1,57 baseline caché, bf16).

Base : llama.cpp officiel, commit `fd36a77cf9f29abaabf0ab43dbd0667110077e15`
(2026-12-27), licence MIT. Architecture Qwen3.5 déjà supportée en amont
(`LLM_ARCH_QWEN35`, Gated DeltaNet). Le patch est dans
`patches/llama-cpp-qwen35-loop.patch` (à appliquer sur ce commit) ; le clone
modifié est dans `llama.cpp/` (non versionné).

## Configuration

Variables d'environnement, lues au chargement du modèle (Qwen3.5 dense
uniquement) :

| Variable | Défaut | Rôle |
|---|---|---|
| `LLAMA_LOOP_K` | 1 | nombre de passes sur la fenêtre (1 = modèle d'origine) |
| `LLAMA_LOOP_START` | 8 | première couche de la fenêtre |
| `LLAMA_LOOP_END` | 12 | couche après la fenêtre |
| `LLAMA_LOOP_ALPHA` | 0.5 | amortissement, dans (0, 1] |

Sans `LLAMA_LOOP_K` (ou K=1), le comportement est celui de llama.cpp
d'origine : parité vérifiée en perplexité, sortie identique au bit près sur
le texte de test.

## Build et modèle

```sh
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j4 --target llama-cli llama-bench llama-quantize

# conversion depuis le snapshot HF local (Qwen/Qwen3.5-2B-Base)
PYTHONPATH=llama.cpp/gguf-py python llama.cpp/convert_hf_to_gguf.py \
    <snapshot-hf> --outfile qwen3.5-2b-base-bf16.gguf --outtype bf16
./llama.cpp/build/bin/llama-quantize qwen3.5-2b-base-bf16.gguf \
    qwen3.5-2b-base-q4_k_m.gguf Q4_K_M
./llama.cpp/build/bin/llama-quantize qwen3.5-2b-base-bf16.gguf \
    qwen3.5-2b-base-q8_0.gguf Q8_0
```

## Usage

```sh
LLAMA_LOOP_K=2 ./llama.cpp/build/bin/llama-cli \
    -m qwen3.5-2b-base-q4_k_m.gguf -p "Question: ..." -n 128 --temp 0 \
    --single-turn --simple-io

LLAMA_LOOP_K=3 LLAMA_LOOP_ALPHA=0.5 ./llama.cpp/build/bin/llama-bench \
    -m qwen3.5-2b-base-q4_k_m.gguf -p 128 -n 64 -t 4
```

## Mesures

Voir `results/` et le graphique `results/bench-cpu-llama.png`.
VM partagée 4 vCPU (~1,5 CPU effectif), mesures bruitées : les écarts
relatifs K=1/2/3 sont le signal, pas les valeurs absolues. Sur un Mac ou un
PC dédié, attendre nettement mieux.

## Limites

- Qwen3.5 dense seulement (pas le MoE), fenêtre alignée sur le motif de 4
  couches recommandée.
- Alpha scalaire identique à chaque passe (pas de tuple par passe).
- L'état des couches virtuelles augmente la mémoire KV/DeltaNet de
  (K-1) × 4 couches.
- Aucune validation qualité au-delà de la cohérence de génération et de la
  parité K=1 ; les scores benchmarks restent ceux mesurés sur GPU.
