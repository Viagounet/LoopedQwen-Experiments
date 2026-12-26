# LoopedQwen-Experiments

Transformer **Qwen3.5-2B** en *looped transformer* (profondeur récurrente) en réappliquant
un bloc de couches existant plusieurs fois — **premier test sans entraînement**.

> **État : prototype, non entraîné.** Le code exécute un forward bouclé sur le modèle
> d'origine et mesure la perplexité. Testé uniquement sur un faux modèle miniature (CPU) ;
> pas encore exécuté sur le vrai Qwen3.5-2B.

## Idée

Qwen3.5-2B a 24 couches texte = 6 × (3 × Gated DeltaNet + 1 × Gated Attention). On boucle un
motif complet de 4 couches (par défaut 12–15, ou 8–11) `K` fois avec une mise à jour
amortie :

```
h <- h + alpha * (F(h) - h)        # F = un passage dans les 4 couches de la fenêtre
```

* `K = 1, alpha = 1` redonne exactement le modèle d'origine (invariant testé, bit à bit).
* `alpha` peut être un scalaire ou un tuple par itération, p. ex. `(1.0, 0.5, 0.5)`.
* Phase 1 en `use_cache=False` : chaque itération recalcule l'état récurrent DeltaNet
  depuis zéro sur la séquence, donc **états séparés par itération par construction**.

Détails, justification et risques : [`docs/design.md`](docs/design.md).

## Utilisation

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from looped_qwen import LoopConfig, LoopedQwen

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B-Base")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B-Base", dtype=torch.bfloat16, device_map="auto")
looped = LoopedQwen(model, LoopConfig(start_layer=12, num_layers=4, iterations=2, alpha=0.5))

ids = tok("The capital of France is", return_tensors="pt").input_ids.to(model.device)
with torch.inference_mode():
    out = looped(ids)              # out.logits, out.hidden_states, out.stats (norme / mise à jour par itération)
    base = looped(ids, baseline=True)
```

Le wrapper réutilise les modules du modèle chargé (embeddings, couches, norme finale,
`lm_head`) sans copier de poids ; il remplace temporairement les couches de la fenêtre par
des proxies le temps d'un appel, puis restaure le modèle.

## Installation

```bash
pip install -e ".[dev]"          # torch, transformers, accelerate, pytest
pip install -e ".[dev,fast]"     # + kernels flash-linear-attention (optionnel, GPU)
```

Il faut une version de `transformers` qui inclut la famille `qwen3_5`.

## Tests

```bash
pytest
```

Les tests utilisent un faux modèle miniature (`tests/fake_qwen.py`) qui imite la structure
HF : CPU uniquement, aucun téléchargement, `transformers` non requis. Ils couvrent :
l'invariant `K=1, alpha=1` (fp32 et bf16, sorties tensor et tuple, chemins
`ForCausalLM` et `ForConditionalGeneration`), la mise à jour amortie contre une
implémentation de référence indépendante, alpha par itération, le nombre d'appels des
couches bouclées vs non bouclées, les masques par type de couche à chaque itération,
l'absence de cache, la restauration du modèle, la validation de config et les erreurs de
structure, et le pipeline d'éval de bout en bout.

## Évaluation de perplexité

Local (GPU recommandé) :

```bash
python scripts/eval_perplexity.py                         # texte intégré, grille par défaut
python scripts/eval_perplexity.py --text-file corpus.txt --max-length 1024 --max-chunks 8 \
    --windows 8-11 12-15 --iterations 1 2 3 --alphas 0.3 0.5 0.7 1.0 --output results/ppl.json
```

Sur Modal (L4 par défaut, ou A10G ; timeout explicite, pas de retry, poids en cache dans un
Volume) :

```bash
pip install modal && modal setup
modal run scripts/modal_eval.py --gpu L4 --text-file corpus.txt --timeout-minutes 30
```

Sortie : tableau (perplexité, ratio vs baseline, RMS et amplitude de mise à jour à la
dernière itération) + JSON complet. Le rapport inclut `parity_max_abs_diff` : écart max
entre baseline et `K=1, alpha=1` sur le vrai modèle, attendu à 0 — à vérifier en premier.

## Limites

* Aucun entraînement : on s'attend à une dégradation de perplexité ; le but est d'en mesurer
  l'ampleur selon fenêtre / K / alpha.
* Pas de cache ni de génération incrémentale (refusés explicitement) : forward pleine
  séquence seulement.
* Le texte intégré est court : perplexité bruitée. Utiliser un vrai corpus pour conclure.
* Le mécanisme dépend de la structure interne de transformers (boucle sur
  `text_model.layers`) ; il est protégé par des erreurs explicites et le contrôle de parité,
  mais n'a pas encore été vérifié sur le vrai modèle.
* Texte seulement (pas d'entrées image/vidéo).
* vLLM / SGLang ne supportent pas l'architecture modifiée.

## Feuille de route

1. **Phase 1 (en cours)** — grille sans entraînement, perplexité + diagnostics de norme,
   puis benchmarks de log-vraisemblance sur les meilleures configurations.
2. **Phase 2** — cache par (couche, itération) pour DeltaNet (états récurrent + conv) et
   attention (KV), génération incrémentale validée contre le forward de la phase 1.
3. **Phase 3** — continued pretraining du modèle bouclé avec réinjection de l'entrée
   (scalaire/porte appris, à la Huginn/Ouro), alpha appris, adaptateurs par itération.

## Structure

```
src/looped_qwen/
  config.py      LoopConfig (fenêtre, K, alpha scalaire ou par itération, alignement motif)
  hf_parts.py    localisation défensive du modèle texte / layers / lm_head
  looped.py      LoopedQwen : forward bouclé (proxies temporaires, mise à jour amortie, stats)
  eval.py        perplexité par blocs, parité, grille (partagé local / Modal)
  grid.py        construction de la grille + tableau (sans torch, utilisé côté client Modal)
scripts/
  eval_perplexity.py   éval locale (argparse)
  modal_eval.py        même éval sur Modal
tests/                 faux modèle miniature + tests pytest (CPU)
docs/design.md         justification, risques, plan
```
