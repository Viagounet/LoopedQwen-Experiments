# LoopedQwen-Experiments

Transformer **Qwen3.5-2B** en *looped transformer* (profondeur récurrente) en réappliquant
un bloc de couches existant plusieurs fois — **premier test sans entraînement**.

> **État au 2026-12-26 au soir : parité GPU et vitesse validées, benchmarks en cours.**
> SGLang patché contre HF : écarts moyens de logits ≈ 0,011/0,004 (baseline et K=2, α=0,5).
> Génération SGLang batch 32 : 543 tok/s baseline, 469 K=2 (−14 %), 419 K=3 (−23 %).
> GRPO verl + SGLang écrit, pas encore lancé. Synthèse : [`LESSONS.md`](LESSONS.md),
> chronologie : [`docs/journal.md`](docs/journal.md), détail : `logs/<run>/`.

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

Documentation :

* [`LESSONS.md`](LESSONS.md) : grandes leçons, synthèse unique ;
* [`docs/journal.md`](docs/journal.md) : chronologie du projet ;
* [`docs/design.md`](docs/design.md) : choix de design et risques de la boucle ;
* [`docs/benchmarks_grpo.md`](docs/benchmarks_grpo.md) : protocole, tailles, coûts, commandes ;
* [`docs/verl_sglang.md`](docs/verl_sglang.md) : patch SGLang, plugin verl, étapes de validation ;
* [`docs/browsecomp-agentique.md`](docs/browsecomp-agentique.md) : agent BM25 et GRPO sur BrowseComp-Plus ;
* [`docs/hotpotqa-agentique.md`](docs/hotpotqa-agentique.md) : GRPO LoRA agentique sur HotpotQA, loopé contre témoin.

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
pip install -e ".[dev]"          # torch, transformers, accelerate, pytest, matplotlib
pip install -e ".[bench]"        # + datasets et matplotlib, pour les benchmarks
pip install -e ".[dev,fast]"     # + kernels flash-linear-attention (optionnel, GPU)
```

Il faut une version de `transformers` qui inclut la famille `qwen3_5`.

## Tests

```bash
pytest
```

CPU uniquement, faux modèle miniature (`tests/fake_qwen.py`), `transformers` non requis. Deux
tests lisent les clones de SGLang et de verl dans `.vendor_src/` et sont sautés s'ils manquent.

Benchmarks, vitesse et GRPO : extraction et scores, générateurs contre une implémentation de
référence, logs et figures, checkpoint déroulé égal à la boucle (K=2, alpha=1), liaison des
poids, application du patch SGLang, clés de config verl, import des logs verl, garde-fou de
budget, scripts Modal avec un faux module `modal`.

Boucle :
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

Le résultat va dans `logs/<date>_perplexity/`.

## Benchmarks, vitesse et GRPO

```bash
python scripts/estimate_costs.py                          # campagne prévue et coûts, gratuit
python scripts/run_benchmarks.py --help                   # GSM8K, MATH, HotpotQA (GPU local)
python scripts/bench_speed.py --help                      # inférence et entraînement (GPU local)
modal run scripts/modal_benchmarks.py::parity             # SGLang patché contre HF : à faire d'abord
modal run scripts/modal_verl_grpo.py                      # GRPO, 2 steps
python scripts/recover_run.py <run>                       # rapatrie un run du volume, même annulé
```

Chaque lancement Modal vérifie le budget (25 $ par défaut) et écrit dans `logs/<run>/`. Les
commandes complètes sont dans [`docs/benchmarks_grpo.md`](docs/benchmarks_grpo.md).

## Limites

* Aucun entraînement : on s'attend à une dégradation de perplexité ; le but est d'en mesurer
  l'ampleur selon fenêtre / K / alpha.
* Sous HF, la boucle n'a pas de cache : chaque nouveau token recalcule toute la séquence.
  Le cache n'existe que dans SGLang patché.
* Le texte intégré est court : perplexité bruitée. Utiliser un vrai corpus pour conclure.
* Le mécanisme dépend de la structure interne de transformers (boucle sur
  `text_model.layers`) ; il est protégé par des erreurs explicites et le contrôle de parité,
  mais n'a pas encore été vérifié sur le vrai modèle.
* Texte seulement (pas d'entrées image/vidéo).
* Le patch vise SGLang v1.0.0 uniquement et n'a pas encore tourné sur GPU. vLLM n'est pas
  supporté.

## Feuille de route

1. **Phase 1** — code prêt. À lancer : parité K=1 sur le vrai modèle, grille de perplexité.
2. **Phase 2** — cache par (couche, itération) : patch SGLang écrit. À lancer : parité contre
   HF, vitesse, puis GSM8K / MATH / HotpotQA.
3. **Phase 2 bis** — GRPO sur GSM8K : config et scripts écrits. À lancer : 2 steps, puis
   pilote de 50 steps, K=2 contre modèle d'origine.
4. **Phase 3** — continued pretraining du modèle bouclé avec réinjection de l'entrée
   (scalaire/porte appris, à la Huginn/Ouro), alpha appris, adaptateurs par itération.

## Structure

```
src/looped_qwen/
  config.py      LoopConfig (fenêtre, K, alpha scalaire ou par itération, alignement motif)
  hf_parts.py    localisation défensive du modèle texte / layers / lm_head
  looped.py      LoopedQwen : forward bouclé (proxies temporaires, mise à jour amortie, stats)
  eval.py        perplexité par blocs, parité, grille (partagé local / Modal)
  grid.py        construction de la grille + tableau (sans torch, utilisé côté client Modal)
  benchmarks.py  prompts, extraction, scores, statistiques
  generate.py    génération HF sans cache (boucle) et avec cache (baseline)
  bench_plan.py, bench_runner.py   description, exécution et rapport d'un benchmark
  sglang_backend.py, parity.py     moteur SGLang et contrôle contre HF
  speed.py       protocole de vitesse
  verl_plugin.py, verl_external.py boucle dans l'acteur verl
  verl_run.py, grpo.py             commande, données, import des logs ; reward
  unroll.py, tying.py              checkpoint déroulé (alpha = 1) et liaison des copies
  costs.py, campaign.py, modal_common.py, versions.py   coûts, plan, image Modal, versions
  logging_utils.py, figures.py     logs/<run>/ et graphiques
  volume_run.py, recover.py        logs sur le volume Modal pendant le run, et leur récupération
configs/verl_grpo_gsm8k.yaml       GRPO (surcharge de la config verl)
patches/                           patch SGLang v1.0.0
scripts/
  eval_perplexity.py, run_benchmarks.py, bench_speed.py        exécution locale
  modal_eval.py, modal_benchmarks.py, modal_verl_grpo.py       exécution sur Modal
  modal_hotpotqa_grpo.py, modal_hotpotqa.py, analyze_hotpotqa.py   HotpotQA agentique
  make_unrolled_checkpoint.py, estimate_costs.py, recover_run.py   outils
tests/                 faux modèles + tests pytest (CPU)
docs/                  design, protocole et coûts, SGLang / verl
```

Note sur le contenu Git : les figures PNG (`logs/**/figures/`, `logs/comparison/`)
et les `generations.jsonl` volumineux ne sont pas versionnés (push par connecteur
limité au texte UTF-8) ; les figures sont régénérables depuis les `metrics.jsonl`
versionnés. Les générations BrowseComp-Plus sont en outre exclues car elles
contiennent les questions/réponses déchiffrées d'un dataset obfusqué avec canary.
