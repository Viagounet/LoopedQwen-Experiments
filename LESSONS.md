# LoopedQwen — grandes leçons

Fichier unique et synthétique : seuls les retours les plus importants y sont
consignés. Le détail de chaque expérience vit dans `logs/<run>/`
(config, métriques, générations, figures matplotlib, coûts).

## État au 2026-12-26

- Projet lancé : adapter Qwen3.5-2B (hybride 24 couches =
  6 × [3 × Gated DeltaNet + 1 × Gated Attention]) en Looped Transformer.
- Plan : (1) wrapper loopé sans entraînement, motif de 4 couches,
  K = 2–3, damped update α ≈ 0,5 ; (2) benchmarks baseline vs loopé
  (GSM8K, MATH, HotpotQA, BrowseComp-Plus en stretch) ;
  (3) GRPO pilote sur le modèle loopé.
- Budget Modal : 50 $ max au total, coûts loggés à chaque run.
- Aucun résultat mesuré pour l'instant.

## Leçons

_(à remplir au fil des expériences)_

- Chaîne de push vérifiée le 2026-12-26 (commit initial 6a886b7).
