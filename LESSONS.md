# LoopedQwen — grandes leçons

Fichier unique et synthétique : seuls les retours les plus importants y sont
consignés. Le détail de chaque expérience vit dans `logs/<run>/`
(config, métriques, générations, figures matplotlib, coûts) et la chronologie
dans [`docs/journal.md`](docs/journal.md).

## État au 2026-12-26 au soir

- Qwen3.5-2B (hybride 24 couches = 6 × [3 × Gated DeltaNet + 1 × Gated
  Attention]) adapté en Looped Transformer : fenêtre de 4 couches alignée sur
  le motif (12–15 par défaut), K = 2–3, damped update
  `h ← h + α·(F(h) − h)`, α ≈ 0,5, sans entraînement pour l'instant.
- **Parité GPU validée** (Modal L4, `logs/2026-12-26_212049_parity/`) :
  SGLang patché contre HF, baseline et loopé K=2 α=0,5, écarts moyens de
  logits ≈ 0,011 (prefill) et ≈ 0,004 (decode), tolérance 0,05.
- **Vitesse mesurée** (`logs/2026-12-26_212615_speed/`, 10 figures) :
  génération SGLang batch 32, prompt 512 : baseline 543 tok/s, K=2 469
  (−14 %), K=3 419 (−23 %) ; HF avec cache 316 tok/s. Train batch 8,
  séquence 512 : ≈ 1 925 / 1 701 / 1 530 tok/s.
- **Benchmarks training-free** (`logs/2026-12-26_215020_bench-sglang/`,
  0,17 $) : le loop sans entraînement **dégrade** les scores.
  GSM8K n=200 : 67,5 % baseline → 65,5 % K=2 → 59,5 % K=3.
  MATH n=100 : 36 → 33 → 30 %. HotpotQA n=100 : EM 45 → 38 → 37 %,
  F1 0,62 → 0,53 → 0,48. IC larges, K=2 reste dans le bruit sur
  GSM8K/MATH, K=3 et HotpotQA dégradent nettement.
- GRPO (verl + SGLang patché) : 2 steps réussis
  (`logs/2026-12-26_220400_grpo-smoke/`, 0,48 $, 56 s par step après le
  premier). Pilote de 50 steps annulé à ~39 min, sans résultat ; correctif
  écrit, relance à faire.
- Budget Modal : 50 $ max, 25 $ de crédits disponibles au départ ; le
  garde-fou compte 9,92 $ au 2026-12-26 au soir, dont 7,16 $ de plafond pour
  le pilote annulé (≈ 2,33 $ réels estimés ; le tableau de bord Modal fait foi).

## Leçons

### Architecture et implémentation

- **Patcher SGLang, ne pas forker verl.** Un patch de ~218 lignes sur
  SGLang v1.0.0 (`patches/`) donne à chaque passage dans une couche son
  propre cache KV / état DeltaNet, α configurable. Côté verl,
  `external_lib` suffit pour boucler l'acteur. Détail :
  [`docs/verl_sglang.md`](docs/verl_sglang.md).
- **Le checkpoint « unrolled » (24 → 28 couches dupliquées) est un
  contrôle, pas la voie principale** : il ne représente que α = 1 et ses
  copies divergeraient pendant le GRPO.
- **Le surcoût du loop est proportionnel aux couches rejouées**, pas un
  facteur K : 4 couches sur 24 en K=2 = +17 % de couches effectives,
  −14 % de throughput mesuré. Même K=3 dans SGLang bat la baseline HF.
- Côté HF, le wrapper remplace temporairement les couches de la fenêtre
  par des proxies qui rejouent le bloc avec les mêmes masques/positions :
  le préambule HF reste intact, chaque itération recalcule ses états
  DeltaNet depuis zéro, K=1/α=1 est bit à bit identique à la baseline.

### Pièges rencontrés (tous loggés dans `logs/`)

- **flashinfer JIT exige nvcc**, absent d'une image Modal standard, et
  SGLang compile aussi l'activation MLP sans repli : image avec nvcc 13.0
  + compilation d'essai au build (gratuite), backend Triton.
- **Un nom non défini dans le patch** (`_qwen3_5_is_dense`) n'est attrapé
  ni par la compilation ni par les tests CPU classiques : test statique
  ajouté, tout nom global des fichiers patchés doit être défini.
- **Modal relance les containers morts jusqu'à 8 fois** malgré
  `retries=0` ; garde-fou applicatif : un redémarrage autorisé
  (préemption = routine), refus au troisième container.
- **Client Modal derrière un proxy** : installer `modal[api-proxy-support]`,
  sinon « Could not connect to the Modal server ».
- **`--detach` ne suffit pas à survivre au client** : le pilote GRPO a été
  annulé à ~39 min. Cause probable : `.remote()` est un appel synchrone lié
  au client. Il faut `--detach` **et** `.spawn()` (`modal_common.spawn_and_wait`).
- **Ne jamais attendre la fin d'un run pour sauver ses métriques.** Le pilote
  a tout perdu : import et `commit()` en fin de run seulement. Désormais
  chaque step est écrit et commité sur le volume, qui fait référence ; la
  valeur de retour n'est qu'un confort.
- **Pas de fichier gardé ouvert sur un volume Modal** : un commit recharge le
  volume, ce qui échoue si un fichier est ouvert. verl écrit donc sur le
  disque du conteneur, et `VerlMirror` recopie.
- **Un run perdu se récupère sans GPU** : `python scripts/recover_run.py --list`,
  puis `python scripts/recover_run.py <run>`, pendant ou après le run
  (procédure : [`docs/benchmarks_grpo.md`](docs/benchmarks_grpo.md), § 6).
- SGLang et verl exigent des versions de transformers différentes :
  benchmarks et GRPO partagent l'environnement verrouillé de verl.

### Résultats

- **Training-free ≠ gratuit en qualité sur ce modèle** : contrairement
  aux gains rapportés dans la littérature citée au départ (récupération
  d'une partie des gains entraînés), boucler Qwen3.5-2B-Base sans
  entraînement dégrade GSM8K/MATH/HotpotQA, de plus en plus avec K.
  Hypothèses à tester : α et fenêtre non optimaux (balayage perplexité
  à faire), modèle Base déjà fort en maths, hybride DeltaNet jamais
  bouclé dans la littérature citée. C'est précisément ce que le GRPO /
  un continued pretraining doit corriger — ou infirmer.

### Méthode

- Tout run écrit `logs/<date>_<nom>/` : config, métriques, générations,
  figures matplotlib, coût réel, notes. Les échecs sont loggés aussi.
- Validation incrémentale avant dépense : tests CPU →
  parité réduite → parité → vitesse → benchmarks → GRPO 2 steps → pilote.
- Chaque lancement Modal est refusé si son plafond dépasse le budget
  restant ; les coûts réels sont très inférieurs aux plafonds
  (parité 0,10 $, vitesse 0,47 $).
