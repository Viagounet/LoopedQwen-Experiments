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
  écrit, relance à faire (faite le 2026-12-27, ci-dessous).
- Budget Modal : 50 $ max, 25 $ de crédits disponibles au départ ; le
  garde-fou compte 9,92 $ au 2026-12-26 au soir, dont 7,16 $ de plafond pour
  le pilote annulé (≈ 2,33 $ réels estimés ; le tableau de bord Modal fait foi).

## État au 2026-12-27

- **GRPO 50 steps, loopé K=2 contre témoin** (mêmes questions à chaque step,
  3,24 $ + 2,88 $), puis benchmarks des deux modèles entraînés (0,15 $).
  Analyse complète : [`docs/analyse-grpo.md`](docs/analyse-grpo.md).
- Reward des 10 derniers steps : 0,853 (loopé) contre 0,877 (témoin). Les
  deux runs progressent au même rythme ; l'écart, faible et constant, vient
  entièrement des réponses sans `####` (même exactitude au bon format).
- Benchmarks après GRPO, loopé contre témoin : GSM8K 71,5 / 72, MATH 32 / 40,
  HotpotQA EM 44 / 46. Sur les 400 items : −2,75 points [−6,75 ; +1,25],
  contre −3,5 avant GRPO. **Le GRPO n'a pas comblé le handicap du loop** ;
  il améliore les deux bras d'environ +4 points.
- Garde-fou : 16,19 $ comptés, dont 8,7 $ de plafonds d'échecs ; il reste
  8,81 $ sous la limite de 25 $.
- Prochaine étape proposée (non lancée) : balayage α/K et fenêtre, sans
  entraînement et sur les checkpoints entraînés, et diagnostics
  mécanistiques (≈ 1,1 $ à eux deux).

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
- **Un GRPO court ne répare pas la boucle.** 50 steps à lr 1e-6 sur GSM8K :
  la politique se fiabilise (entropie ÷ 3, format, vote majoritaire) mais
  apprend peu de neuf. Les deux bras gagnent autant, et 9 des 19 items
  GSM8K cassés par le loop restent faux après GRPO (3 pour le témoin).
  Pour que la fenêtre accepte sa propre sortie, il faut une loss dense
  (continued pretraining), pas une récompense binaire.
- **α scalaire = premier passage amorti aussi.** K=2, α=0,5 ≈ deux demi-pas
  (h + ½Δ + ½Δ' ≈ h + Δ) ; K=3, α=0,5 ≈ h + 1,5Δ, ce qui est cohérent avec
  la chute de K3. Avant de conclure sur K, tester α = 1/K (prédiction, pas
  encore mesurée).
- **Le loopé a dérivé vers LaTeX/markdown pendant le GRPO** (11 → 77 % des
  rollouts ; témoin stable vers 8 %), sans que la récompense favorise ce
  style. Réponses plus longues, plus coupées, sans marqueur. Une graine
  seulement : propriété du loop ou dérive aléatoire, à trancher.
- **L'écart HotpotQA du loop vient du premier token** (réponse vide : 8 /
  15 / 28 pour base / K2 / K3). Quand les deux conditions répondent, l'EM
  est la même. Sans lien avec la longueur du contexte.

### Méthode

- Tout run écrit `logs/<date>_<nom>/` : config, métriques, générations,
  figures matplotlib, coût réel, notes. Les échecs sont loggés aussi.
- Validation incrémentale avant dépense : tests CPU →
  parité réduite → parité → vitesse → benchmarks → GRPO 2 steps → pilote.
- **Mêmes prompts à l'entraînement et à l'évaluation.** Le GRPO utilise le
  template chat, les benchmarks un few-shot brut : ils mesurent un
  transfert de format et cachent ce que le GRPO a changé.
- **Apparier par question et compter la puissance avant de conclure.**
  À n=200, un écart de moins de 9 points sur GSM8K n'est pas détectable ;
  pour 3 points, il faut le split test entier et plusieurs graines.
  `scripts/analyze_grpo.py` fait l'appariement et les IC sur CPU.
- Avec `ppo_mini_batch_size` = `train_batch_size` et 1 epoch, le clip PPO
  ne joue jamais (`ppo_kl` = 0) : le GRPO se réduit à REINFORCE avec une
  baseline de groupe. Et à 30 steps sur GSM8K, 60 % des groupes n'ont plus
  de signal.
- Chaque lancement Modal est refusé si son plafond dépasse le budget
  restant ; les coûts réels sont très inférieurs aux plafonds
  (parité 0,10 $, vitesse 0,47 $).
