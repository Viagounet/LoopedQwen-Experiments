# Journal de bord

Chronologie du projet. La synthèse vit dans [`../LESSONS.md`](../LESSONS.md),
le détail chiffré dans `logs/<run>/`.

## 2026-12-26

- **18 h 34** — Ismaël lance le projet : Qwen3.5-2B en Looped Transformer,
  à partir d'une conversation Claude (fenêtre 4 couches alignée motif,
  K = 2–3, damped update α ≈ 0,5, états DeltaNet séparés par itération).
  Code sur GitHub (`Viagounet/LoopedQwen-Experiments`), Claude Code comme
  collègue de dev, Muse gère commits/pushs.
- **18 h 45** — Périmètre élargi : benchmarks MATH/GSM8K/HotpotQA
  (BrowseComp-Plus en stretch), GRPO pilote, tout logger dans `logs/`,
  beaucoup de graphiques matplotlib + qualitatif, synthèse unique dans
  `LESSONS.md`. Budget Modal 50 $ max ; crédits disponibles 25 $.
- **18 h 52** — Prototype phase 1 écrit par Claude Code (wrapper proxy HF,
  éval perplexité, scripts Modal), 53 tests verts, poussé (`1930b14`).
- **19 h 01** — GRPO devra se faire avec **verl + SGLang**.
- **19 h 03** — Fork SGLang/verl autorisé si besoin ; tests
  d'optimisation vitesse inférence/train exigés. Claude Code Opus tranche :
  **patcher SGLang (~218 lignes), ne pas forker verl** (`external_lib`
  suffit) ; checkpoint unrolled écarté comme voie principale (α = 1
  seulement, copies divergentes en GRPO). Benchmarks, logging, figures,
  protocole vitesse et configs verl écrits ; 163 tests verts, poussé
  (`497ba62`). Coûts estimés palier 1 : 7,15 $ attendus, 13,75 $ plafond.
- **19 h 45** — Premier run Modal (parité) : échec, flashinfer JIT cherche
  nvcc absent de l'image, container tué (137), relances Modal ×8 malgré
  `retries=0`. Coût ≤ 0,21 $.
- **20 h 18** — Correctif : nvcc 13.0 dans l'image + compilation d'essai
  au build, backend Triton (GRPO aurait échoué pareil), mémoire 32 Gio,
  garde-fou anti-relance. 175 tests verts.
- **20 h 48** — Parité réduite : échec dans notre patch,
  `NameError: _qwen3_5_is_dense` non défini. Test statique ajouté
  (tout nom global des fichiers patchés doit être défini), 181 tests.
- **21 h 01–21 h 19** — Deux tentatives tuées par un redémarrage client
  puis une préemption Modal ; garde-fou assoupli (un redémarrage
  autorisé). Push `ca06139`.
- **21 h 20** — **Parité GPU validée** (`logs/2026-12-26_212049_parity/`) :
  SGLang patché vs HF, baseline et K=2 α=0,5, écarts moyens ≈ 0,011
  prefill / 0,004 decode (tolérance 0,05). Coût réel 0,10 $.
- **21 h 26** — **Vitesse mesurée** (`logs/2026-12-26_212615_speed/`,
  10 figures, 0,47 $) : génération SGLang batch 32 prompt 512 :
  543 tok/s baseline, 469 K=2 (−14 %), 419 K=3 (−23 %) ; HF cache
  316 tok/s. Train batch 8 séq. 512 : ≈ 1 925 / 1 701 / 1 530 tok/s.
- **21 h 50** — Benchmarks GSM8K/MATH/HotpotQA baseline vs loopé lancés
  (SGLang, batch 64).
- **21 h 59** — **Benchmarks terminés** (`logs/2026-12-26_215020_bench-sglang/`,
  0,17 $) : loop training-free dégrade les scores. GSM8K 67,5 → 65,5 (K=2)
  → 59,5 % (K=3) ; MATH 36 → 33 → 30 % ; HotpotQA EM 45 → 38 → 37 %,
  F1 0,62 → 0,53 → 0,48. Documentation mise à jour et poussée.
- **22 h 04** — **GRPO 2 steps réussi** (`logs/2026-12-26_220400_grpo-smoke/`,
  0,48 $, 8 min) : 164 s pour le premier step, 56 s pour le second.
- **22 h 12** — **Pilote GRPO 50 steps : échec**
  (`logs/2026-12-26_221225_grpo-pilot-k2/`). Annulé à ~39 min sur une
  déconnexion du client, malgré `--detach`. Aucune métrique locale ;
  sur le volume, `metrics.jsonl` et `console.log` vides ou non récupérés.
  Coût ≈ 2,33 $ au tarif du conteneur, compté 7,16 $ (plafond) par le garde-fou.
  - *Annulation, cause probable* : `.remote()` est un appel synchrone,
    lié au client ; `--detach` garde l'app en vie, pas forcément cet appel.
    Déduit du code du client Modal, non reproduit.
  - *Perte des métriques, cause établie dans le code* : import des logs verl
    et `volume.commit()` seulement en fin de run, transfert au client par la
    valeur de retour. Aggravant : verl gardait ses fichiers ouverts sur le
    volume, or un commit recharge le volume, ce qui échoue dans ce cas.
  - *Poids perdus aussi* : sauvegarde au seul step 50.
- **Nuit** — **Correctif** (aucun run lancé) : verl écrit sur le disque du
  conteneur, `VerlMirror` recopie chaque step sur le volume (append, fsync,
  fermeture, commit) ; `VolumeRun` tient `cost.json` à jour et y inscrit
  `cancelled` et les dernières métriques dès le signal ; checkpoints aux steps
  25 et 50 ; `.spawn()` au lieu de `.remote()` ; `scripts/recover_run.py`.
  Benchmarks, parité, vitesse et perplexité passent par le même mécanisme.
  Tests CPU seulement : le comportement réel sur Modal reste à confirmer
  pendant les premiers steps de la relance.

## 2026-12-27

- **23 h 49 (26/12) – 00 h 44** — **Pilote GRPO loopé relancé et terminé**
  (`logs/2026-12-26_234954_grpo-pilot-k2/`, 50 steps, 54 min, 3,24 $). Le
  correctif de la nuit fonctionne : métriques et échantillons sur le volume à
  chaque step, checkpoints aux steps 25 et 50. Reward 0,59 au step 1 ; moyenne
  des 10 derniers steps 0,853 ; 57,6 s par step.
- **00 h 09 – 00 h 58** — **GRPO témoin** (`logs/2026-12-27_000937_grpo-baseline/`,
  mêmes données et même graine, 48 min, 2,88 $) : reward 0,61 au step 1 ;
  10 derniers steps 0,877 ; 50,4 s par step.
- **00 h 58 – 01 h 02** — **Benchmarks des deux checkpoints du step 50**
  (`logs/2026-12-27_005827_bench-grpo-*`, 0,15 $). Loopé contre témoin :
  GSM8K 71,5 / 72, MATH 32 / 40, HotpotQA EM 44 / 46 (F1 0,581 / 0,622).
- **Analyse sur CPU** (aucun run lancé) : `scripts/analyze_grpo.py`,
  [`analyse-grpo.md`](analyse-grpo.md), 3 figures dans `logs/comparison/`.
  - Comparaison appariée par question (mêmes 1 600 questions dans les deux
    runs) : même pente de reward ; l'écart du loopé (−1,5 point d'exactitude)
    vient entièrement des réponses sans marqueur.
  - Effet du loop sur les 400 items de benchmark : −3,5 avant GRPO,
    −2,75 après, IC compatibles avec 0. Le GRPO gagne ≈ +4 points sur
    chaque bras.
  - Le loopé dérive vers LaTeX/markdown (11 → 77 %), le témoin non ; ses 8
    réponses par question restent plus diverses.
  - Défauts de protocole trouvés : prompts chat à l'entraînement, few-shot
    brut aux benchmarks ; validation au step 0 seulement ; clip PPO jamais
    actif ; α = 0,5 amortit aussi le premier passage.
  - Suite proposée : balayage α/K et fenêtre sans entraînement et sur les
    checkpoints, diagnostics mécanistiques (≈ 1,1 $ à eux deux), puis graine 2
    (≈ 6,6 $) ou continued pretraining léger.

## Nuit du 2026-12-27 (autonomie)

- Sweep α/K/fenêtre training-free : **fenêtre 8–11 K2 α=0,5 à parité ou
  au-dessus partout** ; confirmée à n=500 : **+2,4 points [+0,5 ; +4,2]
  sur 1 500 items appariés** contre non loopé (GSM8K 66,2/64,4, MATH
  37,2/37,0, HotpotQA 48,4/43,2). K≥3 dégrade même à α=1/K.
- Checkpoint GRPO loopé en K1 = niveau témoin GRPO : GRPO n'a pas appris
  à boucler.
- SFT fenêtre seule implémentée (`scripts/modal_sft.py`) : loopé devant
  témoin SFT dans toutes les variantes, ablation K1 < K2. Fewshot
  110 steps lr 5e-6 : 61,8/37,8/50,0 (n=500) contre témoin
  58,8/37,0/44,0 ; lr 1e-5 : 62,8/37,6/49,6 contre 57,2/36,6/46,6.
  SFT GSM8K seule dégrade GSM8K few-shot des deux bras.
- Rapport : `docs/rapport-nuit-2026-12-27.md`. Garde-fou ≈ 22,9 $/25 $.

## Matin du 2026-12-27 — GRPO sur la fenêtre 8–11

- **07 h 03 – 07 h 55** — **GRPO 50 steps sur fenêtre 8–11, K=2, α=0,5**
  (`logs/2026-12-27_070354_grpo-fenetre-8-11/`, 3,07 $ réels), même
  protocole que les runs de la nuit (32 prompts × 8 rollouts, seed 0).
  Reward des 10 derniers steps : **0,880**, contre 0,877 pour le témoin
  non loopé et 0,853 pour l'ancienne fenêtre 12–15.
- **07 h 55 – 08 h 10** — **Benchmarks n=500 des deux bras GRPO**
  (`logs/2026-12-27_075547_bench-grpo-8-11-n500/`, 0,15 $ ;
  `logs/2026-12-27_080347_bench-grpo-baseline-n500/`, 0,13 $).
  Loopé 8–11 + GRPO contre témoin non loopé + GRPO : GSM8K **71,2 / 69,6**,
  MATH **38,6 / 36,4**, HotpotQA EM **46,8 / 44,6** (F1 0,599 / 0,569).
  Moyenne des trois tâches : **52,2 contre 50,2, soit +2,0 points** pour
  la boucle après GRPO, contre +2,4 en training-free.
- Lecture : sur une fenêtre qui part déjà devant, le GRPO conserve
  l'avantage au lieu de le gommer (contrairement au scénario
  Sukthanker sur boucle en retard) ; il le déplace vers GSM8K, la tâche
  entraînée, et HotpotQA recule de 48,4 (training-free) à 46,8 tout en
  restant au-dessus du témoin. Limites : une seule graine, écarts par
  tâche dans les IC individuels, c'est la régularité sur trois tâches
  qui parle. Figures : `logs/comparison/reward-grpo-8-11.png`,
  `logs/comparison/bench-grpo-8-11-n500.png`,
  `logs/comparison/grpo-8-11-vs-temoin-n500.png`.
