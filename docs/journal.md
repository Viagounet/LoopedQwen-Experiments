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
