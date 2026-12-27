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

## 2026-12-27 matin — BrowseComp-Plus agentique, baseline K3

- Demande d'Ismaël : GRPO agentique BrowseComp-Plus, tool search BM25,
  récompense à la Search-R1, K=3, tool calling natif Qwen (pas <search>).
- Faisabilité : dataset Tevatron/browsecomp-plus (MIT, 830 questions,
  obfusqué XOR, canary public officiel), corpus
  Tevatron/browsecomp-plus-corpus (100 195 docs). BM25 tantivy sur corpus
  complet : download 12 s, index 60 s dans le container. Le papier rapporte
  BM25 recall@5 évidence 1,2 % et Search-R1+BM25 3,86 % d'accuracy.
- Baseline sans entraînement (`logs/2026-12-27_092438_browsecomp-agent-k3-n100/`,
  checkpoint GRPO K2 évalué K3 α=0,5 fenêtre 8–11, n=100, max 4 recherches,
  top-3 snippets 700 car., température 0, coût réel 0,11 $) :
  EM **2,0 %** [0,6 ; 7,0], F1 0,044, format Final answer spontané 0 %,
  réponses forcées 99 %, recherches moyennes 3,96, answer_in_snippets
  6 %, answer_in_docs 20 %. Le modèle utilise le tool natif mais épuise
  ses recherches sans conclure.
- Décision : pas de pilote GRPO lancé ce matin. Signal EM trop sparse
  (groupes uniformes à 0), intégration verl tool_agent (présente au commit
  épinglé, avec parser Qwen3 et exemple search) non testée avec notre patch,
  trajectoires ~2 900 tokens de prompt : 20 steps estimés 2,5–5 $, au-delà
  du pilote ≤3 $ visé vu les crédits restants. Plan chiffré et récompense
  dense proposée dans docs/browsecomp-agentique.md. Attention contamination :
  entraîner sur les 830 questions puis évaluer dessus n'est pas un score
  BrowseComp-Plus ; split train/éval disjoint indispensable.

## 2026-12-27 — BrowseComp-Plus GRPO agentique, récompense dense

Snippets centrés requête + récompense dense implémentés (Claude Code Sonnet, tests verts).
Smoke verl tool_agent 2 steps OK (0,72 $ réel, après échecs canary). Pilote 15 steps
full FT K3 α=0,5 (2,50 $) : reward train −0,048 → 0,174. Éval split 230 avant→après :
EM 0,9→1,3 % (ns), format 1,7→81,3 %, forcées 97,4→9,1 %, recherches 3,93→1,43,
answer_in_docs 17,0→13,5 %, reward −0,030→0,133. Le modèle apprend à conclure,
pas encore à mieux chercher. Suite : LoRA (consigne Ismaël), non lancé.

## 2026-12-27 — HotpotQA agentique, GRPO LoRA loopé K=3 contre témoin (préparé)

Code, configs et tests écrits, rien lancé sur Modal. Plan : deux runs en parallèle de 72 steps
(plafond 9,84 $ chacun), récompense F1 + 0,1·format, LoRA rang 32. Détail :
[`hotpotqa-agentique.md`](hotpotqa-agentique.md).

Résultats ci-dessous.

### Résultats HotpotQA (2026-12-27, après-midi)

Smoke K3 2 steps OK (0,62 $) : LoRA rang 32 + merge SGLang + checkpoint fusionné complet.
Éval avant (n=500, temp 0) : K3 EM 35,4 % / F1 0,446 / format 75,0 % / 2,16 recherches ;
témoin EM 31,2 % / F1 0,400 / format 60,2 % / 2,11 recherches.
Trains parallèles 72 steps, batch 16×4, LoRA lr 1e-5, reward F1 + 0,1·format :
K3 7,11 $ réel, témoin 6,84 $ (conteneur témoin préempté après le step 9, relancé de zéro
par Modal dans un répertoire `-2` ; premier essai ~1,1 $ en plus, total témoin ~7,9 $ < 10 $).
Reward train 10 derniers steps : K3 0,493, témoin 0,437.
Éval après : K3 EM 37,8 % / F1 0,462 / format 99,2 % / 1,04 recherche ;
témoin EM 34,0 % / F1 0,420 / format 99,2 % / 1,04 recherche.
Différences appariées : après−avant reward +0,040 [0,002 ; 0,079] K3, +0,059 [0,020 ; 0,098]
témoin ; K3−témoin après EM +3,8 pts [0,2 ; 7,6], F1 +0,042 [0,006 ; 0,079] ;
diff-in-diff EM −0,4 pt [−5,6 ; +4,8] : l'avantage K3 existait avant le train, le GRPO
améliore les deux bras pareil. Sans pénalité de recherche, les deux bras passent quand
même de ~2,1 à 1,04 recherches (answer_in_docs 70,8→56,8 % K3) : une recherche suffit
souvent, F1 ne récompense pas la vérification. Détail : logs/comparison/hotpotqa-summary.md,
décomposition tokens/temps/mémoire : logs/comparison/metrics-decomposition.md
(scripts/metrics_decomposition.py ; prefill/decode et VRAM rollout non loggés par verl).

## 2026-12-27 — Push HotpotQA, README straightforward, validation courte

Push du batch HotpotQA en deux commits (snapshot 7,5 Mo > limite 413) :
`52e7cef` + `1a482fa`, 368 fichiers, PNG/générations exclus. README : section
« Lancer un entraînement GRPO (le processus straightforward) » — choix de K par
`--loop DÉBUT-FIN:K:ALPHA`, LoRA ou full FT par `--overrides`, coûts mesurés,
logs/checkpoints ; poussée en `dc04001`. Validation courte GRPO LoRA HotpotQA
demandée par Ismaël (« pas beaucoup de steps, juste s'assurer que ça plante pas ») :
5 steps K=3, reward 0,224 → 0,375, checkpoint step 5 fusionné complet,
0,91 $ réel (`logs/2026-12-27_163808_grpo-hotpotqa-validation-courte/`).
Pipeline de bout en bout OK. Suite : tests CPU.

## 2026-12-27 — Tests CPU (VM 4 vCPU partagés, ~6 Gio RAM)

Qwen3.5-2B-Base bf16 (1,88B params, poids 4,5 Go, RSS pic 4,21 Gio), prompt
128 tokens, 8 tokens générés, 4 threads, prefill médiane de 3
(`scripts/bench_cpu.py`, `logs/2026-12-27_172126_bench-cpu/`) :
baseline avec cache prefill 30,2 tok/s, decode 1,57 tok/s ; loopé 8–11 K=2
prefill 30,5 tok/s (bruit CPU partagé, l'écart attendu ~+17 % de couches est
dans le bruit), decode 0,23 tok/s ; K=3 prefill 29,0, decode 0,16 tok/s.
Le decode loopé HF recalcule toute la séquence à chaque token (pas de cache
par construction) : ~7–10× plus lent que le baseline caché, et ça empire avec
la longueur. Le cache par itération n'existe que dans SGLang patché (GPU).
Quantification int8 dynamique torch : OOM-kill sur cette VM (copie des poids
pendant la quantification, pic > 6 Gio). Pour du CPU utilisable : GGUF Q4 via
llama.cpp sur une vraie machine (Mac/Linux d'Ismaël), mais la boucle n'y est
pas implémentée ; ou porter le cache par itération dans le wrapper HF.

## 2026-12-27 — Boucle portée dans llama.cpp (CPU, GGUF)

Autorisation explicite d'Ismaël (19:37) de compiler le clone officiel malgré
l'échec du contrôle de risque. Base llama.cpp `fd36a77` (MIT), Qwen3.5 déjà
supporté. Patch `llama-cpp-loop/patches/llama-cpp-qwen35-loop.patch`
(2 fichiers, +95/−6) : fenêtre [8,12) réappliquée K fois via couches
virtuelles appendues après les couches physiques (poids partagés par
`layer_reuse`, état KV/DeltaNet séparé par slot), amortissement
h <- h + alpha(F(h)-h) après chaque passe, config par variables
d'environnement `LLAMA_LOOP_K/START/END/ALPHA` (défaut K=1, alpha=0,5).
Piège : le GGUF contient une couche MTP (25 couches physiques, trunk 24) ;
l'exclure du schedule et de la mémoire hybride, sinon crash out_ids.
GGUF converti depuis le snapshot HF local : bf16 3,7 Go, Q4_K_M 1,3 Go,
Q8_0 2,0 Go. Parité K=1 exacte en perplexité, génération cohérente K=2/3.
Mesures VM partagée très bruitées (charge jusqu'à 11) : decode Q4 entrelacé
médiane 4,35 / 4,90 / 2,80 tok/s pour K=1/2/3, RSS ~2,0 Gio quasi constant
avec K. Détail `llama-cpp-loop/results/mesures.md`, graphique
`bench-cpu-llama.png`. À remesurer sur machine dédiée.
