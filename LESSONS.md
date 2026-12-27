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
  mécanistiques (≈ 1,1 $ à eux deux). Après le tour de littérature, l'étape
  suivante est une SFT de la fenêtre seule contre un témoin entraîné à
  l'identique (≈ 2–4 $), avant tout nouveau GRPO.

## Nuit du 2026-12-27 — la fenêtre 8–11 marche

Rapport complet : [`docs/rapport-nuit-2026-12-27.md`](docs/rapport-nuit-2026-12-27.md).

- **Fenêtre 8–11, K=2, α=0,5, training-free : avantage +2,4 points
  [+0,5 ; +4,2] sur 1 500 items appariés** (GSM8K 66,2 contre 64,4 ;
  MATH 37,2 contre 37,0 ; HotpotQA EM 48,4 contre 43,2, F1 0,616 contre
  0,557 ; n=500 chacun). La fenêtre 12–15 était la mauvaise fenêtre.
- Sweep : K≥3 dégrade même à α=1/K (qui bat α=0,5 à K=3, prédiction
  confirmée) ; fenêtre large 8–15 et 16–19 inférieures ; amortir le
  premier passage seul (K1 α=0,5) coûte cher.
- Checkpoint GRPO loopé évalué sans boucle = niveau du témoin GRPO :
  le GRPO n'a pas appris à boucler, confirmé.
- **SFT fenêtre seule** (`scripts/modal_sft.py`) : le loopé bat le témoin
  SFT entraîné à l'identique dans toutes les variantes (chat/fewshot,
  110/400 steps) et l'ablation K1 est inférieure à K2 : la boucle est
  utilisée après SFT. Meilleure variante fewshot 110 steps lr 5e-6 :
  61,8 / 37,8 / 50,0 (n=500) contre témoin 58,8 / 37,0 / 44,0. Mais la
  SFT GSM8K seule dégrade GSM8K few-shot des deux bras : il faut des
  données mixtes ou auto-distillées.
- Garde-fou Modal ≈ 23–24 $ comptés sur 25 $ de crédits, réel inférieur.

## Matin du 2026-12-27 — GRPO sur la fenêtre 8–11

- **GRPO 50 steps sur 8–11, K=2, α=0,5** (3,07 $ réels) : reward des
  10 derniers steps **0,880**, contre 0,877 (témoin non loopé) et 0,853
  (12–15).
- **Benchmarks n=500, loopé + GRPO contre témoin + GRPO** : GSM8K
  71,2 / 69,6, MATH 38,6 / 36,4, HotpotQA EM 46,8 / 44,6 (F1
  0,599 / 0,569) ; moyenne **52,2 contre 50,2, soit +2,0 points**,
  contre +2,4 en training-free. Le GRPO conserve l'avantage d'une
  fenêtre qui part déjà devant, en le déplaçant vers la tâche entraînée
  (HotpotQA 48,4 → 46,8). Une seule graine, écarts par tâche dans les
  IC individuels.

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

- **Training-free : tout dépend de la fenêtre.** Sur 12–15, boucler
  Qwen3.5-2B-Base sans entraînement dégrade GSM8K/MATH/HotpotQA, de
  plus en plus avec K. Sur **8–11, K=2, α=0,5, le même modèle gagne
  +2,4 points [+0,5 ; +4,2] sur 1 500 items appariés**, porté par
  HotpotQA (+5,2). Avant de conclure qu'une boucle a posteriori ne sert
  à rien, balayer la fenêtre : le choix par défaut (milieu du réseau)
  n'a rien d'optimal sur cet hybride.
- **Un GRPO court ne répare pas une mauvaise boucle, mais conserve
  l'avantage d'une bonne.** Sur 12–15, voir ci-dessous. Sur 8–11, qui
  part déjà devant, le GRPO garde +2,0 points contre le témoin GRPO
  apparié, en déplaçant le gain vers la tâche entraînée. Sur 12–15,
  50 steps à lr 1e-6 sur GSM8K : la politique se fiabilise (entropie
  ÷ 3, format, vote majoritaire) mais apprend peu de neuf. Les deux
  bras gagnent autant, et 9 des 19 items GSM8K cassés par le loop
  restent faux après GRPO (3 pour le témoin). Pour qu'une fenêtre en
  retard accepte sa propre sortie, il faut une loss dense, pas une
  récompense binaire. **La littérature le confirme** (§ 2.3 de
  l'analyse) :
  - aucune boucle a posteriori en retard n'a été rendue utile par RL seul ;
  - sur des boucles Qwen3.5, le GRPO ne fait que ramener le loopé au niveau
    de son jumeau (arXiv:2610.42030) — notre 8–11 échappe à ce scénario
    parce qu'elle partait déjà devant ;
  - laissé libre, le RL apprend même à moins boucler (arXiv:2610.00673).

  Le signal dense le moins cher est une **SFT de la fenêtre seule**, sur des
  solutions vérifiées du modèle non bouclé (Xie et al., arXiv:2612.35102 ;
  LoopRes sur Qwen3.5-2B, arXiv:2611.31094), avant tout pré-entraînement
  continu. **Toujours comparer à un témoin non bouclé entraîné à
  l'identique** : sans lui, le gain de la SFT se confond avec celui de la
  boucle.
- **α scalaire = premier passage amorti aussi.** K=2, α=0,5 ≈ deux demi-pas
  (h + ½Δ + ½Δ' ≈ h + Δ) ; K=3, α=0,5 ≈ h + 1,5Δ, ce qui est cohérent avec
  la chute de K3. Mesuré chez nous : α = 1/K bat α = 0,5 à K=3, comme le
  prédisent Chen L. et al. (arXiv:2605.23872) et Loop-μP
  (arXiv:2606.18524), mais K=3 reste inférieur à K=2. Et sans
  entraînement, mieux que la parité est possible : +2,4 points sur 8–11.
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
- **Vérifier chaque citation sur sa page arXiv avant de l'écrire.** Au
  premier passage littérature, une référence était introuvable, et trois
  identifiants réels étaient décrits avec un contenu qui n'était pas le leur.
  Un chiffre lu dans un résumé automatique (et non dans le texte) se signale
  comme tel.
- Chaque lancement Modal est refusé si son plafond dépasse le budget
  restant ; les coûts réels sont très inférieurs aux plafonds
  (parité 0,10 $, vitesse 0,47 $).
- **BrowseComp-Plus + BM25 + 2B : le goulot est le retriever et la
  conclusion, pas le format tool.** Baseline agentique K3 (tool natif Qwen,
  corpus complet tantivy, n=100) : EM 2 %, answer_in_docs 20 % mais
  answer_in_snippets 6 % (snippets = début de docs de ~5 000 mots),
  99 % de réponses forcées après 4 recherches. Un GRPO à récompense EM
  seule n'a presque aucun signal ; il faut une récompense dense
  (F1 + answer-in-docs + format) et des snippets centrés sur les termes
  de la requête avant d'entraîner.
- **Récompense dense BrowseComp : elle apprend à conclure avant d'apprendre
  à chercher.** Pilote GRPO agentique 15 steps K3 (snippets centrés,
  EM + 0,5 F1 + 0,2 answer_in_docs + 0,1 format − pénalité recherches) :
  reward train −0,048 → 0,174 ; éval 230 : format 1,7 % → 81,3 %,
  recherches 3,93 → 1,43, answer_in_docs 17,0 % → 13,5 %, EM 0,9 % → 1,3 %
  (non significatif). La pénalité par recherche + le bonus format dominent
  le signal faible answer_in_docs : adoucir la pénalité ou renforcer le
  bonus retrieval au prochain run. Suite en LoRA (consigne Ismaël 2026-12-27).
- **HotpotQA agentique LoRA : le GRPO améliore les deux bras, l'écart K3 préexiste.**
  72 steps, reward F1 + 0,1·format, corpus BM25 483 690 paragraphes poolés du train,
  éval n=500 tenue à l'écart : K3 EM 35,4→37,8 %, témoin 31,2→34,0 % ; diff-in-diff
  −0,4 pt [−5,6 ; +4,8]. Format 60–75 % → 99,2 % des deux côtés. Même sans pénalité
  de recherche, recherches 2,1 → 1,04 : F1 seul n'incite pas à vérifier un second saut.
  LoRA rang 32 merge=true fonctionne avec le patch SGLang ; checkpoint exporté fusionné.
  Un conteneur préempté repart de zéro dans un répertoire `-2` (checkpoints du premier
  essai orphelins, coût du premier essai en plus du coût loggé).
- **CPU : le loopé HF sans cache est inutilisable en decode, le prefill va bien.**
  VM 4 vCPU partagés, bf16 : prefill ~30 tok/s baseline comme K=2/K=3 (bruit),
  decode baseline caché 1,57 tok/s contre 0,23 (K=2) / 0,16 (K=3) tok/s car
  chaque token recalcule toute la séquence. RSS pic 4,21 Gio ; int8 dynamique
  torch OOM sur 6 Gio. La boucle CPU exige un cache par itération (SGLang GPU
  l'a, HF non) ou un portage llama.cpp/GGUF.
- **llama.cpp : couches virtuelles = cache par itération presque gratuit.**
  Append des slots virtuels après les couches physiques, poids partagés via
  `layer_reuse`, état KV/DeltaNet propre à chaque slot : le decode loopé CPU
  passe de 0,23 tok/s (HF sans cache) à plusieurs tok/s en Q4, RSS +~10 Mo
  par passe. Même patron que les couches virtuelles SGLang et que GLM_LOOP
  en amont. Attention au bloc MTP dans le compte de couches du GGUF.
