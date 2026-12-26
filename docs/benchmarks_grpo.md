# Protocole : benchmarks, vitesse, GRPO

État : le code est testé sur CPU avec de faux modèles. `parity` a été lancé deux fois le
2026-12-26 et a échoué deux fois au démarrage de SGLang (§ 5) : **aucun résultat sur GPU.**
Les durées et les coûts ci-dessous sont des estimations.

## 1. Configurations comparées

| Nom | Modèle | Cache | Sert à |
|---|---|---|---|
| `baseline-cache` | d'origine | oui | référence usuelle (HF `generate` ou SGLang) |
| `baseline-nocache` | d'origine | non (HF seulement) | référence de la boucle HF : même code, même padding |
| `12-15:2:0.5` | couches 12-15, K=2, alpha=0,5 | HF non, SGLang oui | boucle |
| `12-15:3:0.5` | couches 12-15, K=3, alpha=0,5 | HF non, SGLang oui | boucle |

Sous HF, la boucle se compare à `baseline-nocache`. Sous SGLang, tout a un cache et la
référence est `baseline-cache`. Comparer une boucle HF sans cache à une baseline avec cache
mesurerait l'absence de cache, pas la boucle.

## 2. Benchmarks

| Benchmark | Dataset (Hub), split | n palier 1 | n palier 2 | Tokens max | Score |
|---|---|---|---|---|---|
| GSM8K | `openai/gsm8k`, test | 200 | 500 | 384 | nombre exact après le premier `####` |
| MATH | `DigitalLearningGmbH/MATH-lighteval`, test | 100 | 500 | 384 | dernier `\boxed{}`, comparaison de chaînes normalisées |
| HotpotQA | `hotpotqa/hotpot_qa`, distractor, validation | 100 | 500 | 64 | exact match et F1 |

* Décodage glouton, 3 exemples few-shot (1 pour HotpotQA) écrits pour ce projet.
* Mêmes questions pour toutes les configurations (échantillon tiré avec une graine fixe).
* Intervalles à 95 % : Wilson pour l'accuracy, bootstrap pour le F1 et pour la **différence
  appariée** avec la référence. C'est cette dernière qui dit si la boucle change quelque chose.
* Une réponse sans marqueur compte comme fausse ; `format_rate` permet de distinguer « ne
  sait plus répondre au format » de « se trompe ».
* Précision attendue : à n=200 et 50 % d'accuracy, l'intervalle est d'environ ±7 points ; à
  n=500, ±4,4. Le palier 1 ne détecte donc que de gros écarts.
* Limite de MATH : `0.5` et `\frac{1}{2}` sont jugés différents. Le biais touche toutes les
  configurations, mais les scores ne sont pas comparables aux chiffres publiés.

### BrowseComp-Plus : non retenu pour l'instant

Ce benchmark évalue un agent de recherche, pas seulement un modèle : il faut un index du
corpus, une boucle d'appels d'outils, de longs contextes et un juge LLM. Trois raisons de le
reporter :

1. Un modèle *base* de 2B aura probablement un score proche de zéro, avec ou sans boucle :
   aucune différence mesurable.
2. L'index et le juge ajoutent un coût absent du budget.
3. Le score dépendrait surtout du retriever et du prompt de l'agent.

HotpotQA (distractor) couvre le raisonnement multi-documents, sans recherche. Si on y
revient : d'abord la variante où les documents de preuve sont donnés dans le contexte, sur
quelques dizaines de questions, après avoir vérifié la licence et la taille du corpus.

## 3. Vitesse

Code : `src/looped_qwen/speed.py`.

* Prompts de tokens aléatoires de longueur exacte, sans préfixe commun ; fin de séquence
  ignorée, donc exactement `new_tokens` tokens par requête (sinon la mesure est rejetée).
* Un appel de chauffe, puis la médiane de 3 répétitions (min et max dans le tableau).
* Prefill = appel à 1 token ; le reste d'un appel complet = décodage.
* Grille : batch {1, 8, 32} × prompt {128, 512, 1024} × 4 configurations, 32 tokens générés.
* Moteurs : HF avec et sans cache, SGLang, et un forward + backward d'entraînement (gradient
  checkpointing actif, sans optimiseur).
* Les cellules sans cache de plus de 150 000 positions par appel sont sautées et notées.
* Mémoire de pointe mesurée sous HF seulement : SGLang réserve une part fixe du GPU.
* Tous les gains sont des ratios mesurés dans la même cellule. Aucun n'est annoncé ici.

Repère théorique : K=2 exécute 28 couches au lieu de 24 (×1,17) et K=3 en exécute 32 (×1,33).
Un surcoût nettement supérieur sous SGLang signalerait un problème.

**Step GRPO décomposé** : les timers de verl sont importés dans `metrics.jsonl`, avec une
figure et un tableau par phase (rollout, anciens log-probs, update, synchronisation des
poids). La reward par règle est calculée pendant le rollout : elle n'a pas de phase propre,
mais son temps moyen est dans `timing_s/agent_loop/compute_score/mean`.

## 4. GRPO

`configs/verl_grpo_gsm8k.yaml` : 32 questions × 8 réponses par step, 384 tokens max, lr 1e-6,
FSDP2 et SGLang sur le même GPU (A100 80 Go). Ces valeurs n'ont pas été réglées.

* Reward : 1 si la réponse est exacte, + 0,1 pour exactement un `#### <nombre>`. Lister
  plusieurs réponses rapporte 0.
* Validation : 64 questions retirées du *train*. Le split test reste réservé aux benchmarks.
* Comparaison : K=2 contre modèle d'origine, mêmes données, même graine ; seconde graine au
  palier 2. **Avec une seule graine, un écart entre les deux courbes ne prouve rien.**
* À surveiller dès le premier step : `training/rollout_probs_diff_mean` (écart entre les
  probabilités SGLang et HF). S'il est nettement plus grand avec la boucle que sans, arrêter.

## 5. Campagne et coûts

Tableau produit par `python scripts/estimate_costs.py`. « Plafond » = prix si le run va
jusqu'à son timeout ; c'est lui que le garde-fou compare au budget.

| Palier | Run | GPU | Est. min | Est. $ | Timeout | Plafond $ |
|---|---|---|---|---|---|---|
| 1 | perplexity (parité K=1, grille) | L4 | 15 | 0,30 | 30 min | 0,59 |
| 1 | parity (SGLang contre HF) | L4 | 15 | 0,30 | 20 min | 0,40 |
| 1 | speed | L4 | 40 | 0,79 | 60 min | 1,19 |
| 1 | bench-hf-check (GSM8K, n=16) | L4 | 29 | 0,57 | 45 min | 0,89 |
| 1 | bench-sglang (n=200/100/100) | L4 | 16 | 0,32 | 60 min | 1,19 |
| 1 | grpo-smoke (2 steps, K=2) | A100-80GB | 12 | 0,74 | 40 min | 2,39 |
| 1 | grpo-pilot-k2 (50 steps) | A100-80GB | 71 | 4,26 | 120 min | 7,16 |
| **1** | **cumul (limite 25 $)** | | | **7,27** | | **13,79** |
| 2 | grpo-pilot-base (50 steps) | A100-80GB | 64 | 3,84 | 120 min | 7,16 |
| 2 | bench-sglang-500 | L4 | 37 | 0,73 | 90 min | 1,78 |
| 2 | bench-trained-k2 (n=500) | L4 | 15 | 0,29 | 45 min | 0,89 |
| 2 | bench-trained-base (n=500) | L4 | 14 | 0,27 | 45 min | 0,89 |
| 2 | grpo-k2-seed1 | A100-80GB | 71 | 4,26 | 120 min | 7,16 |
| 2 | grpo-base-seed1 | A100-80GB | 64 | 3,84 | 120 min | 7,16 |
| **2** | **cumul total (limite 50 $)** | | | **20,50** | | **38,82** |

La marge restante (environ 11 $ sur chaque palier) sert aux échecs et aux relances ; les deux
échecs du 2026-12-26 en consomment 0,76 $ dans le garde-fou (0,56 + 0,20).

### Premier échec de `parity` (2026-12-26, 19 h 49)

Run `logs/2026-12-26_194906_parity`. Message final : `Input failed after 8 attempts`, code
137. Aucune mesure produite.

* **Cause.** Sur L4, SGLang 1.0.0 choisit par défaut l'attention `flashinfer`, compilée à la
  volée avec `nvcc`. L'image ne le contenait pas.
* **Le 137 n'indique pas un manque de mémoire.** Quand son scheduler échoue, SGLang envoie
  SIGKILL à tout l'arbre de processus, parent compris : cela suffit à produire ce code. Un
  dépassement mémoire n'est pas exclu, mais rien ne le montre, et `memory=` est chez Modal
  une demande, pas une limite.
* **Les 8 tentatives.** `retries=0` ne vaut que pour les exceptions. Quand un conteneur meurt,
  le client Modal relance jusqu'à 8 fois (`MAX_INTERNAL_FAILURE_COUNT`, codé en dur).
* **Coût estimé : au plus 0,21 $** = 11 min 27 s entre lancement et échec, au tarif de
  0,000312 $/s, comme si le GPU avait été facturé tout du long. Le garde-fou garde le plafond
  de 0,56 $. Montant réel : tableau de bord Modal.

Correctif (détail des noyaux dans `docs/verl_sglang.md`) :

| Problème | Réglage |
|---|---|
| `nvcc` absent | toolkit CUDA 13.0 dans l'image, avec une compilation d'essai **pendant la construction**, sans GPU |
| Compilation flashinfer à chaque conteneur | noyaux Triton et échantillonnage PyTorch |
| Échec du moteur déguisé en 137 | il lève maintenant une exception, non relancée |
| Relances après mort du conteneur | `claim_attempt` : un second conteneur s'arrête aussitôt, pour tous les runs |
| Durée | timeout de `parity` : 30 → 20 min |
| Mémoire | 24 → 32 Gio par précaution (+0,06 $/h) ; un seul modèle chargé à la fois ; pics notés dans `metrics.jsonl` (`host_memory`) |

Contrepartie : un run préempté par Modal s'arrête au lieu de reprendre à zéro. Il faut alors
le relancer à la main.

### Second échec de `parity` (2026-12-26, 20 h 53)

Run réduit `logs/2026-12-26_205334_parity` (n=4, 64 tokens, timeout de 10 min). Image, `nvcc`
et noyaux Triton : plus d'erreur. Aucune mesure de parité produite.

* **Erreur.** `NameError: name '_qwen3_5_is_dense' is not defined`, dans `_build_loop`
  (`srt/models/qwen3_5.py`, ligne 1874), à la construction du modèle bouclé.
* **Cause : notre patch.** Il appelait un prédicat absent de SGLang v1.0.0, qui ne définit que
  `_qwen3_5_is_moe`. Le test se contentait d'appliquer le patch et de compiler les fichiers :
  Python ne résout les noms globaux qu'à l'exécution.
* **Correctif.** La boucle est refusée si `_qwen3_5_is_moe(config)` est vrai ou si PP > 1.
* **Garde-fou.** `tests/test_sglang_patch.py` contrôle, sans GPU, les noms globaux des fichiers
  patchés, l'import ajouté et les attributs utilisés par le patch, et exécute `_build_loop`
  sur des configs dense, MoE et PP=2.
* **Coût : plafond de 0,20 $**, compté tel quel par le garde-fou. Montant réel : tableau de
  bord Modal.

### Hypothèses

* Prix Modal relevés le 2026-12-26 (`costs.py`), CPU et mémoire inclus.
* **Supposés, non mesurés** : débit SGLang de 1 500 tokens/s sur L4 et 5 000 sur A100 ;
  2·10¹³ et 10¹⁴ FLOP/s utiles ; 10 min de démarrage GRPO ; 15 s de synchronisation par step ;
  250 tokens par réponse GRPO.
* Construction de l'image et démarrage du conteneur non comptés. **Le tableau de bord Modal
  fait foi.**
* Après `speed` et `grpo-smoke`, corriger ces constantes et relancer `estimate_costs.py`
  avant tout run long.

### Garde-fou

Chaque lancement refuse de partir si `dépensé + plafond > --budget-usd` (25 $ par défaut,
50 $ au maximum). La dépense vient des `logs/*/cost.json` : ne pas les supprimer, et ne pas
lancer deux runs depuis deux copies du dépôt. Un run en échec compte pour son plafond.

### Commandes

`--detach` permet au run de survivre au client. Le pilote passe de 120 à 90 min de timeout
(plafond 5,37 $ au lieu de 7,16 $) : d'après `grpo-smoke`, il devrait durer environ 55 min.

```bash
python scripts/estimate_costs.py                       # gratuit
modal run scripts/modal_eval.py --text-file corpus.txt
modal run scripts/modal_benchmarks.py::parity          # bloquant pour toute la suite
modal run scripts/modal_benchmarks.py::speed
modal run scripts/modal_benchmarks.py::bench --name bench-hf-check --benchmarks gsm8k --n 16 \
    --configs baseline-cache,baseline-nocache,12-15:2:0.5 --timeout-minutes 45
modal run scripts/modal_benchmarks.py::bench --name bench-sglang --backend sglang --batch-size 64
modal run scripts/modal_verl_grpo.py                   # 2 steps
modal run --detach scripts/modal_verl_grpo.py --name grpo-pilot-k2 --steps 50 --timeout-minutes 90 --save-model

# Palier 2 : ajouter --budget-usd 50
modal run --detach scripts/modal_verl_grpo.py --name grpo-pilot-base --loop baseline --steps 50 \
    --timeout-minutes 90 --save-model --budget-usd 50
modal run --detach scripts/modal_benchmarks.py::bench --name bench-trained-k2 --backend sglang --batch-size 64 \
    --n 500 --configs 12-15:2:0.5 --model-id /runs/<run>/checkpoints/global_step_50/actor/huggingface \
    --timeout-minutes 45 --budget-usd 50
```

`--save-model` garde les poids à mi-parcours et à la fin (`global_step_25` et `global_step_50`
pour 50 steps). N'utiliser qu'un checkpoint qui contient le fichier `COMPLETE`, écrit en
dernier. Ces poids servent à évaluer, pas à reprendre l'entraînement : l'état de l'optimiseur
n'est pas sauvegardé. Un checkpoint entraîné avec la boucle garde 24 couches : il doit être
évalué **avec la même boucle**.

## 6. Suivre ou récupérer un run

Le volume `looped-qwen-runs` contient un dossier du même nom que `logs/<run>/`, à jour pendant
le run : à chaque step pour GRPO, au plus toutes les 30 s pour les autres tant que des mesures
arrivent. Ces commandes ne lancent aucun conteneur :

```bash
python scripts/recover_run.py --list
python scripts/recover_run.py <run>                                # pendant ou après, répétable
python scripts/recover_run.py <run> --checkpoints                  # poids inclus, plusieurs Go
python scripts/recover_run.py <run du volume> --into <run local>   # runs antérieurs au correctif
```

Le script importe les métriques verl qui ne l'étaient pas et trace les figures manquantes. Des
notes locales qui diffèrent sont gardées : celles du volume vont alors dans `notes.remote.md`.

| `status` dans `cost.json` | Sens | Coût compté |
|---|---|---|
| `finished`, `failed…`, `stopped at the time limit` | fin normale, erreur, limite de temps | réel |
| `cancelled` | signal reçu ; `last_step` et `last_metrics` donnent l'état | réel |
| `running at its last commit` | encore en cours, **ou** tué sans signal : voir `updated_at` | plafond |
| `client lost: …` | le client est parti ; le run continue peut-être | plafond |

Après une préemption, Modal relance le run depuis le début dans `<run>-2` ; le script rapatrie
les deux. Chaque tentative a son propre timeout, donc le pire cas est le double du plafond
annoncé, que le garde-fou ne compte qu'une fois.

## 7. Contenu de `logs/<run>/`

`config.json`, `metrics.jsonl`, `generations.jsonl` (toutes les réponses), `figures/`,
`cost.json`, `notes.md` (tableaux et exemples choisis par règle, pas à la main). Un run
arrêté par la limite de temps garde ce qui est fait et le marque comme partiel.
