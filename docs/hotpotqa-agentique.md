# HotpotQA agentique avec BM25 : GRPO LoRA, loopé K=3 contre témoin

## État au 2026-12-27

Code écrit, **rien n'a été lancé sur Modal**. Les tests CPU de `tests/test_hotpotqa.py` restent à
exécuter (`.venv/bin/pytest`). Les clés LoRA ont été lues dans le code de verl, pas exécutées.

## Question

Deux GRPO identiques en parallèle, à partir des mêmes poids : la boucle (fenêtre 8–11, K=3, α=0,5)
apprend-elle mieux que le modèle non bouclé à chercher et répondre sur HotpotQA ?

## Choix

| point | choix | raison |
|---|---|---|
| données | `hotpotqa/hotpot_qa`, `distractor`, split `train` | la validation officielle reste libre |
| split | ids triés puis mélangés (graine 0) : 500 éval, puis 8192 pool | disjoint, indépendant de l'ordre des fichiers |
| validation verl | 64 premières questions du pool, retirées du train (8128 restantes) | |
| corpus | paragraphes de tous les contextes de `train`, titre + phrases, dédupliqués par (titre normalisé, texte) | imite une recherche *fullwiki* contenant les paragraphes utiles ; aucun label |
| retrieval | BM25 tantivy (`BM25Index`), 3 résultats, extraits de 700 caractères centrés sur la requête, 4 recherches au plus | identique à BrowseComp |
| protocole | tool calling natif Qwen, même prompt système que BrowseComp | |
| récompense | `F1 + 0,1·format` | consigne : ni terme EM, ni `answer_in_docs`, ni pénalité de recherche |
| départ | `global_step_50` du GRPO GSM8K fenêtre 8–11 (K=2), pour les deux bras | mêmes poids ; le témoin n'a pas de boucle |
| adaptateurs | LoRA rang 32, α 64, tous les linéaires, lr 1e-5 | consigne antérieure (LoRA) |

Le corpus réutilise les paragraphes distracteurs : sa taille (quelques centaines de milliers,
**non mesurée**) est écrite dans les notes et `metrics.jsonl` (`kind: corpus`) de chaque run.

## Récompense

`F1` est le recouvrement de tokens après normalisation HotpotQA (yes/no : tout ou rien).
`format` vaut 1 si la réponse suit `Final answer:`. `acc` (EM), `n_searches` et `answer_in_docs`
sont rapportés par `hotpotqa_reward.compute_score` mais n'entrent pas dans le score. Une
recherche ne coûte rien : le plafond de 4 (5 tours) est la seule limite.

Mêmes différences entre évaluation et verl que pour BrowseComp
([`browsecomp-agentique.md`](browsecomp-agentique.md)) : réponse forcée à l'évaluation seulement,
température 1 à l'entraînement, `n_searches` compté sur les balises écrites par verl.

## LoRA et checkpoints

| clé Hydra | valeur |
|---|---|
| `actor_rollout_ref.model.lora_rank` | 32 |
| `actor_rollout_ref.model.lora_alpha` | 64 |
| `actor_rollout_ref.model.target_modules` | `all-linear` |
| `actor_rollout_ref.model.lora.merge` | `true` |
| `actor_rollout_ref.actor.optim.lr` | 1e-5 |
| `actor_rollout_ref.rollout.load_format` | `safetensors` |

Lu dans verl au commit épinglé (`.vendor_src/verl`), **non exécuté** :

- le moteur FSDP active LoRA par les clés plates `lora_rank`, `lora_alpha`, `target_modules` ;
- avec `lora.merge=true`, verl envoie à SGLang les poids fusionnés (mise à jour de poids
  ordinaire, sans adaptateur) ;
- l'export `hf_model` passe par `_get_hf_export_per_tensor_param`, qui **fusionne les
  adaptateurs** : `checkpoints/global_step_N/actor/huggingface` devrait être un modèle complet.

Le script le vérifie (`checkpoint_kind`). S'il ne trouvait qu'un adaptateur, il le fusionnerait
par PEFT dans `actor/merged_hf` ; les notes disent lequel des deux cas s'est produit. Aucun
adaptateur seul n'est conservé (`save_contents: [hf_model]`), donc pas de reprise LoRA.

`all-linear` couvre aussi les linéaires de la tour visuelle, sans gradient ici.

## Dimensionnement

- Batch 16 questions × 4 trajectoires, 72 steps = 1152 questions (moins d'une époque).
- A100-80GB, 8 cœurs, 64 Gio : ≈ 0,000994 $/s.
- Durée supposée : 900 s + 72 × 100 s = 8100 s ≈ **8,05 $ par bras**.
- Timeout 165 min (9900 s) : plafond **9,84 $** < 10 $. verl est arrêté à 9660 s.
- Référence : ≈ 106 s/step en K=3 sur BrowseComp (full FT). À ce rythme, 900 + 72 × 106 = 8532 s, marge ~19 min avant l'arrêt à 9660 s, de quoi absorber
  la construction d'index HotpotQA (corpus plus gros que BrowseComp, non mesurée). 80 steps
  ne laissaient que 280 s de marge : ramené à 72. Si un bras est malgré tout arrêté à la
  limite, comparer les deux au dernier checkpoint commun (20, 40, 60).
- Garde-fou : `BUDGET_TOTAL_USD` passe de 50 à 70 (+20 $ autorisés le 2026-12-27). Il vérifie le
  total ; la limite de 10 $ par bras vient du timeout.
- Évaluations (L4) : plafond ≈ 0,8 $ pièce (40 min), quatre au total, en plus des 20 $
  d'entraînement. Un smoke de 2 steps (plafond ≈ 2,4 $) est lui aussi en plus.

## Lancer

```sh
# 0. tests
.venv/bin/pytest

# 1. smoke conseillé : valide les clés LoRA, l'index et le checkpoint
modal run scripts/modal_hotpotqa_grpo.py --steps 2 --timeout-minutes 40 --name grpo-hotpotqa-smoke

# 2. les deux bras, dans deux terminaux
modal run --detach scripts/modal_hotpotqa_grpo.py --name grpo-hotpotqa-k3
modal run --detach scripts/modal_hotpotqa_grpo.py --name grpo-hotpotqa-control --loop baseline

# 3. évaluation sur les 500, avant
modal run --detach scripts/modal_hotpotqa.py::agent --name hotpotqa-before-k3
modal run --detach scripts/modal_hotpotqa.py::agent --name hotpotqa-before-control --config baseline-cache

# 4. après (merged_hf à la place de huggingface si les notes le disent)
modal run --detach scripts/modal_hotpotqa.py::agent --name hotpotqa-after-k3 \
    --model-id /runs/<run k3>/checkpoints/global_step_80/actor/huggingface
modal run --detach scripts/modal_hotpotqa.py::agent --name hotpotqa-after-control --config baseline-cache \
    --model-id /runs/<run témoin>/checkpoints/global_step_80/actor/huggingface

# 5. analyse locale
python scripts/analyze_hotpotqa.py --train-loop logs/<run k3> --train-control logs/<run témoin> \
    --eval-loop-before logs/<...> --eval-loop-after logs/<...> \
    --eval-control-before logs/<...> --eval-control-after logs/<...>
```

L'analyse écrit `logs/comparison/hotpotqa-{reward,eval}.png` et `hotpotqa-summary.md` :
courbes de récompense, barres avant/après avec IC 95 %, différences appariées (après − avant
par bras, loopé − témoin après, différence de différences) sur EM, F1, récompense et recherches.

## Vérifications sur le smoke

1. Le log montre les adaptateurs LoRA (paramètres entraînables ≪ total) et aucune clé Hydra refusée.
2. SGLang démarre avec `load_format: safetensors` et la boucle ; `training/rollout_probs_diff_mean`
   reste petit après le premier step (poids fusionnés bien synchronisés).
3. Les notes disent que le checkpoint est un modèle complet.
4. Taille du corpus, durée de préparation et mémoire hôte (l'index est construit à côté du
   chargement du modèle).
5. Durée d'un step, à comparer aux 100 s supposés.

## Limites

- Une graine par bras : les IC ne couvrent que le tirage des questions.
- Le corpus vient des contextes de `train` : les questions d'éval y ont leurs paragraphes, comme
  dans un corpus Wikipedia, mais il est bien plus petit qu'un *fullwiki* réel. Les scores ne se
  comparent pas aux résultats publiés.
- L'éval est tirée du split `train` de HotpotQA, pas de la validation officielle.
- Le départ a été entraîné en K=2 sur GSM8K ; il est évalué ici en K=3 ou sans boucle. Les deux
  bras ne partent donc pas forcément au même niveau : lire la différence de différences.
- Récompense sans pression sur le nombre de recherches ni sur le retrieval : le modèle peut
  apprendre à répondre de mémoire.
