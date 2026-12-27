# BrowseComp-Plus agentique avec BM25 : baseline et GRPO

## État au 2026-12-27

- **Baseline exécutée** (`logs/2026-12-27_092438_browsecomp-agent-k3-n100/`, ≈ 0,11 $,
  n=100 tirées des 830) : exact match 2 %, F1 0,044, `answer_in_docs` 20 %,
  `answer_in_snippets` 6 %, 3,96 recherches en moyenne, 99 % de réponses forcées, format 0 %.
  Ses extraits étaient la **tête** des documents.
- **Code écrit depuis, ni testé ni exécuté** : extraits centrés sur la requête, récompense
  dense, split, GRPO agentique (tests, image, run : aucun). Les scores de la baseline ne sont
  donc pas comparables à ce qui suivra ; la relancer sur le split d'évaluation.

## Faisabilité

- Questions `Tevatron/browsecomp-plus` (MIT, 830) : seules `query_id`, `query`, `answer`
  (et `canary` si présente) sont gardées.
- Corpus `Tevatron/browsecomp-plus-corpus` (100 195 docs) : index BM25 construit en ≈ 60 s et
  ≈ 7,3 Gio de mémoire hôte au plus sur le run de la baseline.
- Qwen3.5-2B est très loin de la difficulté de BrowseComp. Sur l'EM, attendre des valeurs
  proches de 0 ; les autres termes portent le signal.

## Choix

| point | choix |
|---|---|
| retrieval | BM25 de tantivy, stemming anglais, index reconstruit sur le disque du conteneur |
| requête | réduite à ses mots, en minuscules, 64 au plus (pas de syntaxe tantivy) |
| extraits | 3 documents, 700 caractères de chacun, centrés sur les termes de la requête |
| protocole | tool calling natif Qwen3.5, sans few-shot |
| boucle d'évaluation | 4 recherches au plus, puis réponse forcée (`Final answer:` prérempli) |
| moteur d'évaluation | SGLang patché, contexte 8192, température 0 |
| modèle | checkpoint GRPO fenêtre 8–11, `global_step_50` (entraîné en K=2) |
| loop | `8-11:3:0.5` |

**Extraits** (`make_snippet`) : fenêtre avec le plus de mots distincts de la requête, puis le
plus d'occurrences, puis la première. Un mot d'au moins 4 lettres accepte ceux qui partagent
ses 4 premières lettres ; les mots vides anglais sont ignorés. Sans correspondance, tête du
document. Le balisage chat et outil est retiré de tout le document.

## Récompense

```
reward = em + 0.5·f1 + 0.2·answer_in_docs + 0.1·format − 0.05·max(0, n_searches − 2)
```

Constantes `REWARD_*` de `browsecomp.py`. `answer_in_docs` : la réponse figure (mots entiers)
dans le texte complet d'un document récupéré. L'évaluation rapporte aussi `reward`.

Différences entre entraînement et évaluation, à garder en tête en comparant les `reward` :

| | évaluation | verl |
|---|---|---|
| après 4 recherches | réponse forcée | aucune : un 5ᵉ tour qui cherche termine sans réponse |
| `format` | `Final answer:` dans un tour terminé, non forcé | `Final answer:` après la dernière réponse d'outil |
| `n_searches` | recherches exécutées | balises `<tool_call>` écrites, dont une non exécutée |
| longueur d'un tour | 256 tokens | non bornée (4096 pour toute la trajectoire) |
| température | 0 | 1 à l'entraînement, 0 en validation |

La baseline forçait 99 % des réponses : au début de l'entraînement, attendre `em` et `format`
presque nuls dans verl, le signal venant de `answer_in_docs` et de la pénalité de recherche.

## Split

`split_rows(rows, train_n=600, seed=0)` : 600 questions d'entraînement, 230 d'évaluation,
triées par id puis tirées, indépendamment de l'ordre des fichiers. La validation de verl
(64 questions) est **retirée des 600** : 536 servent à l'entraînement. Les 230 ne sont jamais
écrites dans le parquet. `--split sample` (défaut) garde l'ancien tirage sur les 830.

Entraîner sur une partie d'un benchmark contamine celui-ci : les scores du modèle entraîné ne
valent que pour le split d'évaluation, et ne se comparent pas au leaderboard.

## GRPO avec `tool_agent` de verl

| pièce | fichier |
|---|---|
| overlay `ppo_trainer` | `configs/verl_grpo_browsecomp.yaml` |
| outil `search` | `src/looped_qwen/search_tool.py`, `configs/browsecomp_search_tool.yaml` |
| récompense | `src/looped_qwen/browsecomp_reward.py` |
| données, index, commande | `verl_run.prepare_browsecomp`, `verl_run.build_command` |
| lancement | `scripts/modal_browsecomp_grpo.py` |

- **Parser** : `multi_turn.format: qwen3_coder`, qui lit la forme native
  `<function=search><parameter=query>` (lu dans `tool_parser.py`, non exécuté). Il ne lit pas
  le repli JSON de type Hermes que l'évaluation accepte.
- **Outil** : un `BaseTool` chargé par `multi_turn.tool_config_path`, et non un
  `@function_tool` : verl ne donne à ce dernier aucun état par trajectoire. L'outil reçoit la
  réponse attendue par `tools_kwargs`, note les documents récupérés dans
  `agent_data.extra_fields["search"]`, que verl verse dans `extra_info` de `compute_score`.
- **Réglages** : 16 questions × 4 trajectoires, `max_model_len` 8192, prompt 1024,
  réponse 4096 (réponses d'outil comprises, exclues de la loss par `response_mask`),
  `max_tool_response_length` 4096 caractères (le défaut, 256, tronquerait les extraits).

### À vérifier sur le smoke

1. Le run démarre : contrôle strict de verl sur les tokens aux frontières de tours
   (`multi_turn.tokenization_sanity_check_mode`), chargement de l'outil.
2. Dans `generations.jsonl` : les `<tool_call>` sont suivis de `<tool_response>` avec des
   extraits, et le tour s'arrête après l'appel.
3. Dans les lignes `validation` : `n_searches` > 0 et `answer_in_docs` non constant.
4. Questions écartées par `filter_overlong_prompts` (compte dans `verl/console.log`).
5. Mémoire GPU et durée d'un step (A100-80GB, K=3, séquences jusqu'à 5120 tokens).

## Protocole d'appel d'outil

- Prompt : `tokenizer.apply_chat_template(messages, tools=[search(query: str)],
  add_generation_prompt=True, enable_thinking=False)`.
- Appel attendu : `<tool_call><function=search><parameter=query>…</parameter></function></tool_call>`.
- Réponse finale : ce qui suit le dernier `Final answer:`, sinon tout le texte nettoyé.

## Obfuscation

Une question qui n'est pas une phrase arrête le run avant le téléchargement du corpus.
`browsecomp.decrypt_string` suit le schéma de BrowseComp **de mémoire, sans comparaison avec le
script officiel** ; le mot de passe se passe avec `--canary`. Une colonne `canary` est utilisée
d'office.

Les logs contiennent questions et réponses en clair (`generations.jsonl`) : **ne pas les
publier**.

## Lancer

Le garde-fou additionne `logs/*/cost.json` : ≈ 27 $ comptés au 2026-12-27 (plafonds des échecs
inclus), au-dessus de sa limite par défaut de 25 $. Vérifier les crédits sur le tableau de bord
Modal avant de passer `--budget-usd`.

```sh
# 1. smoke, 2 steps (plafond 2,39 $)
modal run scripts/modal_browsecomp_grpo.py --budget-usd 30

# 2. pilote, 50 steps, après lecture du smoke (plafond 7,16 $)
modal run --detach scripts/modal_browsecomp_grpo.py --steps 50 --save-model \
    --timeout-minutes 120 --budget-usd 37 --name grpo-browsecomp-pilot

# 3. évaluation sur les 230 : baseline, puis modèle entraîné
modal run --detach scripts/modal_browsecomp.py::agent --split eval --n 230 --name browsecomp-eval-base
modal run --detach scripts/modal_browsecomp.py::agent --split eval --n 230 --name browsecomp-eval-grpo \
    --model-id /runs/<run du pilote>/checkpoints/global_step_50/actor/huggingface
```

Ajouter `--canary '...'` partout si les questions sont chiffrées. Les durées supposées du
script (900 s de démarrage, 90 s par step) ne sont pas mesurées ; elles ne servent qu'à
l'estimation affichée.

## Limites

- La présence de la réponse est une correspondance de mots : les réponses courtes (année,
  nombre) donnent des faux positifs, que la récompense `answer_in_docs` paie aussi.
- Le terme `answer_in_docs` récompense la recherche, pas la conclusion.
- L'exact match ne remplace pas le juge LLM du protocole officiel. BM25 seul, pas de rappel
  sur `gold_docs`.
- Le checkpoint de départ a été entraîné sur GSM8K, en K=2, sans outils.
- LESSONS.md : K=3 était inférieur à K=2 en training-free. Un témoin K=2 ou non bouclé
  demanderait des runs en plus (`--loop baseline` à l'entraînement, `--config baseline-nocache`
  à l'évaluation).

## Pilote GRPO agentique (2026-12-27, récompense dense)

Implémenté : snippets centrés sur les termes de la requête, récompense dense
EM + 0,5·F1 + 0,2·answer_in_docs + 0,1·format − 0,05·max(0, recherches−2),
split déterministe 600 train / 230 éval (val verl 64 retirées du train, 536 restantes),
outil `search` BaseTool verl (tantivy, snippets centrés), parser `qwen3_coder`,
`answer_in_docs` transmis via `extra_fields` à `compute_score`.

- Smoke 2 steps : OK après deux échecs de préparation (canary absent), coût réel 0,72 $.
  Reward train −0,063 → −0,088, val reward −0,022, EM val 0, format val 0,44.
- Pilote 15 steps (réduit de 20–30 pour les crédits), batch 16×4, K3 α=0,5 fenêtre 8–11,
  départ checkpoint GRPO GSM8K K2, full fine-tuning, coût réel 2,50 $.
  Reward train : −0,048 (step 2) → 0,174 (step 15), montée régulière dès le step 6.
- Éval split 230 (température 0, max 4 recherches), avant → après :
  EM 0,9 % → 1,3 % (IC larges, non significatif), F1 0,046 → 0,044,
  format spontané 1,7 % → 81,3 %, réponses forcées 97,4 % → 9,1 %,
  recherches moyennes 3,93 → 1,43, answer_in_docs 17,0 % → 13,5 %,
  answer_in_snippets 6,1 % → 5,2 %, reward dense −0,030 → 0,133.
  Lecture : le pilote a surtout appris à conclure tôt au bon format ; il cherche
  moins, donc récupère un peu moins souvent la réponse. EM inchangé à ce n.
- Coûts réels : smoke 0,72 $ + pilote 2,50 $ + évals 0,16 + 0,21 $ ≈ 3,59 $.
- Suite demandée par Ismaël (2026-12-27) : prochains entraînements en LoRA plutôt
  que full FT. Proposition dimensionnée, non lancée : LoRA rang 32, alpha 64,
  lr 1e-5, 30 steps même protocole, ~4–5 $ estimés (rollout inchangé, actor moins
  cher) ; pénalité de recherche à adoucir ou bonus answer_in_docs à renforcer pour
  éviter l'effondrement du nombre de recherches.
