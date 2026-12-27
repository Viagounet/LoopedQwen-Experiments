# SFT de la fenêtre bouclée (étape 1 du protocole de Xie et al. 2026)

État au 2026-12-27 : code et tests CPU écrits, **aucun run GPU**. Les durées et les coûts
sont des estimations. Contexte : [`analyse-grpo.md`](analyse-grpo.md), piste P4.

## 1. Question

Une SFT courte de la fenêtre seule la rend-elle capable de relire sa propre sortie ?
Comparaison : fenêtre bouclée contre témoin non bouclé, **entraîné à l'identique**. Le
résultat publié (+4,8 points) est celui de SFT puis RLVR. Ce script ne fait que la SFT.

## 2. Protocole

| Élément | Choix |
|---|---|
| Modèle | `Qwen/Qwen3.5-2B-Base` |
| Données | GSM8K train, même mélange que le GRPO ; les 64 questions de validation du GRPO sont exclues et servent de held-out |
| Format | `--data-format chat` (défaut) : prompt du GRPO (`gsm8k_row`, template chat, `enable_thinking=False`), puis solution et `eos`. `fewshot` : prompt brut du benchmark GSM8K, puis ` solution`, `#### nombre` et `eos` |
| Solutions | celles de GSM8K, **sans** les annotations `<<a+b=c>>` |
| Loss | entropie croisée sur la réponse seule, prompt et padding masqués |
| Entraînable | les couches de la fenêtre ; prélude, coda, norme, tête, embeddings et vision gelés (`--train-all` : modèle texte et tête) |
| Optimiseur | AdamW, lr 1e-5, warmup linéaire 10 steps puis cosinus, weight decay 0,01, clip 1,0 |
| Volume | 110 steps × 16 exemples, 768 tokens max (les exemples plus longs sont écartés, pas coupés) |
| Précision | calcul en bf16, copie maîtresse fp32 des poids entraînables (un pas de 1e-5 serait arrondi à zéro en bf16) |
| Appariement | graine 0 ; l'ordre des données ne dépend pas du bras (`train_fingerprint` dans `config.json`) |

Si la mémoire manque, le micro-batch est divisé par deux avec accumulation : la mise à jour
reste celle du batch de 16.

## 3. Commandes

Depuis la racine du dépôt (le garde-fou lit `logs/*/cost.json`).

```bash
# bras loopé
modal run --detach scripts/modal_sft.py --loop 12-15:2:0.5 --name sft-k2
# témoin : même fenêtre entraînable, sans boucle
modal run --detach scripts/modal_sft.py --loop baseline --window 12-15 --name sft-base
```

Fenêtre à deux motifs (plus proche du quart médian de Xie et al.) :

```bash
modal run --detach scripts/modal_sft.py --loop 8-15:2:0.5 --name sft-k2-w8
modal run --detach scripts/modal_sft.py --loop baseline --window 8-15 --name sft-base-w8
```

`--window` est obligatoire pour le témoin : un défaut pourrait entraîner d'autres couches que
le bras loopé. Autres options : `--steps`, `--batch-size`, `--micro-batch-size`, `--lr`,
`--warmup-steps`, `--max-length`, `--seed`, `--train-all`.

Évaluation (chaque modèle avec **sa** configuration ; `<run>` est le nom du dossier de logs) :

```bash
modal run --detach scripts/modal_benchmarks.py::bench --name bench-sft-k2 --backend sglang --batch-size 64 \
    --configs 12-15:2:0.5 --model-id /runs/<run-sft-k2>/checkpoints/final
modal run --detach scripts/modal_benchmarks.py::bench --name bench-sft-base --backend sglang --batch-size 64 \
    --configs baseline-cache --model-id /runs/<run-sft-base>/checkpoints/final
```

N'utiliser qu'un checkpoint qui contient `COMPLETE`. Un run arrêté par la limite de temps
écrit `checkpoints/partial_step_<n>` : ne pas le comparer à un bras complet.

Le checkpoint ne contient pas la tête MTP (`mtp.*`) de la source : transformers ne la charge
pas et SGLang la saute. C'est noté dans `notes.md`. Toute autre différence de noms de tenseurs
fait échouer la sauvegarde.

## 4. Sorties

`logs/<run>/` : `config.json` (avec les empreintes des données), `metrics.jsonl`
(`sft_step` : loss, lr, norme du gradient, tokens/s, mémoire, `iter<k>_update_rel` et
`iter<k>_rms_out` pour le bras loopé ; `sft_val` : loss held-out avant et après), `cost.json`,
`notes.md`, figures. Chaque step est écrit sur le volume ; récupération :
`python scripts/recover_run.py <run>` (`--checkpoints` pour les poids).

## 5. Coût

A100 80 Go, 4 cœurs, 32 Gio : 3,13 $/h.

| | Estimé | Plafond (timeout 45 min) |
|---|---|---|
| Un bras 12-15 (K=2 ou témoin) | ≈ 24 à 26 min, ≈ 1,3 $ | 2,35 $ |
| Les deux bras | ≈ 2,6 $ | 4,70 $ |
| Bench de chaque checkpoint (L4) | ≈ 0,1 $ (mesuré : 0,07 à 0,08 $) | 1,19 $ |

Hypothèses non mesurées : 1 500 tokens/s (le run `speed` a mesuré 1 700 à 1 900 en
forward + backward sur L4), 700 tokens par exemple après padding, 10 min de démarrage et de
sauvegarde. Construction de l'image non comptée.

Au 2026-12-27, le garde-fou compte ≈ 18,56 $, dont 2,37 $ de plafonds pour les deux runs
`sweep-alpha` restés au statut `launched` : il reste ≈ 6,44 $ sous 25 $. Les deux bras
passent, puis les deux benchmarks à condition que les runs SFT soient terminés (leur coût
réel remplace alors leur plafond). Une préemption Modal relance le run depuis le début : le
pire cas est alors le double du plafond.

## 6. Lecture et limites

* Critère : loopé-SFT − témoin-SFT ≥ 0 sur les 400 items appariés, MATH regardé à part.
  Avec n = 200/100/100, un écart de moins de ≈ 5 points sur 400 items n'est pas détectable.
* Différences avec Xie et al. : solutions GSM8K (pas celles d'un enseignant), damping α
  scalaire (pas de porte ancrée), modèle 2B, pas de RLVR ensuite.
* La SFT est au format chat, les benchmarks par défaut en few-shot brut : ils mesurent un
  transfert. `bench --format chat` évalue avec le template chat, en zero-shot. Ce n'est pas
  exactement le prompt d'entraînement : celui-ci contient les trois exemples de `gsm8k_row`.
* La loss held-out n'est pas comparable entre bras comme mesure de qualité : seuls les
  benchmarks tranchent.
