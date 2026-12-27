# Rapport de nuit — 2026-12-27

## Résultat principal

**La fenêtre 8–11, K=2, α=0,5, sans aucun entraînement, bat le modèle non
loopé sur 1 500 items appariés : +2,4 points [IC bootstrap 95 % : +0,5 ;
+4,2].** C'est la première configuration loopée avec un avantage mesurable
et crédible. La fenêtre 12–15 utilisée jusqu'ici était simplement la
mauvaise fenêtre pour ce modèle hybride.

| Benchmark (n=500 chacun) | Base non loopé | Loopé 8–11 K2 α=0,5 | Δ apparié |
|---|---:|---:|---:|
| GSM8K | 64,4 | **66,2** | +1,8 [−1,4 ; +4,8] |
| MATH | 37,0 | **37,2** | +0,2 [−3,0 ; +3,6] |
| HotpotQA EM | 43,2 | **48,4** | **+5,2 [+2,4 ; +8,2]** |
| HotpotQA F1 | 0,557 | **0,616** | — |
| **Total 1 500 items** | | | **+2,4 [+0,5 ; +4,2]** |

Run : `logs/2026-12-27_014546_bench-base0-n500`. Figure :
`logs/comparison/fenetre-8-11-n500.png`. Surcoût d'inférence mesuré
précédemment pour K=2 : environ −14 % de throughput, zéro paramètre en plus.

## Comment on y est arrivé

### 1. Sweep α/K/fenêtre training-free (n=200/100/100)

`logs/2026-12-27_002722_sweep-alpha-base`, figure
`logs/comparison/sweep-alpha-fenetre.png`.

- **8–11 K2 α=0,5 : 67 / 37 / 46** (GSM8K/MATH/HotpotQA EM), à parité ou
  au-dessus de la base (67,5 / 36 / 45) partout. Meilleure fenêtre.
- 12–15 K2 α=(1 ; 0,5) : 67 / 35 / 43, mieux que α=(0,5 ; 0,5)
  (65,5 / 33 / 38) mais sous 8–11.
- 16–19 K2 : 65,5 / 38 / 40. 8–15 K2 (8 couches) : 63 / 32 / 48.
- K3 α=1/3 : 64 / 34 / 39, mieux que K3 α=0,5 (59,5 / 30 / 37) — la
  prédiction α=1/K tient, mais K=3 reste inférieur à K=2.
- K4 α=0,25 : 61,5 / 36 / 39. Plus de boucle ≠ mieux, même à α=1/K.
- K1 α=0,5 (amortissement seul) : 59,5 / 33 / 47 — amortir le premier
  passage coûte cher sur GSM8K.

Checkpoint GRPO loopé évalué sans boucle (K1 α=1) :
72 / 40 / 46, exactement le niveau du témoin GRPO, au-dessus de sa propre
évaluation loopée (71,5 / 32 / 44). Confirmation : **le GRPO n'a pas appris
à se servir de la boucle**, il a amélioré les poids en général.

### 2. SFT de la fenêtre seule (recette Xie et al.)

Nouveau code : `scripts/modal_sft.py`, `src/looped_qwen/sft.py`,
`docs/sft-fenetre.md`, 227+ tests CPU. Fenêtre 8–11 dégelée, reste gelé,
témoin non loopé entraîné à l'identique (mêmes données, même ordre).

- **Chat, 400 steps, lr 1e-5** : loopé 61,5 / 34 / 49 contre témoin
  57,5 / 32 / 49. Loopé devant partout, mais sous la base few-shot :
  transfert de format.
- **Chat, 110 steps, lr 5e-6** : loopé 58,5 / 39 / 51 contre témoin
  59,5 / 32 / 49 ; à n=500 MATH 34,8 contre 35,4, HotpotQA 50,0 contre
  46,4. Ablation K1 du checkpoint loopé inférieure à K2 partout :
  la boucle est utilisée.
- **Fewshot, 110 steps, lr 5e-6** : loopé **61,8 / 37,8 / 50,0** (n=500)
  contre témoin SFT 58,8 / 37,0 / 44,0 et base-0 64,4 / 37,0 / 43,2.
  Le loopé SFT bat le témoin SFT partout et la base sur MATH/HotpotQA,
  mais reste sous la base sur GSM8K : la SFT GSM8K dégrade GSM8K
  few-shot pour les deux bras, le loopé récupère une partie.
  Ablation K1 : 60,6 GSM8K n=500, donc +1,2 dû à la boucle elle-même.
  Figure : `logs/comparison/sft-fewshot-n500.png`.
- Évaluation chat zero-shot : base-0 loopé 8–11 GSM8K 73,5 contre 72,0
  non loopé, HotpotQA 48 contre 45 ; MATH tronqué (format). Les SFT
  chat restent sous base-0 en chat aussi.

### 3. Ce qui ne marche pas

- GRPO seul sur boucle non entraînée (déjà établi, confirmé par K1).
- K≥3, même à α=1/K. Fenêtre large 8–15. Fenêtre 12–15/16–19.
- SFT chat longue : dérive de format, HotpotQA chat effondré (réponses
  longues). SFT GSM8K seule : oubli, GSM8K few-shot en baisse pour les
  deux bras.

## Coûts

Variante lr 1e-5 fewshot : loopé 62,8 / 37,6 / 49,6 contre témoin 57,2 / 36,6 / 46,6 (n=500), même conclusion.

Garde-fou Modal : 22,9 $ comptés sur 25 $ de crédits (plafonds
de runs en cours inclus ; le réel est inférieur, tableau de bord Modal
faisant foi). Runs de la nuit : sweep 0,38 $ + 0,2 $ environ, SFT
≈ 0,3–0,5 $ par bras, benchmarks n=500 ≈ 0,1–0,2 $ pièce. Aucun
dépassement des 25 $ de crédits. Push GitHub en attente d'approbation.

## Pistes

1. **Exploiter 8–11 training-free** : tester 4–7 et 8–11 α=(1 ; 0,5),
   K=2 sur d'autres benchmarks (ARC, BBH, code) pour vérifier que
   l'avantage HotpotQA se généralise ; mesurer le surcoût exact.
2. **SFT mixte** (GSM8K + MATH + données générales/QA) fenêtre 8–11
   pour ne plus perdre GSM8K ; ou SFT sur solutions vérifiées du modèle
   lui-même (rejection sampling), distribution préservée.
3. **GRPO par-dessus la SFT fewshot** ou directement sur 8–11
   training-free, avec filtrage des groupes uniformes (DAPO/Dory).
4. Diagnostics mécanistiques sur 8–11 : pourquoi cette fenêtre ?
   cos(Δ1, Δ2), portes DeltaNet, logit lens par itération.
5. Seconde graine SFT fewshot pour confirmer +3 GSM8K / +6 HotpotQA
   contre témoin.

## Addendum du matin — GRPO sur la fenêtre 8–11

Après le rapport de nuit, GRPO 50 steps directement sur la fenêtre
8–11 (K=2, α=0,5, même protocole, seed 0 ; 3,07 $ réels) : reward des
10 derniers steps **0,880**, contre 0,877 (témoin non loopé) et 0,853
(ancienne fenêtre 12–15).

Benchmarks n=500 des deux bras (`logs/2026-12-27_075547_bench-grpo-8-11-n500/`,
0,15 $ ; `logs/2026-12-27_080347_bench-grpo-baseline-n500/`, 0,13 $) :

| Benchmark (n=500) | Témoin GRPO non loopé | Loopé 8–11 + GRPO | Δ |
|---|---:|---:|---:|
| GSM8K | 69,6 | **71,2** | +1,6 |
| MATH | 36,4 | **38,6** | +2,2 |
| HotpotQA EM | 44,6 | **46,8** | +2,2 |
| HotpotQA F1 | 0,569 | **0,599** | — |
| **Moyenne** | 50,2 | **52,2** | **+2,0** |

Le GRPO n'a pas gommé l'avantage de la bonne fenêtre (+2,4 en
training-free, +2,0 après GRPO) : il l'a conservé en le déplaçant vers
GSM8K, la tâche entraînée, HotpotQA reculant de 48,4 à 46,8. Limites :
une seule graine, écarts par tâche dans les IC individuels. Figures :
`logs/comparison/reward-grpo-8-11.png`,
`logs/comparison/grpo-8-11-vs-temoin-n500.png`.
