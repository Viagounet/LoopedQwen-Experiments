# Analyse : GRPO loopé (K=2) contre témoin, 2026-12-27

Analyse faite sur CPU, uniquement à partir des logs existants. Aucun run Modal lancé.

* Script reproductible : `.venv/bin/python scripts/analyze_grpo.py` (≈ 15 s, numpy et matplotlib seulement).
* Chiffres : `logs/comparison/analyse-grpo.json`. Sauf mention contraire, tout nombre de ce
  document en vient.
* Figures : `logs/comparison/analyse-courbes.png`, `analyse-ecart-apparie.png`,
  `analyse-benchmarks-apparies.png`.
* Runs utilisés :

| Rôle | Run |
|---|---|
| Benchmarks sans entraînement (base, K2, K3) | `logs/2026-12-26_215020_bench-sglang` |
| GRPO loopé 12–15, K=2, α=(0,5 ; 0,5) | `logs/2026-12-26_234954_grpo-pilot-k2` |
| GRPO témoin | `logs/2026-12-27_000937_grpo-baseline` |
| Benchmarks après GRPO (step 50) | `logs/2026-12-27_005827_bench-grpo-looped`, `…_bench-grpo-baseline` |

Notation : **base-0**, **K2-0**, **K3-0** = modèle d'origine sans entraînement (non bouclé,
bouclé K=2, K=3) ; **base-G**, **K2-G** = après 50 steps de GRPO (témoin, loopé).

## 0. En bref

1. **Le GRPO a amélioré les deux modèles d'autant.** Reward d'entraînement : la pente est
   identique (+0,046 par 10 steps pour le témoin et pour le loopé ; différence −0,0006
   ± 0,0064). Gain entre les 10 premiers et les 10 derniers steps : +17,3 points
   d'exactitude pour le témoin, +17,6 pour le loopé.
2. **L'écart du loop ne s'est ni creusé ni comblé.** Sur l'ensemble des rollouts, apparié
   par question : −1,5 point d'exactitude [−2,4 ; −0,6] et −2,2 points de format
   [−2,7 ; −1,7]. **Parmi les réponses au bon format, l'exactitude est la même**
   (steps 31–50 : 80,0 % contre 80,0 %, différence appariée −0,8 [−2,2 ; +0,6]). Pendant
   l'entraînement, le handicap du loop vient donc des réponses sans `#### <nombre>`, pas
   d'un raisonnement plus faux.
3. **Benchmarks, effet du loop après GRPO** : GSM8K −0,5 [−7 ; +6], MATH −8 [−16 ; 0] (McNemar p = 0,08),
   HotpotQA EM −2 [−8 ; +3]. Sur les 400 items mis ensemble : −2,75 [−6,75 ; +1,25],
   contre −3,5 [−7,25 ; +0,25] avant GRPO. **Le loop reste derrière, sans preuve
   significative**, et le GRPO ne l'a pas réparé. Le « 71,5 contre 72 » de GSM8K n'est pas
   un rattrapage : avant GRPO, l'écart était déjà de −2 [−7,5 ; +3,5].
4. **Le GRPO a changé le style du loopé, pas celui du témoin.** Part de réponses en LaTeX :
   11 % → 77 % pour le loopé, 8 % → 6 % pour le témoin. Markdown (`**`, listes,
   `---`) : 5 % → 46 % contre 3 % → 0,4 %. Ce style n'est pas récompensé (§ 2.4) : il
   allonge les réponses (+27 % de tokens au step 50) et fait perdre le marqueur final.
5. **Diversité.** Les 8 réponses d'une même question convergent nettement chez le témoin
   (similarité de Jaccard sur 3-grammes : 0,10 → 0,31), beaucoup moins chez le loopé
   (0,08 → 0,14). Son entropie plafonne à 0,25 nat/token, contre 0,17. La diversité
   gardée par le loopé porte sur la forme : il ne propose pas plus de réponses distinctes
   (1,9 contre 2,0 par groupe de 8).
6. **Avec cette configuration, aucun mécanisme ne peut « apprendre à boucler ».** On a
   50 steps à lr 1e-6 constant, une récompense binaire sur GSM8K, un seul passage
   on-policy par batch (`ppo_kl` = 0, `pg_clipfrac` = 0 : c'est du REINFORCE avec une
   baseline de groupe), et des poids partagés entre les itérations. Le GRPO a affiné la
   politique (entropie ÷ 3, format) sans corriger le décalage de distribution que la
   boucle impose à la fenêtre.
7. **Un défaut de protocole compte dans l'interprétation.** Le GRPO entraîne et valide au
   **format chat** (`user … assistant <think></think>`), alors que les benchmarks utilisent
   un **prompt few-shot brut**, sans template. Les benchmarks mesurent donc un transfert de
   format. Cela explique que la dérive LaTeX/markdown soit absente des benchmarks (0 % de
   LaTeX en GSM8K dans les 5 conditions).
8. **Littérature (second passage, 2026-12-27, références revérifiées sur arXiv).** Le
   résultat central est conforme à ce que publient les travaux qui ont réussi à boucler
   un modèle pré-entraîné : **aucun n'y parvient par RL seul**. Tous passent par une phase
   dense (SFT, pré-entraînement continu ou distillation), et c'est seulement ensuite que
   le RL apporte un gain. Trois travaux portent sur notre famille de modèles :
   * Xie et al. (2026) bouclent des hybrides Qwen3.5 : SFT de la fenêtre, puis RLVR ;
   * LoopRes (Zhao X. et al., 2026) boucle **Qwen3.5-2B lui-même** par SFT seule ;
   * Sukthanker et Cameron (2026) observent qu'après GRPO, les boucles Qwen3.5 de 4B et
     9B ne font que rejoindre leur jumeau non bouclé.

   α = 1/K est la règle canonique de deux papiers indépendants (Chen L. et al., 2026 ;
   Wang S. et al., 2026). La littérature ne dit rien des réponses vides HotpotQA ni du
   MATH niveaux 4–5, et elle relativise « lr trop faible ».

   **Conséquence pour les pistes** : la piste dense la moins chère n'est plus le
   pré-entraînement continu, mais une **SFT de la fenêtre seule** (§ 8, P4 révisé).

   Le tableau ci-dessous donne le bilan par hypothèse. Le détail et les chiffres sont
   dans les paragraphes **Littérature** des sections concernées, la bibliographie en § 10.

| Hypothèse de cette analyse | Ce que dit la littérature | Section |
|---|---|---|
| Le GRPO court ne répare pas la boucle | **Soutenue.** Aucun travail ne rend fonctionnel un modèle bouclé a posteriori par RL seul. Sur des boucles Qwen3.5 entraînées, le GRPO ramène seulement le loopé au niveau de son jumeau (Sukthanker et Cameron, 2026). Le RL peut même **fuir la profondeur** : chez Marchenko et al. (2026), il replie la porte de sortie sur les premières itérations. Il marche sur des modèles déjà bouclés au pré-entraînement (Ouro, Dory). | 2.3 |
| Le retard du loopé tient au format | **Compatible, non tranchée.** Le RLVR sur Qwen gagne beaucoup par la forme (récompense de format seule : +13,8 points sur MATH-500). Les boucles entraînées **raccourcissent** les réponses, la nôtre les allonge : signe d'un décalage, pas d'un « calcul en plus ». | 2.2 |
| Dérive LaTeX/markdown | **Mécanisme plausible** (amplification d'un comportement déjà probable). L'explication par le biais du clip **ne s'applique pas** : le clip ne joue jamais ici. **Piste nouvelle** : dans les hybrides, le style et la langue sont portés par l'état récurrent, la copie exacte par l'attention (Afendulev et al., 2026). La boucle rejoue précisément les états DeltaNet. | 2.4 |
| α = 1/K conserve l'échelle | **Fortement soutenue** en théorie. C'est la mise à jour canonique de deux papiers indépendants, et notre K=2, α=0,5 en est exactement le cas K=2. Les gains attendus sans entraînement restent minimes (≤ 1 point). | 6 |
| Réponses vides HotpotQA | **Rien dans la littérature sur ce symptôme.** Indices indirects : les modèles bouclés échouent sur les questions à deux sauts sans chaîne de pensée (0 %, Marlin), et l'état récurrent des hybrides pilote le comportement global. Consigne de mesure : lentilles par itération (coda lens, lentille ajustée), pas le logit lens brut. | 4.2, 7.2 |
| −8 sur MATH niveaux 4–5 | **Non tranchée.** Les boucles entraînées aident surtout la composition. Sans entraînement, les gains publiés portent sur la connaissance, pas sur les maths difficiles. Réinjecter l'entrée aide les tâches de contexte mais coûte 2,5 à 3,6 points sur GSM8K et MATH (Huang B. et al., 2026). | 5 |
| Signal saturé dès le step 30 | **Soutenue** : filtrage dynamique de DAPO, filtrage 0 < reward < 1 de Dory1.0, loi entropie–performance de Cui et al. | 2.1 |
| lr 1e-6 trop faible | **Plutôt infirmée comme cause principale.** 1e-6 est le lr standard du RLVR, y compris sur des modèles bouclés (Zhang B. et al. ; Xie et al.). Ce qui bride l'apprentissage, c'est la nature du signal et le périmètre entraîné. | 6 |

## 1. Méthode

* **Appariement.** Avec `data.seed=0`, les deux runs ont vu les **mêmes 32 questions** à
  chaque step : 1 600 questions distinctes, vérifié dans `generations.jsonl`. Toutes les
  comparaisons d'entraînement sont appariées par (step, question), sur 8 rollouts chacune.
  Les benchmarks sont appariés par item. Avec ce plan, la variance due à la difficulté des
  questions disparaît : la corrélation entre les deux runs de l'exactitude par step est de
  0,94, et encore de 0,90 une fois la tendance retirée.
* **Intervalles.** Bootstrap percentile 95 % sur les unités indépendantes (questions ou
  items). Pour les benchmarks, on donne aussi le test de McNemar exact sur les paires
  discordantes. Environ 20 contrastes sont testés : un intervalle qui frôle 0 ne vaut pas
  une preuve.
* **Format et exactitude.** Récompense = 1 si la réponse est juste, + 0,1 pour exactement
  un `#### <nombre>`. Un rollout est donc « juste » (1,1), « mauvais nombre » (0,1) ou
  « sans marqueur valide » (0).
* **Équations.** Chaque `a op b [op c] = d` purement numérique d'une réponse est recalculé
  (tolérance 1 %). Ce contrôle est conservateur : il ignore les expressions avec unités ou
  variables.
* **Style.** Détecteurs par regex : LaTeX (`\(`, `\[`, `\frac`, `\times`), markdown
  (`**`, `\n- `, `\n---`), autocorrection (`wait`, `re-read`, `actually`…).
* **MATH « lenient ».** La règle du dépôt, plus : suffixes `\text{…}`, `\frac{a}b`,
  égalité numérique. Elle donne 2 à 3 points de plus à chaque condition et ne change aucun
  contraste de plus d'un point (`lenient_diff` dans le JSON).

## 2. Entraînement

### 2.1 Courbes (moyennes par bloc de 10 steps)

Sources : `metrics.jsonl` des deux runs (champs verl) et `generations.jsonl` (exactitude,
format, similarité, style).

| Métrique | Run | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 |
|---|---|---|---|---|---|---|
| Reward moyenne | témoin | 0,699 | 0,775 | 0,861 | 0,879 | 0,877 |
| | loopé | 0,672 | 0,772 | 0,845 | 0,864 | 0,853 |
| Exactitude | témoin | 60,7 % | 68,1 % | 76,4 % | 78,2 % | 77,9 % |
| | loopé | 58,2 % | 67,9 % | 75,2 % | 76,8 % | 75,8 % |
| Format valide | témoin | 91,9 % | 95,0 % | 97,0 % | 97,3 % | 97,8 % |
| | loopé | 89,7 % | 93,6 % | 93,9 % | 96,1 % | 94,7 % |
| Entropie (nat/token) | témoin | 0,486 | 0,340 | 0,253 | 0,206 | 0,170 |
| | loopé | 0,497 | 0,338 | 0,279 | 0,241 | 0,250 |
| Longueur (tokens) | témoin | 116 | 128 | 132 | 138 | 133 |
| | loopé | 128 | 154 | 163 | 163 | 169 |
| Coupées à 384 tokens | témoin | 4,5 % | 4,7 % | 2,7 % | 2,5 % | 2,1 % |
| | loopé | 5,3 % | 5,9 % | 5,8 % | 3,6 % | 5,0 % |
| Norme du gradient | témoin | 1,80 | 1,46 | 1,26 | 1,19 | 1,14 |
| | loopé | 1,65 | 1,31 | 1,14 | 1,07 | 1,06 |
| Questions avec signal (groupe ni tout juste ni tout faux) | témoin | 74 % | 60 % | 51 % | 44 % | 40 % |
| | loopé | 78 % | 62 % | 49 % | 47 % | 37 % |
| Similarité intra-groupe | témoin | 0,10 | 0,15 | 0,20 | 0,25 | 0,31 |
| | loopé | 0,08 | 0,12 | 0,13 | 0,15 | 0,14 |

Lecture :

* **Courbes de reward parallèles.** L'écart apparié par bloc (figure
  `analyse-ecart-apparie.png`) reste entre −0,2 et −2,5 points, sans tendance (pente de
  l'écart : −0,05 ± 0,62 point par 10 steps, p = 0,89). Ni convergence ni divergence.
* **Plateau dès le step 30** pour les deux runs : +0,2 point de reward entre 31–40 et
  41–50. À ce stade, 60 % des groupes ont 8 récompenses identiques et ne donnent aucun
  gradient. GSM8K devient trop facile, et le batch effectif tombe à environ 13 questions
  sur 32.
* **`ppo_kl` = 0 et `pg_clipfrac` = 0 à tous les steps** (≈ 1e-6 pour le loopé, du bruit
  numérique). Comme `ppo_mini_batch_size` = `train_batch_size` = 32 et `ppo_epochs` = 1,
  il n'y a qu'une mise à jour par batch, faite exactement on-policy : le ratio vaut 1 et le
  clip PPO ne joue jamais. C'est du REINFORCE avec une baseline de groupe, normalisé par
  l'écart-type.
* **La norme du gradient dépasse le seuil de clip (1,0)** à 49 steps sur 50 pour le
  témoin, 42 pour le loopé. Sous AdamW, l'effet sur le pas est faible, mais ce ne sont pas
  des réglages « neutres ».
* **Pas d'écart moteur entre SGLang et l'acteur HF** : `rollout_probs_diff_mean` vaut
  0,0023 (loopé) et 0,0020 (témoin) en fin de run, contre 0,0029 au début pour les deux.
  La boucle dans SGLang reste cohérente avec l'acteur pendant tout l'entraînement. C'était
  le critère d'arrêt de `docs/benchmarks_grpo.md` § 4 ; il est respecté.

**Littérature.**

* **Saturation.** C'est le problème que DAPO (Yu et al., 2025) traite par *dynamic
  sampling* : seuls les groupes de récompenses non uniformes (écart-type > 0) sont
  gardés, et on en accumule jusqu'à remplir le batch. Sur un modèle bouclé, Dory1.0
  (Fishman et al., 2026) ne garde que les prompts dont la reward moyenne est strictement
  entre 0 et 1, avec 384 prompts × 16 réponses par step. Notre 32 × 8 est donc petit, et
  il n'est pas filtré. Dr. GRPO (Liu Z. et al., 2025) ajoute un point qui nous concerne directement. La
  normalisation par l'écart-type surpondère les questions presque toujours réussies ou
  presque toujours ratées, c'est-à-dire précisément les rares groupes encore porteurs de
  signal en fin de run.
* **Entropie.** Cui et al. (2025) montrent que, sans terme d'entropie ni KL, la
  performance suit R = −a·exp(H) + b : le gain s'arrête quand l'entropie est épuisée. Le
  plateau du témoin (entropie 0,17) y est conforme. Le loopé plafonne plus haut (0,25)
  pour une reward plus basse. Avec une seule graine, on ne peut pas dire si c'est la
  boucle qui ajoute du bruit, ou une autre courbe a, b.
* **REINFORCE au lieu de PPO.** Le constat que le GRPO se réduit ici à REINFORCE avec une
  baseline de groupe n'a rien d'un défaut en soi. Ahmadian et al. (2024) trouvent que
  REINFORCE et RLOO égalent ou battent PPO en RLHF (+3,2 à +20,3 points de win-rate), et
  le GRPO original (Shao Z. et al., 2024) prévoit ce cas d'une seule mise à jour par lot.
  En revanche, cela **exclut** deux mécanismes souvent invoqués :
  * le biais du clip, qui amplifie les réponses déjà probables (Shao R. et al., 2025) ;
  * le clip haut, qui fait baisser l'entropie (Park et al., 2025).

  Chez nous, la baisse d'entropie vient donc de REINFORCE seul. C'est la dynamique décrite
  par Cui et al. : l'entropie baisse quand l'avantage est corrélé à la log-probabilité.

### 2.2 D'où vient l'écart d'exactitude

| Steps | Exactitude, témoin | Exactitude, loopé | Exactitude parmi les réponses au bon format, témoin | idem, loopé | Différence appariée |
|---|---|---|---|---|---|
| 1–10 | 60,7 % | 58,2 % | 66,0 % | 64,9 % | −1,1 [−3,4 ; +1,3] |
| 31–50 | 78,1 % | 76,3 % | 80,0 % | 80,0 % | −0,8 [−2,2 ; +0,6] |

Au même format, le loopé est aussi juste que le témoin. Ce qui reste, ce sont les rollouts
sans marqueur : sur les steps 31–50, 219 contre 114 sur 5 120, dont 212 et 113 de plus
de 700 caractères. Ce sont des réponses longues, coupées ou qui ne concluent pas. Le
« mauvais nombre » est au même niveau (18,9 % contre 19,8 % sur 41–50).

**Arithmétique.** Avec l'échantillonnage à température 1, le loopé écrit environ deux fois
plus d'équations fausses : 0,9 à 1,6 % des équations vérifiables, contre 0,15 à 0,9 %
pour le témoin. Mais une équation fausse n'explique que 1 à 7 % des réponses fausses.
Avec le décodage glouton des benchmarks, K2 n'est pas moins bon en calcul que le témoin
(GSM8K : 0,4 % d'équations fausses pour K2-0 et K2-G, 0,6 % et 1,0 % pour base-0 et
base-G). **K3 l'est** : 2,2 % d'équations fausses, et 11 des 81 réponses fausses en
contiennent une.

**Littérature.**

* **« Le retard, c'est le format. »** Le RLVR sur les modèles Qwen gagne beaucoup par la
  forme. Une récompense de format seule donne +13,8 points sur MATH-500 à
  Qwen2.5-Math-7B, contre +29,1 pour la vraie récompense (Shao R. et al., 2025). Chu et
  al. (2025) notent que le RL a besoin d'un format stable pour progresser. Aucun papier ne
  mesure l'exactitude conditionnelle au format d'un modèle bouclé : l'hypothèse n'est ni
  confirmée ni contredite.
* **Une réserve de méthode.** Conditionner sur « bon format » revient à conditionner sur
  une conséquence du traitement. Si la boucle fait perdre le marqueur précisément sur les
  questions qu'elle rate, « même exactitude au bon format » sous-estime son handicap.
  L'appariement par question limite ce biais sans l'annuler.
* **Longueur : signe d'un décalage.** Les boucles entraînées **raccourcissent** les
  réponses. Le Qwen3.8-27B bouclé de Xie et al. (2026) produit 9 756 tokens de
  réflexion, contre 19 508 pour le modèle de base. Attention : son témoin un seul passage,
  entraîné à l'identique, en produit 8 772, donc ce n'est pas la boucle seule qui
  raccourcit. Dory2.0 produit 34 % de tokens en moins à 2 boucles et 44 % à 4 boucles,
  contre une seule (Ladhak et al., 2026). Dory1.0 en produit 1,3 à 2,5 fois moins à
  4 boucles sur les tâches agentiques (Fishman et al., 2026). Notre loopé, lui, allonge ses réponses (+27 %) et en coupe
  davantage. C'est le comportement d'une fenêtre qui reçoit une entrée inhabituelle, pas
  celui d'une boucle qui « calcule plus ».

### 2.3 Ce que le GRPO a changé

Ces effets sont communs aux deux runs :

* exactitude +17 points (10 derniers steps contre 10 premiers) ; format 91–92 % → 97 %
  (témoin) et 95 % (loopé) ;
* entropie divisée par 2 à 3 : la politique se concentre sur ses réponses déjà bonnes.
  L'exactitude « au moins une juste sur 8 » ne bouge presque pas (91,6 % → 94,1 % pour le
  témoin, 91,6 % → 91,3 % pour le loopé) ; le vote majoritaire monte de 79 % à 86 % (témoin)
  et de 80 % à 83 % (loopé). **Le GRPO a surtout rendu fiable ce que le modèle savait déjà
  faire**, comme d'habitude avec peu de steps ;
* réponses plus longues : +13 mots (témoin), +14 (loopé) ;
* moins d'autocorrections (« wait », « re-read ») : 3,5 % → 1,3 % (témoin), 3,8 % → 2,0 %
  (loopé).

Ce qui est propre au loopé : la dérive de style (§ 2.4) et une diversité de surface qui ne
s'effondre pas (similarité 0,14 contre 0,31).

**Littérature : pourquoi le GRPO ne répare pas la boucle.**

* **Le RLVR réordonne, il n'ajoute pas.** Yue et al. (2025) montrent que le RLVR gagne en
  pass@1 mais pas en pass@k à grand k : les bonnes réponses du modèle entraîné étaient
  déjà dans la distribution de base. Notre « au moins une juste sur 8 » quasi fixe (91,6 %
  → 91,3 % pour le loopé) en est un exemple. Shenfeld et al. (2025) ajoutent que le RL
  on-policy reste proche du modèle de départ au sens de la KL. Mukherjee et al. (2025)
  trouvent qu'il ne modifie que 5 à 30 % des paramètres, dans toutes les matrices. Que
  K2-G recopie K2-0 mot pour mot sur 36 % des items MATH est la conséquence attendue.
* **Les boucles a posteriori qui marchent ont toutes une phase dense.**
  * **Xie et al. (2026, arXiv:2612.35102, 21 décembre)** est le travail le plus proche du
    nôtre.
    * **Montage.** Hybrides Gated DeltaNet + attention Qwen3.5-9B et Qwen3.8-27B. Le
      quart médian de la pile est bouclé deux fois : 8 couches sur 32 pour le 9B, soit
      deux motifs [3 GDN + 1 attention]. Chaque passage a son propre état GDN et son
      propre cache KV, comme dans notre patch.
    * **Recette.** La fenêtre est entraînée **par SFT sur des solutions d'un
      enseignant un seul passage** (110 mises à jour pour le 9B), **puis en RLVR**
      (40 + 20 steps), avec prélude, coda et tête gelés. Une porte d'entrée est ancrée
      sur l'entrée d'origine de la fenêtre (§ 6).
    * **Motivation.** C'est exactement notre diagnostic : « On 27B, layer 24 learned to
      read the output of layer 23 », pas celle de la couche 39.
    * **Gains** contre un témoin un seul passage entraîné à l'identique : +4,82 points
      (9B) et +4,67 (27B), à 1 024 tokens de réflexion.
    * **Deux ablations nous concernent** (9B, maths entières) : porte + LoRA seules,
      46,6 contre 46,4 pour le témoin, donc rien ; fenêtre entière dégelée, 50,8 contre
      47,1. Entraîner aussi les 8 couches de sortie coûte 9,38 points (27B, 8 K tokens).
    * **Une réserve que l'ancienne version omettait** : à 65 K tokens de réflexion, le
      9B bouclé fait **moins bien** que son témoin (64,72 contre 73,24, tableau 5). Le
      gain dépend du budget de réflexion.
    * Aucun run en RL sans SFT préalable n'est rapporté.
  * **LoopRes (Zhao X. et al., 2026, arXiv:2611.31094)** boucle par SFT seule des modèles
    pré-entraînés, dont **Qwen3.5-2B, notre modèle**. Chaque passage reçoit la sortie du
    prélude, plus une clé apprise par bloc et par itération. Résultats :
    * Qwen3.5-2B : 52,1 → 64,1 contre une SFT simple ;
    * Qwen3-1.7B-Base : 43,2 → 55,8 à 2× de calcul, avec la moyenne sur 7 benchmarks de
      maths et de code. Une SFT sur deux fois plus de données ne fait que 49,5.

    Le chiffre Qwen3.5-2B vient de la partie du texte lue via résumé : à revérifier dans
    le tableau avant citation formelle. C'est la preuve la plus directe qu'**un signal
    dense de type SFT suffit** à rendre une boucle utile sur notre modèle, sans
    pré-entraînement continu.
  * **Contre-exemple sur le même modèle.** Hu Z. et Zhang Y. (2026, arXiv:2611.19827)
    bouclent les couches 13–20 de Qwen3.5-2B (deux passages, porte résiduelle apprise),
    pour des embeddings multimodaux. Même entraînée, la boucle reste derrière un témoin
    un seul passage entraîné à l'identique : 64,14 contre 64,60 sur MMEB-v2. Le gain
    n'est pas automatique, même avec un signal dense, et le témoin entraîné à
    l'identique est indispensable.
  * **Marchenko et al. (2026, arXiv:2610.00673)** reconvertissent Qwen3-1.7B-Base en
    modèle bouclé (T=3, 28 couches partagées).
    * Constat de départ, cité textuellement : « naively applying the Qwen3-1.7B-Base
      decoder recurrently degrades performance at later iterations ».
    * Il faut un entraînement continu de dizaines de milliards de tokens (84 B + 60 B
      selon la partie lue via résumé, « under 1 % » du calcul de pré-entraînement selon
      le texte). Gain : GSM8K 66,64 → 70,96 contre le témoin continué. Le modèle reste
      derrière Qwen3-4B-Base à calcul égal.
    * Deux phrases nous concernent directement : « Ouro reports no gain from RL on its
      final model », et « RL also collapsed the exit gate onto earlier iterations when
      the exit probabilities received the policy gradient ». **Laissé libre, le RL
      apprend à moins boucler, pas à mieux boucler.**
  * **Sukthanker et Cameron (2026, arXiv:2610.42030, « There Is No Free Loop »)**
    bouclent des Qwen3.5 de 0,8B, 4B et 9B (même architecture hybride que nous), avec
    une conversion entraînée. Résultats :
    * Seul le 0,8B gagne significativement : 44,2 → 48,3.
    * Le 4B ne gagne rien de significatif (65,1 → 66,3, p = 0,42), le 9B non plus
      (86,5 → 85,9).
    * D'après la partie lue via résumé, la boucle est derrière son jumeau avant le GRPO,
      et revient « within half a point » après.

    C'est l'ordre de grandeur réaliste de ce que GRPO peut faire pour une boucle
    Qwen3.5 : **combler un retard, pas créer un avantage**. Nos benchmarks (−3,5 → −2,75
    points sur 400 items) sont compatibles avec ce scénario. Mais notre IC ne permet pas
    de distinguer « léger rattrapage » de « rien ».
  * **Les grands modèles bouclés de décembre 2026 ne publient pas leur recette.**
    * **GLM-5.4** (Z.ai/Zhipu, annoncé fin novembre 2026). La fiche Hugging Face
      confirme 754 B paramètres, une architecture « Loop Transformer » (type
      `glm_loop`) et l'absence de rapport technique propre ; elle renvoie au rapport de
      GLM-5. Les détails suivants viennent **seulement de la presse** :
      * les 28 couches médianes de GLM-5 sont bouclées deux fois ;
      * la conversion se fait par entraînement continu ;
      * des portes par token, un cache KV hybride, et la réutilisation des indices
        d'attention creuse entre boucles ;
      * une tendance à une réflexion trop longue, qui fait écho à notre allongement.
    * **Grok 4.8** (xAI). Message d'Elon Musk sur X, le 24 décembre (rapporté par
      ForkLog) : « We decided to go with the 1.8T looped model for Grok 4.8, as it far
      outperformed the 1.7T unlooped. The 1.8T is now in RL and climbing. » Aucun détail
      d'architecture, aucun chiffre vérifiable. À citer comme signal d'adoption, pas comme
      résultat. Les deux ont en commun que **le RL vient après** une phase de
      pré-entraînement ou d'entraînement continu bouclé.
* **Le RL marche sur des boucles déjà fonctionnelles.**
  * **Zhang B. et al. (2026, arXiv:2612.03067)** passent Ouro-1.4B, Dory-4B et
    Huginn-3.5B en GRPO, à lr 1e-6 pour Ouro et Dory d'après la partie lue via résumé.
    Ouro, moyenne sur 7 tâches : 69,5 → 75,6, et 76,8 en entraînant à profondeur 2
    puis en déployant à 4. Dory-4B : 81,5 → 90,4 (91,7).
  * **Dory1.0 et Dory2.0** (Fishman et al., 2026 ; Ladhak et al., 2026) font 200 steps
    de GRPO, mais après 6 à 7 T tokens de pré-entraînement bouclé et une SFT.
  * **Sur Ouro, le GRPO nu reste modeste.** 100 steps donnent +1,17 point (Zhang L.,
    2026, ELGO), et les variantes qui marchent mieux ajoutent un signal dense par
    itération (récompense de trajectoire latente : Williams et Tureci, 2026). Elles
    peuvent aussi ajouter un enseignant extrapolé d'une itération plus profonde (ELGO),
    ou une distillation inter-boucles on-policy (Wang Y. et al., 2026 ; Dory2.0 : 38,5 →
    43,3 à une boucle).

  Notre fenêtre n'a jamais été entraînée à relire sa propre sortie : le RL n'a rien de
  fonctionnel à affiner.

### 2.4 Dérive de style du loopé

Part de rollouts en LaTeX au step 1, 10, 20, 30, 50 : 11 → 26 → 57 → 79 → 77 % pour le
loopé, 8 → 7 → 16 → 13 → 6 % pour le témoin. Markdown : 5 → 5 → 27 → 26 → 46 % contre
4 → 1 → 5 → 0 → 0 %.

* **Une légère prédisposition dès le départ** : sur les steps 1 à 3, avant tout effet
  d'apprentissage, le loopé écrit déjà un peu plus de LaTeX (+2,9 points [+0,1 ; +5,7]) et
  de markdown (+2,2 [+0,5 ; +3,9]).
* **La récompense ne favorise pas ce style.** Dans une même question, l'avantage GRPO moyen
  des réponses en LaTeX moins celui des réponses sans LaTeX est de +0,03 [−0,01 ; +0,08]
  pour le loopé (steps 21–50, 683 questions) ; pour le markdown, de −0,04
  [−0,09 ; +0,01]. Chez le témoin, le markdown est même pénalisé : −0,23 [−0,41 ; −0,05].
* **Hypothèse** : une direction quasi neutre pour la récompense, mais qui se renforce
  d'elle-même (une fois le style adopté, les tokens suivants en dépendent), dérive sans
  frein car il n'y a ni KL ni entropie. Elle part de la petite asymétrie initiale.
  **Une seule graine ne permet pas de distinguer une propriété du loop d'une dérive
  aléatoire** : c'est l'un des tests de la graine 2.
* **Littérature.**
  * **L'amplification d'un comportement déjà probable est documentée.** Avec des
    récompenses aléatoires, Qwen2.5-Math-7B passe de 65 % à plus de 90 % de « raisonnement
    en code » (Shao R. et al., 2025). Sans contrainte de lisibilité, DeepSeek-R1-Zero
    dérive vers un mélange de langues et des textes peu lisibles, corrigés ensuite par une
    récompense de cohérence de langue (DeepSeek-AI, 2025). Notre LaTeX 11 → 77 % ressemble
    à ces cas.
  * **Mais le mécanisme publié ne s'applique pas ici.**
    * Shao R. et al. attribuent l'effet des récompenses aléatoires au biais du clip.
      Leur figure 4 : « random rewards yield consistent improvements only when clipping
      is present ».
    * Chen P. et al. (2025, arXiv:2512.16912) contestent cette explication : le biais
      du clip seul n'apporte aucun signal. Le clip fait baisser l'entropie, et c'est cela
      qui joue.
    * Park et al. (2025) précisent que le clip haut fait baisser l'entropie et que le
      clip bas la fait monter.

    Chez nous, le clip ne joue jamais. Il reste l'affûtage par REINFORCE d'un mode
    légèrement favorisé, qui se renforce de lui-même. Notre dérive ne tranche donc pas ce
    débat, mais elle montre qu'une dérive de style peut se produire **sans** clip.
  * **Piste propre aux hybrides (nouvelle).** Dans les modèles hybrides attention +
    récurrence linéaire, l'attention porte la copie exacte des faits et du format, et
    l'état récurrent porte le comportement global : langue, persona, style.
    * Afendulev et al. (2026, arXiv:2609.04434) : la récupération survit avec le seul
      cache KV et s'effondre avec le seul état récurrent ; la langue et la persona
      survivent surtout dans l'état récurrent.
    * Dubovikov et al. (2026), sur des hybrides de 4B à 35B : reconstruire l'état
      récurrent à partir des 5 % finaux du prompt fait perdre à certains modèles la
      langue de sortie demandée.

    Or notre boucle rejoue précisément trois couches DeltaNet sur quatre, avec un état
    neuf à l'itération 2. **Hypothèse testable** : la prédisposition initiale au LaTeX
    (+2,9 points dès les steps 1–3) vient d'un état DeltaNet d'itération 2 moins
    contraint par le registre du prompt. M4 (§ 7.2) peut la tester : comparer la
    sensibilité du style à l'état DeltaNet de l'itération 2, par exemple en le
    remplaçant par celui de l'itération 1, comme l'ablation « état partagé » de Xie et
    al.
  * **Correction de la version précédente.** L'agrégation `token-mean` (celle de DAPO)
    donne à chaque token le même poids. Les réponses longues pèsent donc plus, **dans le
    sens de leur avantage**, qu'il soit positif ou négatif. Elle n'oriente vers le style
    LaTeX que si ce style a un avantage moyen non nul, et on a mesuré +0,03 [−0,01 ;
    +0,08]. Ce n'est pas un moteur plausible de la dérive.
  * **Aucun papier n'observe de dérive de style propre aux modèles bouclés.** La
    question reste celle de la graine 2.
* **Coût de ce style** : au-delà du step 40, les réponses en LaTeX du loopé font en moyenne
  462 caractères contre 383 pour les autres, et 5,7 % n'ont pas de marqueur contre 2,7 %.
  Leur exactitude est la même (76 %).

### 2.5 Temps et coûts

Moyennes sur les steps 2–50 (`notes.md`) : 57,6 s pour le loopé contre 50,4 s pour le
témoin (+14 %). Par phase : rollout 14,5 contre 12,0 s (+21 %, dont une partie vient des
réponses plus longues), anciens log-probs 11,1 contre 10,2 (+9 %), mise à jour de l'acteur
28,7 contre 25,1 (+14 %). C'est cohérent avec +17 % de couches effectives. Sur les 10
derniers steps : 59,4 contre 50,6 s (+17 %), le rollout s'allongeant avec les réponses.

| Run | Durée du conteneur | Coût |
|---|---|---|
| GRPO loopé | 54,4 min | 3,24 $ |
| GRPO témoin | 48,2 min | 2,88 $ |
| Benchmarks après GRPO (×2) | 3,4 + 3,9 min | 0,07 + 0,08 $ |
| **Cumul compté par le garde-fou** (`logs/*/cost.json`) | | **16,19 $** |

Le cumul inclut 7,16 $ de plafond pour le pilote annulé (≈ 2,33 $ réels) et 1,55 $ de
plafonds pour les échecs de `parity`. Le tableau de bord Modal fait foi. Il reste
**8,81 $** sous la limite par défaut de 25 $ du garde-fou, et 33,81 $ sous les 50 $.

## 3. Benchmarks : 5 conditions, différences appariées

Mêmes items dans les 5 conditions, décodage glouton.

| | GSM8K (200) | MATH (100) | HotpotQA EM (100) | HotpotQA F1 | HotpotQA, réponse vide |
|---|---|---|---|---|---|
| base-0 | 67,5 | 36 | 45 | 0,618 | 8 |
| K2-0 | 65,5 | 33 | 38 | 0,527 | 15 |
| K3-0 | 59,5 | 30 | 37 | 0,482 | 28 |
| base-G | 72,0 | 40 | 46 | 0,622 | 7 |
| K2-G | 71,5 | 32 | 44 | 0,581 | 12 |

Différences appariées en points (IC 95 % bootstrap ; gagnés/perdus ; McNemar). Une borne
d'intervalle proche de 0 bouge d'environ un point d'un tirage bootstrap à l'autre (version
de numpy, graine) : MATH « loop après » donne [−16 ; −1] ou [−16 ; 0] selon le tirage. Le
McNemar, exact, ne dépend pas du tirage.

| Contraste | GSM8K | MATH | HotpotQA EM |
|---|---|---|---|
| Loop avant GRPO (K2-0 − base-0) | −2,0 [−7,5 ; +3,5] (15/19) | −3 [−11 ; +4] (6/9) | **−7 [−13 ; −2]** (1/8, p = 0,04) |
| Loop après GRPO (K2-G − base-G) | −0,5 [−7 ; +6] (21/22) | −8 [−16 ; 0] (4/12, p = 0,08) | −2 [−8 ; +3] (3/5) |
| GRPO sur le témoin (base-G − base-0) | +4,5 [−1 ; +10] (21/12) | +4 [−3 ; +11] | +1 [−2 ; +5] |
| GRPO sur le loopé (K2-G − K2-0) | +6,0 [+0,5 ; +12] (24/12, p = 0,07) | −1 [−7 ; +6] | **+6 [+1 ; +12]** (7/1, p = 0,07) |
| Interaction (gain loopé − gain témoin) | +1,5 [−6,5 ; +9] | −5 [−15 ; +4] | +5 [−1 ; +12] |
| K3 − base-0 | −8 [−15,5 ; −0,5] (24/40, p = 0,06) | −6 [−15 ; +3] | −8 [−17 ; +1] |
| K2-G − base-0 (loopé entraîné contre modèle d'origine) | +4,0 [−2,5 ; +10,5] | −4 [−11 ; +3] | −1 [−6 ; +4] |

Sur les 400 items mis ensemble : loop avant −3,5 [−7,25 ; +0,25] ; loop après −2,75
[−6,75 ; +1,25] ; GRPO sur le témoin +3,5 [0 ; +7] ; GRPO sur le loopé +4,25
[+0,75 ; +7,75] ; K3 −7,5 [−12,5 ; −2,5].

**Puissance.** Sur GSM8K, 21,5 % des items sont discordants entre K2-G et base-G. Avec
n=200, l'effet détectable à 80 % de puissance est d'environ **9 points** ; pour en
détecter 3, il faudrait environ 1 900 items, plus que le split test (1 319, où l'effet
détectable est d'environ 3,5 points). Pour MATH : 11 points à n=100, environ 1 340 items
pour 3 points. Pour HotpotQA : 8 points à n=100, environ 700 pour 3. **Aucune différence
de 2 à 5 points entre conditions n'est interprétable avec les tailles actuelles.**

## 4. Qualitatif

### 4.1 Le GRPO garde les erreurs propres au loop

Items justes pour base-0 mais faux pour K2-0 :

| | Items cassés par le loop | encore faux en K2-G | faux en base-G (contrôle) |
|---|---|---|---|
| GSM8K | 19 | 9 | 3 |
| MATH | 9 | 6 | 2 |
| HotpotQA | 8 | 4 | 1 |

Les textes le confirment : en MATH, K2-G recopie K2-0 mot pour mot dans 36 % des items,
mais base-G dans 17 % seulement. Le GRPO est une petite perturbation, qui laisse intacts
les comportements induits par la boucle. Exemples :

* **Dernière étape oubliée** (le mode d'échec du loop le plus visible). `gsm8k-1266` :
  K2-0 et K2-G calculent la consommation par jour (21 kg) et oublient le « × 7 jours » ;
  base-0 et base-G concluent à 147. `math-3317` : $\frac{57}{16}\cdot\frac{1}{10} =
  3{,}5625$, la division par 10 est perdue, dans K2-0 comme dans K2-G. `math-2729` : la
  bonne identité est écrite, puis « $3xyz = 0$ » alors que $xyz = 1$, même texte dans K2-0
  et K2-G.
* **Mauvais référent.** `gsm8k-128` : « an orange costs 5 less than a watermelon »
  devient `15 − 5` (le prix du poivron), dans K2-0 et K2-G.
* **Gains du GRPO sur le loopé** : surtout des items où K2-0 se trompait de lecture et où
  K2-G détaille davantage (`gsm8k-161` : K2-G reprend chaque espèce, 19 + 5 + 3 + 5 = 32 ;
  `gsm8k-1128` : K2-G pense à rajouter les 2 ans).

### 4.2 Modes d'échec par benchmark

* **GSM8K** : erreurs de mise en équation (lecture, référent, dernière étape), presque
  jamais d'arithmétique en décodage glouton pour K2. Format à 99,5–100 % partout.
* **MATH** : algèbre de niveau 4–5. Exactitude (règle lenient) sur les niveaux 4–5
  (n=51) : base-0 15,7 %, K2-0 17,6 %, base-G 21,6 %, **K2-G 11,8 %** ; niveaux 1–2
  (n=30) : 73 / 63 / 80 / 70 %. Le −8 de K2-G se concentre sur les problèmes difficiles,
  par des simplifications fausses à la dernière ligne (`math-1998` : « $38a^2+2a=12a$ »).
* **HotpotQA** : deux mécanismes distincts.
  1. **Réponse vide** : le premier token généré est un saut de ligne, qui est aussi le
     critère d'arrêt. 8 cas pour base-0, 15 pour K2-0, **28 pour K3-0**, 12 pour K2-G.
  2. **Une fois la réponse donnée, le loop ne se trompe pas plus.** Différence d'EM
     appariée sur les items où les deux conditions répondent : K2-0 − base-0 −2,4
     [−7,1 ; +2,4] ; K2-G − base-G +1,1 [−3,4 ; +5,7] ; K3-0 − base-0 +1,4 [−7 ; +10].
     **Presque tout l'écart HotpotQA vient du premier token, pas de la recherche dans le
     contexte.**
  * Les réponses vides ne dépendent pas de la longueur du prompt : de part et d'autre de la
    médiane (1 453 tokens), base-0 4/4, K2-0 9/6, K3-0 14/14, K2-G 5/7. L'hypothèse d'un
    état DeltaNet qui dériverait avec la longueur du contexte n'est **pas soutenue** par
    cette mesure grossière.
  * **Littérature.** Aucun travail ne décrit de réponse vide ou de premier token
    dégénéré dû à une boucle : la question est ouverte. Deux éléments indirects :
    * Xie et al. (2026) mesurent que l'état GDN propre à chaque passage porte l'essentiel
      du gain de la boucle. Partager l'état GDN en garde 69 %, partager l'attention 19 %.
      Le chemin DeltaNet est donc bien là où la boucle agit, dans un sens comme dans
      l'autre, même si notre mesure par longueur de prompt ne le voit pas.
    * *Correction de la version précédente* : la référence « Licakova et al. (2026) »
      sur les « ancres » d'attention des hybrides bouclés est **introuvable** (recherches
      par auteur, titre et thème). Elle est retirée.
    * **Le multi-saut sans chaîne de pensée est un point faible connu des modèles
      bouclés.** Marlin (Sarantinos et Sarantinos, 2026, arXiv:2612.39723, 23 décembre)
      mesure **0,0 %** d'exactitude sur des questions à deux sauts inédites, sans chaîne
      de pensée, pour Ouro-1.4B, Ouro-2.6B, Huginn-3.5B et Dory1.0-4B. Une brève
      fine-tune avec mémoire KV récurrente les amène à 95,5–99,6 %. Sur GSM8K, en
      revanche, le gain est de moins d'un point. HotpotQA est multi-saut, mais nos
      réponses sont courtes et extraites du contexte. Notre handicap vient du premier
      token, pas de la composition, et ce papier ne l'explique donc pas directement. Il
      indique seulement que la boucle n'apporte pas de composition à deux sauts « gratuite ».
    * **Format et état récurrent.** Dans les hybrides, l'état récurrent porte le
      comportement global et l'attention la copie exacte (Afendulev et al., 2026 ; § 2.4).
      Notre premier token est un saut de ligne, et ce saut de ligne est un choix de format.
      C'est donc un candidat naturel pour une perturbation de l'état DeltaNet de
      l'itération 2, même sans lien avec la longueur du contexte.
    * Le diagnostic doit cibler la position du premier token généré (§ 7.2, M2 et M4).

## 5. Pourquoi MATH et HotpotQA ne suivent pas GSM8K

1. **Rien n'a été entraîné pour eux.** GRPO sur GSM8K uniquement : arithmétique courte en
   texte, format `####`. Pour le témoin, le transfert reste dans le bruit (MATH +4 [−3 ;
   +11], HotpotQA +1). Rien ne prouve que le GRPO ait aidé MATH, ni pour un modèle ni pour
   l'autre.
2. **Le décalage de format.** Entraînement au format chat, benchmarks au format few-shot
   brut. La stratégie apprise par le loopé (LaTeX/markdown longs) n'apparaît pas en
   few-shot brut, où le style est fixé par les exemples. Ce qui reste du GRPO dans ce
   format, c'est la seule « fiabilisation ».
3. **MATH demande ce que la boucle abîme**, c'est-à-dire des chaînes de manipulations
   symboliques exactes. Le mode « dernière étape faussée ou oubliée » y coûte plus cher que
   sur GSM8K. Le −8 se concentre sur les niveaux 4–5. Mais c'est un intervalle à n=100 et
   le McNemar donne p = 0,08 (4 gagnés contre 12 perdus) : signal à confirmer à n=500.
4. **HotpotQA mesure surtout la capacité à commencer la réponse.** Le GRPO a réduit les
   réponses vides du loopé (15 → 12) et donné +6 [+1 ; +12] d'EM, mais le premier token
   reste fragile. Ce benchmark mesure donc mal le raisonnement multi-sauts du loop. Un
   extracteur qui ignore un saut de ligne initial (`stop` après au moins un token)
   corrigerait cet artefact, à l'avantage des trois configurations bouclées.

**Littérature (MATH niveaux 4–5).**

* **Ce qui va dans notre sens.** Quand la boucle est *entraînée*, c'est sur la
  composition qu'elle aide le plus. Dans Ouro, entre 1 et 4 boucles du même modèle, MMLU
  « Elementary Mathematics » gagne +155,6 % et « Formal Logic » +143,3 %, contre +8 %
  pour les catégories factuelles. Looper augmente la manipulation de connaissances, pas
  leur stockage, qui reste d'environ 2 bits par paramètre (Zhu et al., 2025). Dory2.0
  répartit d'ailleurs les problèmes difficiles vers plus de boucles en RL.
* **Ce qui va contre une boucle sans entraînement.** Les gains publiés portent sur des
  tâches de connaissance (MMLU-Pro +2,64, CommonsenseQA +1,14), et GPQA-Diamond *baisse*
  (−1,51 sur Qwen3-30B-A3B ; Chen L. et al., 2026). Huginn ne montre guère de chaîne de
  pensée latente lisible, et plus d'itérations n'aident que faiblement sur GSM8K (Lu et
  al., 2025). Au-delà de la profondeur entraînée, Ouro se dégrade (OlympiadBench 76,4 →
  39,3 de T=4 à T=8, résumé non vérifié verbatim).
* **L'injection de l'entrée coûte précisément sur les maths.** Huang B. et al. (2026,
  arXiv:2610.23036) entraînent depuis zéro des modèles bouclés de 730 M paramètres. Ils
  réinjectent la sortie du prélude avant chaque passage. Résultat : +6,63 sur BBH-CoT et
  +2,53 sur MMLU, mais **−3,60 sur MATH-500 et −2,51 sur GSM8K**. Cela compte pour le
  choix d'une porte ancrée sur l'entrée à la Xie et al. (§ 6, P4) : il faudra regarder
  MATH à part, pas seulement la moyenne.
* **Conclusion.** Il est plausible qu'une boucle non entraînée coûte surtout sur les
  longues chaînes symboliques. Mais à n=51, rien ne le montre : la littérature ne remplace
  pas le n=500 de P3.

## 6. Rôle des choix de configuration

* **α = 0,5 appliqué aux deux itérations** (config `"alphas": [0.5, 0.5]`). Le premier
  passage est donc déjà amorti : la couche 16 ne voit jamais la sortie d'origine de la
  fenêtre. Si l'on note Δ(h) = F(h) − h la mise à jour résiduelle des 4 couches, on a
  h₂ = h + ½Δ(h) + ½Δ(h + ½Δ(h)). Si Δ varie peu, **h₂ ≈ h + Δ(h)** : K=2, α=0,5 ressemble
  à deux demi-pas d'Euler, c'est-à-dire au modèle d'origine plus une correction du second
  ordre. Ce choix est raisonnable. Il prédit aussi ceci :
  * **K=3, α=0,5 ≈ h + 1,5·Δ**, un dépassement de 50 %. Cohérent avec la dégradation de K3
    (−7,5 points sur les 400 items, arithmétique 4 fois plus fausse) ;
  * α = 1/K devrait conserver l'échelle pour tout K (K=3, α=⅓) ; α = (1 ; 0,5) donnerait
    h + 1,5·Δ dès K=2 ;
  * **ces deux prédictions sont testables sans entraînement** (§ 8, P1), avec
    cos(Δ₁, Δ₂) et ‖Δ₂‖/‖Δ₁‖ comme diagnostic direct (§ 7.2).
  * **Littérature : la règle α = 1/K est établie, mais elle n'en promet pas beaucoup.**
    * **La règle.** Chen L. et al. (2026, *Training-Free Looped Transformers*)
      prennent pour mise à jour canonique x ← (1 − 1/K)·x + (1/K)·g(x), un pas d'Euler
      amorti de poids 1/K. Pour K=2, c'est **exactement** notre α=0,5. Sur
      Qwen3-1.7B-Base, aucune des 24 variantes essayées (RK4, Anderson, heavy-ball…)
      ne fait mieux que ce K=2. Indépendamment, Wang S. et al. (2026, Loop-μP) montrent
      qu'un multiplicateur résiduel de 1/N, avec un lr indépendant de N, est la seule
      paramétrisation à la fois stable et à mises à jour maximales pour une couche
      bouclée N fois. Notre K=3 à α=0,5 sort de cette règle. Sa dégradation est le
      résultat attendu.
    * **La fenêtre.** Chen L. et al. retiennent 4 couches vers 45 à 60 % de la
      profondeur ([12–15] pour Qwen3-1.7B). Notre 12–15 sur 24 couches (50–62 %) tombe
      dans cette zone. Ils précisent que la zone favorable est large, et qu'une fenêtre
      choisie sur un crible peut perdre 1 à 1,4 point sur des données tenues à part.
      Sukthanker et Cameron (2026) trouvent la même zone sur Qwen3-8B sans
      entraînement : meilleures fenêtres centrées à 0,47 ± 0,03 de la profondeur, et
      fenêtres commençant dans les 7 premières couches destructrices. Ils mesurent un
      petit gain non significatif (GSM8K 89,4 → 91,4, p = 0,06). Sur Qwen3.5, en
      revanche, les fenêtres commençant aux couches 13–20 augmentent la perplexité
      (partie lue via résumé, sur des modèles de 4B et 9B à 32 couches ou plus). La zone
      optimale d'un hybride n'est donc pas établie : **8–11 et 4–7 méritent d'être
      testées en P1**, pas seulement 8–11.
    * **Ce qu'on peut en attendre.** Les gains publiés sont petits : +0,2 à +0,85 point
      sur leur crible à K=2, quelques points sur des benchmarks isolés. K=3 en amorti
      α=0,3 fait −1,07 point. La boucle naïve fait très mal (LAMBADA : perplexité 13 →
      1 054 à K=4 sur un 0,6B). Les modèles **« sous ~1,7B (Qwen3) ou ~3B (Llama) »
      manquent de la redondance au milieu de la pile** sur laquelle la boucle s'appuie.
      Notre 2B est à la limite, et c'est un hybride, que ce papier ne teste pas.
    * **Conclusion pour P1.** Le meilleur résultat réaliste, sans entraînement, est la
      **parité** avec base-0, pas un gain. Notre −2 [−7,5 ; +3,5] sur GSM8K est d'ailleurs
      compatible avec la parité.
    * **Une autre forme d'amortissement.** Xie et al. (2026) remplacent α par une porte
      apprise. L'entrée du second passage vaut a + clip(g ⊙ (ŝ − a)), où a est l'entrée
      d'origine de la fenêtre et ŝ la sortie du premier passage, ramenée à la norme RMS
      de a. La correction est bornée (‖δ‖ ≤ 0,40‖a‖). La projection de sortie de la
      porte part de zéro (rang 136, tanh), et la porte ajoute moins de 0,02 % de
      paramètres. Cette porte
      résout aussi le premier défaut relevé ci-dessus : avec α scalaire, le premier
      passage est amorti lui aussi.
    * **Les modèles entraînés depuis zéro ont le même souci d'échelle.** Parcae (Prairie
      et al., 2026) contraint la norme spectrale des paramètres d'injection pour éviter
      l'explosion de l'état résiduel. Polyphase (Wang Z. et al., 2026,
      arXiv:2612.39608, 23 décembre) s'en passe : il calcule K états voisins en
      parallèle, repérés par une phase sinusoïdale. À paramètres et tokens égaux, il
      bat Parcae de 140 M à 1,3 B paramètres : perte de validation −0,037 à −0,058,
      LAMBADA +4,2 à +4,4 points. Ces deux papiers concernent l'entraînement depuis zéro,
      pas la conversion d'un modèle existant. Ils confirment seulement que l'échelle de
      l'état bouclé est *le* problème de stabilité, ce que α = 1/K traite à poids fixes.
* **Fenêtre 12–15** : un seul motif, au milieu de la pile, avec une des 6 couches
  d'attention complète (15). Aucune autre fenêtre n'a été testée en benchmark. 8–11 se teste
  sans entraînement pour 0,1 $.
* **DeltaNet** : chaque itération a son propre état (parité validée), mais l'itération 2
  relit toute la séquence avec des entrées que les portes n'ont jamais vues. Rien dans les
  données disponibles ne permet d'isoler l'effet DeltaNet de l'effet attention (§ 7.2,
  diagnostics de portes).
* **lr 1e-6 constant, sans warmup ni KL, AdamW (wd 0,01), clip de gradient 1,0** : prudent
  et adapté pour ne pas abîmer le modèle. Mais 50 pas de 1e-6 font au plus environ 5e-5
  d'Adam cumulé par poids, trop peu pour réapprendre la fonction de la fenêtre, et assez
  pour affiner l'échantillonnage. Comportement observé : entropie ÷ 3, style.
  **Littérature : le lr n'est probablement pas la cause principale.**
  * 1e-6 constant est le lr de DAPO (Yu et al., 2025). C'est aussi celui de Zhang B. et
    al. (2026) pour Ouro et Dory, avec +6 points, et celui de la fenêtre chez Xie et al.
    (2026). Ces deux derniers chiffres viennent de la partie lue via résumé. Dory1.0
    utilise 4e-6 constant, mais avec 384 × 16 rollouts par step.
  * Seuls Marchenko et al. (2026) rapportent qu'à 1e-6 la politique ne quitte pas sa
    référence (KL ≈ 2e-4), et qu'à 1e-5 elle gagne 12 points sur GSM8K. Mais c'est sur un
    checkpoint faible (30 % de réussite), et ce chiffre vient du résumé de leur annexe,
    non vérifié. Le seul fait vérifié textuellement est que leur RL « added twelve GSM8K
    points to the pretraining checkpoint, which solved about 30% ».
  * La SFT de Xie et al. (fenêtre seule, 110 mises à jour) et celle de LoopRes montrent
    qu'un signal dense, même court, déplace la fenêtre là où 50 steps de REINFORCE ne
    l'ont pas fait.
  * Notre run, lui, a bougé : entropie ÷ 3, +17 points de reward.
  * Monter à 2–3e-6 reste possible, mais c'est un levier secondaire. Ce qui manque, c'est
    une perte dense, et une fenêtre seule entraînable (§ 8, P4).
* **Batch 32 × 8** : la proportion de groupes porteurs de signal tombe de 75 % à 40 %.
  Il faudrait un tri dynamique (écarter les groupes uniformes, à la DAPO) ou des données
  plus difficiles (questions de GSM8K ratées par le modèle de base, MATH niveaux 1–3).
* **50 steps** : le plateau arrive dès le step 30 sur GSM8K. Davantage de steps sur les
  mêmes données n'apportera pas grand-chose sans données plus difficiles. Pour la question
  du loop, la durée ne se justifie que si P1 montre que la boucle sert à quelque chose.
* **Graine unique** : l'appariement règle la variance due aux données, pas celle du run
  (échantillonnage, trajectoire de la politique). La dérive de style et le −8 de MATH sont
  exactement le genre de résultat qu'une seconde graine peut faire disparaître.
* **Validation** : uniquement au step 0 (`test_freq: -1`), sur 64 items (base 71,9 %,
  loopé 65,6 %). Aucune courbe held-out pendant l'entraînement.

## 7. Interprétabilité

### 7.1 Ce qui a été mesuré sans GPU

| Mesure | Résultat | Section |
|---|---|---|
| Exactitude parmi les réponses au bon format | identique entre loopé et témoin | 2.2 |
| Équations fausses (rollouts / benchmarks) | ×2 pour le loopé échantillonné, nulle en glouton K2, ×4 pour K3 | 2.2 |
| Similarité intra-groupe, nombre de réponses distinctes, vote majoritaire | le loopé garde sa diversité de forme, pas de fond | 2.1, 2.3 |
| Style (LaTeX, markdown, autocorrection) et avantage associé | dérive non récompensée | 2.4 |
| Similarité de texte entre conditions | K2-G proche de K2-0 (MATH : 36 % de textes identiques) | 4.1 |
| Réponses vides contre longueur du prompt | aucun lien | 4.2 |

Avec les seuls textes, on ne peut pas aller plus loin dans le mécanisme. On n'a pas les
log-probs par token des benchmarks, et seule l'entropie moyenne par step est loggée.

**Une analyse lourde reste faisable sur CPU, après téléchargement** : les différences de
poids. `python scripts/recover_run.py <run> --checkpoints` rapatrie les checkpoints des
steps 25 et 50 (plusieurs Go, aucun conteneur lancé). En lisant les safetensors tenseur
par tenseur (la machine n'a que 7 Go de RAM), on obtient ‖W₅₀ − W₀‖/‖W₀‖ par couche et
par module pour les deux runs. Question posée : le GRPO loopé concentre-t-il ses mises à
jour dans la fenêtre 12–15, ou en aval (16–23), pour compenser ? Les deux runs ont des
données identiques : une différence de profil entre eux est due à la boucle.

### 7.2 Protocole mécanistique (GPU), à lancer ensuite

Un seul conteneur L4, HF sans cache (`LoopedQwen`, qui collecte déjà `update_rel` et
`rms_out`). Modèles : base-0, K2-G et base-G (step 50), et K2 au step 25 si le temps le
permet. Entrées : 100 items GSM8K, 100 MATH et 100 HotpotQA, aux deux formats de prompt.

| # | Mesure | Question | Coût |
|---|---|---|---|
| M1 | ‖h‖, ‖Δₖ‖/‖h‖ par itération et par position ; **cos(Δ₁, Δ₂)**, ‖Δ₂‖/‖Δ₁‖ | La boucle K=2 est-elle « deux demi-pas » (cos ≈ 1, ratio ≈ 1) ou un vrai calcul supplémentaire ? Le GRPO a-t-il changé ce rapport ? | forward seuls, < 5 min |
| M2 | Logit lens aux couches 11, 15 (itération 1), 15 (itération 2), 19, 23 : KL à la sortie finale, rang du token de réponse juste | L'itération 2 rapproche-t-elle de la bonne réponse, ou ajoute-t-elle du bruit ? | < 5 min |
| M3 | Ablation à poids fixes : K2-G évalué en K=1 α=1, K=1 α=0,5, K=2, K=3 α=⅓ (perplexité de la réponse de référence et benchmarks) | **Le modèle entraîné utilise-t-il la boucle ?** S'il est aussi bon sans elle, non. | benchmarks via SGLang : voir P1 |
| M4 | Portes DeltaNet des couches 12–14 (oubli g, β de la règle delta) et normes d'état par itération, selon la position dans la séquence | Saturation ou effacement à l'itération 2, surtout sur les contextes longs de HotpotQA ? | hooks, < 10 min |
| M5 | Attention de la couche 15 par itération (entropie, masse sur les paragraphes de preuve de HotpotQA) | L'itération 2 relit-elle le contexte différemment ? | < 5 min |
| M6 | Sonde linéaire (régression logistique, CPU) : « la réponse finale sera juste » à partir de h₁₅ après l'itération 1 et après l'itération 2 | L'itération 2 rend-elle l'information plus lisible linéairement ? | activations sauvegardées (≈ 300 × 2 048 × 2 floats), sonde sur CPU |
| M7 | Différences de poids (§ 7.1) | Où le GRPO loopé a-t-il modifié le réseau ? | CPU, 0 $ |

M1, M2, M4, M5 et l'extraction de M6 tiennent dans un run d'environ 30 min sur L4, soit
**≈ 0,6 $** (L4 + 4 cœurs + 32 Gio ≈ 1,19 $/h). Il faut écrire le script et le tester sur
CPU avec `tests/fake_qwen.py` avant de dépenser quoi que ce soit.

**Littérature : ce qu'elle change au protocole.**

* **M2 : décoder par la suite du réseau, pas par le seul logit lens.**
  * Sur Huginn, Lu et al. (2025) trouvent que le logit lens donne des lectures
    incohérentes d'un bloc récurrent à l'autre, et que le *coda lens* est plus fiable.
    Le coda lens fait passer l'état intermédiaire par les couches de sortie du modèle
    avant de le décoder.
  * Sur Ouro et Huginn, Wang W. et Reid (2026, arXiv:2609.01924 ; auteurs relevés
    dans une citation, non vérifiés sur la page arXiv) trouvent qu'une lentille unique
    échoue sur les modèles bouclés. **Une lentille ajustée par itération** rétablit la
    lecture.
  * Sur une tâche de parcours de permutation, le logit lens ne voit presque rien avant
    la dernière itération, alors que des sondes linéaires décodent les sauts
    intermédiaires (arXiv:2610.24135).

  Pour nous : décoder h₁₅ après l'itération 1 et après l'itération 2 **à travers les
  couches 16–23 puis la tête** (coda lens). On garde le logit lens brut en complément,
  et M6 (sondes) devient la mesure de référence plutôt qu'un complément. Ajouter la
  position du premier token généré pour HotpotQA (§ 4.2).
* **M1 : ne pas attendre un point fixe, et ne pas lire un cosinus élevé comme « rien ne
  se passe ».** *Correction de la version précédente*, qui attribuait à deux de ces
  références des contenus qu'elles n'ont pas.
  * Les itérations d'un modèle bouclé partagent **un même espace de features**, et la
    boucle **répare** une feature retirée. Après l'itération suivante, il manque encore
    23 % d'une feature retirée dans Ouro, contre 83 à 98 % dans les modèles non bouclés
    (Li A. et al., 2026, arXiv:2612.21288). Wang W. et Reid observent aussi qu'Ouro
    « reconstruit » l'état d'une itération à l'autre.
  * Les représentations d'une même couche d'une boucle à l'autre sont plus similaires
    qu'attendu (Zeitoun et al., 2026, Hyperloop).
  * Polyphase (arXiv:2612.39608) observe des cycles de période K et l'absence de
    convergence vers un point fixe sous sa perte par défaut. Ce sont des mesures de
    distance RMS, lues via résumé.
  * Fixed-Point Reasoners (Movahedi et al., 2026) arrêtent la boucle quand l'état
    converge. Zhang T. et al. (2026, arXiv:2607.20594) montrent qu'à un point fixe
    exact, des mesures locales ne suffisent pas à identifier le calcul qui y a mené.
  * arXiv:2602.10097 (Kaissis et al.) traite d'attribution de données par itération,
    pas de cycles d'états : retiré de cette liste.

  Conséquence pour M1 : un cos(Δ₁, Δ₂) proche de 1 est attendu même dans une boucle
  *entraînée*, puisque l'espace de features est partagé. Il ne suffit donc pas à
  conclure que l'itération 2 n'apporte rien. Il faut le croiser avec M2 et M6 (est-ce
  que la prédiction ou la sonde change ?) et avec ‖Δ₂‖/‖Δ₁‖. Avec K=2, M1 sert à
  départager « deux demi-pas » et « calcul nouveau ». Il ne dira rien sur la
  convergence.
* **Test bon marché supplémentaire, à côté de M3 : le décodage contrastif entre
  itérations.** LoopCD (Liu W. et al., 2026, arXiv:2610.02185) contraste la prédiction
  finale avec celle d'une itération antérieure, sans entraînement. Ouro-2.6B-Thinking
  passe de 61,88 % à 73,33 % en pass@1 sur AIME 2024, et Huginn de 22,56 % à 31,71 % sur
  HumanEval. C'est à essayer sur K2-G (K=2 contre K=1 α=0,5) seulement si M2 montre que
  l'itération 2 apporte une information propre. Sur une boucle non entraînée, le
  contraste risque d'amplifier le bruit.
* **M7 : mesurer une proportion, pas seulement une norme.** Le RL ne modifie que 5 à
  30 % des paramètres, dans toutes les matrices, avec des mises à jour presque de rang
  plein (Mukherjee et al., 2025). Il faut donc ajouter, par couche, la **part de poids
  exactement inchangés** à ‖W₅₀ − W₀‖/‖W₀‖. Une concentration dans 12–15 se verrait
  mieux sur cette part que sur la norme.

## 8. Pistes, par priorité

Tarifs des conteneurs (`costs.py`) : L4 ≈ 1,19 $/h, A100-80 Go ≈ 3,58 $/h. GRPO mesuré :
3,24 $ pour 50 steps loopés, 2,88 $ pour le témoin.

| # | Piste | Coût estimé | Critère de décision |
|---|---|---|---|
| **P0** | **Corrections gratuites (CPU)** : benchmarks aussi au format chat (celui de l'entraînement) ; arrêt HotpotQA après au moins un token ; `test_freq=10` sur 256 items held-out ; logger la part de LaTeX et l'avantage par style ; tests CPU de `analyze_grpo.py` | 0 $ | préalable à tout nouveau run |
| **P1** | **Balayage α/K et fenêtre, sans entraînement et sur les checkpoints entraînés** (SGLang, n=200/100/100) : base en K2 α=(1 ; 0,5), K3 α=⅓, K=1 α=0,5 (effet de l'amortissement seul), fenêtre 8–11 K2 α=0,5 ; **K2-G évalué en K=1 α=1 et en K=1 α=0,5** ; K2 au step 25 | ≈ 0,5 $ (≈ 25 min L4) | (a) K2-G en K=1 ≥ K2-G en K=2 (sur les 400 items) → **le GRPO n'a pas appris à se servir de la boucle** : on abandonne la voie « GRPO seul » au profit de P4. (b) Une config sans entraînement à moins d'un point de base-0 → elle remplace 12–15/0,5 pour la suite. (c) K3 α=⅓ ≫ K3 α=0,5 → l'analyse « demi-pas » tient, α = 1/K devient la règle. |
| **P2** | **Run de diagnostics mécanistiques** M1–M6 (+ M7 sur CPU) | ≈ 0,6 $ | cos(Δ₁, Δ₂) > 0,9 et ratio ≈ 1 → la boucle n'ajoute presque rien : il faut de l'entraînement dense (P4). Portes saturées à l'itération 2 → piste d'un α par type de couche, ou d'une boucle sans les couches DeltaNet. L'itération 2 améliore le rang de la bonne réponse en logit lens → la capacité existe et il faut mieux l'exploiter. |
| **P3** | **Seconde graine** des deux bras (50 steps, `data.seed=1`), avec P0 ; benchmarks n=500/500/500 sur les quatre modèles (base-G et K2-G, graines 0 et 1) | ≈ 6,1 $ de GRPO + ≈ 0,5 $ de benchmarks ≈ **6,6 $** | La dérive LaTeX revient sur la graine 1 → propriété du loop (à corriger par KL/entropie ou un format imposé). L'écart du loop sur les 1 500 items de benchmark, moyenné sur les deux graines, a un IC entièrement < 0 → le handicap est établi ; sinon, conclure « pas de différence détectable à ±2 points ». |
| **P4 (révisé après la littérature)** | **SFT de la fenêtre seule, à la Xie et al. (2026)**. Solutions vérifiées produites par le modèle non bouclé : réponses justes de base-0/base-G sur le train GSM8K et MATH niveaux 1–3, quelques milliers d'exemples, génération SGLang. Fenêtre 12–15 dégelée, reste gelé, lr ≈ 1e-6 à 1e-5 ; option : porte ancrée bornée (‖δ‖ ≤ 0,4‖a‖, sortie initialisée à zéro) à la place de α. **Témoin indispensable** : même SFT sur le modèle non bouclé, mêmes couches dégelées. GRPO ensuite seulement. | ≈ 2 à 4 $ (quelques M tokens sur A100, + ≈ 0,3 $ de génération) ; nouveau code (boucle SFT, porte), à tester sur CPU d'abord | Loopé-SFT − témoin-SFT ≥ 0 sur les 400 items (IC), **MATH regardé à part** (l'injection d'entrée y coûte chez Huang B. et al.) → GRPO des deux bras par-dessus (P5). Loopé-SFT < témoin-SFT → essayer la porte, puis l'entraînement continu (ancien P4 : 20–50 M tokens, ≈ 5–12 $). |
| P5 | GRPO après P4, sur les deux bras SFT : tri dynamique des groupes (0 < reward moyenne < 1, comme Dory1.0), données plus difficiles (GSM8K filtré, MATH niveaux 1–3), 100–150 steps, lr 1e-6 à 3e-6 | ≈ 17–19 $ (≈ 9,5 + 8 $) | **Plus jamais sur une boucle non entraînée** : aucun papier ne montre que le RL seul rend une boucle utile, et il peut au contraire apprendre à l'éviter (Marchenko et al.). Succès : K2 − témoin > 0 sur 1 500 items, deux graines. |
| P6 | K adaptatif (sortie anticipée à la Ouro, tête de halting), ou distillation inter-profondeur (K=2 enseignant de K=1, comme Dory2.0) | > 10 $, beaucoup de code | Après P4/P5, si une profondeur supplémentaire aide sur certains items (M2 par item). |

**Ce que la littérature change à l'ordre des pistes.**

* **P4 passe avant P3 si P1/P2 ne trouvent pas de config sans entraînement à
  parité.** C'est très probable : Chen L. et al. ne promettent que la parité, et
  Marchenko et al. constatent qu'une boucle naïve se dégrade.
* **P4 coûte moins cher que prévu.** Une SFT courte sur la fenêtre (110 mises à jour
  chez Xie et al. ; LoopRes sur Qwen3.5-2B) remplace l'entraînement continu de 20–50 M
  tokens comme premier essai.
* **P3 reste utile pour la dérive de style**, mais elle répond à une question
  secondaire. Elle peut attendre le résultat de P4, puisque le GRPO sur une boucle non
  entraînée n'est plus la voie principale.
* **P1** : ajouter la fenêtre 4–7 (§ 6). Sur les hybrides, la zone optimale n'est pas
  établie.
* **P2** : utiliser des lentilles par itération (coda lens) et donner aux sondes (M6)
  le premier rôle. Lire cos(Δ₁, Δ₂) avec prudence (§ 7.2). Ajouter à M4 l'échange de
  l'état DeltaNet d'itération 2 contre celui de l'itération 1 (§ 2.4, § 4.2).

Budget : P0–P2 ≈ 1,1 $, puis P4 ≈ 2–4 $, ce qui **tient dans les 8,81 $ restant** sous
la limite de 25 $ du garde-fou. P3 (≈ 6,6 $) et P5 exigent `--budget-usd 50`, donc
l'accord d'Ismaël. Ordre conseillé : P0 → P1 + P2 (même journée, ≈ 1,1 $) → décision
→ P4 → P5 (ou P3 si la dérive de style devient la question principale).

## 9. Limites de cette analyse

* Une graine par bras ; n = 200/100/100 aux benchmarks. Les écarts de 2 à 5 points ne
  sont pas interprétables (§ 3, puissance). Environ 20 contrastes : sans correction pour
  comparaisons multiples, les p ≈ 0,04–0,08 ne sont pas significatifs.
* Détecteurs de style et vérificateur d'équations heuristiques (regex). Les tendances sont
  nettes, les niveaux absolus approximatifs. Le vérificateur ignore les équations avec
  unités ou variables.
* La similarité de Jaccard sur 3-grammes mesure la forme, pas le raisonnement.
* Pas de log-probs par token ni d'activations : aucune affirmation mécanistique de ce
  document n'est vérifiée. L'analyse « demi-pas d'Euler » est une prédiction, à tester
  (P1, M1).
* Benchmarks et entraînement utilisent des formats de prompt différents : les gains GRPO
  mesurés aux benchmarks sous-estiment probablement ce qui a été appris, pour les deux
  bras.
* Les coûts sont calculés sur le temps dans le conteneur (construction de l'image et
  démarrage exclus). Le tableau de bord Modal fait foi.
* **Littérature.** Beaucoup de papiers cités datent de moins de deux mois, et aucun n'a
  été reproduit. Plusieurs chiffres viennent de la partie des textes lue via résumé
  automatique ; ils sont signalés comme tels. Aucun papier n'étudie un hybride *bouclé
  sans entraînement puis passé en GRPO*, c'est-à-dire exactement notre cas. Les
  conclusions « soutenues » du § 0 le sont par analogie avec des montages voisins, pas
  par réplication.

## 10. Bibliographie

Références vérifiées sur leur page arXiv (titre, auteurs, date de v1) le 2026-12-27, sauf
mention contraire. Les chiffres cités ont été lus dans le résumé ou le texte HTML. Le
texte HTML n'a souvent été lu que sur ses premiers ≈ 40 000 caractères ; au-delà, il est
passé par un résumé automatique. Les chiffres qui en viennent sont signalés « lu via
résumé » dans le corps du document. Les **papiers de décembre 2026** sont marqués ★.

### Modèles bouclés (récurrence en profondeur)

* Geiping J., McLeish S., Jain N., Kirchenbauer J. et al. *Scaling up Test-Time Compute
  with Latent Reasoning: A Recurrent Depth Approach* (Huginn). 7 févr. 2025.
  [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)
* Zhu R.-J., Wang Z., Hua K., Zhang T. et al. *Scaling Latent Reasoning via Looped
  Language Models* (Ouro). 29 oct. 2025. [arXiv:2510.25741](https://arxiv.org/abs/2510.25741)
* Prairie H., Novack Z., Berg-Kirkpatrick T., Fu D. Y. *Parcae: Scaling Laws For Stable
  Looped Language Models*. 14 avr. 2026. [arXiv:2604.12946](https://arxiv.org/abs/2604.12946)
* ★ Wang Zekun, Geng S., Chen H., Sun C., Wang Zekai, Ge Y. *Polyphase Looped Language
  Models*. 23 déc. 2026. [arXiv:2612.39608](https://arxiv.org/abs/2612.39608)
* ★ Sarantinos K., Sarantinos G. *Marlin: Recurrent KV Memory for Looped Language
  Models*. 23 déc. 2026. [arXiv:2612.39723](https://arxiv.org/abs/2612.39723)
* Fishman M., Sun S., Acharya S., Ladhak F. et al. *Dory1.0-4B: A Looped
  Normalized-GPT*. 2 nov. 2026. [arXiv:2611.03998](https://arxiv.org/abs/2611.03998)
* ★ Ladhak F., Acharya S., Renduchintala A., Chmiel B. et al. (NVIDIA). *Dory2.0 4B: A
  Looped Language Model That Teaches Itself*. Page de recherche, 22 déc. 2026, sans
  article arXiv. <https://research.nvidia.com/labs/nemotron/dory2.0/>
* ★ Z.ai (Zhipu). GLM-5.4, « first flagship model built on the Loop Transformer
  architecture ». Fiche du modèle : <https://huggingface.co/zai-org/GLM-5.4>. Pas de
  rapport technique. Le billet <https://z.ai/blog/glm-5.4> n'a pas pu être lu (délai
  dépassé) ; les détails d'architecture cités viennent de la presse, par exemple
  <https://www.tech360.tv/zhipu-opens-glm-5-4-weights-with-a-loop-transformer-at-754b>.
* ★ Grok 4.8 (xAI) : message d'E. Musk sur X du 24 déc. 2026, rapporté par ForkLog le
  25 déc. <https://forklog.com/en/musk-revises-grok-4-8-plans-announces-beta-version/>.
  Aucune source technique.
* Zeitoun A., Torroba-Hennigen L., Kim Y. *Hyperloop Transformers*. Avr. 2026.
  [arXiv:2604.21254](https://arxiv.org/abs/2604.21254)
* Huang B., Shi C., Chen J., Wen S. et al. *Towards Looped Models Done Right, Part I:
  Topology, Input Injection, Recurrent-State Design*. 16 oct. 2026.
  [arXiv:2610.23036](https://arxiv.org/abs/2610.23036)
* Bae S., Fisch A., Harutyunyan H. et al. *Relaxed Recursive Transformers: Effective
  Parameter Sharing with Layer-wise LoRA*. 28 oct. 2024.
  [arXiv:2410.20672](https://arxiv.org/abs/2410.20672)

### Boucler un modèle pré-entraîné (sans entraînement ou par conversion)

* Chen L., Li J., Liang C., Lao N., Liu Q. *Training-Free Looped Transformers*. 22 mai
  2026. [arXiv:2605.23872](https://arxiv.org/abs/2605.23872)
* Wang S., Li B., Zhu T., Zhang G. et al. *Loop-μP: Residual Scaling and Hyperparameter
  Transfer in Looped Transformers*. 16 juin 2026.
  [arXiv:2606.18524](https://arxiv.org/abs/2606.18524)
* Marchenko A., Bezrukov V., Kashurin O., Fedorova I. et al. *Closing the Loop: Practical
  Training Recipes for Looped Language Models*. 30 sept. 2026 (v3 du 18 déc.).
  [arXiv:2610.00673](https://arxiv.org/abs/2610.00673)
* Sukthanker R. S., Cameron P. *There Is No Free Loop: When Does Looping a Trained Model
  Pay for Its Inference Compute?* 30 oct. 2026.
  [arXiv:2610.42030](https://arxiv.org/abs/2610.42030)
* Hu Z., Zhang Y. *When Does Reusing Layers Help Multimodal Embeddings?* 15 nov. 2026.
  [arXiv:2611.19827](https://arxiv.org/abs/2611.19827)
* Zhao X., Xu H., Wang K., Luo Y. et al. *Unlocking the Power of Loops in Pretrained LLMs
  with Loop Residuals* (LoopRes). 23 nov. 2026.
  [arXiv:2611.31094](https://arxiv.org/abs/2611.31094)
* ★ Xie B., Wei Y., Dong P., Zhang T. et al. *Post-Training Loops Work in Hybrid LLMs*.
  21 déc. 2026. [arXiv:2612.35102](https://arxiv.org/abs/2612.35102)

### RL sur modèles bouclés

* Williams J., Tureci E. *Prioritize the Process, Not Just the Outcome: Rewarding Latent
  Thought Trajectories Improves Reasoning in Looped Language Models* (RLTT). 11 févr.
  2026. [arXiv:2602.10520](https://arxiv.org/abs/2602.10520)
* Wang Y., Qian R., Li Y., Yao H. et al. *Recurrent Self-Improvement: Dynamic Cross-Loop
  On-Policy Distillation for Looped Language Models*. 7 oct. 2026.
  [arXiv:2610.10623](https://arxiv.org/abs/2610.10623)
* Zhang L. *Beyond the Last Loop: Reinforcement Learning with a Teacher Extrapolated from
  the Model Itself* (ELGO). 24 nov. 2026. [arXiv:2611.31939](https://arxiv.org/abs/2611.31939)
* ★ Zhang B., Ma S., Gao Y., Zhang Y. et al. *Shallow Training, Deep Gains: Scaling
  Reward Fine-Tuning Across Depths in Looped Models*. 2 déc. 2026.
  [arXiv:2612.03067](https://arxiv.org/abs/2612.03067)

### GRPO / RLVR : signal, entropie, généralisation

* Shao Z., Wang P., Zhu Q. et al. *DeepSeekMath* (GRPO). 5 févr. 2024.
  [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
* Ahmadian A., Cremer C., Gallé M. et al. *Back to Basics: Revisiting REINFORCE Style
  Optimization for Learning from Human Feedback in LLMs*. 22 févr. 2024.
  [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)
* DeepSeek-AI, Guo D., Yang D. et al. *DeepSeek-R1*. 22 janv. 2025.
  [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
* Chu T., Zhai Y., Yang J. et al. *SFT Memorizes, RL Generalizes*. 28 janv. 2025.
  [arXiv:2501.17161](https://arxiv.org/abs/2501.17161)
* Yu Q., Zhang Z., Zhu R. et al. *DAPO: An Open-Source LLM Reinforcement Learning System
  at Scale*. 18 mars 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
* Liu Z., Chen C., Li W. et al. *Understanding R1-Zero-Like Training: A Critical
  Perspective* (Dr. GRPO). 26 mars 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
* Yue Y., Chen Z., Lu R. et al. *Does Reinforcement Learning Really Incentivize Reasoning
  Capacity in LLMs Beyond the Base Model?* 18 avr. 2025.
  [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)
* Mukherjee S., Yuan L., Hakkani-Tur D. et al. *Reinforcement Learning Finetunes Small
  Subnetworks in Large Language Models*. 16 mai 2025.
  [arXiv:2505.11711](https://arxiv.org/abs/2505.11711)
* Cui G., Zhang Y., Chen J. et al. *The Entropy Mechanism of Reinforcement Learning for
  Reasoning Language Models*. 28 mai 2025. [arXiv:2505.22617](https://arxiv.org/abs/2505.22617)
* Shao R., Li S. S., Xin R. et al. *Spurious Rewards: Rethinking Training Signals in
  RLVR*. 12 juin 2025 (PMLR v306). [arXiv:2506.10947](https://arxiv.org/abs/2506.10947)
* Shenfeld I., Pari J., Agrawal P. *RL's Razor: Why Online Reinforcement Learning Forgets
  Less*. 4 sept. 2025. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259)
* Park J. R., Kim J., Kim G., Jo J. et al. *Clip-Low Increases Entropy and Clip-High
  Decreases Entropy in Reinforcement Learning of Large Language Models*. 30 sept. 2025.
  [arXiv:2509.26114](https://arxiv.org/abs/2509.26114)
* Chen P. et al. *Exploration vs Exploitation: Rethinking RLVR through Clipping, Entropy,
  and Spurious Reward* (ICLR 2026). Déc. 2025.
  [arXiv:2512.16912](https://arxiv.org/abs/2512.16912). Auteurs et date relevés via
  moteur de recherche, page arXiv non ouverte.

### Hybrides attention + récurrence linéaire

* Afendulev K., Dontsov A., Tutubalina E., Korznikov A. *What Attention Recalls and
  Recurrence Controls in Hybrid Language Models*. Findings of EMNLP 2026.
  [arXiv:2609.04434](https://arxiv.org/abs/2609.04434). Auteurs relevés dans l'ACL
  Anthology.
* ★ Dubovikov K., Takáč M., Lahlou S. *How Hybrid Language Models Use Attention and
  Recurrent State for In-Context Memory*. 17 déc. 2026, d'après le site miroir
  deeplearn.org ; identifiant arXiv non confirmé.

### Interprétabilité des modèles bouclés

* Lu W., Yang Y., Lee K., Li Y. et al. *Latent Chain-of-Thought? Decoding the
  Depth-Recurrent Transformer*. 2 juil. 2025. [arXiv:2507.02199](https://arxiv.org/abs/2507.02199)
* Movahedi S., Milovanović V., Libo Feigin S., Theus A. et al. *Fixed-Point Reasoners:
  Stable and Adaptive Deep Looped Transformers*. 16 juin 2026.
  [arXiv:2606.18206](https://arxiv.org/abs/2606.18206)
* Zhang T., Hu J., Peng Y., Xie T. *When Does Recurrence Become an Algorithm? Convergence
  Selection in Weight-Tied Looped Transformers*. 22 juil. 2026.
  [arXiv:2607.20594](https://arxiv.org/abs/2607.20594)
* Wang W., Reid F. *Looped Transformers under the Jacobian Lens: Does the Global
  Workspace Survive Recurrence?* 2026. [arXiv:2609.01924](https://arxiv.org/abs/2609.01924).
  Auteurs relevés dans une citation, page arXiv non ouverte.
* *Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal*.
  2026. [arXiv:2610.24135](https://arxiv.org/abs/2610.24135). Auteurs non relevés.
* Liu W., Zheng H., Chen T., Dilip R. et al. *Decoding Looped Transformers Better for
  (Almost) Free* (LoopCD). 1er oct. 2026. [arXiv:2610.02185](https://arxiv.org/abs/2610.02185)
* ★ Li A., Ge Z., Qian J., Qiu W. *Looped Transformers Share One Feature Space and Repair
  Removed Features*. 14 déc. 2026. [arXiv:2612.21288](https://arxiv.org/abs/2612.21288)

### Retirées après vérification

* « Licakova et al. (2026) », sur les ancres d'attention des hybrides bouclés :
  introuvable.
* Kaissis G. et al., arXiv:2602.10097 (*Step-resolved data attribution for looped
  transformers*) : réel, mais il ne traite pas des cycles d'états qu'on lui attribuait.
