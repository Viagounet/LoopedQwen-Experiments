# Design — Looped Qwen3.5 (phase 1, sans entraînement)

## 1. Objectif

Tester si l'on peut transformer **Qwen3.5-2B-Base** en *looped transformer* (profondeur
récurrente) en réappliquant un bloc de couches existant plusieurs fois, **sans aucun
entraînement**, et mesurer le coût en perplexité. Ce test sert de point de départ et de
ligne de base pour une phase ultérieure de *continued pretraining*.

## 2. Architecture cible

Pile texte de Qwen3.5-2B : 24 couches = 6 × (3 × Gated DeltaNet + 1 × Gated Attention),
hidden 2048, vocabulaire 248 320 (embeddings liés), contexte 262k. Dans transformers, la
famille `qwen3_5` expose `Qwen3_5ForCausalLM` / `Qwen3_5TextModel` / `Qwen3_5DecoderLayer`,
avec un cache dynamique qui porte, par couche, soit un KV-cache (attention), soit des états
récurrents et de convolution (DeltaNet).

## 3. Choix de design

### 3.1 Boucler un motif complet de 4 couches

La fenêtre bouclée doit être une suite de motifs complets (3 DeltaNet + 1 attention), par
exemple 8–11 ou 12–15. Boucler un morceau de motif changerait la séquence de types de
couches vue par le flux résiduel, et donc ajouterait une perturbation supplémentaire sans
intérêt. `LoopConfig` impose `start_layer % 4 == 0` et `num_layers % 4 == 0`
(désactivable via `pattern_period=None`), et `LoopedQwen.validate_config` vérifie en plus
que les types de couches de la fenêtre (lus dans `config.layer_types` ou `layer.layer_type`)
reproduisent bien le motif du modèle.

On choisit des fenêtres **au milieu** de la pile : les premières couches construisent les
représentations de tokens et les dernières préparent la prédiction ; la littérature sur le
partage de couches et les modèles récurrents en profondeur boucle en général le bloc central
(prélude / bloc récurrent / coda chez Huginn).

### 3.2 Mise à jour amortie

Avec `F` = un passage séquentiel dans la fenêtre, l'itération `k` applique

```
h_k = h_{k-1} + alpha_k * (F(h_{k-1}) - h_{k-1})
```

* `alpha = 1` : boucle « brute » `h <- F(h)`. Sans entraînement, chaque passage ajoute à
  nouveau la contribution résiduelle du bloc, ce qui fait croître la norme des activations
  et décale la distribution vue par les couches suivantes.
* `alpha < 1` : interpolation entre l'état d'entrée et la sortie du bloc (relaxation, comme
  dans les itérations de point fixe amorties). Limite la dérive.
* `alpha` peut être scalaire (même valeur pour toutes les itérations, **y compris la
  première**) ou un tuple par itération, p. ex. `(1.0, 0.5, 0.5)` pour garder le premier
  passage identique au modèle d'origine et n'amortir que les passages supplémentaires.
* Cas `alpha == 1` : on renvoie `F(h)` tel quel (et non `h + 1·(F(h) − h)`) pour garantir
  l'invariant bit à bit. Pour `alpha < 1`, l'interpolation est faite en fp32 (`torch.lerp`)
  puis reconvertie au dtype du modèle (bf16).

Invariant testé : `K = 1, alpha = 1` reproduit **exactement** le forward d'origine.

### 3.3 Phase 1 : `use_cache=False`, forward pleine séquence

Toutes les évaluations de la phase 1 se font sur des séquences complètes, sans cache.
Conséquence clé pour Gated DeltaNet : à chaque appel d'une couche, son état récurrent (et
l'état de sa convolution courte) est recalculé **depuis zéro** sur toute la séquence. Chaque
itération de la boucle a donc son propre état, par construction. C'est exactement ce qu'on
veut : l'itération 2 de la couche 12 ne doit pas « continuer » l'état de l'itération 1.

C'est suffisant pour mesurer la perplexité et faire des benchmarks de type log-vraisemblance.
Ce n'est pas suffisant pour la génération efficace (voir phase 2) : générer token par token
sans cache recalculerait toute la séquence à chaque pas.

Le wrapper refuse explicitement `use_cache=True` et tout `past_key_values` /
`cache_params` (`NotImplementedError`).

### 3.4 Mécanisme : proxies temporaires sur `layers`, pas de réimplémentation du préambule

Écart assumé par rapport à « itérer manuellement toutes les couches du modèle texte » :
ce prototype a été écrit **sans accès au code source de `transformers.models.qwen3_5`**
(ni réseau ni transformers installé dans l'environnement de dev). Or le préambule du
forward texte est la partie la plus fragile à recopier : position ids et rotary
(M-RoPE pour un modèle multimodal), masque causal pour l'attention, masque spécifique pour
les couches linéaires, kwargs exacts passés à chaque couche selon son type.

Plutôt que de deviner ce code, on laisse le forward HF du modèle texte s'exécuter
normalement et on remplace, **le temps d'un appel**, les couches de la fenêtre dans le
`nn.ModuleList` par des proxies qui :

1. enregistrent les arguments (masques, position embeddings, …) que HF passe à chaque
   couche de la fenêtre — ils diffèrent selon le type de couche ;
2. laissent passer la première itération ;
3. à la dernière couche de la fenêtre, appliquent la mise à jour amortie, puis ré-exécutent
   les couches originales `K − 1` fois avec les arguments enregistrés couche par couche.

L'itération sur les couches de la fenêtre est donc bien manuelle ; seul le préambule
(embeddings, masques, rotary) et la norme finale sont délégués à HF. Le `lm_head` est
appliqué par le wrapper (par blocs de lignes dans l'éval, vu la taille du vocabulaire).
Aucune copie de poids : les proxies référencent les modules d'origine, restaurés dans un
`finally` après chaque appel (y compris en cas d'exception).

Garde-fous :

* recherche défensive du modèle texte (`model.model.language_model`, `model.language_model`,
  `model.model`, puis l'objet lui-même) et du `lm_head`, avec message explicite listant les
  chemins essayés ;
* délégation des attributs du proxy (`layer_type`, `attention_type`, …) vers la couche ;
* sorties de couche tensor ou tuple gérées ;
* si le forward HF n'est pas passé par la fenêtre (p. ex. s'il itère une liste figée et non
  `self.layers`), erreur explicite « loop NOT applied » au lieu d'un résultat silencieusement
  faux ;
* le script d'éval mesure à l'exécution l'écart max entre baseline et `K=1, alpha=1` sur le
  vrai modèle (`parity_max_abs_diff`, attendu : 0).

Si l'on préfère plus tard une itération manuelle de bout en bout (utile pour la phase 2),
il suffira de reproduire le préambule HF une fois le code source vérifié ; le test de
parité ci-dessus servira de garde-fou.

## 4. Risques

### 4.1 Spécifiques à Gated DeltaNet

* **Partage d'état entre itérations** : le risque principal en mode cache. Une couche
  DeltaNet maintient un état matriciel par tête, mis à jour token après token (règle delta
  avec porte d'oubli), plus un état de convolution courte. Si les K itérations d'une même
  couche partageaient le même emplacement de cache (même `layer_idx`), l'itération 2
  reprendrait l'état laissé par l'itération 1, ce qui revient à lui faire « voir » la
  séquence deux fois. Évité en phase 1 (pas de cache), à traiter explicitement en phase 2.
* **Sensibilité à la distribution d'entrée** : les portes (oubli, bêta de la règle delta)
  dépendent de l'entrée. Une entrée hors distribution (sortie de la couche 15 réinjectée en
  couche 12) peut saturer ces portes : effacement ou accumulation excessive de l'état.
* **Normes** : l'état récurrent intègre sur toute la séquence ; une dérive de norme des
  activations par itération peut s'amplifier sur les longues séquences. À surveiller via
  les diagnostics `rms_out` / `update_rel` et en évaluant sur des contextes plus longs.
* **Kernels** : sans `flash-linear-attention`, transformers utilise un chemin torch plus
  lent ; les chemins fla et torch ne sont pas forcément bit-identiques entre eux.

### 4.2 Généraux

* Sans entraînement, la couche 12 reçoit en itération 2 une représentation qu'elle n'a
  jamais vue à cet endroit ; on s'attend à une **dégradation** de perplexité. La question
  est son ampleur selon (fenêtre, K, alpha), pas d'obtenir un gain.
* La perplexité sur un petit texte est bruitée ; il faut un corpus plus grand (plusieurs
  milliers de tokens, plusieurs domaines) avant de conclure.
* Dépendance à la structure interne de transformers (noms d'attributs, boucle sur
  `self.layers`, signature des couches) : couverte par les erreurs explicites et le test
  de parité, mais une nouvelle version peut casser le mécanisme.
* SGLang ne supporte la boucle qu'avec notre patch (`docs/verl_sglang.md`), pas encore
  exécuté sur GPU ; vLLM ne la supporte pas.

## 5. Plan

### Phase 1 (ce dépôt) — boucle sans entraînement
Grille fenêtres {8–11, 12–15} × K {1, 2, 3} × alpha {0.3, 0.5, 0.7, 1.0}, perplexité vs
baseline, diagnostics de norme. Ensuite : benchmarks de log-vraisemblance (p. ex. via
lm-evaluation-harness avec un modèle custom) sur la meilleure poignée de configurations.

### Phase 2 — cache et génération
* Cache avec **un emplacement par (couche, itération)** : KV pour l'attention, état
  récurrent + état de convolution pour DeltaNet. Piste : « couches virtuelles » partageant
  les poids mais avec des `layer_idx` distincts (indice virtuel = position dans la pile
  dépliée), et un `layer_types` déplié pour dimensionner le cache.
* Test de cohérence : la génération incrémentale doit donner les mêmes logits que le
  forward pleine séquence de la phase 1 (qui sert d'oracle).
* Réalisation retenue : couches virtuelles dans SGLang (`docs/verl_sglang.md`) plutôt qu'un
  cache HF.

### Phase 3 — continued pretraining
* Entraîner le modèle bouclé (éventuellement seulement la fenêtre + paramètres ajoutés).
* Ajouter une **réinjection de l'entrée** à chaque itération (scalaire/porte appris), à la
  manière des modèles à profondeur récurrente (Huginn réinjecte l'embedding d'entrée à
  chaque pas récurrent ; Ouro entraîne un modèle bouclé avec sortie anticipée apprise).
* Alpha appris (par itération, voire par canal), K variable à l'entraînement, adaptateurs
  par itération type LoRA (Relaxed Recursive Transformers) pour relâcher le partage strict.

## 6. Références

Titres cités pour situer les idées ; aucun chiffre n'en est repris ici. Vérifier les
références exactes (auteurs, versions arXiv) avant toute citation formelle.

* Bae et al., *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise
  LoRA* (2024) — convertir un LLM pré-entraîné en modèle récursif par partage de couches,
  relâché par des LoRA par itération.
* Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth
  Approach* (2025) — modèle « Huginn » : prélude / bloc récurrent / coda, réinjection de
  l'entrée à chaque itération, nombre d'itérations variable.
* *Scaling Latent Reasoning via Looped Language Models* (2025) — modèles « Ouro »,
  pré-entraînés bouclés avec mécanisme de sortie anticipée.
* *Scaling Laws for Looped Transformers* — lois d'échelle pour les modèles bouclés.
* Yang, Kautz, Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*
  (2024/2025) — la couche linéaire utilisée par Qwen3.5.
* Dehghani et al., *Universal Transformers* (2019) — partage de poids en profondeur.
