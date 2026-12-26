# Boucle dans SGLang et verl : fork ou checkpoint déroulé ?

## Recommandation

**Patcher SGLang (218 lignes de diff), ne pas forker verl.** Le checkpoint déroulé ne sert
que de contrôle pour alpha = 1.

| | Patch SGLang + plugin verl | Checkpoint déroulé |
|---|---|---|
| alpha < 1 (notre cas, 0,5) | oui | **impossible** : aucune pile des couches d'origine ne mélange l'entrée de la fenêtre avec sa sortie |
| Poids partagés à l'entraînement | par construction (24 couches physiques) | non : copies indépendantes, à lier après chaque backward |
| Checkpoint | format d'origine, 24 couches | 28 ou 32 couches |
| Synchronisation des poids | noms HF habituels, recopiés dans SGLang | sans modification |
| Code à maintenir | un patch lié à SGLang v1.0.0 | aucun dans SGLang |

Le premier critère suffit à décider. Le second compte pour GRPO : sans liaison des copies, on
entraîne un modèle plus profond, pas un modèle bouclé.

verl n'a pas besoin de fork : `actor_rollout_ref.model.external_lib` importe notre module
dans chaque processus avant la construction du modèle.

## Versions lues

SGLang v1.0.0 (`168f85b3`), verl `8cbf2fe2`, transformers 5.24.1 (`e68083bd`). SGLang 1.0.0
épingle transformers 5.19.0 ; verl force 5.24.1 dans son lock. Toutes nos images SGLang
s'installent donc depuis ce lock (`modal_common.looped_image`).

## Noyaux GPU et `nvcc`

Le premier run `parity` (2026-12-26) a échoué faute de `nvcc` ; récit et coût dans
`docs/benchmarks_grpo.md`, § 5. Ce que dit le code de SGLang v1.0.0 :

| Composant | Par défaut sur L4 / A100 | Notre réglage |
|---|---|---|
| Attention | `flashinfer`, compilé par `nvcc` (verl le force aussi) | `attention_backend: triton` |
| DeltaNet, prefill | `triton` ; `flashinfer` possible sur H100 | `linear_attn_prefill_backend: triton` |
| Échantillonnage | `flashinfer` si top-k, top-p ou min-p | `sampling_backend: pytorch` |
| Activation du MLP (`silu_and_mul`) | **compilée par SGLang avec `nvcc`**, sans repli | inchangé |

La dernière ligne décide : **changer d'attention ne suffit pas, il faut `nvcc`.** L'image
installe donc les paquets apt de CUDA 13.0, la version du torch verrouillé (`cu130`). Triton
est gardé en plus, pour ne pas recompiler l'attention sur un GPU facturé à chaque conteneur.

* Base fixée à `python:3.12-slim-bookworm` : NVIDIA ne publie pas CUDA 13.0 pour Debian 13,
  que `debian_slim` utilise dans les versions récentes de Modal.
* Le lock verl n'est pas touché : transformers reste en 5.24.1.
* Écarté : l'image `nvidia/cuda:*-devel`, qui n'a pas le Python attendu par `uv sync` ; le
  `nvcc` de PyPI, rangé dans `lib` alors que les deux JIT cherchent `lib64`.
* `MAX_JOBS=4` borne les compilations parallèles, donc leur mémoire.
* Les réglages sont dans `sglang_backend.KERNEL_BACKENDS` et recopiés dans la config GRPO ; un
  test vérifie qu'ils sont identiques. Triton peut être plus lent que flashinfer : non mesuré.

## Principe

```
couches physiques   0..11 | 12 13 14 15 |                | 16..23
couches virtuelles  0..11 | 12 13 14 15 | 16 17 18 19    | 20..27      (K = 2)
                            passe 1       passe 2
```

* **SGLang** voit 28 couches. Chaque (couche, passe) a donc ses propres pages KV et son
  propre état DeltaNet. Les poids des couches 12-15 sont copiés dans 16-19 au chargement et à
  chaque synchronisation. Après chaque passe : `h <- lerp(h_entrée, F(h), alpha)`.
* **Acteur HF (verl)** : 24 couches, fenêtre exécutée K fois, sans cache. Le gradient d'un
  poids somme les K passages.

## Fichiers et symboles touchés

SGLang (`patches/sglang-v1.0.0-qwen3_5-loop.patch`) :

| Fichier | Symbole | Changement |
|---|---|---|
| `srt/configs/qwen3_5.py` | `Qwen3_5TextConfig` | champs `loop_start`, `loop_end`, `loop_alphas`, `loop_physical_layers` |
| `srt/configs/qwen3_5_loop.py` (nouveau) | `LoopSchedule`, `build_loop_schedule` | correspondance des couches, copie des poids, validation |
| `srt/models/qwen3_5.py` | `Qwen3_5ForCausalLM._build_loop` | lecture de la config, refus du MoE et de PP > 1 |
| `srt/models/qwen3_5.py` | `Qwen3_5ForCausalLM.forward` | damping en fin de passe |
| `srt/models/qwen3_5.py` | `load_weights` (les deux classes) | copie des poids de la fenêtre |

Côté verl, sans modification de son code :

| Fichier | Rôle |
|---|---|
| `src/looped_qwen/verl_plugin.py` | remplace `Qwen3_5TextModel.forward`, lit `LOOPED_QWEN_LOOP` |
| `src/looped_qwen/verl_external.py` | point d'entrée de `external_lib` |
| `src/looped_qwen/verl_run.py` | dérive la config de l'acteur **et** celle de SGLang d'un seul `LoopConfig` |

## Risques

| Risque | Ce que dit le code | Parade |
|---|---|---|
| **Cache de préfixes (radix)** | État DeltaNet et KV sont indexés par couche virtuelle ; un préfixe calculé avec d'anciens poids serait faux | désactivé au départ ; verl vide aussi le cache après chaque synchronisation |
| **Graphes CUDA** | L'état de la boucle traverse les segments du graphe comme `hidden_states`. Raisonnement sur le code, **non testé** | graphe de prefill désactivé dans la config GRPO ; relancer la parité avec `--no-cuda-graph` en cas d'écart |
| **Pools d'état** | Pour K=2/3 : attention 6 → 7/8 couches, DeltaNet 18 → 21/24. Moins de requêtes simultanées à mémoire égale | `max_num_seqs: 64`, à ajuster après le smoke |
| **Synchronisation des poids** | SGLang ignore sans erreur les couches au-delà de `num_hidden_layers` | le patch exige `virtuelles = physiques + répétées` au démarrage |
| **Boucle d'un seul côté** | GRPO tournerait sans erreur sur la mauvaise politique | config unique ; `training/rollout_probs_diff_mean` |
| **FSDP** | Une couche est appelée K fois par forward | gradients exacts vérifiés avec FSDP2 sur CPU, 1 processus ; **non vérifiés** en multi-GPU, avec offload ou gradient checkpointing |
| **Séquences compactées** | verl impose `use_remove_padding: true` (il refuse `false`) alors que son exemple Qwen3.5 met encore `false` | `rollout_probs_diff_mean` de la baseline au smoke |
| **Limites du patch** | modèle dense (`_qwen3_5_is_moe` faux), pas de pipeline parallèle, fenêtre alignée sur 4 couches | erreurs explicites |
| **Nom ou attribut inexistant dans SGLang** | Python ne le signale qu'à l'exécution : second échec de `parity` (`docs/benchmarks_grpo.md`, § 5) | contrôle statique dans `tests/test_sglang_patch.py` |

## Validation, dans l'ordre

Chaque étape bloque la suivante.

1. **CPU (fait).** Le patch s'applique aux fichiers de v1.0.0 et sa correspondance des
   couches est identique à celle du checkpoint déroulé. Le forward du plugin et ses
   gradients sont égaux à une implémentation indépendante, sur faux modèle.
2. **HF, vrai modèle** (`modal_eval.py`) : `parity_max_abs_diff` = 0 pour K=1, alpha=1.
3. **SGLang seul contre HF** (`modal_benchmarks.py::parity`) : SGLang décode, HF renote les
   mêmes tokens. Les écarts sont séparés entre prompt et tokens générés : un état partagé
   entre deux passes ne fausserait que les seconds. La baseline passe le même contrôle et
   sert à calibrer le seuil (0,05 est un point de départ). K=2 avec alpha=1 est inclus ; le
   checkpoint déroulé permet, en cas d'échec, de savoir si la faute vient du patch.
4. **verl, 2 steps** (`modal_verl_grpo.py`) : écart rollout/acteur proche de la baseline,
   **y compris au step 2**, donc après une synchronisation des poids. Phases chronométrées.
5. **Pilote, 50 steps**, K=2 puis baseline.

Ensuite seulement : réactiver le graphe de prefill puis le cache radix, un à la fois, en
repassant l'étape 3 à chaque fois.
