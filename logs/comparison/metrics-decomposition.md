# Décomposition tokens / temps / mémoire

Comptage : Qwen tokenizer (/tmp/qwen-tokenizer.json).

## 2026-12-27_142507_grpo-hotpotqa-k3-lora (train, 4607 trajectoires)

| segment | tokens/trajectoire (moy.) | total |
|---|---|---|
| system_and_tools | 330.0 | 1520310 |
| user_question | 23.4 | 107938 |
| templating | 12.0 | 55284 |
| think | 252.5 | 1163339 |
| tool_call_search | 48.1 | 221666 |
| tool_call_other | 1.3 | 5780 |
| tool_response | 820.7 | 3781001 |
| final_answer | 11.0 | 50729 |
| other_assistant | 257.2 | 1184722 |

Recherches/trajectoire : 1.55.

| phase (s/step, moy.) | valeur |
|---|---|
| timing_s/gen | 27.87 |
| timing_s/old_log_prob | 23.19 |
| timing_s/adv | 0.08 |
| timing_s/update_actor | 24.61 |
| timing_s/update_weights | 16.63 |
| timing_s/save_checkpoint | 21.03 |
| timing_s/step | 93.66 |

Mémoire pic : VRAM actor allouée 61.47996759414673 Go, réservée 63.771484375 Go, RAM actor 41.145023345947266 Go.
Throughput moyen : 1202 tokens/s.

Non récupérable des logs existants :
- prefill vs decode split inside rollout generation (verl logs gen as one phase)
- per-turn timing in training rollouts
- SGLang rollout VRAM peak (only the gpu_memory_utilization cap and actor peaks are logged)
- search tool latency inside gen (included, not separated)

## 2026-12-27_142552_grpo-hotpotqa-temoin-lora (train, 4607 trajectoires)

| segment | tokens/trajectoire (moy.) | total |
|---|---|---|
| system_and_tools | 330.0 | 1520310 |
| user_question | 23.4 | 107939 |
| templating | 12.0 | 55284 |
| think | 197.0 | 907740 |
| tool_call_search | 45.0 | 207454 |
| tool_call_other | 0.1 | 352 |
| tool_response | 732.0 | 3372433 |
| final_answer | 10.3 | 47426 |
| other_assistant | 69.1 | 318155 |

Recherches/trajectoire : 1.43.

| phase (s/step, moy.) | valeur |
|---|---|
| timing_s/gen | 21.78 |
| timing_s/old_log_prob | 12.72 |
| timing_s/adv | 0.11 |
| timing_s/update_actor | 22.05 |
| timing_s/update_weights | 12.45 |
| timing_s/save_checkpoint | 18.07 |
| timing_s/step | 70.25 |

Mémoire pic : VRAM actor allouée 61.4703574180603 Go, réservée 63.771484375 Go, RAM actor 40.0173454284668 Go.
Throughput moyen : 1326 tokens/s.

Non récupérable des logs existants :
- prefill vs decode split inside rollout generation (verl logs gen as one phase)
- per-turn timing in training rollouts
- SGLang rollout VRAM peak (only the gpu_memory_utilization cap and actor peaks are logged)
- search tool latency inside gen (included, not separated)

## 2026-12-27_141655_hotpotqa-eval-avant-k3 (eval, 500 trajectoires)

| segment | tokens/trajectoire (moy.) | total |
|---|---|---|
| system_prompt | 58.0 | 29000 |
| user_question | 24.4 | 12218 |
| tool_call_search | 66.0 | 32994 |
| tool_response_snippets | 655.7 | 327858 |
| final_answer | 8.2 | 4119 |
| other_assistant | 89.5 | 44735 |

Recherches/trajectoire : 2.16.

Temps génération total 236.3 s, recherche 2.98 s, 4 tours.
Phases : {'dataset': 4.4573644859999995, 'index': 22.934198244, 'engine_start': 153.30761613099997, 'agent': 258.055186339}.
RAM hôte pic : {'kind': 'host_memory', 'self_gib': 5.203399658203125, 'largest_child_gib': 4.787872314453125}.

Non récupérable des logs existants :
- prefill vs decode split (SGLang batch generation timed as one block per turn)
- VRAM peak during eval (only the engine memory cap is known)
- templating tokens are inside prompt_tokens, not separated per message

## 2026-12-27_162508_hotpotqa-eval-apres-k3 (eval, 500 trajectoires)

| segment | tokens/trajectoire (moy.) | total |
|---|---|---|
| system_prompt | 58.0 | 29000 |
| user_question | 24.4 | 12218 |
| tool_call_search | 33.0 | 16476 |
| tool_response_snippets | 314.2 | 157093 |
| final_answer | 7.4 | 3714 |
| other_assistant | 122.0 | 61010 |

Recherches/trajectoire : 1.04.

Temps génération total 161.4 s, recherche 1.69 s, 4 tours.
Phases : {'dataset': 3.9075829460000016, 'index': 21.739563412, 'engine_start': 138.258731452, 'agent': 176.539242656}.
RAM hôte pic : {'kind': 'host_memory', 'self_gib': 5.112762451171875, 'largest_child_gib': 4.708381652832031}.

Non récupérable des logs existants :
- prefill vs decode split (SGLang batch generation timed as one block per turn)
- VRAM peak during eval (only the engine memory cap is known)
- templating tokens are inside prompt_tokens, not separated per message

## 2026-12-27_141716_hotpotqa-eval-avant-temoin (eval, 500 trajectoires)

| segment | tokens/trajectoire (moy.) | total |
|---|---|---|
| system_prompt | 58.0 | 29000 |
| user_question | 24.4 | 12218 |
| tool_call_search | 66.1 | 33066 |
| tool_response_snippets | 643.7 | 321872 |
| final_answer | 6.8 | 3380 |
| other_assistant | 42.7 | 21345 |

Recherches/trajectoire : 2.11.

Temps génération total 166.4 s, recherche 3.12 s, 4 tours.
Phases : {'dataset': 6.304888317, 'index': 23.158546321999996, 'engine_start': 143.028156894, 'agent': 193.417605288}.
RAM hôte pic : {'kind': 'host_memory', 'self_gib': 5.166439056396484, 'largest_child_gib': 4.754749298095703}.

Non récupérable des logs existants :
- prefill vs decode split (SGLang batch generation timed as one block per turn)
- VRAM peak during eval (only the engine memory cap is known)
- templating tokens are inside prompt_tokens, not separated per message

## 2026-12-27_162747_hotpotqa-eval-apres-temoin2 (eval, 500 trajectoires)

| segment | tokens/trajectoire (moy.) | total |
|---|---|---|
| system_prompt | 58.0 | 29000 |
| user_question | 24.4 | 12218 |
| tool_call_search | 32.4 | 16175 |
| tool_response_snippets | 312.6 | 156319 |
| final_answer | 6.9 | 3458 |
| other_assistant | 21.2 | 10606 |

Recherches/trajectoire : 1.04.

Temps génération total 92.7 s, recherche 1.86 s, 4 tours.
Phases : {'dataset': 4.170357356000002, 'index': 23.523603322, 'engine_start': 152.273903895, 'agent': 102.93488632500001}.
RAM hôte pic : {'kind': 'host_memory', 'self_gib': 5.115863800048828, 'largest_child_gib': 4.711578369140625}.

Non récupérable des logs existants :
- prefill vs decode split (SGLang batch generation timed as one block per turn)
- VRAM peak during eval (only the engine memory cap is known)
- templating tokens are inside prompt_tokens, not separated per message
