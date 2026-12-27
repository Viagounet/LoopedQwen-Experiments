# Mesures CPU llama.cpp loopé — 2026-12-27

VM partagée 4 vCPU (~1,5 CPU effectif, charge machine jusqu'à 11 pendant les
mesures, autres chantiers en parallèle). Valeurs absolues très bruitées ;
protocole entrelacé (K=1/2/3 alternés, 2 cycles) pour comparer à contention
comparable. À remesurer sur machine dédiée.

## Parité et cohérence

- Perplexité (texte répétitif de contrôle, Q4_K_M) : sans variable
  [1]1.0053,[2]1.0045 ; `LLAMA_LOOP_K=1` identique au bit près ;
  K=2 [1]1.0069,[2]1.0052 ; K=3 [1]1.0061,[2]1.0047.
- Génération greedy cohérente K=1/2/3, sorties différentes dès K=2.

## llama-cli entrelacé (prompt 36 tok, génération 48 tok, 4 threads)

Médiane de 2 cycles, tok/s :

| Quant | K | Prefill | Decode | RSS pic |
|---|---|---:|---:|---:|
| Q4_K_M (1,3 Go) | 1 | 26,9 | 4,35 | 2,01 Gio |
| Q4_K_M | 2 | 18,0 | 4,90 | 2,02 Gio |
| Q4_K_M | 3 | 4,0 | 2,80 | 2,02 Gio |
| Q8_0 (2,0 Go) | 1 | 8,95 | 3,60 | 2,15 Gio |
| Q8_0 | 2 | 8,15 | 1,25 | 2,15 Gio |
| Q8_0 | 3 | 7,8 | 3,00 | 2,15 Gio |

Points bruts dans `cli-*.txt`, graphique `bench-cpu-llama.png`.
Un point Q8 K=2 decode à 0,2 tok/s (pic de contention) tire la médiane.

## llama-bench (pp128/tg64, r=3, Q4_K_M, série séquentielle)

K=1 : pp 32,1 ± 6,2, tg 4,20 ± 1,35. K=2 : pp 18,0 ± 6,6, tg 1,31 ± 0,21.
K=3 : pp 14,1 ± 1,5, tg 1,12 ± 0,46. RSS ~1,98 Gio.
Série séquentielle pendant une montée de contention : surcoût K surestimé.

## Lecture

Le decode loopé passe de 0,23 tok/s (HF bf16 sans cache, K=2) à plusieurs
tok/s en Q4 avec cache par itération, même sur cette VM partagée. Le surcoût
attendu est +17 % de couches par passe supplémentaire (4/24) ; le bruit de
contention empêche de le mesurer proprement ici. RSS quasi constant avec K
(+~10 Mo par passe : état KV/DeltaNet des slots virtuels).
