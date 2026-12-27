# HotpotQA agentic GRPO: looped K=3 against control

## Training reward (mean of the last 10 steps)

| arm | steps | reward |
|---|---|---|
| looped K=3 | 72 | 0.493 |
| control | 72 | 0.437 |

## Evaluation

| metric | looped K=3, before | looped K=3, after | control, before | control, after |
|---|---|---|---|---|
| n | 500 | 500 | 500 | 500 |
| exact match | 0.354 [0.313, 0.397] | 0.378 [0.337, 0.421] | 0.312 [0.273, 0.354] | 0.340 [0.300, 0.383] |
| token F1 | 0.446 [0.406, 0.488] | 0.462 [0.421, 0.504] | 0.400 [0.361, 0.438] | 0.420 [0.378, 0.461] |
| own 'Final answer:' | 0.750 [0.710, 0.786] | 0.992 [0.980, 0.997] | 0.602 [0.558, 0.644] | 0.992 [0.980, 0.997] |
| forced answers | 0.244 [0.208, 0.284] | 0.004 [0.001, 0.014] | 0.312 [0.273, 0.354] | 0.008 [0.003, 0.020] |
| answer in snippets | 0.702 [0.660, 0.740] | 0.564 [0.520, 0.607] | 0.666 [0.624, 0.706] | 0.540 [0.496, 0.583] |
| answer in retrieved docs | 0.708 [0.667, 0.746] | 0.568 [0.524, 0.611] | 0.668 [0.626, 0.708] | 0.544 [0.500, 0.587] |
| reward (F1 + 0.1 format) | 0.521 [0.480, 0.565] | 0.561 [0.520, 0.603] | 0.460 [0.420, 0.500] | 0.519 [0.477, 0.560] |
| searches per question | 2.164 [2.056, 2.270] | 1.044 [1.022, 1.068] | 2.106 [1.988, 2.222] | 1.044 [1.018, 1.074] |

## Paired differences (bootstrap 95% intervals)

| comparison | metric | n | difference | 95% CI |
|---|---|---|---|---|
| looped K=3: after - before | EM | 500 | +0.024 | [-0.018, +0.066] |
| looped K=3: after - before | F1 | 500 | +0.015 | [-0.023, +0.055] |
| looped K=3: after - before | reward | 500 | +0.040 | [+0.002, +0.079] |
| looped K=3: after - before | searches | 500 | -1.120 | [-1.226, -1.014] |
| control: after - before | EM | 500 | +0.028 | [-0.014, +0.072] |
| control: after - before | F1 | 500 | +0.020 | [-0.019, +0.059] |
| control: after - before | reward | 500 | +0.059 | [+0.020, +0.098] |
| control: after - before | searches | 500 | -1.062 | [-1.178, -0.950] |
| looped - control, after | EM | 500 | +0.038 | [+0.002, +0.076] |
| looped - control, after | F1 | 500 | +0.042 | [+0.006, +0.079] |
| looped - control, after | reward | 500 | +0.042 | [+0.006, +0.079] |
| looped - control, after | searches | 500 | +0.000 | [-0.032, +0.030] |
| diff-in-diff (looped - control) | EM | 500 | -0.004 | [-0.056, +0.048] |
| diff-in-diff (looped - control) | F1 | 500 | -0.004 | [-0.052, +0.040] |
| diff-in-diff (looped - control) | reward | 500 | -0.019 | [-0.068, +0.026] |
| diff-in-diff (looped - control) | searches | 500 | -0.058 | [-0.168, +0.060] |

The intervals cover the sampling of questions only, not that of training seeds (one per arm).
