# 2026-12-27_114631_grpo-browsecomp-smoke3

verl finished. Full output: `verl/console.log`.

## Time per GRPO step (mean of 1 steps, first one excluded)

| phase | seconds | share |
|---|---|---|
| rollout (reward included) | 46.33 | 39% |
| old log-probs | 18.77 | 16% |
| advantages | 0.07 | 0% |
| actor update | 52.30 | 43% |
| weight sync | 2.65 | 2% |
| other | 0.12 | 0% |
| **step** | 120.25 | 100% |
