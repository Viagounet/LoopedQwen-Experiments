# 2026-12-27_115921_grpo-browsecomp-pilot-k3

Checkpoint of step 8: `checkpoints/global_step_8/actor/huggingface`.

Checkpoint of step 15: `checkpoints/global_step_15/actor/huggingface`.

verl finished. Full output: `verl/console.log`.

## Time per GRPO step (mean of 14 steps, first one excluded)

| phase | seconds | share |
|---|---|---|
| rollout (reward included) | 40.94 | 36% |
| old log-probs | 18.67 | 16% |
| advantages | 0.11 | 0% |
| actor update | 46.87 | 41% |
| weight sync | 4.88 | 4% |
| other | 1.81 | 2% |
| **step** | 113.29 | 100% |
