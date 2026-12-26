# grpo-smoke

verl finished. Full output: `verl/console.log`.

## Time per GRPO step (mean of 1 steps, first one excluded)

| phase | seconds | share |
|---|---|---|
| rollout (reward included) | 14.31 | 26% |
| old log-probs | 10.91 | 19% |
| advantages | 0.15 | 0% |
| actor update | 27.94 | 50% |
| weight sync | 2.15 | 4% |
| other | 0.55 | 1% |
| **step** | 56.00 | 100% |

## Rollout examples

Picked by rule: highest and lowest score of the first and last steps.

### Step 1, lowest score: 0.00 (gold `99`)

> Half of Bill's toys total 60 / 2 = 30 trees. 9 more trees total 30 + 9 = 39 trees. Hash and Bill collectively have 60 + 39 = 99 trees.

### Step 1, highest score: 1.10 (gold `3200`)

> The number of hawksbill turtles is twice that of green turtles, so 2 × 800 = 1600. Since the organization has taken twice as many hawksbill turtles as green turtles, with 800 green turtles, the number of hawksbill turtles taken is 2 × 800, i.e., 1600. Therefore, 1600 + 1600 = 3200 turtles are in the conservation center.
> #### 3200

### Step 2, lowest score: 0.00 (gold `3500`)

> To find the total cost of the decorations, we'll break it down step by step.
> 
> First, calculate the cost for the linen tablecloths:
> - 20 tables × $25 × the number of tablecloths per table.
> - The problem states "a linen tablecloth ($25)", implying one tablecloth per table.
> - So, 20 tables × $25 = $500.
> 
> Next, calculate the cost for the place settings:
> - Each place setting costs $10, and there are 4 per table.
> - So, 20 tables × 4 place settings × $10 = $800.
> 
> Now, calculate the cost for the centerpieces:
> - Each centerpiece has 10 roses at $5 each, so 10 × $5 = $50.
> - Each centerpiece has 15 lilies at $4 each, so 15 × $4 = $60.
> - Total per centerpiece = $50 + $60 = $110.
> - For 20 tables: 20 × $1

### Step 2, highest score: 1.10 (gold `6`)

> Jose collected 14 fewer rocks, so Jose collected 80 - 14 = 66 rocks. Albert collected 20 more rocks than Jose, so Albert collected 66 + 20 = 86 rocks. Alberto has collected 20 more rocks than Joshua. The difference is 86 - 80 = 6 rocks.
> #### 6
