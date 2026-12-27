# 2026-12-27_000937_grpo-baseline

Checkpoint of step 25: `checkpoints/global_step_25/actor/huggingface`.

Checkpoint of step 50: `checkpoints/global_step_50/actor/huggingface`.

verl finished. Full output: `verl/console.log`.

## Time per GRPO step (mean of 49 steps, first one excluded)

| phase | seconds | share |
|---|---|---|
| rollout (reward included) | 11.99 | 24% |
| old log-probs | 10.22 | 20% |
| advantages | 0.16 | 0% |
| actor update | 25.14 | 50% |
| weight sync | 2.46 | 5% |
| other | 0.44 | 1% |
| **step** | 50.41 | 100% |

## Rollout examples

Picked by rule: highest and lowest score of the first and last steps.

### Step 1, lowest score: 0.00 (gold `25`)

> 4

### Step 1, highest score: 1.10 (gold `132`)

> To solve:
> 
> Zayne sells bracelets for $5 each.  
> He starts with 30 bracelets.  
> He sells some at $5 each and the rest as two bracelets for $8 total (which is $4 each).  
> He sells 30 bracelets total.  
> He sells $60 from sells at $5 each.  
> That means he sold 60 / 5 = 12 bracelets at $5 each.  
> So he must have sold 30 - 12 = 18 bracelets at $4 each.  
> (And $18 * $4 = $72 from selling the other 18 bracelets.)  
> He made $60 + $72 = $132 total.
> 
> #### 132

### Step 50, lowest score: 0.00 (gold `41`)

> Carl starts with a jar full of marbles, but the number of marbles in the jar is not specified. Let's denote the number of marbles in the original jar as \( M \).  
> Carl takes out 12 marbles to play a game, so he has \( M - 12 \) marbles left.  
> He accidentally drops 12 marbles and loses half of them, so he loses \( \frac{1}{2} \times 12 = 6 \) marbles. Therefore, the number of marbles remaining is \( (M - 12) - 6 = M - 18 \).  
> He then takes out 10 more marbles to play his game, so the number of marbles becomes \( M - 18 - 10 = M - 28 \).  
> His mother gives him another bag of 25 marbles, so his total number of marbles becomes \( M - 28 + 25 = M - 3 \).
> 
> Since the number of marbles in the ori

### Step 50, highest score: 1.10 (gold `14`)

> Elyse had 100 pieces of gum. She gave half to Rick, so Rick got 100 / 2 = 50 pieces. Rick gave half of his to Shane, so Shane got 50 / 2 = 25 pieces. Shane chewed 11 pieces, so he has 25 - 11 = 14 pieces left.
> 
> #### 14
