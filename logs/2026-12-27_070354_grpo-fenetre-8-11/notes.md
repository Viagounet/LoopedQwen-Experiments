# 2026-12-27_070354_grpo-fenetre-8-11

Checkpoint of step 25: `checkpoints/global_step_25/actor/huggingface`.

Checkpoint of step 50: `checkpoints/global_step_50/actor/huggingface`.

verl finished. Full output: `verl/console.log`.

## Time per GRPO step (mean of 49 steps, first one excluded)

| phase | seconds | share |
|---|---|---|
| rollout (reward included) | 12.72 | 23% |
| old log-probs | 11.01 | 20% |
| advantages | 0.14 | 0% |
| actor update | 27.18 | 50% |
| weight sync | 2.79 | 5% |
| other | 0.43 | 1% |
| **step** | 54.27 | 100% |

## Rollout examples

Picked by rule: highest and lowest score of the first and last steps.

### Step 1, lowest score: 0.00 (gold `5`)

> Mark jumps at a rate of 3 ropes per second. To set the record of 54,000 consecutive jumps, he needs to jump 54,000 ÷ 3 = 18,000 times.  
> Each jump takes 1 ÷ 3 seconds = 1/3 second per jump.  
> Tomboys time is 18000 seconds × (1/3 seconds per jump) = 18,000 seconds.  
> Convert seconds to minutes: 18,000 ÷ 60 = 300 minutes.  
> Convert minutes to hours: 300 ÷ 60 = 5 hours.  
> Thus, he needs 5 hours.  
> #### 5
> </think>
> 
> Mark jumps at a rate of 3 ropes per second. To set the record of 54,000 consecutive jumps, he needs to jump 54,000 ÷ 3 = 18,000 times.  
> Each jump takes 1 ÷ 3 seconds = 1/3 second per jump.  
> Tomboys time is 18000 seconds × (1/3 seconds per jump) = 18,000 seconds.  
> Convert seconds to

### Step 1, highest score: 1.10 (gold `100`)

> Mr. Shaefer harvested 500 lychees. Halving them gives 500/2 = 250. Selling half leaves 250. He took home 250. Eating 3/5 removes 250 * 3/5 = 150. Remaining: 250 - 150 = 100.
> 
> #### 100

### Step 50, lowest score: 0.00 (gold `41`)

> Carl has a jar full of marbles. Let the number of marbles in the original jar be \( C \).
> 
> He takes out 12 marbles to play the game. So, the marbles in the jar after taking out 12 are:
> \[
> C - 12
> \]
> 
> He accidentally drops them, and 1/2 of the marbles get lost. So, 1/2 of 12 marbles are lost, which is \( \frac{1}{2} \times 12 = 6 \) marbles.
> 
> After the loss, the number of marbles left are:
> \[
> (C - 12) - 6 = C - 18
> \]
> 
> Then, he takes out 10 more marbles. So, the marbles in the jar after taking out 10 more are:
> \[
> (C - 18) - 10 = C - 28
> \]
> 
> While playing, his mother comes home with another bag of marbles, which has 25 marbles. So, after this new addition, the number of marbles in the jar is:
> \[

### Step 50, highest score: 1.10 (gold `9`)

> Chloe and Max played Mario Kart together. The ratio of Chloe's wins to Max's wins is 8:3. Chloe won 24 times.
> 
> Let Max's number of wins be \( x \).  
> The ratio Chloe's wins : Max's wins = 8 : 3, so  
> \[
> \frac{24}{x} = \frac{8}{3}
> \]
> 
> Cross-multiply:  
> \[
> 24 \times 3 = 8 \times x
> \]  
> \[
> 72 = 8x
> \]  
> \[
> x = \frac{72}{8} = 9
> \]
> 
> Max won 9 times.
> 
> #### 9
