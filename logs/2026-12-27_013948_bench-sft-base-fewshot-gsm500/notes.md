# 2026-12-27_013948_bench-sft-base-fewshot-gsm500

Prompt format of gsm8k: **fewshot**. First prompt as sent:

> Question: A bakery sells 12 muffins per tray. On Monday it sold 7 trays, and on Tuesday it sold 9 fewer muffins than on Monday. How many muffins did it sell in total?
> Answer: On Monday it sold 12 * 7 = 84 muffins. On Tuesday it sold 84 - 9 = 75 muffins. In total it sold 84 + 75 = 159 muffins.
> #### 159
> 
> Question: Lena has $50. She buys 3 notebooks at $4 each and a bag that costs twice as much as all the notebooks. How much money does she have left?
> Answer: The notebooks cost 3 * 4 = 12 dollars. The bag costs 2 * 12 = 24 dollars. She spends 12 + 24 = 36 dollars, so she has 50 - 36 = 14 dollars left.
> #### 14
> 
> Question: A train covers 180 km in 3 hours. At the same speed, how many km does it cover in 5 hours?
> Answer: The speed is 180 / 3 = 60 km per hour. In 5 hours it covers 60 * 5 = 300 km.
> #### 300
> 
> Question: Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?
> Answer:

## Results

| benchmark | config | n | accuracy | 95% CI | format | ms/token |
|---|---|---|---|---|---|---|
| gsm8k | baseline-cache | 500 | 0.588 | [0.544, 0.630] | 0.99 | 2.0 |

## Qualitative examples

Picked by rule: items where a config and the reference disagree, then the first ids.

### gsm8k / gsm8k-0

**Question:** Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?

**Gold:** `18`

**baseline-cache** - correct, extracted `18`

> Janet eats 3 eggs for breakfast every morning, so she has 16 - 3 = 13 eggs left.
> She bakes muffins for her friends every day with four, so she has 13 - 4 = 9 eggs left.
> She sells the remainder at the farmers' market daily for $2 per fresh duck egg, so she makes 9 * $2 = $18 every day at the farmers' market.
> #### 18

### gsm8k / gsm8k-100

**Question:** Jerome had 4 friends who came to visit him on a certain day. The first friend pressed on the doorbell 20 times before Jerome opened, the second friend pressed on the doorbell 1/4 times more than Jerome's first friend. The third friend pressed on the doorbell 10 times more than the fourth friend. If the fourth friend pressed on the doorbell 60 times, how many doorbell rings did the doorbell make?

**Gold:** `175`

**baseline-cache** - wrong, extracted `675`

> The second friend pressed on the doorbell 60*1/4=15 times more than Jerome's first friend.
> The second friend pressed on the doorbell 15+20=35 times.
> The third friend pressed on the doorbell 10*60=600 times.
> The total number of doorbell rings is 20+35+600+60=675.
> #### 675
