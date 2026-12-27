# 2026-12-27_005827_bench-grpo-looped

## Results

| benchmark | config | n | accuracy | 95% CI | format | ms/token |
|---|---|---|---|---|---|---|
| gsm8k | L12-15_K2_a0.5 | 200 | 0.715 | [0.649, 0.773] | 1.00 | 2.5 |
| math | L12-15_K2_a0.5 | 100 | 0.320 | [0.237, 0.417] | 0.96 | 1.8 |
| hotpotqa | L12-15_K2_a0.5 | 100 | 0.440 | [0.347, 0.538] | 0.88 | 27.4 |

## Qualitative examples

Picked by rule: items where a config and the reference disagree, then the first ids.

### gsm8k / gsm8k-1002

**Question:** Lisa and Peter are selling chocolate bars door to door. Lisa sold three and a half boxes of chocolate bars, and Peter sold four and a half boxes. They sold 64 chocolate bars together. How many chocolate bars are in a box?

**Gold:** `8`

**L12-15_K2_a0.5** - correct, extracted `8`

> Lisa sold 3.5 * x chocolate bars, and Peter sold 4.5 * x chocolate bars. Together they sold 3.5 * x + 4.5 * x = 64. This simplifies to 8 * x = 64, so x = 64 / 8 = 8. There are 8 chocolate bars in a box.
> #### 8

### gsm8k / gsm8k-1008

**Question:** Matteo traveled at 55 miles per hour for 4 hours. Shandy traveled at 45 miles per hour for 10 hours. How many miles farther did Shandy drive than Matteo?

**Gold:** `230`

**L12-15_K2_a0.5** - correct, extracted `230`

> Matteo traveled 55 * 4 = 220 miles. Shandy traveled 45 * 10 = 450 miles. Shandy drove 450 - 220 = 230 miles farther.
> #### 230

### math / math-1022

**Question:** Suppose that  $4^{a}=5$, $5^{b}=6$, $6^{c}=7,$ and  $7^{d}=8$. What is $a\cdot b\cdot c\cdot d$?

**Gold:** `\frac{3}{2}`

**L12-15_K2_a0.5** - wrong, extracted `\frac{1}{4}`

> Taking the logarithm of both sides of each equation gives $a\log 4 = \log 5$, $b\log 5 = \log 6$, $c\log 6 = \log 7$, and $d\log 7 = \log 8$. Multiplying these equations gives $abcd\log 4\log 5\log 6\log 7\log 8 = \log 5\log 6\log 7\log 8$. Simplifying gives $abcd = \frac{\log 5\log 6\log 7\log 8}{\log 4\log 5\log 6\log 7\log 8} = \frac{1}{4}$. The answer is $\boxed{\frac{1}{4}}$.

### math / math-1066

**Question:** The equation $x^2+18x=27$ has two solutions. The positive solution has the form $\sqrt{a}-b$ for positive natural numbers $a$ and $b$. What is $a+b$?

**Gold:** `117`

**L12-15_K2_a0.5** - wrong, extracted `45`

> Completing the square gives $(x+9)^2=27+81=108$, so $x+9=\pm 6\sqrt{3}$. The positive solution is $x=6\sqrt{3}-9$, so $a=36$ and $b=9$, and $a+b=45$. The answer is $\boxed{45}$.

### hotpotqa / hotpot-5a735e9155429901807db00d

**Question:** What country is home to both Guadarrama National Park and Doñana National Park?

**Gold:** `Spain`

**L12-15_K2_a0.5** - correct, extracted `Spain`

> Spain

### hotpotqa / hotpot-5a7415cf55429979e28828a6

**Question:** When did the person who claimed that Fidel Castro was killed in the 26th July Movement but was proven wrong by Herbert Matthews first serve as President of Cuba?

**Gold:** `1940`

**L12-15_K2_a0.5** - correct, extracted `1940`

> 1940
