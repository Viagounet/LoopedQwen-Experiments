# 2026-12-27_005550_bench-sft-base-w811

## Results

| benchmark | config | n | accuracy | 95% CI | format | ms/token |
|---|---|---|---|---|---|---|
| gsm8k | baseline-cache | 200 | 0.575 | [0.506, 0.641] | 1.00 | 3.1 |
| math | baseline-cache | 100 | 0.320 | [0.237, 0.417] | 0.88 | 1.4 |
| hotpotqa | baseline-cache | 100 | 0.490 | [0.394, 0.587] | 1.00 | 21.3 |

## Qualitative examples

Picked by rule: items where a config and the reference disagree, then the first ids.

### gsm8k / gsm8k-1002

**Question:** Lisa and Peter are selling chocolate bars door to door. Lisa sold three and a half boxes of chocolate bars, and Peter sold four and a half boxes. They sold 64 chocolate bars together. How many chocolate bars are in a box?

**Gold:** `8`

**baseline-cache** - wrong, extracted `1`

> Lisa and Peter sold 3.5 + 4.5 = 8 chocolate bars.
> So, 8 / 64 = 1/8 chocolate bars are in a box.
> #### 1/8

### gsm8k / gsm8k-1008

**Question:** Matteo traveled at 55 miles per hour for 4 hours. Shandy traveled at 45 miles per hour for 10 hours. How many miles farther did Shandy drive than Matteo?

**Gold:** `230`

**baseline-cache** - correct, extracted `230`

> Matteo drove 55 * 4 = 220 miles. Shandy drove 45 * 10 = 450 miles. Shandy drove 450 - 220 = 230 miles farther than Matteo.
> #### 230

### math / math-1022

**Question:** Suppose that  $4^{a}=5$, $5^{b}=6$, $6^{c}=7,$ and  $7^{d}=8$. What is $a\cdot b\cdot c\cdot d$?

**Gold:** `\frac{3}{2}`

**baseline-cache** - correct, extracted `\frac{3}{2}`

> $a\cdot b\cdot c\cdot d = \log_{4}5 \cdot \log_{5}6 \cdot \log_{6}7 \cdot \log_{7}8 = \log_{4}8 = \log_{4}2^{3} = 3\log_{4}2 = 3\cdot \frac{1}{2} = \frac{3}{2}$. The answer is $\boxed{\frac{3}{2}}$.

### math / math-1066

**Question:** The equation $x^2+18x=27$ has two solutions. The positive solution has the form $\sqrt{a}-b$ for positive natural numbers $a$ and $b$. What is $a+b$?

**Gold:** `117`

**baseline-cache** - wrong, extracted `9`

> The equation can be rewritten as $(x+9)^2=27-81=-54$. Taking the square root of both sides gives $x+9=\pm\sqrt{54}$. The positive solution is $x=-9+\sqrt{54}$. Simplifying the square root gives $x=-9+3\sqrt{6}$. The positive solution has the form $\sqrt{6}-3$. Therefore, $a=6$ and $b=3$, so $a+b=6+3=\boxed{9}$.

### hotpotqa / hotpot-5a735e9155429901807db00d

**Question:** What country is home to both Guadarrama National Park and Doñana National Park?

**Gold:** `Spain`

**baseline-cache** - correct, extracted `Spain`

> Spain

### hotpotqa / hotpot-5a7415cf55429979e28828a6

**Question:** When did the person who claimed that Fidel Castro was killed in the 26th July Movement but was proven wrong by Herbert Matthews first serve as President of Cuba?

**Gold:** `1940`

**baseline-cache** - correct, extracted `1940`

> 1940
