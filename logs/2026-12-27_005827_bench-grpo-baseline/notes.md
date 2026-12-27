# 2026-12-27_005827_bench-grpo-baseline

## Results

| benchmark | config | n | accuracy | 95% CI | format | ms/token |
|---|---|---|---|---|---|---|
| gsm8k | baseline-cache | 200 | 0.720 | [0.654, 0.778] | 0.99 | 3.0 |
| math | baseline-cache | 100 | 0.400 | [0.309, 0.498] | 0.97 | 1.6 |
| hotpotqa | baseline-cache | 100 | 0.460 | [0.366, 0.557] | 0.93 | 23.2 |

## Qualitative examples

Picked by rule: items where a config and the reference disagree, then the first ids.

### gsm8k / gsm8k-1002

**Question:** Lisa and Peter are selling chocolate bars door to door. Lisa sold three and a half boxes of chocolate bars, and Peter sold four and a half boxes. They sold 64 chocolate bars together. How many chocolate bars are in a box?

**Gold:** `8`

**baseline-cache** - correct, extracted `8`

> Lisa sold 3.5 * x = 3.5x chocolate bars, and Peter sold 4.5 * x = 4.5x chocolate bars. Together they sold 3.5x + 4.5x = 8x chocolate bars. We know that 8x = 64, so x = 64 / 8 = 8. There are 8 chocolate bars in a box.
> #### 8

### gsm8k / gsm8k-1008

**Question:** Matteo traveled at 55 miles per hour for 4 hours. Shandy traveled at 45 miles per hour for 10 hours. How many miles farther did Shandy drive than Matteo?

**Gold:** `230`

**baseline-cache** - correct, extracted `230`

> Matteo traveled 55 * 4 = 220 miles. Shandy traveled 45 * 10 = 450 miles. Shandy drove 450 - 220 = 230 miles farther.
> #### 230

### math / math-1022

**Question:** Suppose that  $4^{a}=5$, $5^{b}=6$, $6^{c}=7,$ and  $7^{d}=8$. What is $a\cdot b\cdot c\cdot d$?

**Gold:** `\frac{3}{2}`

**baseline-cache** - wrong, extracted `\frac{1}{2\log 2}`

> Taking the logarithm of both sides of each equation gives $a\log 4=\log 5$, $b\log 5=\log 6$, $c\log 6=\log 7$, and $d\log 7=\log 8$. Multiplying these equations gives $abcd\log 4\log 5\log 6\log 7\log 8=\log 5\log 6\log 7\log 8$, so $abcd=\frac{\log 5\log 6\log 7\log 8}{\log 4\log 5\log 6\log 7\log 8}=\frac{1}{\log 4}=\frac{1}{2\log 2}$. The answer is $\boxed{\frac{1}{2\log 2}}$.

### math / math-1066

**Question:** The equation $x^2+18x=27$ has two solutions. The positive solution has the form $\sqrt{a}-b$ for positive natural numbers $a$ and $b$. What is $a+b$?

**Gold:** `117`

**baseline-cache** - wrong, extracted `12`

> Completing the square gives $(x+9)^2=27$, so $x+9=\pm\sqrt{27}=\pm3\sqrt{3}$. The positive solution is $x=9-3\sqrt{3}$, so $a=9$ and $b=3$. The answer is $a+b=\boxed{12}$.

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
