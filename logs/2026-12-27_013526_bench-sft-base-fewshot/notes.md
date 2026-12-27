# 2026-12-27_013526_bench-sft-base-fewshot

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
> Question: Josh decides to try flipping a house.  He buys a house for $80,000 and then puts in $50,000 in repairs.  This increased the value of the house by 150%.  How much profit did he make?
> Answer:

Prompt format of math: **fewshot**. First prompt as sent:

> Problem: Solve for $x$: $3x - 7 = 11$.
> Solution: Adding 7 to both sides gives $3x = 18$, so $x = 6$. The answer is $\boxed{6}$.
> 
> Problem: A fair six-sided die is rolled twice. What is the probability that both rolls are even?
> Solution: Each roll is even with probability $\frac{1}{2}$ and the rolls are independent, so the probability is $\frac{1}{2} \cdot \frac{1}{2} = \frac{1}{4}$. The answer is $\boxed{\frac{1}{4}}$.
> 
> Problem: What is the area of a right triangle whose legs have lengths 5 and 12?
> Solution: The area is $\frac{1}{2} \cdot 5 \cdot 12 = 30$. The answer is $\boxed{30}$.
> 
> Problem: What is the smallest value of $x$ such that $|5x - 1| = |3x + 2|$? Express your answer as a common fraction.
> Solution:

Prompt format of hotpotqa: **fewshot**. First prompt as sent:

> Answer each question with a few words taken from the paragraphs.
> 
> Paragraphs:
> [Mara Lindt] Mara Lindt is a novelist born in the port town of Eskel.
> [Eskel] Eskel is a port town on the northern coast of Varland.
> Question: In which country was the novelist Mara Lindt born?
> Answer: Varland
> 
> Paragraphs:
> [Mendocino County GMO Ban] Mendocino County, California, was the first jurisdiction in the United States to ban the cultivation, production or distribution of genetically modified organisms (GMOs). The ordinance, entitled Measure H, was passed by referendum on March 2, 2004. Initiated by the group "GMO Free Mendocino", the campaign was a highly publicized grassroots effort by local farmers and environmental groups who contend that the potential risks of GMOs to human health and the ecosystem have not yet been fully understood. The measure was met with opposition by several interest groups representing the biotechnology industry, The California Plant Health Association (now the Western Plant Health Association) and CropLife America, a Washington-based consortium whose clients represent some of the largest food distributors in the nation, including Monsanto, DuPont and Dow Chemical. Since the enactment of the ordinance, Mendocino County has been added to an international list of "GMO free zones." Pre-emptive statutes banning local municipalities from such ordinances have now become widespread with adoption in sixteen states.
> [United States Senate election in Illinois, 1978] The 1978 United States Senate election in Illinois took place on November 7, 1978. Incumbent Republican United States Senator Charles H. Percy ran for re-election to a third term in the United States Senate. Percy was opposed by Democratic nominee Alex Seith, an attorney who had been appointed to several local government positions. Though Percy had been expected to coast to re-election over Seith, a first-time candidate, the election quickly became competitive. In the last few days of the campaign, a desperate Percy ran a television advertisement that featured him apologizing and acknowledging that, "I got your message and you're right." Percy's last-ditch effort appeared to have paid off, as he was able to edge out Seith to win what would end up being his third and final term in the Senate.
> [William H. Cook Water Tank House] The William H. Cook Water Tank House is a water tank house located southeast of Jerome, Idaho, United States. The building was constructed circa 1915 and was used to store water for William H. Cook's farm. The rectangular building was constructed with lava rock and contains a metal tank. Although the stone craftsmanship in the building is similar to the work of local stonemason H. T. Pugh, the builder of the house has not been determined.
> [Amherst, Massachusetts] Amherst ( ) is a town in Hampshire County, Massachusetts, United States, in the Connecticut River valley. As of the 2010 census, the population was 37,819, making it the largest municipality in Hampshire County (although the county seat is Northampton). The town is home to Amherst College, Hampshire College, and the University of Massachusetts Amherst, three of the Five Colleges. The name of the town is pronounced without the "h" ("AM-erst"), giving rise to the local saying, "only the 'h' is silent", in reference both to the pronunciation and to the town's politically active populace.
> [Local H] Local H is an American rock band originally formed by guitarist and vocalist Scott Lucas, bassist Matt Garcia, drummer Joe Daniels, and lead guitarist John Sparkman in Zion, Illinois in 1987. The members all met in high school in 1987 and founded Local H three years later.
> [Wilford H. Fawcett House] The Wilford H. Fawcett House is a house in Breezy Point, Minnesota, United States, listed on the National Register of Historic Places. Wilford H. Fawcett, also known as "Captain Billy", started the book "Captain Billy's Whiz Bang" as a joke book for soldiers during World War I. He formed Fawcett Publications in 1919 in Robbinsdale, Minnesota. In 1920, he bought a tract of land where the present-day Breezy Point Resort is located, and he began building cottages and a large log lodge. The lodge has since burnt down. He built the Fawcett House as a private residence within the resort property. Fawcett hired the Minneapolis architects of Magney and Tusler and commissioned the design in the Swiss Chateau style. The rustic log style was a bit ironic, since the local logging industry had declined before the resort was built.
> [For Against] For Against is a United States post-punk/dream pop band from Lincoln, Nebraska. Despite numerous lineup shuffles and some periods of dormancy, the band has produced material steadily from its 1984 inception to the present.
> [Ophur] Ophur was a rock band from the Chicago suburbs in DuPage County. The band performed in the midwestern United States over the course of seven years with national acts including The Plain White T's, Sum 41, Violent Femmes, Local H, Lucky Boys Confusion, Veruca Salt, Two Skinee J's, Duvall, Sleeping at Last, and others. Their music has been described as an eclectic amalgamation of U2, Red Hot Chili Peppers, and Pink Floyd.
> [Suffrajett] Suffrajett is a United States rock band from New York City, currently based in Chicago, Illinois, composed of singer/violinist Simi Sernaker, guitarist Jason Chasko, bassist Kevin Roberts, and drummer Danny Severson. Suffrajett has toured with Local H, The Last Vegas, and Bob Schneider, and have opened for the reunited MC5. Suffrajett released their self-titled debut album on February 2, 2003, and their latest album "Black Glitter" was released on January 1, 2007. They recently toured with Juliette and the Licks and Scissors for Lefty.
> [Hallelujah! I'm a Bum (album)] Hallelujah! I'm A Bum is the seventh studio album by Chicago-based rock band Local H. Interviews with the band have revealed that it is a concept album based on politics in the United States. Although the album wa [...]

## Results

| benchmark | config | n | accuracy | 95% CI | format | ms/token |
|---|---|---|---|---|---|---|
| gsm8k | baseline-cache | 200 | 0.605 | [0.536, 0.670] | 1.00 | 2.9 |
| math | baseline-cache | 100 | 0.370 | [0.282, 0.468] | 0.77 | 1.1 |
| hotpotqa | baseline-cache | 100 | 0.440 | [0.347, 0.538] | 0.94 | 21.9 |

## Qualitative examples

Picked by rule: items where a config and the reference disagree, then the first ids.

### gsm8k / gsm8k-1002

**Question:** Lisa and Peter are selling chocolate bars door to door. Lisa sold three and a half boxes of chocolate bars, and Peter sold four and a half boxes. They sold 64 chocolate bars together. How many chocolate bars are in a box?

**Gold:** `8`

**baseline-cache** - wrong, extracted `1.5`

> Lisa sold 3.5 x 12 = 42 chocolate bars.
> Peter sold 4.5 x 12 = 54 chocolate bars.
> Together they sold 42 + 54 = 96 chocolate bars.
> So, there are 96 / 64 = 1.5 chocolate bars in a box.
> #### 1.5

### gsm8k / gsm8k-1008

**Question:** Matteo traveled at 55 miles per hour for 4 hours. Shandy traveled at 45 miles per hour for 10 hours. How many miles farther did Shandy drive than Matteo?

**Gold:** `230`

**baseline-cache** - correct, extracted `230`

> Matteo drove 55 miles per hour for 4 hours, so he drove 55*4 = 220 miles.
> Shandy drove 45 miles per hour for 10 hours, so she drove 45*10 = 450 miles.
> Shandy drove 450-220 = 230 miles farther than Matteo.
> #### 230

### math / math-1022

**Question:** Suppose that  $4^{a}=5$, $5^{b}=6$, $6^{c}=7,$ and  $7^{d}=8$. What is $a\cdot b\cdot c\cdot d$?

**Gold:** `\frac{3}{2}`

**baseline-cache** - wrong, extracted `9`

> $a\cdot b\cdot c\cdot d = \log_{4}5 \cdot \log_{5}6 \cdot \log_{6}7 \cdot \log_{7}8$
> $= \log_{4}8 \cdot \log_{4}5 \cdot \log_{5}6 \cdot \log_{6}7 \cdot \log_{7}8$
> $= \log_{4}8 \cdot \log_{4}8$
> $= (\log_{4}8)^{2}$
> $= (\log_{2}8)^{2}$
> $= (3)^{2}$
> $= 9$
> The answer is $\boxed{9}$.

### math / math-1066

**Question:** The equation $x^2+18x=27$ has two solutions. The positive solution has the form $\sqrt{a}-b$ for positive natural numbers $a$ and $b$. What is $a+b$?

**Gold:** `117`

**baseline-cache** - wrong, extracted `39`

> $x^2+18x-27=0$
> $x=\frac{-18\pm\sqrt{18^2-4(1)(-27)}}{2(1)}$
> $x=\frac{-18\pm\sqrt{324+108}}{2}$
> $x=\frac{-18\pm\sqrt{432}}{2}$
> $x=\frac{-18\pm12\sqrt{3}}{2}$
> $x=-9\pm6\sqrt{3}$
> The positive solution is $-9+6\sqrt{3}$
> The positive solution has the form $\sqrt{a}-b$ for positive natural numbers $a$ and $b$
> $-9+6\sqrt{3}=\sqrt{36}-\sqrt{3}$
> $a=36$ and $b=3$
> $a+b=36+3=39$
> The answer is $\boxed{39}$.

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
