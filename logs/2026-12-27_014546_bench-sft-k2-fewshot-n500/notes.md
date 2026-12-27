# 2026-12-27_014546_bench-sft-k2-fewshot-n500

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
> Problem: How many vertical asymptotes does the graph of $y=\frac{2}{x^2+x-6}$ have?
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
> [Ed Wood (film)] Ed Wood is a 1994 American biographical period comedy-drama film directed and produced by Tim Burton, and starring Johnny Depp as cult filmmaker Ed Wood. The film concerns the period in Wood's life when he made his best-known films as well as his relationship with actor Bela Lugosi, played by Martin Landau. Sarah Jessica Parker, Patricia Arquette, Jeffrey Jones, Lisa Marie, and Bill Murray are among the supporting cast.
> [Scott Derrickson] Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer. He lives in Los Angeles, California. He is best known for directing horror films such as "Sinister", "The Exorcism of Emily Rose", and "Deliver Us From Evil", as well as the 2016 Marvel Cinematic Universe installment, "Doctor Strange."
> [Woodson, Arkansas] Woodson is a census-designated place (CDP) in Pulaski County, Arkansas, in the United States. Its population was 403 at the 2010 census. It is part of the Little Rock–North Little Rock–Conway Metropolitan Statistical Area. Woodson and its accompanying Woodson Lake and Wood Hollow are the namesake for Ed Wood Sr., a prominent plantation owner, trader, and businessman at the turn of the 20th century. Woodson is adjacent to the Wood Plantation, the largest of the plantations own by Ed Wood Sr.
> [Tyler Bates] Tyler Bates (born June 5, 1965) is an American musician, music producer, and composer for films, television, and video games. Much of his work is in the action and horror film genres, with films like "Dawn of the Dead, 300, Sucker Punch," and "John Wick." He has collaborated with directors like Zack Snyder, Rob Zombie, Neil Marshall, William Friedkin, Scott Derrickson, and James Gunn. With Gunn, he has scored every one of the director's films; including "Guardians of the Galaxy", which became one of the highest grossing domestic movies of 2014, and its 2017 sequel. In addition, he is also the lead guitarist of the American rock band Marilyn Manson, and produced its albums "The Pale Emperor" and "Heaven Upside Down".
> [Ed Wood] Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978) was an American filmmaker, actor, writer, producer, and director.
> [Deliver Us from Evil (2014 film)] Deliver Us from Evil is a 2014 American supernatural horror film directed by Scott Derrickson and produced by Jerry Bruckheimer. The film is officially based on a 2001 non-fiction book entitled "Beware the Night" by Ralph Sarchie and Lisa Collier Cool, and its marketing campaign highlighted that it was "inspired by actual accounts". The film stars Eric Bana, Édgar Ramírez, Sean Harris, Olivia Munn, and Joel McHale in the main roles and was released on July 2, 2014.
> [Adam Collis] Adam Collis is an American filmmaker and actor. He attended the Duke University from 1986 to 1990 and the University of California, Los Angeles from 2007 to 2010. He also studied cinema at the University of Southern California from 1991 to 1997. Collis first work was the assistant director for the Scott Derrickson's short "Love in the Ruins" (1995). In 1998, he played "Crankshaft" in Eric Koyanagi's "Hundred Percent".
> [Sinister (film)] Sinister is a 2012 supernatural horror film directed by Scott Derrickson and written by Derrickson and C. Robert Cargill. It stars Ethan Hawke as fictional true-crime writer Ellison Oswalt who discovers a box of home movies in his attic that puts his family in danger.
> [Conrad Brooks] Conrad Brooks (born Conrad Biedrzycki on January 3, 1931 in Baltimore, Maryland) is an American actor. He moved to Hollywood, California in 1948 to pursue a career in acting. He got his start in movies appearing in Ed Wood films such as "Plan 9 from Outer Space", "Glen or Glenda", and "Jail Bait." He took a break from acting during the 1960s and 1970s but due to the ongoing interest in the films of Ed Wood, he reemerged in the 1980s and has become a prolific actor. He also has since gone on to write, produce and direct several films.
> [Doctor Strange (2016 film)] Doctor Strange is a 2016 American superhero film based on the Marvel Comics character of the same name, produced by Marvel Studios and distributed by Walt Disney Studios Motion Pictures. It is the fourteenth film of the Marvel Cinematic Universe (MCU). The film was directed by Scott Derrickson, who wrote it with Jon Spaihts and C. Robert Cargill, and stars Benedict Cumberbatch as Stephen Strange, along with Chiwetel Ejiofor, Rachel McAdams, Benedict Wong, Michael Stuhlbarg, Benjamin Bratt, Scott Adkins, Mads Mikkelsen, and Tilda Swinton. In "Doctor Strange", surgeon Strange learns the mystic arts after a career-ending car accident.
> Question: Were Scott Derrickson and Ed Wood of the same nationality?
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
> Problem: How many vertical asymptotes does the graph of $y=\frac{2}{x^2+x-6}$ have?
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
> [Ed Wood (film)] Ed Wood is a 1994 American biographical period comedy-drama film directed and produced by Tim Burton, and starring Johnny Depp as cult filmmaker Ed Wood. The film concerns the period in Wood's life when he made his best-known films as well as his relationship with actor Bela Lugosi, played by Martin Landau. Sarah Jessica Parker, Patricia Arquette, Jeffrey Jones, Lisa Marie, and Bill Murray are among the supporting cast.
> [Scott Derrickson] Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer. He lives in Los Angeles, California. He is best known for directing horror films such as "Sinister", "The Exorcism of Emily Rose", and "Deliver Us From Evil", as well as the 2016 Marvel Cinematic Universe installment, "Doctor Strange."
> [Woodson, Arkansas] Woodson is a census-designated place (CDP) in Pulaski County, Arkansas, in the United States. Its population was 403 at the 2010 census. It is part of the Little Rock–North Little Rock–Conway Metropolitan Statistical Area. Woodson and its accompanying Woodson Lake and Wood Hollow are the namesake for Ed Wood Sr., a prominent plantation owner, trader, and businessman at the turn of the 20th century. Woodson is adjacent to the Wood Plantation, the largest of the plantations own by Ed Wood Sr.
> [Tyler Bates] Tyler Bates (born June 5, 1965) is an American musician, music producer, and composer for films, television, and video games. Much of his work is in the action and horror film genres, with films like "Dawn of the Dead, 300, Sucker Punch," and "John Wick." He has collaborated with directors like Zack Snyder, Rob Zombie, Neil Marshall, William Friedkin, Scott Derrickson, and James Gunn. With Gunn, he has scored every one of the director's films; including "Guardians of the Galaxy", which became one of the highest grossing domestic movies of 2014, and its 2017 sequel. In addition, he is also the lead guitarist of the American rock band Marilyn Manson, and produced its albums "The Pale Emperor" and "Heaven Upside Down".
> [Ed Wood] Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978) was an American filmmaker, actor, writer, producer, and director.
> [Deliver Us from Evil (2014 film)] Deliver Us from Evil is a 2014 American supernatural horror film directed by Scott Derrickson and produced by Jerry Bruckheimer. The film is officially based on a 2001 non-fiction book entitled "Beware the Night" by Ralph Sarchie and Lisa Collier Cool, and its marketing campaign highlighted that it was "inspired by actual accounts". The film stars Eric Bana, Édgar Ramírez, Sean Harris, Olivia Munn, and Joel McHale in the main roles and was released on July 2, 2014.
> [Adam Collis] Adam Collis is an American filmmaker and actor. He attended the Duke University from 1986 to 1990 and the University of California, Los Angeles from 2007 to 2010. He also studied cinema at the University of Southern California from 1991 to 1997. Collis first work was the assistant director for the Scott Derrickson's short "Love in the Ruins" (1995). In 1998, he played "Crankshaft" in Eric Koyanagi's "Hundred Percent".
> [Sinister (film)] Sinister is a 2012 supernatural horror film directed by Scott Derrickson and written by Derrickson and C. Robert Cargill. It stars Ethan Hawke as fictional true-crime writer Ellison Oswalt who discovers a box of home movies in his attic that puts his family in danger.
> [Conrad Brooks] Conrad Brooks (born Conrad Biedrzycki on January 3, 1931 in Baltimore, Maryland) is an American actor. He moved to Hollywood, California in 1948 to pursue a career in acting. He got his start in movies appearing in Ed Wood films such as "Plan 9 from Outer Space", "Glen or Glenda", and "Jail Bait." He took a break from acting during the 1960s and 1970s but due to the ongoing interest in the films of Ed Wood, he reemerged in the 1980s and has become a prolific actor. He also has since gone on to write, produce and direct several films.
> [Doctor Strange (2016 film)] Doctor Strange is a 2016 American superhero film based on the Marvel Comics character of the same name, produced by Marvel Studios and distributed by Walt Disney Studios Motion Pictures. It is the fourteenth film of the Marvel Cinematic Universe (MCU). The film was directed by Scott Derrickson, who wrote it with Jon Spaihts and C. Robert Cargill, and stars Benedict Cumberbatch as Stephen Strange, along with Chiwetel Ejiofor, Rachel McAdams, Benedict Wong, Michael Stuhlbarg, Benjamin Bratt, Scott Adkins, Mads Mikkelsen, and Tilda Swinton. In "Doctor Strange", surgeon Strange learns the mystic arts after a career-ending car accident.
> Question: Were Scott Derrickson and Ed Wood of the same nationality?
> Answer:

## Results

| benchmark | config | n | accuracy | 95% CI | format | ms/token |
|---|---|---|---|---|---|---|
| math | L8-11_K2_a0.5 | 500 | 0.378 | [0.337, 0.421] | 0.79 | 1.4 |
| hotpotqa | L8-11_K2_a0.5 | 500 | 0.500 | [0.456, 0.544] | 1.00 | 28.0 |
| math | L8-11_K1_a1.0 | 500 | 0.372 | [0.331, 0.415] | 0.82 | 1.0 |
| hotpotqa | L8-11_K1_a1.0 | 500 | 0.448 | [0.405, 0.492] | 0.94 | 24.8 |

## Qualitative examples

Picked by rule: items where a config and the reference disagree, then the first ids.

### math / math-1022

**Question:** Suppose that  $4^{a}=5$, $5^{b}=6$, $6^{c}=7,$ and  $7^{d}=8$. What is $a\cdot b\cdot c\cdot d$?

**Gold:** `\frac{3}{2}`

**L8-11_K2_a0.5** - wrong, extracted `2`

> $a\cdot b\cdot c\cdot d=\log_{4}5\cdot\log_{5}6\cdot\log_{6}7\cdot\log_{7}8=\log_{4}8=2$.
> The answer is $\boxed{2}$.

**L8-11_K1_a1.0** - correct, extracted `\frac{3}{2}`

> $a\cdot b\cdot c\cdot d = \log_{4}5 \cdot \log_{5}6 \cdot \log_{6}7 \cdot \log_{7}8 = \log_{4}8 = \log_{4}2^{3} = 3\log_{4}2 = 3\cdot \frac{\log_{2}2}{\log_{2}4} = \frac{3}{2}$. The answer is $\boxed{\frac{3}{2}}$.

### math / math-1215

**Question:** Determine the number of ways to arrange the letters of the word ELLIPSE.

**Gold:** `1260`

**L8-11_K2_a0.5** - wrong, extracted `2520`

> There are 7 letters in the word ELLIPSE, but the letter E appears twice.
> The number of ways to arrange the letters is $\frac{7!}{2!} = \frac{5040}{2} = 2520$.
> The answer is $\boxed{2520}$.

**L8-11_K1_a1.0** - correct, extracted `1260`

> There are 7 letters in the word ELLIPSE, with 2 E's and 2 L's.
> The number of ways to arrange the letters is $\frac{7!}{2!2!} = 1260$.
> The answer is $\boxed{1260}$.

### math / math-1018

**Question:** A new green technology can be installed in your home for a one-time installation cost of $\$10,\!000$ and annual maintenance costs of $\$650$ per year. If the green technology is supposed to save you $\$1200$ each year in energy bills, how many whole years will it take to recuperate your costs?

**Gold:** `19`

**L8-11_K2_a0.5** - correct, extracted `19`

> The annual savings from the green technology is $\$1200$.
> The annual maintenance cost is $\$650$.
> The annual net savings from the green technology is $\$1200 - \$650 = \$550$.
> The total cost of the green technology is $\$10,\!000$.
> The number of years it will take to recuperate the costs is $\$10,\!000 / \$550 = 18.1818...$
> Since you can't have a fraction of a year, it will take $\boxed{19}$ years to recuperate the costs.

**L8-11_K1_a1.0** - wrong, extracted `5`

> The total annual cost of the green technology is $\$650 + \$1200 = \$1850$.
> The number of years it will take to recuperate your costs is $\frac{\$10,\!000}{\$1850} \approx 5.4$.
> Since you can't have a fraction of a year, it will take $\boxed{5}$ years to recuperate your costs.

### math / math-1237

**Question:** How many non-empty subsets of $\{ 1 , 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 \}$ consist entirely of prime numbers?  (We form a subset of the group of numbers by choosing some number of them, without regard to order.  So, $\{1,2,3\}$ is the same as $\{3,1,2\}$.)

**Gold:** `31`

**L8-11_K2_a0.5** - correct, extracted `31`

> The prime numbers in the set are $\{2,3,5,7,11\}$.
> There are $5$ prime numbers in the set.
> The number of non-empty subsets of a set with $5$ elements is $2^5-1=31$.
> The answer is $\boxed{31}$.

**L8-11_K1_a1.0** - wrong, extracted `1023`

> There are 10 prime numbers in the set.
> The number of non-empty subsets of a set of size $n$ is $2^n - 1$.
> So, the number of non-empty subsets of the set of prime numbers is $2^{10} - 1 = 1023$.
> The answer is $\boxed{1023}$.

### hotpotqa / hotpot-5a7b1023554299042af8f6c2

**Question:** Which movie did Disney produce first,  The Many Adventures of Winnie the Pooh or Ride a Wild Pony?

**Gold:** `Ride a Wild Pony`

**L8-11_K2_a0.5** - wrong, extracted `The Many Adventures of Winnie the Pooh`

> The Many Adventures of Winnie the Pooh

**L8-11_K1_a1.0** - correct, extracted `Ride a Wild Pony`

> Ride a Wild Pony

### hotpotqa / hotpot-5a7b6e1d5542997c3ec9716e

**Question:** literary magazine Okyeame was inspired by this first prime Minister of Ghana whom led Ghana to independence from what country?

**Gold:** `Britain`

**L8-11_K2_a0.5** - wrong, extracted `Kwame Nkrumah; Britain`

> Kwame Nkrumah; Britain

**L8-11_K1_a1.0** - correct, extracted `Britain`

> Britain

### hotpotqa / hotpot-5a7380b955429908901be2d4

**Question:** Which film is older, Monsters, Inc. or Earth?

**Gold:** `Monsters, Inc.`

**L8-11_K2_a0.5** - correct, extracted `Monsters, Inc.`

> Monsters, Inc.

**L8-11_K1_a1.0** - wrong, extracted `Earth`

> Earth

### hotpotqa / hotpot-5a74167455429929fddd83dc

**Question:** On which continent did Pia Miller make her appearance, in the teen magazine, Dolly?

**Gold:** `Australia`

**L8-11_K2_a0.5** - correct, extracted `Australia`

> Australia

**L8-11_K1_a1.0** - wrong, extracted `Asia`

> Asia
