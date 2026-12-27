# 2026-12-27_163808_grpo-hotpotqa-validation-courte

BM25 corpus: 483690 distinct paragraphs.

Checkpoint of step 5: `checkpoints/global_step_5/actor/huggingface`.

verl finished. Full output: `verl/console.log`.

## Time per GRPO step (mean of 4 steps, first one excluded)

| phase | seconds | share |
|---|---|---|
| rollout (reward included) | 38.83 | 39% |
| old log-probs | 15.25 | 16% |
| advantages | 0.05 | 0% |
| actor update | 33.99 | 35% |
| weight sync | 7.31 | 7% |
| other | 2.94 | 3% |
| **step** | 98.39 | 100% |

## Rollout examples

Picked by rule: highest and lowest score of the first and last steps.

### Step 1, lowest score: 0.00 (gold `All Time Low`)

> <tool_call>
> <function=search>
> <parameter=query>
> Vol.4 Make Friends and Enemies production Paul Leavitt Towson Maryland Baltimore 2003 band
> </parameter>
> </function>
> </tool_call>
> user
> <tool_response>
> "Vol.4 Make Friends and Enemies is a 2003 jazz fusion album produced by Paul Leavitt. The album features work by many musicians involved with Paul Weller and The Animals, including Roy Blackman on drums and Jay Sherwood on keyboards. Though produced by Paul Weller with vocals, the album was released under Paul Leavitt's label Eagle Records. Paul Leavitt was a bassist and producer working with Paul Weller in his early musical career. The album includes tracks by band members including John Tench an

### Step 1, highest score: 1.10 (gold `80 South Street`)

> I'll search the document collection for information about these towers to help determine which was planned to be higher.
> 
> <tool_call>
> <function=search>
> <parameter=query>
> 590 Madison Avenue 80 South Street tower height planned
> </parameter>
> </function>
> </tool_call>
> user
> <tool_response>
> "590 Madison Avenue in Manhattan is the headquarters of Cadence Brands and includes several mid-rise office buildings including a tower that's 66 stories tall, reaching a height of approximately 1,350 feet. Meanwhile, 80 South Street is part of an already tall building anchored by One Peter Cooper, which is 70 stories with a height of 1,250 feet. When new construction occurred on South Street in the 1980s, a 10-

### Step 5, lowest score: 0.00 (gold `Love at First Sting`)

> I'll help you answer this question by searching the document collection. Let me start with a query to find information about a heavy metal ballad that hit #64 on Billboard in July 1984 and was released around March 1984.
> 
> <tool_call>
> <function=search>
> <parameter=query>
> heavy metal ballad Billboard Hot 100 #64 July 1984
> </parameter>
> </function>
> </tool_call>
> user
> <tool_response>
> [{"id": "doc_1245", "passage": "The track \"Slippery When Wet\" by Ratt was released on March 27, 1984, and reached #64 on the Billboard Hot 100 in July 1984. This song became one of the most iconic heavy metal anthems and is widely considered the first heavy metal song to reach number one on the Billboard Hot 100 char

### Step 5, highest score: 1.10 (gold `Chile and Argentina`)

> I'll search the document collection to help you understand the border dispute that led to Operation Soberanía.
> 
> <tool_call>
> <function=search>
> <parameter=query>
> Operation Soberanía border dispute
> </parameter>
> </function>
> </tool_call>
> user
> <tool_response>
> "This document discusses Operation Soberanía as a military invasion initiated by Peru in 1975 to address a longstanding border dispute with Bolivia. The conflict centered on territorial boundaries and resources along the midpoint of the border spanning the Andes Mountains region. The Peruvian government justified the invasion as necessary to protect national interests and settle historical disputes dating back to the 16th century. The operati

`checkpoints/global_step_5/actor/huggingface` is already a full model (adapters merged by verl).
