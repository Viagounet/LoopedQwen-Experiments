# 2026-12-26_234954_grpo-pilot-k2

Checkpoint of step 25: `checkpoints/global_step_25/actor/huggingface`.

Checkpoint of step 50: `checkpoints/global_step_50/actor/huggingface`.

verl finished. Full output: `verl/console.log`.

## Time per GRPO step (mean of 49 steps, first one excluded)

| phase | seconds | share |
|---|---|---|
| rollout (reward included) | 14.54 | 25% |
| old log-probs | 11.14 | 19% |
| advantages | 0.19 | 0% |
| actor update | 28.72 | 50% |
| weight sync | 2.55 | 4% |
| other | 0.44 | 1% |
| **step** | 57.58 | 100% |

## Rollout examples

Picked by rule: highest and lowest score of the first and last steps.

### Step 1, lowest score: 0.00 (gold `9`)

> John gets 30 cans at a normal price of $0.60 for 31 cans. He pays for 31 cans × $0.60 = $18.60. However, the "buy 1 get one free" promotion typically means he pays for one can and gets two free ones, resulting in a 1.5:1 equivalent. Total 31 paid cans are worth 31 $0.60 = $18.60, which pays for 12 paid cans and 2 cans for free, equivalent to the value (18.60 / 2 = 9.30) of 2 cans. To get 30 cans total, he pays for 18 (30 ÷ 2 = 15? Re-read: 30 paid, 15 free; perceptually 3:2 ratio? Let's compute properly: If buy 1 get 1 free, cost is 1:2; 30 cans means 15 paid: 15 free. Regular price: Cost $0.60 per can, 31 total cans cost $0.60*31 =$18.60. He pays only $18.60 for 31 cans (which include 30 pa

### Step 1, highest score: 1.10 (gold `4`)

> Let \( b \) be the number of bats Randy has.  
> Then the number of baseball gloves is \( 7b + 1 \).  
> Given \( 7b + 1 = 29 \),  
> subtract 1: \( 7b = 28 \),  
> divide by 7: \( b = 4 \).  
> 
> #### 4

### Step 50, lowest score: 0.00 (gold `560`)

> Linda's bedroom has dimensions:
> - width = 20 ft
> - length = 20 ft
> - height = 8 ft
> 
> The walls are four walls, but three of them have openings:
> 
> ---
> 
> **1. First wall (over the entrance? - not specified which; just calculate area):**
> - Area of the 4x8 wall (20 ft × 8 ft) = \(20 \times 8 = 160\) ft²
> 
> **2. This wall has a 3 ft by 7 ft doorway:**
> - Subtract door area: \(3 \times 7 = 21\) ft²
> 
> **Remaining painted area on this wall:**
> 
> \(160 - 21 = 139\) ft²
> 
> ---
> 
> **3. Second wall:**
> - Area: \(20 \times 8 = 160\) ft²
> - Window: \(6 \times 4 = 24\) ft²
> 
> **Painted area:**
> 
> \(160 - 24 = 136\) ft²
> 
> ---
> 
> **3. Third wall (doorway to walk-in closet):**
> - Area: \(20 \times 8 = 160\) ft²
> - Doorway: \(5 \times 

### Step 50, highest score: 1.10 (gold `44`)

> Each large box uses 4 feet of packing tape to seal.  
> Debbie packed 2 large boxes → \(2 \times 4 = 8\) feet of seal tape.  
> 
> Each medium box uses 2 feet of packing tape to seal.  
> Debbie packed 8 medium boxes → \(8 \times 2 = 16\) feet of seal tape.  
> 
> Each small box uses 1 foot of packing tape to seal.  
> Debbie packed 5 small boxes → \(5 \times 1 = 5\) feet of seal tape.  
> 
> Also, each box takes 1 foot of packing tape to stick the address label on.  
> So Debbie must staple 2 large + 8 medium + 5 small boxes:  
> \(2 + 8 + 5 = 15\) boxes.  
> 
> The address label tape needed is \(15 \times 1 = 15\) feet.  
> 
> Total packing tape used:  
> \(8\) (large) + \(16\) (medium) + \(5\) (small) + \(15\) (label) =
