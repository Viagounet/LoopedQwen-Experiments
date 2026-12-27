# 2026-12-27_011314_sft-base-w811-gentle

Data: {'train_fingerprint': '1a565bb68e865824', 'held_out_fingerprint': 'c8ac05a87031993a', 'train_examples': 1760, 'held_out_examples': 64, 'overlong_dropped': 1, 'eos_token': '<|endoftext|>'}

Trainable: 228,877,280 parameters in 53 tensors (layers 8-11).

Checkpoint without the 15 `mtp.*` tensors of the source (multi-token prediction head: not loaded by transformers, skipped by SGLang).

Checkpoint after 110/110 steps: `/runs/2026-12-27_011314_sft-base-w811-gentle/checkpoints/final`.

Held-out loss per response token: step 0: 0.9486, step 110: 0.5931
