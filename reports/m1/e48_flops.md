# Forward FLOPs of one training step

Two FLOPs per multiply-add in matrix products, linear layers and attention (torch FlopCounterMode), GRU layers counted from their shapes, forward pass only, for one batch of the training size. Relative: to the first run.

| Run | Model | Parameters | Positions per step | GFLOPs per step | of which GRU | Relative | MFLOPs per character | Train minutes |
|---|---|---|---|---|---|---|---|---|
| `e38_v2_outdrop02_s0` | slot | 75.5M | 16,384 | 2,376 | 201 | 1.00 | 19.81 | 26 |
| `e41_v2_char_s0` | char | 25.4M | 119,808 | 9,101 | 0 | 3.83 | 75.96 | 38 |
| `e42_bpe32k_s0` | bpe | 41.6M | 19,812 | 1,729 | 0 | 0.73 | 14.41 | 13 |
| `e42_morphbpe32k_s0` | bpe | 41.6M | 29,406 | 2,625 | 0 | 1.11 | 21.92 | 19 |
| `e47_bpe32k_l19_s0` | bpe | 76.2M | 19,812 | 3,213 | 0 | 1.35 | 26.78 | 20 |
| `e47_bpe32k_d768l7_s0` | bpe | 74.1M | 19,812 | 3,045 | 0 | 1.28 | 25.38 | 17 |
| `e47_morphbpe32k_l19_s0` | bpe | 76.2M | 29,406 | 4,910 | 0 | 2.07 | 40.99 | 166 |
| `e47_morphbpe32k_d768l7_s0` | bpe | 74.1M | 29,406 | 4,598 | 0 | 1.94 | 38.39 | 24 |
