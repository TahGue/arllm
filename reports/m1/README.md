# M1: slot LM vs char baselines (Tashkeela, 20M training words)

Bits per character on the val split, all on the same text form (tokens joined by single spaces, one newline per document). Slot-model BPC is the exact NLL of each word's canonical derivation, so it is an upper bound on its true string BPC.

| Run | Params (backbone) | Context | Steps | Train time | **Val BPC** |
|---|---|---|---|---|---|
| m1_char768_s0 | 57.0M (56.6M) | 1536 chars | 5000 | 64 min | **1.1963** |
| m1_char_s0 | 25.4M (25.2M) | 1536 chars | 5000 | 38 min | **1.2160** |
| m1_slot_s0 | 69.7M (25.2M) | 256 words | 5000 | 7 min | **1.2992** |

## Where the slot model's bits go (val, bits per character)

| Run | route | pattern | root | prefix | suffix | memory | sound |
|---|---|---|---|---|---|---|---|
| m1_slot_s0 | 0.113 | 0.382 | 0.285 | 0.067 | 0.107 | 0.272 | 0.072 |

## Data

- Vocab sizes: {"root": 3835, "pattern": 2594, "prefix": 123, "suffix": 2722, "memory": 30000, "chars": 462}
- Train: 20,143,922 tokens, routes {"MORPH": 55.06, "MEMORY": 44.23, "SOUND": 0.71}
- Val: 233,911 tokens, routes {"MORPH": 49.07, "MEMORY": 48.76, "SOUND": 2.17}

## Learning curves (val BPC)

- m1_char768_s0: 500: 1.578, 1000: 1.412, 1500: 1.352, 2000: 1.307, 2500: 1.285, 3000: 1.270, 3500: 1.314, 4000: 1.249, 4500: 1.227, 5000: 1.196
- m1_char_s0: 500: 1.636, 1000: 1.448, 1500: 1.385, 2000: 1.340, 2500: 1.316, 3000: 1.300, 3500: 1.353, 4000: 1.277, 4500: 1.248, 5000: 1.216
- m1_slot_s0: 500: 1.564, 1000: 1.450, 1500: 1.403, 2000: 1.379, 2500: 1.361, 3000: 1.350, 3500: 1.344, 4000: 1.341, 4500: 1.311, 5000: 1.299
