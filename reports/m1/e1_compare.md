# M1 per-word comparison (val)

Bits per character within each group; the same words and characters for every model. 233,706 words scored by all models.

| Group | Words | Chars | slot `m1_slot_s0` | slot `m1_slot_s1` | slot `e1_root_s0` | slot `e1_root_s1` | char `m1_char_s0` | char `m1_char768_s0` |
|---|---|---|---|---|---|---|---|---|
| all words | 233,706 | 100.0% | 1.299 | 1.298 | 1.297 | 1.298 | 1.216 | 1.197 |
| MORPH, frequent (in memory) | 77,183 | 44.5% | 0.990 | 0.988 | 0.983 | 0.983 | 0.923 | 0.913 |
| MORPH, rare (not in memory) | 37,478 | 24.8% | 1.820 | 1.821 | 1.818 | 1.821 | 1.654 | 1.623 |
| MEMORY | 113,968 | 27.8% | 1.151 | 1.150 | 1.153 | 1.154 | 1.163 | 1.141 |
| SOUND | 5,077 | 2.9% | 3.012 | 3.012 | 3.024 | 3.023 | 2.483 | 2.435 |

## MORPH words by what training saw

A pair is a root–pattern combination; a word is pair + prefix + suffix.

| MORPH group | Words | Chars | slot `m1_slot_s0` | slot `m1_slot_s1` | slot `e1_root_s0` | slot `e1_root_s1` | char `m1_char_s0` | char `m1_char768_s0` |
|---|---|---|---|---|---|---|---|---|
| pair unseen (root and pattern seen) | 1,502 | 0.9% | 3.209 | 3.209 | 3.255 | 3.223 | 3.010 | 2.967 |
| root unseen | 0 | 0.0% | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pair seen, word unseen | 7,198 | 4.8% | 2.315 | 2.307 | 2.317 | 2.311 | 2.079 | 2.055 |
| word seen, not in memory | 28,778 | 19.1% | 1.631 | 1.635 | 1.626 | 1.632 | 1.484 | 1.451 |
| word seen, in memory | 77,183 | 44.5% | 0.990 | 0.988 | 0.983 | 0.983 | 0.923 | 0.913 |

## Train/val gap (eval mode, same scoring)

Train: random windows from the whole train file (1,024 slot / 256 char windows). Val: all scored words.

| Model | Train BPC | Val BPC | Gap |
|---|---|---|---|
| slot `m1_slot_s0` | 0.798 | 1.299 | 0.501 |
| slot `m1_slot_s1` | 0.797 | 1.298 | 0.502 |
| slot `e1_root_s0` | 0.797 | 1.297 | 0.500 |
| slot `e1_root_s1` | 0.796 | 1.298 | 0.501 |
| char `m1_char_s0` | 0.800 | 1.216 | 0.416 |
| char `m1_char768_s0` | 0.768 | 1.197 | 0.429 |

## Components of slot `m1_slot_s0` (MORPH words, bits per char)

| MORPH group | route | root | pattern | prefix | suffix |
|---|---|---|---|---|---|
| all MORPH | 0.072 | 0.412 | 0.551 | 0.097 | 0.155 |
| pair unseen (root and pattern seen) | 0.098 | 1.378 | 1.093 | 0.213 | 0.427 |
| root unseen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pair seen, word unseen | 0.088 | 0.811 | 0.722 | 0.226 | 0.467 |
| word seen, not in memory | 0.076 | 0.587 | 0.626 | 0.127 | 0.214 |
| word seen, in memory | 0.068 | 0.274 | 0.490 | 0.068 | 0.090 |

## Components of slot `m1_slot_s1` (MORPH words, bits per char)

| MORPH group | route | root | pattern | prefix | suffix |
|---|---|---|---|---|---|
| all MORPH | 0.071 | 0.413 | 0.550 | 0.097 | 0.154 |
| pair unseen (root and pattern seen) | 0.098 | 1.382 | 1.086 | 0.215 | 0.428 |
| root unseen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pair seen, word unseen | 0.084 | 0.813 | 0.720 | 0.224 | 0.467 |
| word seen, not in memory | 0.074 | 0.590 | 0.629 | 0.127 | 0.214 |
| word seen, in memory | 0.067 | 0.275 | 0.488 | 0.068 | 0.089 |

## Components of slot `e1_root_s0` (MORPH words, bits per char)

| MORPH group | route | root | pattern | prefix | suffix |
|---|---|---|---|---|---|
| all MORPH | 0.073 | 0.710 | 0.248 | 0.097 | 0.155 |
| pair unseen (root and pattern seen) | 0.098 | 1.360 | 1.145 | 0.212 | 0.441 |
| root unseen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pair seen, word unseen | 0.087 | 1.005 | 0.533 | 0.224 | 0.468 |
| word seen, not in memory | 0.077 | 0.859 | 0.348 | 0.127 | 0.215 |
| word seen, in memory | 0.069 | 0.601 | 0.156 | 0.068 | 0.089 |

## Components of slot `e1_root_s1` (MORPH words, bits per char)

| MORPH group | route | root | pattern | prefix | suffix |
|---|---|---|---|---|---|
| all MORPH | 0.071 | 0.710 | 0.250 | 0.097 | 0.154 |
| pair unseen (root and pattern seen) | 0.099 | 1.357 | 1.121 | 0.212 | 0.433 |
| root unseen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pair seen, word unseen | 0.085 | 1.002 | 0.533 | 0.224 | 0.467 |
| word seen, not in memory | 0.075 | 0.861 | 0.353 | 0.127 | 0.216 |
| word seen, in memory | 0.068 | 0.601 | 0.158 | 0.068 | 0.088 |
