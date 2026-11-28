# M1 per-word comparison (val)

Bits per character within each group; the same words and characters for every model. 233,686 words scored by all models.

| Group | Words | Chars | slot `m1_slot_s0` | char `m1_char_s0` | char `m1_char768_s0` |
|---|---|---|---|---|---|
| all words | 100.0% | 100.0% | 1.298 | 1.215 | 1.196 |
| MORPH, frequent (in memory) | 33.0% | 44.5% | 0.990 | 0.923 | 0.913 |
| MORPH, rare (not in memory) | 16.0% | 24.8% | 1.820 | 1.654 | 1.623 |
| MEMORY | 48.8% | 27.9% | 1.151 | 1.163 | 1.141 |
| SOUND | 2.2% | 2.9% | 2.978 | 2.447 | 2.398 |

- `m1_char_s0`: MORPH, frequent (in memory): slot better on 45% of words; MORPH, rare (not in memory): slot better on 39% of words; MEMORY: slot better on 50% of words; SOUND: slot better on 25% of words
- `m1_char768_s0`: MORPH, frequent (in memory): slot better on 43% of words; MORPH, rare (not in memory): slot better on 36% of words; MEMORY: slot better on 48% of words; SOUND: slot better on 24% of words
