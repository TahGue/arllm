# Held-out root–pattern pairs (val)

1,861 pairs held out; 540,885 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e41_v2_tf_outdrop02_s0` | slot `e38_v2_outdrop02_s0` | char `e41_v2_char_s0` | char `r2_char_wd0.8_s0` | subword `e44_bpe32k_heldout_s0` | subword `e44_morphbpe32k_heldout_s0` | subword `e42_bpe32k_s0` | subword `e42_morphbpe32k_s0` |
|---|---|---|---|---|---|---|---|---|---|
| held-out pairs | 8,709 | 2.018 | 1.322 | 2.068 | 1.318 | 2.564 | 2.740 | 1.400 | 1.366 |
| other MORPH, not in memory | 31,849 | 1.716 | 1.699 | 1.650 | 1.640 | 1.854 | 1.830 | 1.848 | 1.817 |
| all words | 233,706 | 1.243 | 1.202 | 1.242 | 1.195 | 1.337 | 1.328 | 1.262 | 1.235 |

## Derivations of slot `e41_v2_tf_outdrop02_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.90 | 0.00 | 0.10 | 2.069 | — | 2.018 |
| other MORPH, not in memory | 0.92 | 0.00 | 0.08 | 1.769 | 3.065 | 1.716 |
| all words | 0.89 | 0.09 | 0.02 | 1.309 | — | 1.243 |

## Derivations of slot `e38_v2_outdrop02_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.81 | 0.16 | 0.02 | 1.404 | — | 1.322 |
| other MORPH, not in memory | 0.93 | 0.00 | 0.07 | 1.749 | 3.090 | 1.699 |
| all words | 0.89 | 0.09 | 0.02 | 1.268 | — | 1.202 |
