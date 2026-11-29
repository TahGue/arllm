# E6: held-out root–pattern pairs (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_tf_marginal_s0` | slot `e5_tf_marginal_s0` | slot `e6_gru_s0` | slot `r2_wd0.8_s0` | char `e6_char_s0` | char `r2_char_wd0.8_s0` |
|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.203 | 1.368 | 2.253 | 1.433 | 2.044 | 1.318 |
| other MORPH, not in memory | 31,530 | 1.822 | 1.803 | 1.819 | 1.808 | 1.660 | 1.647 |
| all words | 233,706 | 1.288 | 1.227 | 1.327 | 1.276 | 1.248 | 1.195 |

## Derivations of slot `e6_tf_marginal_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.63 | 0.00 | 0.37 | 2.959 | — | 2.203 |
| other MORPH, not in memory | 0.65 | 0.00 | 0.35 | 2.698 | 2.619 | 1.822 |
| all words | 0.58 | 0.28 | 0.14 | 2.515 | — | 1.288 |

## Derivations of slot `e5_tf_marginal_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.45 | 0.36 | 0.19 | 2.474 | — | 1.368 |
| other MORPH, not in memory | 0.64 | 0.00 | 0.36 | 2.653 | 2.620 | 1.803 |
| all words | 0.58 | 0.29 | 0.13 | 2.462 | — | 1.227 |

## Derivations of slot `e6_gru_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.313 | — | 2.253 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.840 | 3.233 | 1.819 |
| all words | 0.99 | 0.00 | 0.01 | 1.336 | — | 1.327 |

## Derivations of slot `r2_wd0.8_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.98 | 0.00 | 0.01 | 1.438 | — | 1.433 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.829 | 3.264 | 1.808 |
| all words | 0.99 | 0.00 | 0.01 | 1.282 | — | 1.276 |
