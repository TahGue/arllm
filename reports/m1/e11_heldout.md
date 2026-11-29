# E11: held-out root–pattern pairs, id and radical root heads mixed (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_gru_s0` | slot `e10_gru_rad_s0` | slot `e11_gru_both_s0` | slot `e6_tf_marginal_s0` | slot `e10_tf_rad_s0` | slot `e11_tf_both_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.253 | 2.184 | 2.261 | 2.203 | 2.215 | 2.196 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.819 | 1.950 | 1.819 | 1.822 | 1.841 | 1.820 | 1.660 |
| all words | 233,706 | 1.327 | 1.370 | 1.331 | 1.288 | 1.296 | 1.285 | 1.248 |

## Derivations of slot `e6_gru_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.313 | — | 2.253 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.840 | 3.233 | 1.819 |
| all words | 0.99 | 0.00 | 0.01 | 1.336 | — | 1.327 |

## Derivations of slot `e10_gru_rad_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.91 | 0.00 | 0.09 | 2.230 | — | 2.184 |
| other MORPH, not in memory | 0.94 | 0.00 | 0.06 | 1.977 | 3.228 | 1.950 |
| all words | 0.99 | 0.00 | 0.01 | 1.379 | — | 1.370 |

## Derivations of slot `e11_gru_both_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.322 | — | 2.261 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.840 | 3.236 | 1.819 |
| all words | 0.99 | 0.00 | 0.01 | 1.340 | — | 1.331 |

## Derivations of slot `e6_tf_marginal_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.63 | 0.00 | 0.37 | 2.959 | — | 2.203 |
| other MORPH, not in memory | 0.65 | 0.00 | 0.35 | 2.698 | 2.619 | 1.822 |
| all words | 0.58 | 0.28 | 0.14 | 2.515 | — | 1.288 |

## Derivations of slot `e10_tf_rad_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.24 | 0.00 | 0.76 | 3.975 | — | 2.215 |
| other MORPH, not in memory | 0.19 | 0.00 | 0.81 | 3.906 | 1.967 | 1.841 |
| all words | 0.48 | 0.28 | 0.23 | 3.606 | — | 1.296 |

## Derivations of slot `e11_tf_both_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.62 | 0.00 | 0.38 | 2.990 | — | 2.196 |
| other MORPH, not in memory | 0.64 | 0.00 | 0.36 | 2.733 | 2.598 | 1.820 |
| all words | 0.59 | 0.28 | 0.13 | 2.536 | — | 1.285 |
