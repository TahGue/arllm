# E12: held-out root–pattern pairs, id and radical root heads mixed, each trained on its own loss (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_gru_s0` | slot `e10_gru_rad_s0` | slot `e12_gru_split_s0` | slot `e6_tf_marginal_s0` | slot `e10_tf_rad_s0` | slot `e12_tf_split_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.253 | 2.184 | 2.210 | 2.203 | 2.215 | 2.177 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.819 | 1.950 | 1.815 | 1.822 | 1.841 | 1.812 | 1.660 |
| all words | 233,706 | 1.327 | 1.370 | 1.331 | 1.288 | 1.296 | 1.284 | 1.248 |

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

## Derivations of slot `e12_gru_split_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.90 | 0.00 | 0.10 | 2.259 | — | 2.210 |
| other MORPH, not in memory | 0.96 | 0.00 | 0.04 | 1.835 | 3.232 | 1.815 |
| all words | 0.99 | 0.00 | 0.01 | 1.338 | — | 1.331 |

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

## Derivations of slot `e12_tf_split_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.65 | 0.00 | 0.35 | 2.915 | — | 2.177 |
| other MORPH, not in memory | 0.66 | 0.00 | 0.34 | 2.669 | 2.648 | 1.812 |
| all words | 0.60 | 0.28 | 0.12 | 2.482 | — | 1.284 |
