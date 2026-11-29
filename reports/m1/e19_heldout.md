# E19: held-out root–pattern pairs, canonical aux loss with the transformer letter decoder (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e17_gru_patspell_s0` | slot `e6_tf_marginal_s0` | slot `e19_tf_aux_s0` | slot `e17_tf_patspell_s0` | slot `e19_tf_patspell_aux_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.088 | 2.203 | 2.217 | 2.190 | 2.073 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.824 | 1.822 | 1.821 | 1.816 | 1.814 | 1.660 |
| all words | 233,706 | 1.321 | 1.288 | 1.301 | 1.285 | 1.293 | 1.248 |

## Derivations of slot `e17_gru_patspell_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.91 | 0.00 | 0.09 | 2.137 | — | 2.088 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.848 | 3.238 | 1.824 |
| all words | 0.99 | 0.00 | 0.01 | 1.330 | — | 1.321 |

## Derivations of slot `e6_tf_marginal_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.63 | 0.00 | 0.37 | 2.959 | — | 2.203 |
| other MORPH, not in memory | 0.65 | 0.00 | 0.35 | 2.698 | 2.619 | 1.822 |
| all words | 0.58 | 0.28 | 0.14 | 2.515 | — | 1.288 |

## Derivations of slot `e19_tf_aux_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.86 | 0.00 | 0.14 | 2.296 | — | 2.217 |
| other MORPH, not in memory | 0.93 | 0.00 | 0.07 | 1.856 | 3.155 | 1.821 |
| all words | 0.93 | 0.05 | 0.02 | 1.342 | — | 1.301 |

## Derivations of slot `e17_tf_patspell_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.30 | 0.00 | 0.70 | 4.041 | — | 2.190 |
| other MORPH, not in memory | 0.27 | 0.00 | 0.73 | 3.956 | 2.031 | 1.816 |
| all words | 0.50 | 0.28 | 0.22 | 3.388 | — | 1.285 |

## Derivations of slot `e19_tf_patspell_aux_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.87 | 0.00 | 0.13 | 2.148 | — | 2.073 |
| other MORPH, not in memory | 0.92 | 0.00 | 0.08 | 1.861 | 3.087 | 1.814 |
| all words | 0.93 | 0.05 | 0.02 | 1.338 | — | 1.293 |
