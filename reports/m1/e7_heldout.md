# E7: held-out root–pattern pairs, chain orders (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_gru_s0` | slot `e7_gru_rootfirst_s0` | slot `e7_gru_indep_s0` | slot `e6_tf_marginal_s0` | slot `e7_tf_indep_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.253 | 2.223 | 2.125 | 2.203 | 2.177 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.819 | 1.820 | 2.074 | 1.822 | 1.866 | 1.660 |
| all words | 233,706 | 1.327 | 1.326 | 1.518 | 1.288 | 1.299 | 1.248 |

## Derivations of slot `e6_gru_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.313 | — | 2.253 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.840 | 3.233 | 1.819 |
| all words | 0.99 | 0.00 | 0.01 | 1.336 | — | 1.327 |

## Derivations of slot `e7_gru_rootfirst_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.284 | — | 2.223 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.842 | 3.237 | 1.820 |
| all words | 0.99 | 0.00 | 0.01 | 1.335 | — | 1.326 |

## Derivations of slot `e7_gru_indep_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.90 | 0.00 | 0.10 | 2.178 | — | 2.125 |
| other MORPH, not in memory | 0.92 | 0.00 | 0.08 | 2.113 | 3.242 | 2.074 |
| all words | 0.98 | 0.00 | 0.02 | 1.531 | — | 1.518 |

## Derivations of slot `e6_tf_marginal_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.63 | 0.00 | 0.37 | 2.959 | — | 2.203 |
| other MORPH, not in memory | 0.65 | 0.00 | 0.35 | 2.698 | 2.619 | 1.822 |
| all words | 0.58 | 0.28 | 0.14 | 2.515 | — | 1.288 |

## Derivations of slot `e7_tf_indep_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.45 | 0.00 | 0.55 | 3.244 | — | 2.177 |
| other MORPH, not in memory | 0.38 | 0.00 | 0.62 | 3.176 | 2.204 | 1.866 |
| all words | 0.51 | 0.29 | 0.20 | 3.006 | — | 1.299 |
