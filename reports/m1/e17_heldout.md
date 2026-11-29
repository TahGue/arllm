# E17: held-out root–pattern pairs, root first and the pattern spelled (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_gru_s0` | slot `e12_gru_split_s0` | slot `e7_gru_rootfirst_s0` | slot `e17_gru_patspell_s0` | slot `e6_tf_marginal_s0` | slot `e12_tf_split_s0` | slot `e17_tf_rootfirst_s0` | slot `e17_tf_patspell_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.253 | 2.210 | 2.223 | 2.088 | 2.203 | 2.177 | 2.192 | 2.190 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.819 | 1.815 | 1.820 | 1.824 | 1.822 | 1.812 | 1.817 | 1.816 | 1.660 |
| all words | 233,706 | 1.327 | 1.331 | 1.326 | 1.321 | 1.288 | 1.284 | 1.286 | 1.285 | 1.248 |

## Derivations of slot `e6_gru_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.313 | — | 2.253 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.840 | 3.233 | 1.819 |
| all words | 0.99 | 0.00 | 0.01 | 1.336 | — | 1.327 |

## Derivations of slot `e12_gru_split_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.90 | 0.00 | 0.10 | 2.259 | — | 2.210 |
| other MORPH, not in memory | 0.96 | 0.00 | 0.04 | 1.835 | 3.232 | 1.815 |
| all words | 0.99 | 0.00 | 0.01 | 1.338 | — | 1.331 |

## Derivations of slot `e7_gru_rootfirst_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.284 | — | 2.223 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.842 | 3.237 | 1.820 |
| all words | 0.99 | 0.00 | 0.01 | 1.335 | — | 1.326 |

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

## Derivations of slot `e12_tf_split_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.65 | 0.00 | 0.35 | 2.915 | — | 2.177 |
| other MORPH, not in memory | 0.66 | 0.00 | 0.34 | 2.669 | 2.648 | 1.812 |
| all words | 0.60 | 0.28 | 0.12 | 2.482 | — | 1.284 |

## Derivations of slot `e17_tf_rootfirst_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.64 | 0.00 | 0.36 | 2.905 | — | 2.192 |
| other MORPH, not in memory | 0.66 | 0.00 | 0.34 | 2.638 | 2.628 | 1.817 |
| all words | 0.59 | 0.28 | 0.13 | 2.448 | — | 1.286 |

## Derivations of slot `e17_tf_patspell_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.30 | 0.00 | 0.70 | 4.041 | — | 2.190 |
| other MORPH, not in memory | 0.27 | 0.00 | 0.73 | 3.956 | 2.031 | 1.816 |
| all words | 0.50 | 0.28 | 0.22 | 3.388 | — | 1.285 |
