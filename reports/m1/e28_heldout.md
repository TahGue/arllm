# E28: held-out root–pattern pairs, prefix chosen before the root (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e24_tf_sufspell_aux03_s0` | slot `e27_tf_rootmlp_s0` | slot `e28_tf_prefixfirst_s0` | slot `e28_tf_prefixfirst_mlp_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.016 | 2.012 | 1.999 | 2.004 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.780 | 1.773 | 1.773 | 1.757 | 1.660 |
| all words | 233,706 | 1.263 | 1.258 | 1.260 | 1.258 | 1.248 |

## Derivations of slot `e24_tf_sufspell_aux03_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.84 | 0.00 | 0.16 | 2.118 | — | 2.016 |
| other MORPH, not in memory | 0.87 | 0.00 | 0.13 | 1.868 | 2.876 | 1.780 |
| all words | 0.86 | 0.10 | 0.03 | 1.358 | — | 1.263 |

## Derivations of slot `e27_tf_rootmlp_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.85 | 0.00 | 0.15 | 2.104 | — | 2.012 |
| other MORPH, not in memory | 0.87 | 0.00 | 0.13 | 1.861 | 2.870 | 1.773 |
| all words | 0.87 | 0.10 | 0.03 | 1.351 | — | 1.258 |

## Derivations of slot `e28_tf_prefixfirst_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.86 | 0.00 | 0.14 | 2.089 | — | 1.999 |
| other MORPH, not in memory | 0.88 | 0.00 | 0.12 | 1.851 | 2.912 | 1.773 |
| all words | 0.87 | 0.11 | 0.03 | 1.351 | — | 1.260 |

## Derivations of slot `e28_tf_prefixfirst_mlp_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.85 | 0.00 | 0.15 | 2.105 | — | 2.004 |
| other MORPH, not in memory | 0.89 | 0.00 | 0.11 | 1.836 | 2.906 | 1.757 |
| all words | 0.88 | 0.09 | 0.03 | 1.339 | — | 1.258 |
