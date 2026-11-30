# E21: held-out root–pattern pairs, weight of the canonical aux loss (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e17_tf_patspell_s0` | slot `e21_tf_patspell_aux01_s0` | slot `e21_tf_patspell_aux03_s0` | slot `e19_tf_patspell_aux_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.190 | 2.066 | 2.051 | 2.073 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.816 | 1.799 | 1.804 | 1.814 | 1.660 |
| all words | 233,706 | 1.285 | 1.275 | 1.275 | 1.293 | 1.248 |

## Derivations of slot `e17_tf_patspell_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.30 | 0.00 | 0.70 | 4.041 | — | 2.190 |
| other MORPH, not in memory | 0.27 | 0.00 | 0.73 | 3.956 | 2.031 | 1.816 |
| all words | 0.50 | 0.28 | 0.22 | 3.388 | — | 1.285 |

## Derivations of slot `e21_tf_patspell_aux01_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.78 | 0.00 | 0.22 | 2.211 | — | 2.066 |
| other MORPH, not in memory | 0.79 | 0.00 | 0.21 | 1.956 | 2.696 | 1.799 |
| all words | 0.78 | 0.17 | 0.06 | 1.452 | — | 1.275 |

## Derivations of slot `e21_tf_patspell_aux03_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.83 | 0.00 | 0.17 | 2.163 | — | 2.051 |
| other MORPH, not in memory | 0.86 | 0.00 | 0.14 | 1.897 | 2.856 | 1.804 |
| all words | 0.85 | 0.11 | 0.03 | 1.375 | — | 1.275 |

## Derivations of slot `e19_tf_patspell_aux_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.87 | 0.00 | 0.13 | 2.148 | — | 2.073 |
| other MORPH, not in memory | 0.92 | 0.00 | 0.08 | 1.861 | 3.087 | 1.814 |
| all words | 0.93 | 0.05 | 0.02 | 1.338 | — | 1.293 |
