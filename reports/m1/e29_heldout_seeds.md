# E29: held-out root–pattern pairs, seeds for prefix first + root MLP (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e24_tf_sufspell_aux03_s0` | slot `e24_tf_sufspell_aux03_s1` | slot `e24_tf_sufspell_aux03_s2` | slot `e28_tf_prefixfirst_mlp_s0` | slot `e28_tf_prefixfirst_mlp_s1` | slot `e28_tf_prefixfirst_mlp_s2` | char `e6_char_s0` | char `e6_char_s1` | char `e6_char_s2` |
|---|---|---|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.016 | 2.019 | 2.014 | 2.004 | 1.998 | 2.006 | 2.044 | 2.042 | 2.047 |
| other MORPH, not in memory | 31,530 | 1.780 | 1.781 | 1.775 | 1.757 | 1.759 | 1.755 | 1.660 | 1.665 | 1.668 |
| all words | 233,706 | 1.263 | 1.265 | 1.265 | 1.258 | 1.256 | 1.257 | 1.248 | 1.246 | 1.251 |

## Derivations of slot `e24_tf_sufspell_aux03_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.84 | 0.00 | 0.16 | 2.118 | — | 2.016 |
| other MORPH, not in memory | 0.87 | 0.00 | 0.13 | 1.868 | 2.876 | 1.780 |
| all words | 0.86 | 0.10 | 0.03 | 1.358 | — | 1.263 |

## Derivations of slot `e24_tf_sufspell_aux03_s1`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.85 | 0.00 | 0.15 | 2.115 | — | 2.019 |
| other MORPH, not in memory | 0.88 | 0.00 | 0.12 | 1.866 | 2.892 | 1.781 |
| all words | 0.87 | 0.10 | 0.03 | 1.356 | — | 1.265 |

## Derivations of slot `e24_tf_sufspell_aux03_s2`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.85 | 0.00 | 0.15 | 2.106 | — | 2.014 |
| other MORPH, not in memory | 0.87 | 0.00 | 0.13 | 1.861 | 2.893 | 1.775 |
| all words | 0.87 | 0.10 | 0.03 | 1.357 | — | 1.265 |

## Derivations of slot `e28_tf_prefixfirst_mlp_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.85 | 0.00 | 0.15 | 2.105 | — | 2.004 |
| other MORPH, not in memory | 0.89 | 0.00 | 0.11 | 1.836 | 2.906 | 1.757 |
| all words | 0.88 | 0.09 | 0.03 | 1.339 | — | 1.258 |

## Derivations of slot `e28_tf_prefixfirst_mlp_s1`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.86 | 0.00 | 0.14 | 2.088 | — | 1.998 |
| other MORPH, not in memory | 0.89 | 0.00 | 0.11 | 1.835 | 2.915 | 1.759 |
| all words | 0.88 | 0.09 | 0.03 | 1.335 | — | 1.256 |

## Derivations of slot `e28_tf_prefixfirst_mlp_s2`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.85 | 0.00 | 0.15 | 2.103 | — | 2.006 |
| other MORPH, not in memory | 0.88 | 0.00 | 0.12 | 1.835 | 2.911 | 1.755 |
| all words | 0.88 | 0.09 | 0.03 | 1.338 | — | 1.257 |
