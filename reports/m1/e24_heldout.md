# E24: held-out root–pattern pairs, spelled suffix head (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e17_gru_patspell_s0` | slot `e24_gru_sufspell_s0` | slot `e21_tf_patspell_aux03_s0` | slot `e24_tf_sufspell_aux03_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.088 | 2.048 | 2.051 | 2.016 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.824 | 1.797 | 1.804 | 1.780 | 1.660 |
| all words | 233,706 | 1.321 | 1.310 | 1.275 | 1.263 | 1.248 |

## Derivations of slot `e17_gru_patspell_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.91 | 0.00 | 0.09 | 2.137 | — | 2.088 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.848 | 3.238 | 1.824 |
| all words | 0.99 | 0.00 | 0.01 | 1.330 | — | 1.321 |

## Derivations of slot `e24_gru_sufspell_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.92 | 0.00 | 0.08 | 2.092 | — | 2.048 |
| other MORPH, not in memory | 0.96 | 0.00 | 0.04 | 1.817 | 3.235 | 1.797 |
| all words | 0.99 | 0.00 | 0.01 | 1.317 | — | 1.310 |

## Derivations of slot `e21_tf_patspell_aux03_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.83 | 0.00 | 0.17 | 2.163 | — | 2.051 |
| other MORPH, not in memory | 0.86 | 0.00 | 0.14 | 1.897 | 2.856 | 1.804 |
| all words | 0.85 | 0.11 | 0.03 | 1.375 | — | 1.275 |

## Derivations of slot `e24_tf_sufspell_aux03_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.84 | 0.00 | 0.16 | 2.118 | — | 2.016 |
| other MORPH, not in memory | 0.87 | 0.00 | 0.13 | 1.868 | 2.876 | 1.780 |
| all words | 0.86 | 0.10 | 0.03 | 1.358 | — | 1.263 |
