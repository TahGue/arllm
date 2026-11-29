# E18: seeds 0–2 of E6 and E17 (GRU), held-out root–pattern pairs (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_gru_s0` | slot `e6_gru_s1` | slot `e6_gru_s2` | slot `e17_gru_patspell_s0` | slot `e17_gru_patspell_s1` | slot `e17_gru_patspell_s2` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.253 | 2.258 | 2.260 | 2.088 | 2.087 | 2.096 | 2.044 |
| other MORPH, not in memory | 31,530 | 1.819 | 1.824 | 1.821 | 1.824 | 1.826 | 1.825 | 1.660 |
| all words | 233,706 | 1.327 | 1.329 | 1.333 | 1.321 | 1.322 | 1.322 | 1.248 |

## Derivations of slot `e6_gru_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.313 | — | 2.253 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.840 | 3.233 | 1.819 |
| all words | 0.99 | 0.00 | 0.01 | 1.336 | — | 1.327 |

## Derivations of slot `e6_gru_s1`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.89 | 0.00 | 0.11 | 2.319 | — | 2.258 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.844 | 3.249 | 1.824 |
| all words | 0.99 | 0.00 | 0.01 | 1.337 | — | 1.329 |

## Derivations of slot `e6_gru_s2`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.321 | — | 2.260 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.842 | 3.247 | 1.821 |
| all words | 0.99 | 0.00 | 0.01 | 1.341 | — | 1.333 |

## Derivations of slot `e17_gru_patspell_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.91 | 0.00 | 0.09 | 2.137 | — | 2.088 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.848 | 3.238 | 1.824 |
| all words | 0.99 | 0.00 | 0.01 | 1.330 | — | 1.321 |

## Derivations of slot `e17_gru_patspell_s1`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.91 | 0.00 | 0.09 | 2.136 | — | 2.087 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.847 | 3.249 | 1.826 |
| all words | 0.99 | 0.00 | 0.01 | 1.330 | — | 1.322 |

## Derivations of slot `e17_gru_patspell_s2`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.92 | 0.00 | 0.08 | 2.140 | — | 2.096 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.847 | 3.247 | 1.825 |
| all words | 0.99 | 0.00 | 0.01 | 1.329 | — | 1.322 |
