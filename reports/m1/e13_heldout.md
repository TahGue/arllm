# E13: held-out root–pattern pairs, split root heads with the gate fitted on dev pairs (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_gru_s0` | slot `e12_gru_split_s0` | slot `e13_gru_splitdev_s0` | slot `e6_tf_marginal_s0` | slot `e12_tf_split_s0` | slot `e13_tf_splitdev_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.253 | 2.210 | 2.220 | 2.203 | 2.177 | 2.196 | 2.044 |
| dev pairs (E9: train text, not the conditional head) | 8,935 | 1.417 | 1.420 | 2.034 | 1.375 | 1.368 | 1.444 | 1.319 |
| other MORPH, not in memory | 27,268 | 1.843 | 1.838 | 1.833 | 1.843 | 1.834 | 1.831 | 1.680 |
| all words | 233,706 | 1.327 | 1.331 | 1.359 | 1.288 | 1.284 | 1.289 | 1.248 |

## Derivations of slot `e6_gru_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.313 | — | 2.253 |
| dev pairs (E9: train text, not the conditional head) | 0.98 | 0.00 | 0.01 | 1.422 | 3.264 | 1.417 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.867 | 3.241 | 1.843 |
| all words | 0.99 | 0.00 | 0.01 | 1.336 | — | 1.327 |

## Derivations of slot `e12_gru_split_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.90 | 0.00 | 0.10 | 2.259 | — | 2.210 |
| dev pairs (E9: train text, not the conditional head) | 0.99 | 0.00 | 0.01 | 1.424 | 3.256 | 1.420 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.861 | 3.241 | 1.838 |
| all words | 0.99 | 0.00 | 0.01 | 1.338 | — | 1.331 |

## Derivations of slot `e13_gru_splitdev_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.90 | 0.00 | 0.10 | 2.269 | — | 2.220 |
| dev pairs (E9: train text, not the conditional head) | 0.93 | 0.02 | 0.06 | 2.061 | 3.258 | 2.034 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.854 | 3.245 | 1.833 |
| all words | 0.99 | 0.00 | 0.01 | 1.367 | — | 1.359 |

## Derivations of slot `e6_tf_marginal_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.63 | 0.00 | 0.37 | 2.959 | — | 2.203 |
| dev pairs (E9: train text, not the conditional head) | 0.41 | 0.41 | 0.17 | 2.475 | 2.636 | 1.375 |
| other MORPH, not in memory | 0.64 | 0.00 | 0.36 | 2.737 | 2.621 | 1.843 |
| all words | 0.58 | 0.28 | 0.14 | 2.515 | — | 1.288 |

## Derivations of slot `e12_tf_split_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.65 | 0.00 | 0.35 | 2.915 | — | 2.177 |
| dev pairs (E9: train text, not the conditional head) | 0.43 | 0.41 | 0.17 | 2.456 | 2.684 | 1.368 |
| other MORPH, not in memory | 0.65 | 0.00 | 0.35 | 2.708 | 2.651 | 1.834 |
| all words | 0.60 | 0.28 | 0.12 | 2.482 | — | 1.284 |

## Derivations of slot `e13_tf_splitdev_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.62 | 0.00 | 0.38 | 2.962 | — | 2.196 |
| dev pairs (E9: train text, not the conditional head) | 0.21 | 0.46 | 0.34 | 2.910 | 2.196 | 1.444 |
| other MORPH, not in memory | 0.64 | 0.00 | 0.36 | 2.742 | 2.587 | 1.831 |
| all words | 0.58 | 0.28 | 0.14 | 2.526 | — | 1.289 |
