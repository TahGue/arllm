# E9: held-out root–pattern pairs, back-off root head trained on dev pairs (val)

1,863 pairs held out; 552,588 train tokens removed (2.7%). Bits per character; the same words for every model.

| Group | Words | slot `e6_gru_s0` | slot `e8_gru_mix_s0` | slot `e9_gru_backoff_s0` | slot `e6_tf_marginal_s0` | slot `e9_tf_backoff_s0` | char `e6_char_s0` |
|---|---|---|---|---|---|---|---|
| held-out pairs | 9,043 | 2.253 | 2.258 | 2.250 | 2.203 | 2.198 | 2.044 |
| dev pairs (E9: train text, not the conditional head) | 8,935 | 1.417 | 1.416 | 1.813 | 1.375 | 1.437 | 1.319 |
| other MORPH, not in memory | 27,268 | 1.843 | 1.844 | 1.848 | 1.843 | 1.842 | 1.680 |
| all words | 233,706 | 1.327 | 1.329 | 1.355 | 1.288 | 1.292 | 1.248 |

## Derivations of slot `e6_gru_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.313 | — | 2.253 |
| dev pairs (E9: train text, not the conditional head) | 0.98 | 0.00 | 0.01 | 1.422 | 3.264 | 1.417 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.867 | 3.241 | 1.843 |
| all words | 0.99 | 0.00 | 0.01 | 1.336 | — | 1.327 |

## Derivations of slot `e8_gru_mix_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.323 | — | 2.258 |
| dev pairs (E9: train text, not the conditional head) | 0.99 | 0.00 | 0.01 | 1.421 | 3.268 | 1.416 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.870 | 3.243 | 1.844 |
| all words | 0.99 | 0.00 | 0.01 | 1.338 | — | 1.329 |

## Derivations of slot `e9_gru_backoff_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.88 | 0.00 | 0.12 | 2.314 | — | 2.250 |
| dev pairs (E9: train text, not the conditional head) | 0.94 | 0.01 | 0.04 | 1.833 | 3.263 | 1.813 |
| other MORPH, not in memory | 0.95 | 0.00 | 0.05 | 1.874 | 3.247 | 1.848 |
| all words | 0.99 | 0.00 | 0.01 | 1.365 | — | 1.355 |

## Derivations of slot `e6_tf_marginal_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.63 | 0.00 | 0.37 | 2.959 | — | 2.203 |
| dev pairs (E9: train text, not the conditional head) | 0.41 | 0.41 | 0.17 | 2.475 | 2.636 | 1.375 |
| other MORPH, not in memory | 0.64 | 0.00 | 0.36 | 2.737 | 2.621 | 1.843 |
| all words | 0.58 | 0.28 | 0.14 | 2.515 | — | 1.288 |

## Derivations of slot `e9_tf_backoff_s0`

Share: mean posterior of the route. Alone: bits per char if only that route scored.

| Group | canonical share | memory share | spelled share | canonical alone | spelled alone | sum |
|---|---|---|---|---|---|---|
| held-out pairs | 0.61 | 0.00 | 0.39 | 2.977 | — | 2.198 |
| dev pairs (E9: train text, not the conditional head) | 0.29 | 0.46 | 0.26 | 2.805 | 2.405 | 1.437 |
| other MORPH, not in memory | 0.62 | 0.00 | 0.38 | 2.772 | 2.586 | 1.842 |
| all words | 0.58 | 0.28 | 0.14 | 2.549 | — | 1.292 |
