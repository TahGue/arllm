# E16: held-out pairs, cost by character role (val)

Bits per character of each group's text; each row sums to the group total. Slot models: canonical derivation only (route, prefix, root, pattern, suffix).

| Group | Words | Chars | prefix | root | pattern letter | pattern mark | suffix | boundary |
|---|---|---|---|---|---|---|---|---|
| held-out pairs | 9,019 | 86,272 | 0.12 | 0.29 | 0.10 | 0.21 | 0.19 | 0.10 |
| other MORPH, not in memory | 31,544 | 319,307 | 0.13 | 0.27 | 0.10 | 0.19 | 0.21 | 0.10 |

(0 words skipped: split does not spell the word.)

## held-out pairs (9,007 words, 86,131 chars)

| Model | prefix | root | pattern letter | pattern mark | suffix | boundary | total |
|---|---|---|---|---|---|---|---|
| char `e6_char_s0` | 0.138 | 1.165 | 0.235 | 0.233 | 0.209 | 0.062 | 2.042 |

| Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| slot `e28_tf_prefixfirst_mlp_s0` | 0.179 | 1.026 | 0.548 | 0.231 | 0.116 | 2.101 |
| slot `e31_tf_film_s0` | 0.178 | 1.029 | 0.536 | 0.231 | 0.115 | 2.089 |
| slot `e31_tf_lowrank_s0` | 0.178 | 1.030 | 0.545 | 0.233 | 0.117 | 2.103 |

## other MORPH, not in memory (31,530 words, 319,134 chars)

| Model | prefix | root | pattern letter | pattern mark | suffix | boundary | total |
|---|---|---|---|---|---|---|---|
| char `e6_char_s0` | 0.171 | 0.853 | 0.235 | 0.170 | 0.191 | 0.040 | 1.660 |

| Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| slot `e28_tf_prefixfirst_mlp_s0` | 0.202 | 0.889 | 0.381 | 0.253 | 0.111 | 1.836 |
| slot `e31_tf_film_s0` | 0.202 | 0.887 | 0.378 | 0.252 | 0.111 | 1.830 |
| slot `e31_tf_lowrank_s0` | 0.202 | 0.888 | 0.381 | 0.251 | 0.112 | 1.834 |
