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
| slot `e32_tf_outmlp_s0` | 0.177 | 1.026 | 0.554 | 0.234 | 0.114 | 2.105 |
| slot `e34_tf_outdrop02_s0` | 0.176 | 1.023 | 0.546 | 0.231 | 0.115 | 2.091 |
| slot `e34_tf_outdrop05_s0` | 0.177 | 1.030 | 0.552 | 0.225 | 0.116 | 2.100 |

## other MORPH, not in memory (31,530 words, 319,134 chars)

| Model | prefix | root | pattern letter | pattern mark | suffix | boundary | total |
|---|---|---|---|---|---|---|---|
| char `e6_char_s0` | 0.171 | 0.853 | 0.235 | 0.170 | 0.191 | 0.040 | 1.660 |

| Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| slot `e28_tf_prefixfirst_mlp_s0` | 0.202 | 0.889 | 0.381 | 0.253 | 0.111 | 1.836 |
| slot `e32_tf_outmlp_s0` | 0.200 | 0.884 | 0.340 | 0.258 | 0.109 | 1.791 |
| slot `e34_tf_outdrop02_s0` | 0.202 | 0.885 | 0.347 | 0.256 | 0.110 | 1.800 |
| slot `e34_tf_outdrop05_s0` | 0.201 | 0.883 | 0.357 | 0.253 | 0.112 | 1.806 |
