# E28: cost by character role, prefix chosen before the root (val)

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
| slot `e24_tf_sufspell_aux03_s0` | 0.123 | 1.021 | 0.613 | 0.237 | 0.121 | 2.115 |
| slot `e27_tf_rootmlp_s0` | 0.122 | 1.019 | 0.604 | 0.234 | 0.122 | 2.101 |
| slot `e28_tf_prefixfirst_s0` | 0.178 | 1.019 | 0.535 | 0.233 | 0.121 | 2.085 |
| slot `e28_tf_prefixfirst_mlp_s0` | 0.179 | 1.026 | 0.548 | 0.231 | 0.116 | 2.101 |

## other MORPH, not in memory (31,530 words, 319,134 chars)

| Model | prefix | root | pattern letter | pattern mark | suffix | boundary | total |
|---|---|---|---|---|---|---|---|
| char `e6_char_s0` | 0.171 | 0.853 | 0.235 | 0.170 | 0.191 | 0.040 | 1.660 |

| Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| slot `e24_tf_sufspell_aux03_s0` | 0.153 | 0.914 | 0.426 | 0.257 | 0.117 | 1.868 |
| slot `e27_tf_rootmlp_s0` | 0.154 | 0.913 | 0.424 | 0.253 | 0.117 | 1.861 |
| slot `e28_tf_prefixfirst_s0` | 0.201 | 0.902 | 0.380 | 0.252 | 0.115 | 1.851 |
| slot `e28_tf_prefixfirst_mlp_s0` | 0.202 | 0.889 | 0.381 | 0.253 | 0.111 | 1.836 |
