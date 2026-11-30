# E27: cost by character role, root heads under root-first order (val)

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
| slot `e27_tf_rootsplit_s0` | 0.123 | 1.004 | 0.610 | 0.235 | 0.121 | 2.094 |
| slot `e27_tf_rootmlp_s0` | 0.122 | 1.019 | 0.604 | 0.234 | 0.122 | 2.101 |

## other MORPH, not in memory (31,530 words, 319,134 chars)

| Model | prefix | root | pattern letter | pattern mark | suffix | boundary | total |
|---|---|---|---|---|---|---|---|
| char `e6_char_s0` | 0.171 | 0.853 | 0.235 | 0.170 | 0.191 | 0.040 | 1.660 |

| Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| slot `e24_tf_sufspell_aux03_s0` | 0.153 | 0.914 | 0.426 | 0.257 | 0.117 | 1.868 |
| slot `e27_tf_rootsplit_s0` | 0.156 | 0.906 | 0.428 | 0.259 | 0.116 | 1.865 |
| slot `e27_tf_rootmlp_s0` | 0.154 | 0.913 | 0.424 | 0.253 | 0.117 | 1.861 |
