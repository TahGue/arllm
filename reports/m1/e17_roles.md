# E17: held-out pairs, cost by character role, root first and the pattern spelled (val)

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
| slot `e6_gru_s0` | 0.125 | 1.165 | 0.666 | 0.273 | 0.080 | 2.309 |
| slot `e12_gru_split_s0` | 0.125 | 1.103 | 0.668 | 0.277 | 0.082 | 2.255 |
| slot `e7_gru_rootfirst_s0` | 0.123 | 1.011 | 0.792 | 0.273 | 0.080 | 2.279 |
| slot `e17_gru_patspell_s0` | 0.123 | 1.013 | 0.643 | 0.273 | 0.079 | 2.131 |

## other MORPH, not in memory (31,530 words, 319,134 chars)

| Model | prefix | root | pattern letter | pattern mark | suffix | boundary | total |
|---|---|---|---|---|---|---|---|
| char `e6_char_s0` | 0.171 | 0.853 | 0.235 | 0.170 | 0.191 | 0.040 | 1.660 |

| Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| slot `e6_gru_s0` | 0.154 | 0.659 | 0.669 | 0.278 | 0.081 | 1.840 |
| slot `e12_gru_split_s0` | 0.156 | 0.644 | 0.672 | 0.281 | 0.081 | 1.835 |
| slot `e7_gru_rootfirst_s0` | 0.153 | 0.916 | 0.411 | 0.280 | 0.081 | 1.842 |
| slot `e17_gru_patspell_s0` | 0.153 | 0.919 | 0.413 | 0.281 | 0.081 | 1.848 |
