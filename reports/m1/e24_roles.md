# E24: cost by character role, spelled suffix head (val)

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
| slot `e17_gru_patspell_s0` | 0.123 | 1.013 | 0.643 | 0.273 | 0.079 | 2.131 |
| slot `e24_gru_sufspell_s0` | 0.124 | 1.008 | 0.641 | 0.234 | 0.081 | 2.087 |
| slot `e21_tf_patspell_aux03_s0` | 0.121 | 1.028 | 0.611 | 0.275 | 0.124 | 2.160 |
| slot `e24_tf_sufspell_aux03_s0` | 0.123 | 1.021 | 0.613 | 0.237 | 0.121 | 2.115 |

## other MORPH, not in memory (31,530 words, 319,134 chars)

| Model | prefix | root | pattern letter | pattern mark | suffix | boundary | total |
|---|---|---|---|---|---|---|---|
| char `e6_char_s0` | 0.171 | 0.853 | 0.235 | 0.170 | 0.191 | 0.040 | 1.660 |

| Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| slot `e17_gru_patspell_s0` | 0.153 | 0.919 | 0.413 | 0.281 | 0.081 | 1.848 |
| slot `e24_gru_sufspell_s0` | 0.155 | 0.918 | 0.412 | 0.250 | 0.082 | 1.817 |
| slot `e21_tf_patspell_aux03_s0` | 0.153 | 0.915 | 0.423 | 0.285 | 0.120 | 1.896 |
| slot `e24_tf_sufspell_aux03_s0` | 0.153 | 0.914 | 0.426 | 0.257 | 0.117 | 1.868 |
