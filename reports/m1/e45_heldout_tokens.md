# Tokens of the subword models on held-out pairs (val)

Bits per character of the group's words, split into the bits of each word's first token and of its later tokens. The same words for every run.

## held-out pairs (8,711 words)

| Run | tokens per word | one-token words | first token | later tokens | sum | bits per later token |
|---|---|---|---|---|---|---|
| `e44_bpe32k_heldout_s0` | 2.59 | 0.0% | 1.246 | 1.318 | 2.564 | 8.03 |
| `e44_morphbpe32k_heldout_s0` | 3.10 | 0.3% | 1.088 | 1.653 | 2.740 | 7.60 |
| `e42_bpe32k_s0` | 1.93 | 35.0% | 1.051 | 0.349 | 1.400 | 3.65 |
| `e42_morphbpe32k_s0` | 2.47 | 9.0% | 0.871 | 0.494 | 1.365 | 3.25 |

## other MORPH, not in memory (31,854 words)

| Run | tokens per word | one-token words | first token | later tokens | sum | bits per later token |
|---|---|---|---|---|---|---|
| `e44_bpe32k_heldout_s0` | 2.59 | 0.2% | 1.100 | 0.754 | 1.854 | 4.81 |
| `e44_morphbpe32k_heldout_s0` | 2.85 | 1.6% | 0.920 | 0.909 | 1.830 | 5.01 |
| `e42_bpe32k_s0` | 2.60 | 0.2% | 1.086 | 0.762 | 1.848 | 4.85 |
| `e42_morphbpe32k_s0` | 2.86 | 1.4% | 0.906 | 0.911 | 1.816 | 4.97 |

## all words (233,730 words)

| Run | tokens per word | one-token words | first token | later tokens | sum | bits per later token |
|---|---|---|---|---|---|---|
| `e44_bpe32k_heldout_s0` | 1.35 | 77.2% | 1.053 | 0.284 | 1.336 | 5.27 |
| `e44_morphbpe32k_heldout_s0` | 1.77 | 52.2% | 0.906 | 0.422 | 1.328 | 3.56 |
| `e42_bpe32k_s0` | 1.33 | 77.9% | 1.029 | 0.232 | 1.262 | 4.54 |
| `e42_morphbpe32k_s0` | 1.75 | 52.5% | 0.878 | 0.357 | 1.235 | 3.10 |

## Held-out pairs by number of tokens

Share of the held-out words, and bits per character of those words.

| Run | 1 token | 2 tokens | 3 tokens | 4 or more |
|---|---|---|---|---|
| `e44_bpe32k_heldout_s0` | 0.0%: 2.991 | 47.7%: 2.720 | 46.0%: 2.450 | 6.3%: 2.427 |
| `e44_morphbpe32k_heldout_s0` | 0.3%: 4.054 | 19.8%: 3.531 | 52.4%: 2.767 | 27.6%: 2.406 |
| `e42_bpe32k_s0` | 35.0%: 1.101 | 40.7%: 1.487 | 21.1%: 1.585 | 3.1%: 1.749 |
| `e42_morphbpe32k_s0` | 9.0%: 2.115 | 43.9%: 1.451 | 38.8%: 1.209 | 8.4%: 1.428 |

## Tokens of the held-out words by place in the word

Tokens per word, then bits per character of the held-out words spent on them. A token is in the stem if all its characters are; `prefix + stem` crosses that boundary.

| Run | in prefix | prefix + stem | in stem | stem + suffix | in suffix | prefix + stem + suffix |
|---|---|---|---|---|---|---|
| `e44_bpe32k_heldout_s0` | 0.05: 0.044 | 0.42: 0.541 | 1.19: 1.187 | 0.82: 0.724 | 0.12: 0.066 | 0.00: 0.001 |
| `e44_morphbpe32k_heldout_s0` | 0.26: 0.136 | 0.22: 0.240 | 1.74: 1.948 | 0.18: 0.154 | 0.70: 0.261 | 0.00: 0.001 |
| `e42_bpe32k_s0` | 0.04: 0.031 | 0.31: 0.335 | 0.65: 0.532 | 0.71: 0.353 | 0.10: 0.032 | 0.12: 0.118 |
| `e42_morphbpe32k_s0` | 0.32: 0.142 | 0.16: 0.141 | 1.12: 0.944 | 0.12: 0.030 | 0.76: 0.107 | 0.00: 0.001 |
