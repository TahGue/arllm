# Learned chooser over AlKhalil candidates

- Training: 49,139 QAC words from verses containing no evaluation word (28,290 words held out). Fit time 29.8 s for both models.
- Each cell: **root, exact letters** (words with a gold root) | no-root agreement (words without) | **all words right**.
- *ceiling* = a correct candidate exists among AlKhalil's analyses.
- *token memory* = how often the same input form had this root in training verses. It helps on repeated Quranic text and should be read as an upper estimate for new text.

| Method | seed 0 (tuning): root / no-root / all | seed 1 (unseen): root / no-root / all |
|---|---|---|
| CAMeL, `#` resolved | 85.2% | 96.4% | 89.2% | 87.6% | 95.4% | 90.3% |
| AlKhalil priority | 69.5% | 26.3% | 54.1% | 70.1% | 27.5% | 55.4% |
| rule hybrid | 87.1% | 96.4% | 90.4% | 88.5% | 95.7% | 91.0% |
| **chooser (with token memory)** | 96.6% | 97.8% | 97.0% | 96.5% | 97.4% | 96.8% |
| **chooser (no token memory)** | 93.9% | 96.9% | 95.0% | 95.0% | 97.1% | 95.7% |
| ceiling | 98.1% | 100.0% | 98.8% | 97.9% | 100.0% | 98.6% |

## Weights

- chooser (with token memory): `token_mem` +9.168, `token_mem_seen` -5.509, `camel_unanalyzable` +4.113, `no_root` -3.132, `pos_proper` -2.591, `root_eq_camel_top_lenient` +1.588, `root_eq_camel_top` +1.165, `root_in_camel_any` +1.154, `agree_rooted` +0.892, `lemma_in_camel_any` +0.793, `priority` +0.784, `root_prior` +0.737, `pos_verb` -0.734, `pos_other` +0.565, `pos_tool` +0.509, `log_n` -0.429, `is_max_priority` +0.427, `pos_noun` -0.377, `lemma_eq_camel_top` -0.204, `rank_frac` -0.127, `pos_match` -0.127
- chooser (no token memory): `camel_unanalyzable` +7.717, `no_root` -3.442, `pos_proper` -3.181, `agree_rooted` +3.015, `root_eq_camel_top_lenient` +2.288, `pos_verb` -2.259, `root_in_camel_any` +1.736, `pos_noun` -1.719, `pos_other` +1.262, `root_eq_camel_top` +1.199, `root_prior` +1.098, `priority` +0.941, `is_max_priority` +0.563, `lemma_in_camel_any` +0.441, `log_n` -0.407, `pos_match` +0.248, `lemma_eq_camel_top` -0.124, `pos_tool` -0.049, `rank_frac` +0.002, `token_mem` +0.0, `token_mem_seen` +0.0
