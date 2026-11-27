# CAMeL Tools on the QAC gold sample (qac_sample_dev_seed1.tsv)

- Analyzer: CAMeL Tools 1.6.0, `morphology-db-msa-r13`, MLE disambiguator `disambig-mle-calima-msa-r13`, each word disambiguated in its verse.
- Gold: 1,000 QAC v0.4 words (seed 0), 655 with a root, 345 without.
- Input: Uthmani form converted to undiacritized Imla'i with the **v0 converter** (`arllm.normalize.uthmani`). Conversion errors count against the analyzer here.

| Metric | Value |
|---|---|
| Root, top analysis (`#` matches any weak/hamza radical) | **91.5%** |
| Top roots containing `#` (weak radical not identified) | 45.2% |
| Root, top analysis (weak letters merged) | 91.5% |
| Root in any analysis (upper bound for a better disambiguator) | 95.7% |
| Root in any analysis (weak letters merged) | 95.7% |
| **Root, top analysis, exact letters (`#` resolved, ADR-001)** | **87.6%** |
| Root in any analysis, exact letters | 92.2% |
| Top roots still containing `#` after resolution | 1 of 307 |
| Words without a root where CAMeL also gives none | 95.4% |
| Lemma, top analysis (undiacritized) | 84.5% |
| Words with no analysis at all | 2.3% |
| Speed (analyze + disambiguate, verse context) | 1,710 words/s |

Outcomes: ok 599, no_root_ok 329, wrong_root 28, no_analysis 20, no_root_but_predicted 16, root_missing 8

Right with `#` but wrong after resolution: weak_letter_only 25. Weak-radical table built from 8,516 (root, lemma) pairs in 0.2 s (`arllm.morph.weak_radicals`).

Wrong or missing root by QAC part of speech: N 27, V 19, T 1, PN 1

Pattern accuracy is not measured: QAC has no pattern (wazn) tags.

Scoring notes: CAMeL writes `#` for any weak or hamza radical, so it never says which of و/ي/ء a root has; `#` is scored as matching any of them. Function words (CAMeL POS outside nouns, adjectives and verbs) count as 'no root', as in QAC.
