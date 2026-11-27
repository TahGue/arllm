# CAMeL Tools on the QAC gold sample

- Analyzer: CAMeL Tools 1.6.0, `morphology-db-msa-r13`, MLE disambiguator `disambig-mle-calima-msa-r13`, each word disambiguated in its verse.
- Gold: 1,000 QAC v0.4 words (seed 0), 643 with a root, 357 without.
- Input: Uthmani form converted to undiacritized Imla'i with the **v0 converter** (`arllm.normalize.uthmani`). Conversion errors count against the analyzer here.

| Metric | Value |
|---|---|
| Root, top analysis (`#` matches any weak/hamza radical) | **90.0%** |
| Top roots containing `#` (weak radical not identified) | 46.0% |
| Root, top analysis (weak letters merged) | 90.0% |
| Root in any analysis (upper bound for a better disambiguator) | 95.5% |
| Root in any analysis (weak letters merged) | 95.5% |
| Words without a root where CAMeL also gives none | 95.5% |
| Lemma, top analysis (undiacritized) | 79.0% |
| Words with no analysis at all | 1.9% |
| Speed (analyze + disambiguate, verse context) | 1,587 words/s |

Outcomes: ok 579, no_root_ok 341, wrong_root 40, no_analysis 16, no_root_but_predicted 16, root_missing 8

Wrong or missing root by QAC part of speech: V 32, N 18, PN 4, ADJ 2

Pattern accuracy is not measured: QAC has no pattern (wazn) tags.

Scoring notes: CAMeL writes `#` for any weak or hamza radical, so it never says which of و/ي/ء a root has; `#` is scored as matching any of them. Function words (CAMeL POS outside nouns, adjectives and verbs) count as 'no root', as in QAC.
