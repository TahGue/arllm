# AlKhalil Morpho Sys 2 on the QAC gold sample (qac_sample_1000.tsv)

- Analyzer: official AlKhalil Morpho Sys 2 source (2024-02-03), run locally through `scripts/alkhalil/AlKhalilBatch.java`.
- Gold: 1000 QAC v0.4 words, 643 with a root, 357 without. Input: v0 Uthmani→Imla'i converter, undiacritized.
- AlKhalil writes every radical (no `#`), so all root scores are exact-letter scores.
- Convention mapping: AlKhalil's اسم الجلالة (no root) is scored as root اله, as QAC tags it.
- **hybrid** = among AlKhalil analyses that agree with CAMeL's in-context choice on whether the word has a root, the one whose lemma matches CAMeL's lemma (891 of 1000 words), else the highest priority.

| Metric | AlKhalil (priority) | Hybrid (CAMeL context) |
|---|---|---|
| **Root, top analysis, exact letters** | **69.7%** | **87.1%** |
| Root, top analysis (weak letters merged) | 76.2% | 92.4% |
| Root in any analysis, exact letters | 98.1% | 98.1% |
| Words without a root where AlKhalil also gives none | 26.3% | 96.4% |
| Lemma, top analysis (undiacritized) | 63.4% | 84.4% |
| Words with no analysis at all | 0.8% | 0.8% |

Analyses per word: median 10, max 134. (739 distinct tokens analyzed in 1.1 s; too few to measure speed.)

Outcomes (priority): ok 448, no_root_but_predicted 263, no_root_ok 94, wrong_root 89, root_missing 61, weak_letter_only 42, no_analysis 3

Outcomes (hybrid): ok 560, no_root_ok 344, wrong_root 40, weak_letter_only 34, no_root_but_predicted 13, root_missing 6, no_analysis 3
