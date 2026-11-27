# AlKhalil Morpho Sys 2 on the QAC gold sample (qac_sample_dev_seed1.tsv)

- Analyzer: official AlKhalil Morpho Sys 2 source (2024-02-03), run locally through `scripts/alkhalil/AlKhalilBatch.java`.
- Gold: 1000 QAC v0.4 words, 655 with a root, 345 without. Input: v0 Uthmani→Imla'i converter, undiacritized.
- AlKhalil writes every radical (no `#`), so all root scores are exact-letter scores.
- Convention mapping: AlKhalil's اسم الجلالة (no root) is scored as root اله, as QAC tags it.
- **hybrid** = among AlKhalil analyses that agree with CAMeL's in-context choice on whether the word has a root, the one whose lemma matches CAMeL's lemma (880 of 1000 words), else the highest priority.

| Metric | AlKhalil (priority) | Hybrid (CAMeL context) |
|---|---|---|
| **Root, top analysis, exact letters** | **69.9%** | **88.5%** |
| Root, top analysis (weak letters merged) | 76.2% | 92.8% |
| Root in any analysis, exact letters | 97.9% | 97.9% |
| Words without a root where AlKhalil also gives none | 27.5% | 95.9% |
| Lemma, top analysis (undiacritized) | 63.6% | 84.2% |
| Words with no analysis at all | 0.8% | 0.8% |

Analyses per word: median 9, max 120. (732 distinct tokens analyzed in 1.2 s; too few to measure speed.)

Outcomes (priority): ok 458, no_root_but_predicted 250, no_root_ok 95, wrong_root 85, root_missing 65, weak_letter_only 41, no_analysis 6

Outcomes (hybrid): ok 580, no_root_ok 331, wrong_root 34, weak_letter_only 28, no_root_but_predicted 14, root_missing 7, no_analysis 6
