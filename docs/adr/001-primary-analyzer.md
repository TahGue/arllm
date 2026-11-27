# ADR-001: Primary morphological analyzer

- **Status:** proposed
- **Date:** 2026-11-27
- **Plan reference:** MEGA_PLAN P0.1.4, open decision D2

## Context
Phase 0 needs a starting analyzer that returns root, pattern, affixes and features for each
word. We add our own rules on top; the analyzer only has to be a good first guess. It must be
scored against the Quranic Arabic Corpus gold tags.

## Options
1. **CAMeL Tools** — actively maintained Python package, analyzer + diacritizer + disambiguator.
   Check the separate license of its morphology database.
2. **AlKhalil Morpho Sys** — strong root/pattern output, Java; harder to integrate.
3. **Own analyzer from scratch** — full control, but months of work before the first number.

## Evaluation (to fill in, week 1)
Run each candidate on the same 1,000 QAC words (`scripts/qac_sample.py`):

Gold sample: `data/interim/qac_sample_1000.tsv` (seed 0, 1,000 words from 91 chapters, 643
with a root). Not committed: it is an extract of QAC, which forbids changed copies.

Scoring rules to apply before filling the table:
- **Script.** QAC forms are Uthmani (e.g. ٱلْكِتَٰبُ with alif wasla and dagger alif). Analyzers
  expect Imla'i, so convert first (ADR-002 mapping table) and also score on undiacritized input.
- **Hamza in roots.** QAC writes a hamza root letter as alif (ءَامَنَ → root `Amn` = امن).
  Map all hamza forms (ء أ إ ؤ ئ ا) to one symbol in both gold and predicted roots.
- **Weak radicals.** QAC roots use و/ي as the base letter (بسم → `smw`); check how each
  analyzer writes weak roots and map consistently.
- **Words without a root** (357 of 1,000: particles, pronouns, some proper nouns): score
  separately as "correctly says no root".

| Analyzer | Root acc. | Pattern acc. | Words/s | License OK? |
|---|---|---|---|---|
| CAMeL Tools | | | | |
| AlKhalil | | | | |

## Decision
Pending the table above. Default if no clear winner: CAMeL Tools.

## Consequences
Our tag schema (`arllm.morph`) is independent of the chosen analyzer, so it can be swapped.
