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

| Analyzer | Root acc. | Pattern acc. | Words/s | License OK? |
|---|---|---|---|---|
| CAMeL Tools | | | | |
| AlKhalil | | | | |

## Decision
Pending the table above. Default if no clear winner: CAMeL Tools.

## Consequences
Our tag schema (`arllm.morph`) is independent of the chosen analyzer, so it can be swapped.
