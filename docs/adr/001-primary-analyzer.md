# ADR-001: Primary morphological analyzer

- **Status:** proposed
- **Date:** 2026-11-27
- **Plan reference:** MEGA_PLAN P0.1.4, open decision D2

## Context
Phase 0 needs a starting analyzer that returns root, pattern, affixes and features for each
word. We add our own rules on top; the analyzer only has to be a good first guess. It must be
scored against the Quranic Arabic Corpus gold tags.

## Options
(Licenses researched 2026-11-27; details and caveats in `data/licenses.yaml`.)

| Option | Code license | Data license | Root | Pattern | Integration | Risk |
|---|---|---|---|---|---|---|
| **CAMeL Tools 1.6.0** + `morphology-db-msa-r13` | MIT | GPL v2 | yes (`root`) | yes (`pattern`) | Python; needs Rust; known kenlm build issue | Install on Windows / Py 3.13 untested |
| **AlKhalil Morpho Sys 2** (official JAR) | not stated | not stated | yes (derived words only) | yes (lemma and stem patterns) | Java; local JAR or REST API | License unknown until the zip is read |
| **farahidi** (Python port of AlKhalil 2) | GPL-3.0+ | GPL-3.0 (port author's claim) | yes | yes | `pip install`, pure Python | New, tiny project; review code before use |
| **Own analyzer** | ours | ours | — | — | — | Months before a first number |

Notes:
- Avoid `morphology-db-msa-s31`: it is LDC-licensed (needs a paid SAMA 3.1 licence).
- With GPL data, running the analyzer and training on its outputs is fine; copying its tables
  into our repo (e.g. its pattern list) makes that file GPL. Keep our own pattern inventory
  derived from QAC + our own rules (MEGA_PLAN P0.3.3), not copied from an analyzer DB.
- AlKhalil's public REST API must not receive QAC or Tashkeela text; run locally only.

**Recommended order:** install CAMeL Tools first (clear licenses, maintained, root + pattern
keys). Then AlKhalil via the official JAR once its license is found. Use farahidi only after a
code review, and cross-check it against the JAR on the gold sample.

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
