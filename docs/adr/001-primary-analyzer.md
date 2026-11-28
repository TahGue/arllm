# ADR-001: Primary morphological analyzer

- **Status:** accepted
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

| Analyzer | Root acc. (top) | Root in any analysis | No-root agreement | Lemma (top) | Words/s | License OK? |
|---|---|---|---|---|---|---|
| CAMeL Tools 1.6.0, msa-r13 + MLE | **90.0%** | 95.5% | 95.5% | 79.0% | ~1,600 (with disambiguation) | Yes (MIT + GPL v2), verified |
| AlKhalil 2 (priority ranking only) | 69.7% | **98.1%** | 26.3% | 63.4% | n/a (JVM batch) | Yes (GPL v3), verified |
| **Hybrid: AlKhalil roots, CAMeL in-context choice** | **87.1%** | 98.1% | 96.4% | 84.4% | both | both |

Exact-letter roots (no `#` wildcard), tuning sample (seed 0) / unseen dev sample (seed 1):

| Method | Seed 0 | Seed 1 (unseen) |
|---|---|---|
| CAMeL + `arllm.morph.weak_radicals` | 85.2% | 87.6% |
| AlKhalil alone (highest priority) | 69.7% | 69.9% |
| **Hybrid** | **87.1%** | **88.5%** |
| AlKhalil, right root anywhere in its analyses (ceiling) | 98.1% | 97.9% |

Reports: `reports/analyzer_scores/alkhalil2.md`, `alkhalil2_dev.md`, `camel_msa_r13.md`,
`camel_msa_r13_dev.md`. CAMeL rows above were rerun after the converter fixes below (lemma
79.0% → 84.4%).

What the AlKhalil run taught us:
- **AlKhalil has the right answer almost always (98%) but cannot choose it.** It has no
  in-context disambiguation; its `priority` only ranks verbs (nouns all get 0), and it offers
  rooted readings for function words (مَنّ for من), so alone it scores 70%.
- **The hybrid** keeps the AlKhalil analyses that agree with CAMeL on "has a root", then the
  one whose lemma matches CAMeL's in-context lemma. It beats CAMeL with resolved `#` by about
  1–2 points and gives real radicals and traditional فعل patterns (يَفْعُلُ، مُفْعَل) directly.
- **The 95% gate is a selection problem**, not a coverage problem: a trained chooser over
  AlKhalil's candidates (features: CAMeL's choice, context, priority) has a 98% ceiling.
- **Convention mapping:** AlKhalil gives الله (اسم الجلالة) no root; QAC gives اله. Mapped
  explicitly in `scripts/score_alkhalil.py`. 27 of 1,000 sample words are الله.
- **Converter fixes found through AlKhalil** (it is strict about spelling where CAMeL is
  lenient): the Uthmani madd sign is not hamza (جَزَآءُ → جزاء, وَمَآ → وما), and Uthmani
  writes ي without dots (فِى → في, شَىْء → شيء). AlKhalil no-analysis fell 6.7% → 0.8%.

## Learned chooser (2026-11-27)
`arllm.morph.chooser`: logistic regression scoring each AlKhalil candidate, with features
from the candidate (priority, rank, POS, has-root), agreement with CAMeL's in-context
analysis (lemma, resolved root, root/no-root, POS), and training statistics (root frequency;
optionally per-token root memory). Trained on the 49,139 QAC words in verses that contain no
evaluation word (`scripts/train_chooser.py`, 30 s). Full table: `reports/analyzer_scores/chooser.md`.

| Exact-letter roots (words with a gold root) | Seed 0 (tuning) | Seed 1 (unseen) |
|---|---|---|
| CAMeL, `#` resolved | 85.2% | 87.6% |
| Rule hybrid | 87.1% | 88.5% |
| **Chooser, no token memory** | **93.9%** | **95.0%** |
| Chooser, with token memory | 96.6% | 96.5% |
| Ceiling (a correct candidate exists) | 98.1% | 97.9% |

All words (rooted + rootless) right, seed 1: chooser without memory 95.7%, with memory 96.8%.

Caveats:
- **Training and evaluation are both Quranic text.** Held-out verses avoid direct leakage,
  but style and vocabulary are shared. There is no gold for Tashkeela, so accuracy on
  classical prose and MSA is unmeasured; a small hand-checked Tashkeela sample is needed.
- **The analyzer is context-free (found 2026-11-28).** CAMeL's `MLEDisambiguator` gives
  the same top analysis for a word alone as in its sentence, and the chooser's other
  features come from AlKhalil, so the whole analyzer is a function of the undiacritized word.
  "In-context" above means "per word". This lets `scripts/build_slots.py` cache roots per
  word. The design doc's latent-analysis model (docs/design/slot-network.md §2.4) is the
  path to real in-context choice.
- **Token memory** mostly re-applies the root a form had elsewhere in the Quran. Report the
  no-memory figure as the analyzer's quality; use memory only when analyzing the Quran itself.
- Seed 0 (93.9%) is just under the 95% gate, seed 1 (95.0%) just meets it: the gate is met
  only at the margin.

## Decision
**Accepted (2026-11-27):** the Phase 0 analyzer is AlKhalil Morpho Sys 2 for candidates
(real radicals, traditional patterns) + CAMeL Tools for in-context features + the learned
chooser (without token memory by default). CAMeL with `arllm.morph.weak_radicals` stays as the
fallback for the ~1% of words AlKhalil cannot analyze.

Full report: `reports/analyzer_scores/camel_msa_r13.md` (2026-11-27, `scripts/score_camel.py`,
v0 Uthmani→Imla'i converter). Pattern accuracy cannot be scored: QAC has no pattern tags.

What the CAMeL run taught us:
- **CAMeL never names weak radicals.** It writes `#` for any of و/ي/ء, which is the case for
  46% of its roots on this sample. Our generator needs the real radicals.
  **Recovered** by `arllm.morph.weak_radicals`: it aligns the root against every vowelled
  stem of the same lemma in CAMeL's database, reads the letter in each `#` slot, weights it by
  i'lal reliability (consonantal و/ي and hamza strong; ī after kasra, ي with shadda and hamza
  after alif weak or none), and lets a lemma without strong evidence take its root's majority.

  | Sample | Root (top), `#` as wildcard | Root (top), exact letters | Any analysis, exact |
  |---|---|---|---|
  | Tuning (seed 0, rules were fitted on its errors) | 90.0% | 85.2% | 90.8% |
  | **Dev (seed 1, unseen)** | 91.5% | **87.6%** | 92.2% |

  About 90% of `#` roots are resolved to the right letter. Remaining errors are mostly
  و vs ي in roots where both readings exist or where QAC and CAMeL follow different
  conventions (رضو vs رضي, حيي vs حيو), plus الله (QAC root اله). A pattern-digit-based
  first version was dropped: CAMeL's pattern digits are sometimes misaligned (مُؤْمِن is
  stored as `2ُؤْمِ3`). Future tuning should use a third, untouched sample.
- **Function words get pseudo-roots** (من → م.ن). Use CAMeL's POS to decide "no root".
- **Classical gaps:** the MSA database has no analysis for some Quranic/classical forms
  (plural imperatives like اسجدوا, energetic لنؤمنن, interrogative أفحسبتم, apocopated يك,
  مُبَدِّل, الوثقى). About 2% of words. These are candidates for our own rules (P0.3.5).
- **Disambiguation costs about 5 points:** 90.0% top vs 95.5% any. An in-context model trained
  on Tashkeela could close part of that gap.
- **The 95% gate** (MEGA_PLAN P0.8) is not met by CAMeL alone; the 95.5% "any analysis" ceiling
  says it is reachable with better choice among analyses plus rules for the classical gaps.

## Decision
Pending the table above. Default if no clear winner: CAMeL Tools.

## Consequences
Our tag schema (`arllm.morph`) is independent of the chosen analyzer, so it can be swapped.
