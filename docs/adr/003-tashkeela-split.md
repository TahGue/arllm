# ADR-003: Tashkeela document-level split

- **Status:** accepted
- **Date:** 2026-11-27
- **Plan reference:** MEGA_PLAN P1.1.2, §2.5

## Context
Tashkeela v0.3 has ~390 documents of very uneven size: classical books from a few thousand
to millions of words, and many small MSA web pages. A split by line would leak a book's
style and repeated passages into the test set. A plain hash split by document would give
held-out sets whose size depends on whether a huge book happened to land in them.

## Decision
`arllm.data.tashkeela.assign_splits`:
- Splits whole documents, never lines.
- Works separately for the classical and MSA parts, so both are represented in val and test.
- Orders documents by `sha256("tashkeela-v0.3:" + doc_id)` and fills test, then val, up to
  5% of the part's words each. A document is only held out if it fits within 1.5× the
  target, so a huge book always goes to train.
- The result is committed as `configs/splits/tashkeela_v0.3.json` (file names and counts only).

## Consequences
- Reproducible on any machine with the same zip (checksum in the local manifest).
- **Contamination warning:** the Fadel et al. (2019) diacritization benchmark is built from
  Tashkeela lines, so its test lines may sit inside our *train* documents. Before reporting
  DER on that benchmark, remove its val/test lines from our training data (exact and
  near-duplicate match). Tracked as a Phase 1 task.
- Changing the salt or fractions creates a new split; never edit the committed one in place.
