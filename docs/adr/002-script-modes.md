# ADR-002: Uthmani and Imla'i script modes

- **Status:** accepted (mapping table still to be built)
- **Date:** 2026-11-27
- **Plan reference:** MEGA_PLAN §2.6, P0.2.3

## Context
The Quranic Arabic Corpus is written in Uthmani orthography (dagger alif, small waw/ya,
special hamza seats, Quranic annotation marks). Training text is in modern Imla'i spelling.
A single normalizer would either corrupt the Quran or fail on modern text.

## Decision
`arllm.normalize.normalize(text, mode=...)` has two modes:

- `uthmani` — lossless: only Unicode NFC, tatweel removal and diacritic ordering. Quranic
  marks are kept. Used for gold morphology evaluation.
- `imlai` — the training/evaluation string form (MEGA_PLAN §2.5). Additionally:
  - removes Quranic annotation marks U+06D6–U+06ED, **except** small waw (U+06E5) and small
    ya (U+06E6), which are kept until the mapping table decides how to write them;
  - maps alif wasla (ٱ, U+0671) to plain alif (ا);
  - maps Persian/Urdu look-alike letters (ی U+06CC, ک U+06A9) to Arabic ي and ك;
  - will apply the Uthmani → Imla'i mapping table once it exists.

Both modes keep the dagger alif (U+0670), which is also used in Imla'i (هٰذا).

## Diacritic order
The canonical order is Unicode's own canonical ordering (what NFC produces): e.g. fatha
(ccc 30) comes before shadda (ccc 33). The plan said "shadda before vowel"; we use the Unicode
order instead because any NFC step in another tool would reorder marks anyway, which would
break idempotence and round-trip tests. Renderers display both orders identically.

## Still to do
- Build the mapping table (dagger alif → alif where Imla'i writes one, alif wasla → alif, etc.).
  Each entry needs a test case. Many mappings are word-specific (e.g. الرحمن keeps no alif in
  Imla'i), so this is a table plus an exception list, not one rule.

## Consequences
Round-trip gates are reported separately per mode.
