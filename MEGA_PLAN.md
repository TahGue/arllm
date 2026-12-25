# Arabic Phonetic LLM from Scratch — Mega Plan

*Version 1.0 · 27 Nov 2026 · Owner: Tahar Guemir*
*This expands the original project plan into workstreams, tasks, specs, experiments, schedules and decision points. Task IDs (e.g. `P0.3.2`) can become issues one-for-one.*

> **Status note, 5 Dec 2026.** The plan below is unchanged from version 1.0. What has happened since:
>
> - **The order changed.** A Phase 1 prototype (M1) was started in week 1, before the Phase 0 gate and without the generator. It cuts each written word around its root letters instead (ADR-005). Phase 0 is unfinished: the generator, the phonetic converter and the rhythm tagger are not started.
> - **Where each gate stands** is in the README's Status section, line by line.
> - **Two assumptions of this plan do not hold on the data so far.** (1) Density: a 32k BPE needs 1.21 tokens per word on Tashkeela (1.33 on val), so one position per word is 1.2 to 1.3 times fewer positions, not 2.5 times (§1 goal 1, P1.6). (2) The baseline: a char-level model with the same backbone beats every BPE and MorphBPE run and is level with the slot model, so 32k BPE is the weaker of the two baselines (§2.9, P1.2). Both are open decisions D7 and D8 in §14.
> - **The slot design has moved** from the one in §2.1 and §3.4: the best model writes the pattern and the suffix letter by letter and chooses only the prefix and the root from tables (ADR-005).
> - **Added 25 Dec 2026 (E52).** BPE gets better as its vocabulary shrinks: 1.210 at 1k tokens against 1.260 at 32k, with the same backbone and 2.5 tokens per word. So the 32k vocabulary this plan names is not the strongest BPE on this text. Against BPE 1k the slot model has 0.39 of the positions and is 0.008 ahead at equal FLOPs; BPE 1k with a backbone at the slot model's parameter count scores 1.175, 0.027 ahead of it, at 2.8 times the FLOPs. With the same backbone the slot model scores 1.185, 0.010 behind BPE 1k (E53). This bears on D7 and D8, which stay open.

---

## 0. How to read this plan

| Section | What it gives you |
|---|---|
| 1. North star | What "done" means, in measurable terms |
| 2. Design corrections | Gaps found in v0 of the plan that must be fixed before coding |
| 3. System spec | Token format, model architecture, loss, generator — the contracts |
| 4. Repository and engineering | Folder layout, tooling, testing, data versioning |
| 5–9. Phases 0–4 | Every task, deliverable and gate |
| 10. Cross-cutting tracks | Evaluation, data governance, infra, docs/research output |
| 11. Timeline | Week-by-week schedule for ~12 months |
| 12. Budget | Compute and money per phase, with the arithmetic |
| 13. Risk register | Expanded, with owners and triggers |
| 14. Decision log and open decisions | What is decided, what still needs you |
| 15. First 30 days | The concrete checklist to start Monday |

---

## 1. North star

**Goal:** an Arabic-first decoder LM whose unit is the *word slot*, factored into root + pattern + affixes (+ sound fallback + word memory), with spelling, vowelling and pronunciation handled by deterministic rules.

**Success at the end of the project (v1):**

1. **Density:** ≥ 2.5× fewer sequence positions than a 32k BPE on the same diacritized text.
2. **Quality:** bits-per-character (BPC) ≤ BPE baseline at equal parameters and equal training FLOPs.
3. **Generalization:** ≥ +15 points over BPE on held-out root×pattern words and broken-plural generation.
4. **Diacritization:** diacritic error rate (DER) competitive with open diacritizers on the standard Tashkeela test split, *as a side effect of the LM*.
5. **Usefulness:** a 1B instruction-tuned model that writes fluent, correctly vowelized Fusha and is competitive with open Arabic models of similar size on ArabicMMLU-class benchmarks.
6. **Openness:** tokenizer, rule engine, eval suite and model released under clear licenses, with a technical report.

**Non-goals for v1:** dialects as a primary target, speech output (TTS), models > 1B, multilingual capability beyond basic loanword handling.

---

## 2. Design corrections (fix before writing code)

These are issues in the v0 plan that would silently break experiments. Each one becomes a design task in Phase 0.

### 2.1 Summed input embeddings are fine; independent output heads are not
`e_word = e_root + e_pattern + ...` is a good input. But predicting root, pattern, prefix and suffix with *independent* heads lets the model pick a root from one word and a pattern from another, producing invalid combinations, and it makes probabilities wrong.
**Fix:** autoregressive factorization *inside the slot*:

```
P(word) = P(route) · P(pattern | route, h) · P(root | pattern, h) · P(prefix | root, pattern, h) · P(suffix | …, h)
```

Implemented as a tiny sequential decoder (or chained heads with teacher-forced conditioning) on top of the transformer hidden state `h`. Cost is negligible next to the main model.

### 2.2 Each word needs exactly one canonical analysis
If two analyses generate the same surface word, the model's probability over strings is miscounted and BPC is not comparable with BPE.
**Fix:** a deterministic *canonical analysis* function: for each (word in context) pick one analysis (gold tags when available, analyzer's top choice otherwise, with a fixed tie-break). Training targets always use the canonical analysis. The generator must be a *function* (analysis → string) and the round-trip test enforces `generate(canon(w)) == w`.

### 2.3 Routing must be explicit
The three layers need a rule for *which* route a word takes as a target. Proposed:

| Route | Condition | Target |
|---|---|---|
| `MORPH` | Analyzer finds a root+pattern and the generator reproduces the word exactly | pattern, root, prefix, suffix |
| `MEMORY` | Word is in the memory vocab **and** route MORPH fails or is irregular | memory id |
| `SOUND` | Everything else (names, loanwords, typos) | sequence of sound units, ended by `<eow>` |

Frequent regular words: **both** memory and morph embeddings are summed on input; the *target* route is MORPH (keeps generalization pressure). An ablation tests "frequent words target MEMORY" instead.

### 2.4 The sound route is not one token
A loanword like تِلِفِزْيُون is many sound units. **Fix:** the in-slot decoder can emit a variable number of sound units for the `SOUND` route. Positions in the main transformer stay one-per-word; the in-slot decoder handles length. Input embedding for a SOUND word = mean/attention-pool of its sound-unit embeddings.

### 2.5 BPC must be measured on one shared text form
**Fix:** fix one evaluation string form (normalized, fully diacritized, Imla'i spelling, words separated by single spaces). BPC = total negative log2-likelihood of the held-out set ÷ number of characters in that form. Both models are scored on the exact same bytes. Spaces and punctuation count.

### 2.6 Quranic text uses Uthmani script
The Quranic Arabic Corpus is in Uthmani orthography (e.g. dagger alif, special hamza seats, small high signs), which differs from modern Imla'i spelling.
**Fix:** two normalizer modes: `uthmani` (lossless, used for the Quran evaluation set) and `imlai` (target form for training). A mapping table Uthmani → Imla'i is a Phase 0 deliverable. The 95% root/pattern gate is measured on the Quranic corpus but generation round-trip is measured per script.

### 2.7 التجويد is a recitation mode, not general phonology
Idgham, ikhfa, iqlab and madd lengths apply to Quranic recitation. Applying them to news text is wrong.
**Fix:** the phonetic converter has profiles: `msa` (sun/moon letters, hamzat al-wasl, shadda, waqf) and `tajweed` (adds the recitation rules). Training uses `msa`; `tajweed` is used for Quran speech alignment in Stage D.

### 2.8 Numbers, punctuation, Latin, code
**Fix:** reserved non-Arabic routes: `DIGIT` (digit-by-digit), `PUNCT`, `LATIN` (byte fallback), `SPECIAL` (`<bos>`, `<eos>`, `<pad>`, `<unk_sound>`). These count toward the "tokens per word" density metric honestly.

### 2.9 The baseline must be fair
**Fix:** the BPE baseline gets the same parameter count *including embeddings*, the same data bytes, the same FLOPs budget and its own learning-rate sweep. Report both "equal params" and "equal FLOPs" comparisons, because one slot holds more information than one BPE token and may cost more compute per position.

---

## 3. System specification

### 3.1 Data flow

```
raw text
  → [N] Normalizer (Unicode NFC, tatweel removal, diacritic ordering, script mode)
  → [D] Diacritizer (temporary; skipped if already fully diacritized)
  → [A] Morph analyzer + canonical analysis
  → [P] Phonetic converter (profile: msa | tajweed)
  → [R] Rhythm tagger (متحرك/ساكن, light/heavy syllables)
  → [T] Tokenizer → WordSlot records
  → ========= MODEL (learned) =========
  → [G] Generator: WordSlot → diacritized word → optional تشكيل stripping
```

Only the MODEL box is learned. N, A (rules part), P, R, T, G are deterministic and unit-tested.

### 3.2 WordSlot record (the core contract)

```python
@dataclass(frozen=True)
class WordSlot:
    surface: str  # normalized, diacritized surface form
    route: Route  # MORPH | MEMORY | SOUND | DIGIT | PUNCT | LATIN | SPECIAL
    root: int | None  # id in root vocab (e.g. ك-ت-ب)
    pattern: int | None  # id in pattern vocab (e.g. يَفْعُلُونَ)
    prefix: int | None  # id in prefix-combination vocab (e.g. وَسَ)
    suffix: int | None  # id in suffix-combination vocab (e.g. هَا)
    memory: int | None  # id in word-memory vocab
    sound: tuple[
        int, ...
    ]  # sound units (always filled; used for SOUND route and as auxiliary target)
    rhythm: tuple[int, ...]  # per-letter متحرك/ساكن bits, syllable weights
    features: Features  # POS, gender, number, case/mood, definiteness (from analyzer; aux targets)
    source: AnalysisSource  # GOLD | ANALYZER | FALLBACK  (for noise analysis)
```

Serialized as packed arrays (Arrow/Parquet or numpy memmap) for training.

### 3.3 Vocabularies (initial targets, tuned in Phase 1)

| Vocab | Size | Built from |
|---|---|---|
| Roots | ~10k (cap 12k) | Analyzer output on full corpus, min freq ≥ 3; rest → SOUND |
| Patterns | 1–2k | Pattern templates including verb form (I–X), voice, tense, person |
| Prefix combos | ~150 | وَ، فَ، بِ، لِ، كَ، الـ، سَ and their combinations |
| Suffix combos | ~150 | Pronoun clitics, case endings, plural/dual/feminine markers |
| Word memory | 30–50k | Most frequent surface forms |
| Sound units | ~200–300 | Consonant × {fatha, kasra, damma, sukun, tanwin×3, shadda variants} + long vowels |
| Articulation features | ~20 dims | مخرج (place), صفات (emphatic, voiced, fricative, …) per consonant |

**Open design question (Phase 0):** do case endings live in the pattern or in the suffix? Recommendation: **suffix**, so the pattern vocab stays small and case/mood becomes a separately learnable decision (also helps self-diacritization).

### 3.4 Model architecture

> Experimental extensions (root encoder, pattern operator, latent analysis, copy route,
> Khalil layer, …) are designed in `docs/design/slot-network.md`.

- Decoder-only transformer, pre-norm (RMSNorm), SwiGLU MLP, rotary position embeddings, no biases.
- **Input layer:** `x = E_root[r] + E_pat[p] + E_pre[a] + E_suf[s] + E_mem[m] + Pool(E_sound[u…]) + W·f_artic(root consonants) + E_route[route]`. Missing parts contribute 0. Learned per-part scale gates.
- **Output layer:** in-slot decoder (2 small layers or chained MLP heads) emitting route → pattern → root → prefix → suffix, or route → sound units… → `<eow>`.
- **Optional constraint masking:** at sampling time, mask root ids not attested with the chosen pattern (from a root×pattern attestation table; later replaced by the Khalil dictionary layer).
- **Auxiliary losses (small weight, ablated):** sound-unit prediction for every word, morphological features, rhythm bits.

### 3.5 Loss

```
L = Σ_slots [ CE(route) + CE(pattern|·) + CE(root|·) + CE(prefix|·) + CE(suffix|·) + Σ CE(sound_i|·) ]  (only parts present in the target route)
  + λ_aux · (feature + rhythm losses)
```

Reported likelihood for BPC excludes aux losses.

### 3.6 Generator

Deterministic `generate(slot) -> str`:
1. Apply pattern template to root consonants (فعل slots), including weak-root rules (إعلال، إبدال، إدغام) — this is the hardest part of Phase 0.
2. Attach prefixes/suffixes with junction rules (e.g. لِ + الـ → لِلـ, hamza seat changes, ta marbuta → ta before suffix).
3. Output fully diacritized string; optional `strip_tashkeel` / `partial_tashkeel` modes.
Tested by round trip on every word in the corpora.

---

## 4. Repository and engineering

### 4.1 Layout

```
arllm/
  README.md  MEGA_PLAN.md  LICENSE  pyproject.toml
  docs/                 # design notes, decision records (ADR-xxx.md), specs
  src/arllm/
    normalize/          # unicode, tatweel, diacritic order, uthmani<->imlai
    diacritize/         # wrapper around external diacritizer(s)
    morph/              # analyzer wrapper, own rules, canonical analysis
      patterns/         # pattern templates (data files, YAML)
      weak_roots/       # إعلال/إبدال rules
    phonetics/          # sun/moon, wasl, waqf, shadda, tajweed profile
    rhythm/             # arud tagger, syllabifier
    tokenizer/          # WordSlot, vocab builders, (de)serialization
    generator/          # slot -> word
    model/              # transformer, factored embedding, in-slot decoder
    train/              # training loop, curriculum scheduler
    eval/               # BPC, density, new-words, broken plurals, DER, meter
    data/               # corpus loaders, license registry, dedup, filters
  configs/              # experiment configs (YAML), one file per run
  tests/                # pytest; golden files per component
  scripts/              # CLI entry points
  data/                 # gitignored; managed by DVC or plain manifests
```

### 4.2 Tooling
- Python 3.11+, `uv` for environments, PyTorch 2.x, `ruff` + `mypy`, `pytest` + `hypothesis` (property-based round-trip tests).
- Experiment tracking: Weights & Biases (free tier) or MLflow locally.
- Data versioning: manifest files (source, URL, license, sha256, date) committed; large files in DVC or object storage.
- Config: one YAML per experiment; seed, git SHA and data manifest hash logged with every run.
- Git: `main` protected; feature branches; every component has golden-file tests before merge.

### 4.3 Engineering rules
- Every deterministic component has: unit tests, golden tests (≥ 200 hand-checked examples), and a corpus-wide round-trip report.
- Every model run has a config, a seed and an eval report; no "I remember it was better" results.
- Architecture Decision Records (ADR) for every design choice in §2 and §14.

---

## 5. Phase 0 — Rule engine and 3-layer tokenizer (≈ 12 weeks)

**Objective:** lossless text ↔ WordSlot pipeline, validated on gold data. No training.

### P0.1 Setup (week 1)
- P0.1.1 Repo, tooling, CI (lint + tests on every push).
- P0.1.2 License registry (`data/licenses.yaml`) — every source recorded before download.
- P0.1.3 Download and checksum: Quranic Arabic Corpus (morphology v0.4), Tashkeela, plus their licenses. *(Verify both licenses permit your intended release; the QAC morphology data is under a GPL-style license — check what that means for redistributing derived data.)*
- P0.1.4 Evaluate candidate external tools and record licenses: CAMeL Tools (analyzer + diacritizer), AlKhalil Morpho Sys, Qutrub (verb conjugation), Mishkal, Farasa. Pick one primary analyzer → ADR-001.

### P0.2 Normalizer (weeks 1–2)
- P0.2.1 Unicode NFC, remove tatweel, unify alef/ya/hamza variants **only in a "search key" view** (surface kept as written).
- P0.2.2 Canonical diacritic order (shadda before vowel, etc.).
- P0.2.3 Uthmani → Imla'i mapping (dagger alif, small waw/ya, hamza seats, pause marks) → ADR-002.
- P0.2.4 Tests: idempotence (`norm(norm(x)) == norm(x)`), golden set of 300 tricky words.

### P0.3 Morphological analyzer + canonical analysis (weeks 2–7) — *critical path*
- P0.3.1 Wrap chosen analyzer; map its tag set to our schema (root, pattern, prefix, suffix, features).
- P0.3.2 Map QAC gold tags to our schema (QAC segments + lemma + root → our pattern templates).
- P0.3.3 Pattern template inventory: derive from QAC + analyzer output; hand-curate verb forms I–X, masdars, participles, broken plural patterns (فُعُول، أَفْعَال، فُعَلَاء، مَفَاعِل، …).
- P0.3.4 Canonical analysis function + tie-break rules → an ADR of its own when the generator exists (what M1 does is in ADR-005; ADR-003 is the Tashkeela split).
- P0.3.5 Own rules for analyzer failures found in error analysis (iterate weekly).
- P0.3.6 Metric script: root accuracy, pattern accuracy, full-analysis accuracy vs QAC, broken down by POS and by weak/sound root.

### P0.4 Generator (weeks 4–9) — *critical path, built in parallel with P0.3*
- P0.4.1 Sound-root template filling.
- P0.4.2 Weak roots: مثال، أجوف، ناقص، لفيف; hamzated roots; doubled roots (مضعف).
- P0.4.3 Affix junction rules.
- P0.4.4 Round-trip harness: `generate(canon(w)) == w` over QAC + Tashkeela; failure report grouped by rule.
- P0.4.5 Hypothesis property tests: random valid (root, pattern, affixes) → generate → analyze → same tuple.

### P0.5 Phonetic converter (weeks 6–8)
- P0.5.1 `msa` profile: sun/moon letters, hamzat al-wasl in context, shadda → doubled consonant, waqf (pause) forms, tanwin.
- P0.5.2 `tajweed` profile: idgham (with/without ghunna), ikhfa, iqlab, izhar, madd types with lengths, qalqala.
- P0.5.3 Sound-unit inventory frozen (~200–300 units) → an ADR, numbered when written (ADR-004 is the exploration policies).
- P0.5.4 Articulation feature table (مخارج + صفات) per consonant, reviewed by you.

### P0.6 Rhythm tagger (weeks 8–9)
- P0.6.1 متحرك/ساكن per letter from diacritized + phonetic form.
- P0.6.2 Syllabification and light/heavy weights.
- P0.6.3 Sanity check on a small set of verses with known بحر (e.g. from the APCD poetry dataset — verify license).

### P0.7 Tokenizer and vocab builders (weeks 9–11)
- P0.7.1 WordSlot dataclass + packed serialization.
- P0.7.2 Vocab builders (roots, patterns, affix combos, memory, sound) with frequency thresholds as config.
- P0.7.3 Routing rule (§2.3) → ADR-005 (the rule M1 uses; point 3 there).
- P0.7.4 Throughput benchmark: words/second/core. Target ≥ 20k words/s/core with caching of analyses by surface form (most tokens repeat).

### P0.8 Gate review (week 12)
Produce `reports/phase0_gate.md` with:

| Metric | Target | Notes |
|---|---|---|
| Round-trip lossless (Imla'i, Tashkeela) | ≥ 99.9% of word tokens | Failures listed by rule |
| Round-trip lossless (Uthmani, QAC) | ≥ 99.5% | Script is harder |
| Root accuracy vs QAC gold | ≥ 95% | By POS |
| Pattern accuracy vs QAC gold | ≥ 90% (stretch 95%) | Proposed split target: pattern is harder than root |
| Slots per word (density) | ≤ 1.05 | Counting DIGIT/PUNCT honestly |
| Route mix | MORPH ≥ 70%, SOUND ≤ 5% of tokens | On Tashkeela |
| Throughput | ≥ 20k words/s/core | With cache |

**No-go actions:** if pattern accuracy is low, simplify patterns (merge rare templates); if round trip fails on a class of words, route that class to MEMORY until fixed.

---

## 6. Phase 1 — The decisive experiment (≈ 5 weeks)

**Objective:** prove (or disprove) that factored word slots beat BPE at small scale.

### P1.1 Data (week 1)
- P1.1.1 Build `d1` dataset: 50–200M words diacritized (Quran, Tashkeela, vowelized children's text where licensed).
- P1.1.2 Dedup (exact + MinHash near-dup), split by *document* into train/val/test (no verse/page leakage). Tashkeela split done: ADR-003, `configs/splits/tashkeela_v0.3.json`.
- P1.1.2b Remove the Fadel et al. benchmark's val/test lines from our training data before reporting DER on it (they come from Tashkeela; see ADR-003).
- P1.1.3 Special held-out sets:
  - `newwords`: (root, pattern) pairs whose surface forms are removed from train, but both root and pattern appear elsewhere. ~2k items.
  - `plurals`: ~1k singular → broken plural pairs, plurals' patterns seen in train but not with these roots.
  - `diac`: test split with تشكيل stripped from input.

### P1.2 Baseline (week 1–2)
- P1.2.1 Train 32k BPE (SentencePiece/HF tokenizers) on the diacritized train split. Also a 64k variant (one run) to check vocab-size sensitivity.
- P1.2.2 Baseline model, ~30M params *including embeddings*.

### P1.3 Our model (weeks 2–3)
- P1.3.1 Implement factored embedding + in-slot decoder.
- P1.3.2 Unit tests: probabilities sum to 1 over valid analyses for a toy vocab; generation matches generator.

### P1.4 Experiment matrix (weeks 3–5)

| Run | Tokenizer | Notes |
|---|---|---|
| B0 | BPE 32k | Baseline, LR sweep (3 values) |
| B1 | BPE 64k | Vocab sensitivity |
| F0 | Factored, full | LR sweep (3 values) |
| F1 | − sound layer | SOUND words → `<unk_sound>` + memory |
| F2 | − word memory | MORPH + SOUND only |
| F3 | − articulation features | |
| F4 | independent heads | Shows why §2.1 matters |
| F5 | frequent words target MEMORY | Routing ablation (§2.3) |
| M0 | Morpheme-sequence (prefix / stem / suffix tokens) | The fallback design, run now so the fallback is ready |

Each run: 2 seeds for B0, F0 and M0 (to measure noise); 1 seed for ablations. Model size ~30M, 8 layers × 512. Equal-FLOPs and equal-params reported.

### P1.5 Metrics

| Metric | Definition |
|---|---|
| Density | Sequence positions per 1k characters of held-out text |
| BPC | §2.5 |
| New-word accuracy | Top-1 / top-5 of generating the held-out surface form given context |
| Broken plurals | Exact-match on `plurals` set, prompted with the singular in a template sentence |
| Self-diacritization | DER and WER on `diac` (case endings reported separately) |
| Throughput | Train tokens/s and *characters*/s; tokenizer words/s |

### P1.6 Gate review (week 5)

| Condition | Go if |
|---|---|
| BPC | F0 ≤ B0 (both equal-params and equal-FLOPs, difference > seed noise) |
| New words, plurals | F0 ≥ B0 + 10 points |
| Density | F0 ≤ 0.5 × B0 positions |
| Throughput | Characters/s of F0 ≥ 0.7 × B0 |

**No-go path:** inspect ablations → if M0 wins, switch to morpheme sequence; if F0 loses only on BPC but wins generalization, test hybrid (factored input, BPE-like output). Time-box to 3 extra weeks.

---

## 7. Phase 2 — Data and child-like curriculum (≈ 10 weeks)

### P2.1 Data acquisition (weeks 1–5)

| Bucket | Candidate sources (verify each license) | Target size | Stage |
|---|---|---|---|
| Classical diacritized | Quran, Tashkeela, diacritized hadith and poetry collections (e.g. open Shamela-derived sets with clear terms) | 0.1–0.5B words | A |
| Children/school | Openly licensed vowelized stories, public school textbooks where permitted | 10–50M words | A |
| MSA | Arabic Wikipedia, OSCAR/CulturaX Arabic, 101 Billion Arabic Words, news with permissive terms | 1–20B words | B–C |
| Speech | EveryAyah/Quranic recitation, Common Voice Arabic, MGB-2 (license-check), ClArTTS, open audiobooks | 500–3,000 h | D |
| Dialects | Later | — | — |

- P2.1.1 Every source enters `licenses.yaml` before download (license, attribution, commercial use yes/no, redistribution yes/no).
- P2.1.2 Quality filters: language ID, script ratio, repetition, length, toxicity/PII filters, boilerplate removal.
- P2.1.3 Dedup across all buckets; decontaminate against every eval set.

### P2.2 Processing pipeline at scale (weeks 3–7)
- P2.2.1 Parallel processing (multiprocessing or Ray) with analysis cache keyed by surface form.
- P2.2.2 Auto-diacritization of MSA with the temporary diacritizer; store a confidence per word; low-confidence words flagged.
- P2.2.3 Shard format: packed WordSlot arrays, ~1 GB shards, manifest with hashes.
- P2.2.4 Throughput target: full corpus processed in ≤ 3 days on a rented 64-core machine.

### P2.3 Speech to sound units (weeks 5–9)
- P2.3.1 Forced alignment of Quran recitation to text (`tajweed` profile) → gold sound-unit sequences.
- P2.3.2 For general speech: train/finetune a phone recognizer that outputs our sound units (start from an open multilingual speech model; verify license).
- P2.3.3 Output: speech-derived SOUND-route training data.

### P2.4 Curriculum scheduler (weeks 6–8)

| Stage | Data | تشكيل on input | Loss emphasis |
|---|---|---|---|
| A — الكُتّاب | Classical + children | 100% | All routes; memory carries load |
| B — جذور وأوزان | + MSA (auto-diacritized, high-confidence only) | 100% | MORPH route upweighted |
| C — بلا عجلات | Same mix | Linearly removed 0% → 100% of words | Model must predict vowels (targets keep full تشكيل) |
| D — السماع | + speech-derived sound units (≤ 10% of tokens) | — | SOUND route |

- P2.4.1 Scheduler as config: data mixture weights and stripping ratio per step.
- P2.4.2 Ablation at 100M: curriculum vs uniform mix (critical — the "child-like" idea must also be proven, not assumed).

### P2.5 Gate review (week 10)
- Pipeline processes the full corpus within budget.
- 100M factored model (stages A–C) beats 100M BPE on BPC and on new words/plurals.
- Curriculum ≥ uniform mix (else drop curriculum; keep it simple).
- Self-diacritization DER after stage C ≤ the temporary diacritizer's DER → model can replace it for Phase 3 data.

---

## 8. Phase 3 — Full pretraining (≈ 8 weeks)

### P3.1 Scaling sweep (weeks 1–3)
- Models: 30M, 100M, 300M; data: 3 budgets each (e.g. 2B, 6B, 20B characters). 9 runs.
- Fit loss vs (N, D) (Chinchilla-style) for *our* tokens; pick final size and token budget → ADR.
- Same sweep for BPE at 30M/100M only, to show the gap trend with scale.

### P3.2 Infrastructure (weeks 1–3, parallel)
- FSDP or DeepSpeed ZeRO-2, bf16, FlashAttention, activation checkpointing.
- Data loader streaming packed shards; deterministic resume.
- Checkpoint every N steps to object storage; automatic eval on each checkpoint.
- Dry run: 1-hour job on rented 8×GPU to measure MFU and catch failures before the main run.

### P3.3 Main run (weeks 4–7)
- 300M–1B params, context 4k word slots, cosine or WSD learning-rate schedule.
- Monitoring: loss per route, per-part CE, grad norm, route mix drift, sample generations every 1k steps.
- Abort rules: loss spikes not recovered in 500 steps → rollback to last checkpoint with lower LR.

### P3.4 Evaluation suite (built in Phase 1, extended here)
- Arabic knowledge/reasoning: ArabicMMLU, AlGhafa, ACVA, Belebele (Arabic) — *check current versions and licenses*.
- Diacritization: DER/WER with and without case endings.
- Morphology: derived forms, broken plurals, verb conjugation tables (vs Qutrub output).
- Poetry: meter detection (البحر).
- Cost: tokens per page vs existing Arabic models' tokenizers.

### P3.5 Gate review (week 8)
- Fluent, correctly vowelized Fusha in blind human review (you + 2 reviewers, 100 samples, rubric).
- Competitive on benchmarks with open models of similar size.

---

## 9. Phase 4 — Fine-tuning and extra layers (≈ 8 weeks)

### P4.1 Instruction tuning (weeks 1–3)
- Arabic instruction data (licensed open sets + your own hand-written seed set of ~1–2k high-quality examples).
- SFT, then preference tuning (DPO) on pairs you rank.
- Note: instruction data must be run through the tokenizer pipeline; prompts may be undiacritized → model self-diacritizes.

### P4.2 Khalil-style dictionary layer (weeks 2–6)
- P4.2.1 Build root lexicon ordered by مخارج (as in كتاب العين): root → meanings, attested patterns, derived words. Sources: openly licensed lexicon data + corpus attestation.
- P4.2.2 Retrieval memory: when reading/predicting a root, fetch its entry embedding and add it to the hidden state (cross-attention or additive).
- P4.2.3 Generation constraint: root×pattern mask from attested pairs; measure invented-word rate before/after.

### P4.3 Encoder and decoder layers (weeks 4–8) — *scope depends on Open Decision D1*
- Encoder: undiacritized text → WordSlots (already partly solved by self-diacritization); later dialect/other language → WordSlots.
- Decoder: WordSlots → text with/without تشكيل (generator), later → speech (TTS) and other languages.

### P4.4 Source attribution (الإسناد) (weeks 5–8)
- Train with passages that carry source IDs; model learns to emit citations; measure citation precision on a held-out QA set.

### P4.5 Release (week 8)
- Model card, data card (all licenses), tokenizer package on PyPI, eval suite, technical report.

---

## 10. Cross-cutting tracks

### 10.1 Evaluation (runs from Phase 1 onward)
A single command `arllm eval <checkpoint>` producing a JSON + markdown report. Every gate number in this plan comes from it.

### 10.2 Data governance
- `licenses.yaml` is the source of truth; CI fails if a shard references a source missing from it.
- Separate "can train on" from "can redistribute".
- PII and sensitive-content filters; document what was removed.

### 10.3 Infrastructure and cost control
- Phases 0–2: laptop + free Colab/Kaggle + occasional spot GPU.
- Phase 3: rent 8×H100/A100 by the hour; stop instances automatically after job end; weekly spend review.

### 10.4 Research output
- Write-ups at each gate (they become the technical report).
- Candidate paper after Phase 1: "Root-and-pattern factored tokens vs BPE for Arabic LMs" — the result is publishable whether it wins or loses.

---

## 11. Timeline (part-time, 1–2 people)

| Weeks | Work | Milestone |
|---|---|---|
| 1 | Setup, licenses, tool choice | ADR-001 analyzer chosen |
| 1–2 | Normalizer, Uthmani↔Imla'i | Normalizer tests green |
| 2–7 | Analyzer + canonical analysis | Root acc ≥ 95% on QAC |
| 4–9 | Generator incl. weak roots | Round trip ≥ 99.9% Imla'i |
| 6–9 | Phonetics + rhythm | Sound-unit inventory frozen |
| 9–11 | Tokenizer, vocabs, routing | WordSlot shards of d1 |
| **12** | **Gate 0** | |
| 13–17 | Phase 1 runs + ablations | |
| **17** | **Gate 1** (+ up to 3 weeks fallback) | |
| 18–27 | Data, speech units, curriculum, 100M runs | |
| **27** | **Gate 2** | |
| 28–35 | Scaling sweep, main pretraining | |
| **35** | **Gate 3** | |
| 36–43 | SFT/DPO, dictionary layer, encoder/decoder, isnad | |
| **43–45** | **Release v1** | |

≈ 10–11 months with buffer. The critical path is P0.3 + P0.4 (analyzer and generator): start them first and staff them with your Arabic expertise.

---

## 12. Budget

Compute rule: training FLOPs ≈ 6 × N × D. Assume ~40% utilization.

| Run | N | D | FLOPs | Hardware | Time |
|---|---|---|---|---|---|
| Phase 1 run | 30M | 200M | 3.6e16 | 1 × RTX 4090/A10 (~60 TFLOP/s effective) | ~10 min + overhead → < 1 h |
| Phase 1 full matrix | — | — | ~15 runs | same | ~1–2 GPU-days |
| Phase 2 100M runs | 100M | 2B | 1.2e18 | 1 × A100 (~120 TFLOP/s eff.) | ~3 h each |
| Phase 3 sweep (9 runs) | ≤ 300M | ≤ 6B | ≤ 1.1e19 each | 8 × H100 | ~1–4 h each |
| Phase 3 main | 1B | 20B | 1.2e20 | 8 × H100 (~400 TFLOP/s eff. each) | ~83 GPU-h ≈ 10–11 h wall |

| Phase | Rough cost |
|---|---|
| 0 | ~$0 |
| 1 | $0–300 |
| 2 | $300–2,000 (mostly CPU processing + speech model) |
| 3 | $1,000–5,000 (×2–3 for reruns included) |
| 4 | $200–2,000 |
| **Total** | **≈ $1.5k–9k** |

---

## 13. Risk register

| # | Risk | Trigger to watch | Mitigation | Phase |
|---|---|---|---|---|
| R1 | Factored tokens don't beat BPE | Gate 1 BPC | Ablations, M0 fallback, hybrid design | 1 |
| R2 | Generator can't handle weak roots | Round-trip failures cluster in weak roots | Route those to MEMORY; fix iteratively | 0 |
| R3 | Analyzer noise on undiacritized MSA | Low-confidence rate > 15% | Confidence filtering in Stage B; self-diacritization loop | 2 |
| R4 | Invalid root×pattern generations | Invented-word rate > 2% | Attestation mask, dictionary layer | 3–4 |
| R5 | Not enough diacritized data | Stage A data < 100M words | Auto-diacritize + confidence; speech | 2 |
| R6 | Archaic style | Human review flags | Balance mix; more MSA in B–C | 3 |
| R7 | Licensing | Any source without clear terms | Exclude; license registry in CI | All |
| R8 | Slow pipeline | < 5k words/s/core | Cache by surface form; Rust/Cython hot paths | 0–2 |
| R9 | Eval contamination | Quran/hadith appear in benchmarks | Decontamination pass on all evals | 1–3 |
| R10 | Scope creep | More than one new component per phase | Gate discipline; "parking lot" list | All |
| R11 | Unfair baseline accusation | Reviewer feedback | Equal-params and equal-FLOPs, LR sweeps, seeds | 1 |
| R12 | Solo-founder bandwidth | Missed milestone by > 3 weeks | Cut Phase 4 scope first (speech, isnad) | All |

---

## 14. Decision log and open decisions

### Decided in this plan (write each as an ADR)
- ADR-A: Autoregressive in-slot factorization, not independent heads (§2.1).
- ADR-B: Canonical analysis per word (§2.2).
- ADR-C: Explicit routing with MORPH as the target for regular frequent words (§2.3).
- ADR-D: BPC on one shared Imla'i diacritized string form (§2.5).
- ADR-E: Two script modes and two phonetic profiles (§2.6, §2.7).
- ADR-F: Case endings live in the suffix vocab (§3.3) — *confirm with your الصرف/النحو judgment*.

Where these are written (5 Dec 2026): A, B, C, D and F as M1 built them are in ADR-005. A kept the autoregressive chain but changed its order and writes the pattern and the suffix letter by letter; B is now a sum over the ways to produce a word. The script modes of E are ADR-002; the phonetic profiles are not built. F still waits for your judgment.

### Open decisions (need you)

| ID | Question | Needed by | Default if no answer |
|---|---|---|---|
| D1 | What is the "other reason" behind the encoder/decoder layers (translation? dialects? speech? education?) | Phase 4 start | Undiacritized → diacritized + TTS later |
| D2 | Primary analyzer: CAMeL Tools vs AlKhalil vs own | Week 1 | **Decided 2026-11-27 (ADR-001):** AlKhalil 2 candidates + CAMeL context + learned chooser; 95.0% exact-letter roots on unseen QAC words |
| D3 | Release license for model and code. Note: both Phase 0 corpora are GPL (QAC: GPL + "no changes to the file"; Tashkeela: GPLv2), so any *data* we publish that is derived from them (re-mapped tags, cleaned text, possibly vocab files) must stay GPL or not be published at all. Whether model weights trained on GPL text count as derived works is legally unsettled. | Phase 3 | Apache-2.0 code; publish code that rebuilds derived data instead of the data itself; get legal advice before releasing weights |
| D4 | Do we include Quran text in training *and* use it for evaluation? | Phase 1 | Train on it; evaluate morphology on it; keep a held-out portion of Tashkeela for LM metrics |
| D5 | Target users of v1 (researchers, educators, app builders)? | Phase 4 | Researchers + educators |
| D6 | Team: solo or recruit a second person (ML engineer)? | Week 4 | Solo through Phase 1 |
| D7 | Density target (added 5 Dec 2026). §1 goal 1 asks for 2.5× fewer positions than a 32k BPE and P1.6 for half of BPE's positions. Measured: 1.2–1.3× fewer, because BPE already needs only 1.21–1.33 tokens per word here. Added 25 Dec 2026 (E52): BPE with 1k tokens, the best BPE vocabulary found, needs 2.5 tokens per word, so against it the slot model has 2.5× fewer positions. Keep the target, restate it against the char model (7.3× fewer), or drop it as a gate? | Gate 1 | Report both ratios; no go/no-go on density until you decide |
| D8 | Which baseline decides Gate 1 (added 5 Dec 2026). The plan names 32k BPE. On this text the char model with the same backbone is the stronger string model (1.201 against 1.260) and is level with the slot model. Added 25 Dec 2026 (E52): BPE is strongest at 1k tokens, 1.210 with the same backbone (slot 1.202) and 1.175 with a backbone at the slot model's parameter count, at 2.8× its FLOPs; with that backbone the slot model scores 1.185 (E53). Gate against BPE as written, against the char model, or both? | Gate 1 | Report both; treat the char model as the one to beat |

---

## 15. First 30 days — concrete checklist

**Week 1**
- [ ] Create repo with layout §4.1, CI, `licenses.yaml`.
- [ ] Download QAC morphology + Tashkeela; record licenses and checksums.
- [ ] Install CAMeL Tools; run its analyzer on 1,000 QAC words; record a first root accuracy number.
- [ ] Decide D2 → ADR-001.

**Week 2**
- [ ] Normalizer with tests; Uthmani → Imla'i table draft.
- [ ] QAC → our schema mapping script.
- [ ] Draft pattern inventory (verb forms I–X, common nominal and broken-plural patterns).

**Week 3**
- [ ] Canonical analysis v1 + metric script (root/pattern accuracy by POS).
- [ ] Generator v1 for sound triliteral roots + basic affixes.
- [ ] Round-trip harness running nightly; first failure report.

**Week 4**
- [ ] Generator: hollow (أجوف) and defective (ناقص) roots.
- [ ] Error analysis meeting with yourself: top 20 failure classes → tasks.
- [ ] Decide D6; update this plan with real numbers.

---

*Next step after this plan: create the repo skeleton (§4.1) and the Week 1 tasks.*
