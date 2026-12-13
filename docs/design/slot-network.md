# Design: the slot network (experimental)

- **Status:** proposal for experiments (not an ADR yet; each module becomes one when it wins).
  What has been tried is in §0, added 2026-12-05 (E50 added 2026-12-13); the rest is the proposal
  as written on 2026-11-28. The model as built is in ADR-005.
- **Date:** 2026-11-28
- **Builds on:** MEGA_PLAN §2–§3 (WordSlot, routes, in-slot decoder), research report
  `reports/Arabic morphology LM experiments.md`

The MEGA_PLAN fixes the *contract* (one position per word, route → pattern → root → affixes).
This document proposes the *network* that fills it, built as a set of switchable modules so
each idea is one flag and one ablation. Every module is grounded in how Arabic words work.

---

## 0. What has been tried (13 December 2026)

Experiments are the sections of `reports/m1/e1_findings.md`. "Unseen pairs" are val words
whose root–pattern pair was removed from training; scores are bits per character.

| Module | Tried | Result |
|---|---|---|
| 2.1 Root encoder | The root written as its radicals (E10), mixed with the id head (E11 to E15), and a second letter-by-letter root head (E27). Articulation features, the order-free part and wholly held-out roots (E-R1 to E-R3): not tried | Small gains on unseen pairs in some settings (0.02 to 0.07), none kept. A residual MLP before the root table is kept (E27) |
| 2.2 Pattern operator | The pattern acting on the root's input vector, as a gain per dimension and as a rank-8 matrix (E31). The other direction, the chosen root acting on the input of the pattern step through an MLP (E32 to E36). The held-out pair test of E-P1 is the split used since E6, scored in bits per character; the minimal-pair test and E-P2 are not done | E31: no measurable gain. E32 to E36: kept, with the root hidden on 20% of training words (1.212 to 1.205 on all text) |
| 2.3 Two-stream state | Not tried | |
| 2.4 Latent analysis | In part: the word's probability is summed over three ways to produce it (root and pattern, memory entry, whole word spelled), `--marginal`, E4. Summing over all the analyzer's candidate analyses, and E-L1: not tried | Kept (1.282 to 1.250) |
| 2.5 Copy route | Not tried | |
| 2.6 Sound channel | Letters of every input word, as a mean of letter vectors or as hashed letter n-grams (E3). Sound units and rhythm: not tried, the phonetic converter does not exist | No effect |
| 2.7 Khalil layer | Not tried | |
| 2.8 LM as diacritizer | Not tried | |

Two things the proposal did not foresee decided most of the progress. The pattern and the
suffix are written letter by letter instead of chosen from a table (E17, E24), and the
order inside the slot is prefix, root, pattern, suffix (E28).

E50 took the root-and-pattern chain out of the model as built and kept the word memory
and the letter decoder: 1.259 against 1.202 on all text, 2.261 against 2.018 on unseen
pairs. With every word spelled by the letter decoder: 1.277.

On §4: the model as built has 75.5M parameters, not 47M. The baselines do not have the
same total: the char model has 25.4M, the subword models 41.6M (32k tokens) to 76.2M. On
§5: M0 and M1 are done, M2 and M3 were tried as above, M4 to M8 are not started.

---

## 1. The idea in one picture

```mermaid
flowchart TB
  subgraph IN["Slot encoder (one vector per word)"]
    R["Root encoder<br/>consonants + articulation<br/>+ taqālīb (order-free) part"]
    P["Pattern operator<br/>pattern acts ON the root"]
    A["Affix embeddings<br/>prefix / suffix / case"]
    M["Word memory<br/>(frequent forms)"]
    S["Sound pool<br/>(names, loanwords)"]
    R --> P --> X(("x_t"))
    A --> X
    M --> X
    S --> X
  end
  X --> B["Backbone: decoder-only transformer over word slots<br/>(two-stream hidden state: meaning / form)"]
  B --> H(("h_t"))
  subgraph OUT["In-slot decoder (predicts word t+1)"]
    RT["route: MORPH · MEMORY · COPY · SOUND"]
    PT["pattern (carries vowels + rhythm)"]
    RO["root (scored by the root encoder → open vocabulary)"]
    AF["prefix · suffix · case ending"]
    SD["sound units … ‹eow›"]
    CP["copy: point to an earlier slot"]
    RT --> PT --> RO --> AF
    RT --> SD
    RT --> CP
  end
  H --> RT
  K["Khalil layer (decoding only)<br/>lexicon prior: which root×pattern exist<br/>meter automaton: which rhythms fit"] -. masks .-> PT
  K -. masks .-> RO
```

Two Arabic facts drive the design:

1. **The pattern already holds the vowels and the rhythm.** فَاعِل is CVːCiC whatever the root.
   So once the pattern and affixes are chosen, the word's syllable weights are known before
   the root is picked. That makes meter-constrained generation and diacritization cheap.
2. **The root holds the meaning, and it is made of sounds.** A root is three or four
   consonants with articulation features (مخرج، صفات), and classical theory (Ibn Jinnī's
   الاشتقاق الأكبر) claims roots sharing letters in any order share a core meaning
   (ك ل م / م ل ك / ك م ل …). We can *test* that instead of assuming it.

---

## 2. Modules (each is a flag)

### 2.1 Root encoder — roots built from consonants (`root_enc`)

Instead of one ID per root, compose the root from its letters:

```
e_root = α·E_id[root]                                  # optional lookup (memorizes)
       + MLP( concat_i( E_cons[c_i] + E_pos[i] + W·artic(c_i) ) )   # ordered composition
       + β·DeepSets( { E_cons[c_i] } )                 # order-free "taqālīb" part
```

- `artic(c)`: about 20 fixed features per consonant (place, voicing, emphasis, …), from
  the phonetic converter's tables.
- **Output side uses the same encoder**: the root logit is `h_root · e_root(candidate)`. The
  model can then score roots it never saw as targets: all attested roots from the lexicon,
  and even every *possible* triliteral (28³ ≈ 22k, cheap to enumerate). Unseen roots no
  longer have to fall to SOUND.
- Variants to ablate: `id` / `comp` / `id+comp` / `id+comp+taqalib`.

**Experiments**
- **E-R1, open roots:** hold out 10% of roots entirely. Can the model put probability
  on a held-out root in the right context? (`comp` should win; `id` cannot.)
- **E-R2, Ibn Jinnī test:** with `β>0`, probe whether permutations of a root
  (taqālīb) end up closer in embedding space than random roots sharing two letters, and
  whether that helps perplexity. A real linguistic hypothesis, testable cheaply.
- **E-R3, phonosemantics:** does `artic` help on rare roots? Compare BPC on words whose
  root has frequency < 5.

### 2.2 Pattern operator — patterns act on roots (`pattern_op`)

The plan's input sums `e_root + e_pattern`. But in Arabic the pattern *transforms* the
root's meaning (كتب → كاتب "one who writes", مكتوب "thing written", مكتب "place of
writing"). So model the pattern as a function applied to the root:

```
e_word = e_root + g_p ⊙ e_root + U_p (V_pᵀ e_root) + b_p     # low-rank, rank 8
U_p, V_p, g_p, b_p = Hyper(E_pat[p])                         # small hypernetwork, shared
```

- `additive` (baseline, plan §3.4) vs `gated` vs `lowrank` vs `bilinear` variants.
- Same idea on output: the root head is conditioned on the chosen pattern through the
  same operator (the decoder already goes pattern → root).

**Experiments**
- **E-P1, wug test:** hold out root×pattern *combinations* (the root and the pattern were
  each seen, but never together). Score them with BPC and with a minimal-pair test (real
  combination vs swapped). An operator should generalize better than a sum, and this is
  the MEGA_PLAN §1 goal 3 test.
- **E-P2, analogy probe:** is `e(كاتب) − e(كتب)` ≈ `e(دارس) − e(درس)`? With the operator,
  the "agent noun" direction becomes the same function for every root by design. Measure it
  and visualize it.

### 2.3 Two-stream hidden state — meaning vs form (`two_stream`)

Split `h_t` into `h_sem` (d/2) and `h_form` (d/2) in the last layers:

- the root head reads only `h_sem`;
- the pattern, affix and case heads read only `h_form`;
- the route head reads both.

Optionally add a small penalty that stops `h_sem` from predicting case endings (a gradient
reversal on a case probe).

**Experiments**
- **E-S1:** does the split hurt BPC (cost of the constraint) or help (less interference)?
- **E-S2, disentanglement probes:** topic of the document should be decodable from `h_sem`,
  case and mood from `h_form`, and not the other way round.
- **E-S3, style transfer for free:** keep the `h_sem` sequence, resample `h_form` →
  same meaning, different morphology (e.g. verbal sentence ↔ nominal sentence). A toy
  generation demo, purely experimental.

### 2.4 Latent analysis — let the LM choose the analysis (`latent_analysis`)

The plan fixes one canonical analysis per word (§2.2), chosen by our analyzer (95%). The
other option is to treat the analysis as hidden and **sum over every analysis that spells
the word**:

```
P(w | h) = P(MEMORY) P(m_w)  +  P(COPY) Σ_{j: w_j = w} P(j)
         + P(MORPH) Σ_{a ∈ A(w)} P(pattern_a) P(root_a | ·) P(affixes_a | ·)
         + P(SOUND) P(sound(w), ‹eow›)
```

- `A(w)` = the AlKhalil candidates whose vowelled form equals `w` (AlKhalil returns the
  vowelled word for each analysis, so this works **before** our own generator exists).
- This gives exact likelihoods (MEGA_PLAN §2.5) without any canonical choice, and it is the
  Matthews et al. 2018 model rebuilt on a modern backbone.
- **Bonus:** the posterior `P(a | w, context)` is a new analyzer, trained on all of Tashkeela
  without gold labels. Feed it back to the chooser as a feature (EM-style loop).

**Experiments**
- **E-L1:** canonical vs latent: BPC, and root accuracy of the posterior on the QAC dev
  sample (can the LM beat the 95% chooser, toward the 98% ceiling?).
- **E-L2:** route usage over training. Does the model learn to send frequent irregular
  words to MEMORY and names to SOUND on its own, matching our hand rule (§2.3)?

### 2.5 Copy route — document memory (`copy_route`)

Names and loanwords repeat inside a document (a narrator's name in a hadith chain,
a place in a history book). Spelling them again through SOUND each time is wasteful. Add a
fourth route, COPY: a pointer (attention) over earlier slots in the window. It's cheap,
and it should move a lot of SOUND probability mass.

- **E-C1:** BPC on SOUND-route words with and without COPY, especially on isnād-heavy
  books.

### 2.6 Sound channel with rhythm (`sound_stream`)

Every slot has a sound sequence (MEGA_PLAN §3.2). Use it twice:

- **input:** pooled sound embeddings for every word (not only SOUND words), so the
  backbone "hears" each word;
- **auxiliary output:** predict the rhythm string (متحرك/ساكن, light/heavy syllables)
  of the next word: 1–2 bits per letter, a cheap loss.

A running **prosody state** (a tiny GRU over rhythm bits across slots) feeds the route and
pattern heads.

- **E-W1:** does the rhythm aux loss help BPC on poetry vs prose books?
- **E-W2:** does the prosody state let the model predict the next word's rhythm in
  poetry better than chance after a few lines (i.e., has it inferred the meter)?

### 2.7 Khalil layer — knowledge at decoding time (`khalil`)

Named after al-Khalīl ibn Aḥmad, who did both things it does: he enumerated every
permutation of root letters and marked each as used or neglected (مستعمل / مهمل, in
كتاب العين), and he founded ʿarūḍ (meter).

1. **Lexicon prior:** a root×pattern attestation table (from the corpus + analyzer) and a
   tiny classifier that generalizes it. At sampling time it masks or penalizes unattested
   combinations. It can be switched off to let the model invent words.
2. **Meter automaton:** the 16 classical meters as finite-state acceptors over syllable
   weights. Because the pattern fixes the rhythm, the decoder can mask any
   pattern + affixes whose rhythm would break the meter, *before* choosing the root.

- **E-K1, constrained poetry:** generate verses in a chosen بحر. Score with a meter
  classifier (char RNNs reach ~96%) and with human reading. As far as the research found,
  no published system enforces meter as a hard rule in decoding.
- **E-K2, invent mode:** turn the lexicon prior off and sample unattested root×pattern
  words. Do natives find them plausible ("possible but neglected" words, al-Khalil's مهمل)?

### 2.8 LM as diacritizer (`diacritize`)

Given undiacritized text, decode each slot under the constraint "the generated surface
with tashkeel stripped must equal the given letters". The search space is small: the
analyses of that bare word. The output is diacritized text from a model never trained as
a diacritizer.

- **E-D1:** DER/WER on the Fadel test split (de-contaminated, MEGA_PLAN P1.1.2b) and on
  SadeedDiac-25, with and without case endings. Directly MEGA_PLAN §1 goal 4.
- **E-D2:** left-to-right decoding vs a bidirectional rescoring pass (rerank the top-k
  analyses per word with the right context). Case endings often depend on what follows.

---

## 3. Losses

```
L = − log P(w_{t+1} | h_t)                        # exact; summed over routes/analyses if latent
  + λ_r · CE(rhythm_{t+1})                        # sound_stream
  + λ_f · CE(features_{t+1})                      # POS, gender, number, case (from analyzer)
  + λ_adv · GRL(case probe on h_sem)              # two_stream (optional)
```

BPC uses only the first term, measured on one text form (MEGA_PLAN §2.5).

---

## 4. Sizes (single 24 GB GPU)

| Part | Setting | Params |
|---|---|---|
| Backbone | 8 layers, d=512, 8 heads, SwiGLU, RoPE, RMSNorm | ~25M |
| Root encoder | E_cons 40×512, MLP 3·512→512, E_id 10k×256 (proj) | ~3.5M |
| Pattern operator | E_pat 2k×64, hypernet 64 → rank-8 U,V | ~0.6M |
| Affixes, routes, memory | E_mem 30k×512 (tied output, adaptive) | ~16M |
| In-slot decoder | 2-layer GRU/transformer, d=256 | ~2M |
| **Total** | | **~47M** |

The BPE and char baselines get the same total parameters and FLOPs (MEGA_PLAN §2.9).
Training on ~100M words at 4–10 epochs is a few GPU-days per run at this size.

---

## 5. Build order (each step is a runnable, measurable model)

| Step | Model | Flags on | Main question |
|---|---|---|---|
| M0 | char LM + BPE LM | baselines | the numbers to beat |
| M1 | plain slot LM (plan §3.4) | canonical analysis, additive | does one position per word work at all? |
| M2 | + root encoder | `root_enc=id+comp` | E-R1 open roots |
| M3 | + pattern operator | `pattern_op=lowrank` | E-P1 wug test |
| M4 | + copy route | `copy_route` | E-C1 |
| M5 | latent analysis | `latent_analysis` | E-L1: LM vs chooser |
| M6 | + sound stream, rhythm | `sound_stream` | E-W1/W2 |
| M7 | decoding tricks | `khalil`, `diacritize` | E-K1 poetry, E-D1 DER |
| M8 | wild ones | `two_stream`, taqālīb | E-S*, E-R2 |

M0–M1 need the scoring harness from the research report's tier 1. M5 can start
before our own generator exists, using AlKhalil's vowelled forms (§2.4).

---

## 6. Risks

- **BabyLM 2024:** explicit linguistic bias hurt on average. Every module must beat its
  own off-switch at matched compute, with 3 seeds, or it goes.
- **Analyzer noise** (5% wrong roots) caps M1–M4. M5 (latent) is the hedge.
- **Exactness:** any route that can spell the same word two ways must be summed (M5) or
  made impossible (canonical), or BPC is wrong.
- **Wug-test leakage:** held-out root×pattern pairs must be removed from training *in
  every surface form*, including the word memory.
