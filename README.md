# arllm — Arabic Phonetic LLM from Scratch

An experimental Arabic-first language model, built from scratch, whose unit is the **word
slot** instead of a subword token. Each word is factored the way Arabic grammar describes it:

- الجذر **root**: the consonant skeleton that carries the meaning (ك ت ب "writing"),
- الوزن **pattern**: the template of vowels and extra letters that shapes it (مَفْعُول "the
  thing done"),
- الزوائد **affixes**: proclitics, case and mood endings, pronoun suffixes,

with two fallbacks: a **word memory** for frequent irregular forms and function words, and a
**sound route** that spells names and loanwords letter by letter. Spelling, vowelling and
pronunciation are meant to be handled by deterministic rules; only the middle is learned.

This is a long-running research project. Most of it is experiments, and negative results are
kept and written up as carefully as positive ones.

See [MEGA_PLAN.md](MEGA_PLAN.md) for the full plan, specs and gates.

## Why

Subword tokenizers (BPE) cut Arabic words at arbitrary points. Arabic morphology is
non-concatenative: the root is interleaved with the pattern (كَتَبَ، كَاتِب، مَكْتُوب،
كُتُب), so the parts that carry meaning never appear as contiguous substrings. The bet,
and what has been measured so far:

1. **Density:** one position per word gives fewer positions, so a longer context for the
   same compute. *Measured:* 7.3 times fewer positions than a char model, but only 1.2 to
   1.3 times fewer than a 32k BPE, which needs 1.21 tokens per word on the training text
   and 1.33 on val. The plan's target of 2.5 times fewer than a 32k BPE is out of reach
   for a model with one position per word on this text. Against BPE with 1,000 tokens,
   the BPE vocabulary that scores best here, it is 2.5 times fewer (E52).
2. **Generalization:** a model that knows roots and patterns separately should handle a
   root–pattern combination it has never seen, which a string model has to guess from
   letters. *Measured:* on such words the slot model is 0.04 to 0.05 bits per character
   ahead of the char model, 0.55 ahead of BPE with 32k tokens and 0.13 ahead of BPE with
   1k; on rare words whose pair was seen it is 0.07 behind the char model and 0.03 behind
   BPE 1k.
3. **Vowelling for free:** if the model predicts the pattern, it predicts the diacritics, so
   diacritization becomes a side effect of language modeling. *Not tested yet.*

The measurable targets (density, bits per character against a fair baseline,
generalization on held-out root×pattern words, diacritic error rate) are in MEGA_PLAN §1.

## How a word becomes a slot

Until the rule-based generator exists, each diacritized word is split around the letters of
its root, which makes every split exactly reversible:

```
وَالْمَكْتُوبَةُ   root كتب
  prefix   وَالْ         (conjunction + article)
  pattern  مَ1ْ2ُو3      (root letters replaced by their position)
  suffix   َةُ           (last radical's mark, feminine ending, case)
```

Each word gets one route:

| Route | What | Share of training words |
|---|---|---|
| MORPH | root + pattern + prefix + suffix | 55% |
| MEMORY | one of the 30k most frequent words | 44% |
| SOUND | spelled out by a letter decoder | 0.6% |

The model is a decoder-only transformer (pre-norm RMSNorm, SwiGLU, RoPE) with one position
per word. The next word is predicted by a small in-slot chain, each step conditioned on the
earlier ones. In the current best model the order is route, prefix, root, pattern, suffix:
the prefix and the root are chosen from a table, and the pattern and the suffix are
written letter by letter. A word's probability is summed over the ways the model can
produce it: through root and pattern, as a memory entry, or spelled out whole. These
choices are recorded in [ADR-005](docs/adr/005-m1-slot-model.md).

The pattern here is not yet the grammarians' وزن. It is the written word between prefix
and suffix with the root letters replaced by their position, so there are 2,547 patterns
and 2,563 suffixes where the plan expected 1,000 to 2,000 and about 150.

## Data

| Source | Use | License |
|---|---|---|
| Tashkeela v0.3 (75.6M words, diacritized, mostly classical) | training and val text | GPL v2 |
| Quranic Arabic Corpus v0.4 | gold roots to score the analyzer | GPL |
| AlKhalil Morpho Sys 2 | candidate analyses | GPL v3 |
| CAMeL Tools 1.6 + msa-r13 DB | candidate analyses, context features | MIT + GPL v2 |

Every source is recorded in [data/licenses.yaml](data/licenses.yaml) before download. No
corpus text or anything derived from it is committed; it stays in `data/raw` and
`data/interim`.

No license has been chosen for this repository yet (open decision D3 in MEGA_PLAN §14).

## Status

**Where it stands (25 December 2026).** The slot model is compared with a char-level model
with the same backbone on Tashkeela, in bits per character (BPC, lower is better). Both
are trained on 20M words unless the row says otherwise:

| Question | Slot | Char | Basis |
|---|---|---|---|
| All text, 5,000 steps | 1.202 (26 min) | 1.201 (38 min) | means of 2 and 3 seeds; not separated |
| All text, 7,500 steps | 1.182 (39 min) | **1.171** (57 min) | one seed each |
| All text, equal training time (38–39 min) | **1.182** | 1.194 | one seed each |
| All text, 5,000 steps, trained on the whole text (72M tokens, E51) | **1.179** | 1.196 | one seed each |
| Words on root–pattern pairs never seen in training | **2.008** | 2.044 | 3 seeds each, no overlap; old slot data |
| The same test on the rebuilt slot data (E41) | **2.018** | 2.068 | one seed each; other held-out pairs |
| Rare words on seen pairs | 1.733 | **1.664** | 3 seeds each; old slot data |

- Trained on 20M words, the two are level at 5,000 steps and the char model is ahead at
  7,500; the slot model is ahead at equal training time and on root–pattern pairs it has
  never seen.
- Trained on the whole text for 5,000 steps (E51, one seed each), the slot model is 0.018
  ahead. The added text is all classical: both models get better on the classical val
  documents (slot 1.071 to 1.005, char 1.071 to 1.032) and worse on the modern ones
  (1.538 to 1.624 and 1.512 to 1.622), which are 28% of the val characters.
- Subword baselines at 32k and 64k tokens (E42 to E49): the slot model (1.202) is ahead
  of BPE and MorphBPE at 32k tokens (1.260 and 1.236, two seeds each), at 64k (1.292 and
  1.263) and at its own parameter count (1.249 and 1.224), with forward FLOPs on either
  side of its own. On words with an unseen root–pattern pair BPE scores 2.564 and
  MorphBPE 2.740.
- BPE with smaller vocabularies (E52): BPE gets better as the vocabulary shrinks, to
  1.210 at 1k tokens (two seeds). That model uses 1.05 times the slot model's forward
  FLOPs and is 0.008 behind it; on words with an unseen root–pattern pair it scores
  2.148 against 2.018. Given a larger backbone (width 768, 10 layers, 71.6M parameters
  against the slot model's 75.5M) BPE 1k scores 1.175, which is 0.027 ahead of the slot
  model in the same 26 minutes of training, at 2.8 times the forward FLOPs. Given 10,000
  steps (25 minutes) the small one scores 1.179. One seed each. The larger backbone does
  not help on unseen pairs (2.145).
- The slot model with the same larger backbone (E53, one seed): 1.185, so BPE 1k is 0.010
  ahead with the backbone and the training time equal (27 and 26 minutes). The slot
  model uses 0.67 of BPE 1k's forward FLOPs and has twice its parameters (146.5M). The
  larger backbone gives the slot model 0.017 and BPE 1k 0.035. On words with an unseen
  root–pattern pair it helps neither (slot 2.032, BPE 1k 2.145), so the slot model stays
  0.11 ahead there.
- The char model (1.201) is ahead of every subword run with the same backbone and steps.
- The model that reaches these scores writes the pattern and the suffix letter by letter.
  Choosing them from a table, as first planned, was worse (E17, E24).
- What the root-and-pattern part adds (E50, one seed per model): the same model without
  it, with the word memory and the letter decoder kept, scores 1.259 on all text against
  1.202, level with BPE 32k, and 2.261 against 2.018 on words with an unseen root–pattern
  pair. With every word spelled by the letter decoder it scores 1.277. The letter decoder
  has one size (3 layers, width 256); a larger one was not tried.
- Not run yet: the plan's ablations; a second seed with the larger backbone; a larger
  letter decoder; MorphBPE below 32k tokens; on the whole training text, a second seed,
  more than 5,000 steps and the subword baselines.
- Not done yet: a human check of the analyzer on Tashkeela.

**Gates (MEGA_PLAN §5 and §6), as measured so far.** Phase 1, the slot model against the
BPE baseline. The plan names 32k BPE; the best BPE vocabulary found is 1k (E52), so both
are given. Which one the gate is read against is open (decisions D7 and D8):

| Condition in the plan | Measured | Status |
|---|---|---|
| BPC no higher than BPE at equal parameters and at equal FLOPs, beyond seed noise | Slot 1.202 (two seeds). BPE 32k: 1.260 with the same backbone (two seeds, 0.73 times the slot model's forward FLOPs) and 1.249 at equal parameters (one seed, 1.35 times). BPE 64k: 1.292 (one seed, 0.93 times). BPE 1k: 1.210 with the same backbone (two seeds, 1.05 times) and 1.175 at equal parameters (one seed, 2.80 times). With that larger backbone the slot model scores 1.185 (E53, one seed, 146.5M parameters, 1.89 times) | Holds against BPE 32k and 64k on every run made. Against BPE 1k it holds at equal FLOPs, by 0.008, and does not hold at equal parameters, where the slot model is 0.027 behind. With the larger backbone for both, the slot model is 0.010 behind, with 0.67 of the FLOPs and twice the parameters. Missing: a slot model at 2.80 times the FLOPs, second seeds and a learning-rate sweep with the larger backbone, and a sweep for the current slot model |
| New words and broken plurals: 10 points of accuracy above BPE | Accuracy is not measured and the plurals set is not built. In bits per character on words with an unseen root–pattern pair: slot 2.018, BPE 32k 2.564, BPE 1k 2.148 with the same backbone and 2.145 at equal parameters; the slot model with the larger backbone 2.032 (one seed each) | Not measured as defined |
| Half of BPE's positions or fewer | 0.83 of BPE 32k's positions on the training text, 0.75 on val. Of BPE 2k's: 0.49 and 0.47. Of BPE 1k's: 0.39 on both | Not met against BPE 32k, and out of reach there with one position per word on this text. Met against BPE 2k and 1k |
| Characters per second at least 0.7 of BPE's | Against BPE 32k: 0.50 of the model with the same backbone (26 min against 13), 0.65 to 0.77 of the two at equal parameters (17 and 20 min). Against BPE 1k: 0.47 with the same backbone (12 min), 0.98 at equal parameters (26 min), and 0.96 with the larger backbone for both (27 min against 26) | Not met with the 512 × 8 backbone for both. At equal parameters borderline against BPE 32k and met against BPE 1k; met with the 768 × 10 backbone for both. Single timed runs |
| Ablations F1 to F5 and the morpheme-sequence model M0 | Not run. MorphBPE (E42) is the nearest run to M0. E50 takes out the root-and-pattern chain, which is not one of the plan's ablations: 1.259 against 1.202 | Open |

Phase 0, which has not been reviewed (the M1 prototype was started before it):

| Condition in the plan | Measured | Status |
|---|---|---|
| Round trip through the generator: 99.9% of Tashkeela word tokens, 99.5% on the Quranic corpus | There is no generator. M1 cuts each written word around its root letters, which is reversible by construction | Not applicable yet |
| Root accuracy on the Quranic Arabic Corpus at least 95% | About 95% (95.30% with the rules, 95.12% without) | Met at the margin, on Quranic text only. No human check on Tashkeela |
| Pattern accuracy at least 90% | The Quranic corpus has no pattern tags to score against | Not measurable as defined |
| At most 1.05 slots per word | One slot per token, where a token is an Arabic word or one non-Arabic character. Slots per space-separated word are not counted | Not measured as defined |
| Route mix: root and pattern for at least 70% of tokens, spelled for at most 5% | Training text: 55% root and pattern, 44% memory, 0.6% spelled. Val: 49%, 49% and 2.2% | Root-and-pattern share not met |
| Tokenizer speed of 20,000 words per second per core | Not measured | Open |

**Phase 0 (rule engine and tokenizer):** in progress.

- Normalizer, with separate Uthmani and Imla'i script modes (ADR-002).
- Document-level Tashkeela split (ADR-003).
- Morphological analyzer (ADR-001): AlKhalil candidates + CAMeL context + a learned chooser.
  The word's own diacritics rule out the analyses they contradict, and a few rules sit around
  the chooser (fixed words such as بن, CAMeL's root when AlKhalil has no analysis, one-letter
  words). Root accuracy on the Quranic Arabic Corpus is about 95% (95.30% with the rules,
  95.12% without).
- Analyzer on Tashkeela: a 300-word hand check is still waiting for annotation. A pass by
  Claude over the same words (a model check, not the hand check) put root accuracy at 93.3%
  before the fixes above: 94.5% on classical text, 91.0% on modern
  ([report](reports/analyzer_scores/tashkeela_annotation_claude.md)). The fixes were written
  from the errors in that sample, so it can no longer measure accuracy; a fresh sample is
  needed.
- Slot data: the runs up to E37 used data built before the fixes (about 1.0% of its training
  words are بن with the wrong root). `data/interim/slots_v2` is rebuilt with them; 2.3% of
  its training words have another root.
- Not started: the rule-based generator, the phonetic converter and the rhythm tagger.
  Their packages are empty, so nothing phonetic is built yet; the spelled route writes
  letters, not sound units.

**Phase 1 prototype (M1):** the slot LM against a char-level model with the same backbone,
both trained on 20M Tashkeela words and for 5,000 steps unless the row says otherwise
(25M-parameter backbone, RTX 4090). Val bits per character, lower is better:

| Model | Val BPC | Train time |
|---|---|---|
| Char model (seed 0; three seeds give 1.194, 1.206, 1.203, mean 1.201) | 1.194 | 38 min |
| Slot LM, first version | 1.299 | 7 min |
| Slot LM + weight decay 0.8 | 1.282 | 12 min |
| + summed derivations in training | 1.250 | 12 min |
| + transformer letter decoder | 1.227 | 21 min |
| + prefix first, spelled pattern and suffix, deeper root head (E30) | 1.212 | 20 min |
| + the chosen root reshapes the pattern step's input, through an MLP (E33) | 1.204 | 27 min |
| + the root hidden from that MLP on 20% of training words (E36) | 1.205 | 20 min |
| + slot data rebuilt with the corrected analyzer (E38) | 1.202 | 26 min |
| + 7,500 training steps instead of 5,000 (E39, one seed) | 1.182 | 39 min |
| Char model, 7,500 steps (E40, one seed) | 1.171 | 57 min |
| BPE 32k, same backbone (E42 and E46, two seeds: 1.262 / 1.257) | 1.260 | 13 min |
| MorphBPE 32k, same backbone (E42 and E46, two seeds: 1.235 / 1.237) | 1.236 | 19 min |
| BPE 32k at 76M parameters, 19 layers (E47, one seed) | 1.249 | 20 min |
| MorphBPE 32k at 74M parameters, width 768 (E47, one seed) | 1.224 | 24 min |
| BPE 64k, same backbone (E49, one seed) | 1.292 | 21 min |
| MorphBPE 64k, same backbone (E49, one seed; batch in two halves) | 1.263 | 34 min |
| Slot model without the root-and-pattern chain: word memory and letter decoder (E50, one seed) | 1.259 | 30 min |
| Every word spelled by the letter decoder, ids as input (E50, one seed) | 1.277 | 13 min |
| Every word spelled by the letter decoder, letters as input (E50, one seed) | 1.306 | 21 min |
| Slot LM trained on the whole training text, 72M tokens (E51, one seed) | 1.179 | 37 min, with other load on the machine |
| Char model trained on the whole training text (E51, one seed) | 1.196 | 39 min |
| BPE 16k, same backbone (E52, one seed) | 1.243 | 10 min |
| BPE 8k, same backbone (E52, one seed) | 1.231 | 9 min |
| BPE 4k, same backbone (E52, one seed) | 1.221 | 9 min |
| BPE 2k, same backbone (E52, two seeds: 1.217 / 1.221) | 1.219 | 10 min |
| BPE 1k, same backbone (E52, two seeds: 1.212 / 1.209) | 1.210 | 12 min |
| BPE 2k with 10 layers, at the slot model's FLOPs (E52, one seed) | 1.211 | 12 min |
| BPE 1k at 72M parameters, width 768, 10 layers (E52, one seed; batch in two halves) | 1.175 | 26 min |
| BPE 1k, same backbone, 10,000 steps (E52, one seed) | 1.179 | 25 min |
| Slot LM with the 768 × 10 backbone, 146.5M parameters (E53, one seed; batch in two halves) | 1.185 | 27 min |

What we have learned so far, in short. One paragraph per experiment is in
[reports/m1/README.md](reports/m1/README.md), the full log in
[reports/m1/e1_findings.md](reports/m1/e1_findings.md).

- **Against the char model** (same backbone, a third of the slot model's parameters): level
  at 5,000 steps (1.202 against 1.201), behind at 7,500 steps (1.182 against 1.171), ahead
  at equal training time, and 3.8 times cheaper in forward FLOPs per step (E37 to E40,
  E48). Trained on the whole text in place of 20M words it is 0.018 ahead at 5,000 steps
  (1.179 against 1.196, one seed each; E51).
- **Against subword models:** ahead of BPE and MorphBPE at 32k and 64k tokens in every
  comparison made (E42 to E49). But BPE gets better as its vocabulary shrinks, down to
  1k tokens, and the char model, which has no merges, is better than all of them with
  the same backbone and steps. So 32k BPE is a weak baseline on this text (E52).
- **Against the best BPE found, 1k tokens (E52):** 0.008 ahead at equal forward FLOPs
  (1.202 against 1.210, two seeds each). Behind once BPE 1k is given the slot model's
  parameter count (1.175, at 2.8 times the FLOPs) or its training time (1.179 after
  10,000 steps, at 2.1 times the FLOPs), one seed each. Per FLOP the slot model is not
  behind, per minute it is: in a second of training it does 0.35 to 0.45 times the
  forward FLOPs of BPE 1k and the char model. MorphBPE was not tried below 32k.
- **A larger backbone helps BPE 1k twice as much as the slot model (E53).** With width
  768 and 10 layers for both, the slot model scores 1.185 and BPE 1k 1.175: BPE 1k is
  0.010 ahead in the same training time, with 1.5 times the slot model's FLOPs and half
  its parameters. The slot model stays ahead on frequent words and on unseen
  root–pattern pairs. Its letter decoder was left at its size. For the slot model,
  7,500 steps with the small backbone gave as much (1.182) for fewer FLOPs. One seed
  each.
- **Unseen root–pattern pairs:** the slot model is 0.04 to 0.05 ahead of the char model
  (E25, E26, E35, E41), 0.55 ahead of BPE 32k (E44) and 0.13 ahead of BPE 1k (E52). A
  larger backbone helps neither model on these words; with it for both, the slot model
  is 0.11 ahead (E53). On rare words whose pair was seen, the char model is 0.07 ahead
  and BPE 1k 0.03 (0.05 with the larger backbone for both).
- **What made the slot model work was letting it write letters.** First the fallbacks:
  summing a word's probability over the ways to produce it, and a better letter decoder
  (E4, E5: 1.282 to 1.227). Then the root-and-pattern route itself: writing the pattern
  (E17) and the suffix (E24) letter by letter in place of choosing them from a table,
  which had memorized which patterns go with each root.
- **What is left of the factoring** is the prefix and the root as table entries, chosen in
  the order prefix, root, pattern, suffix (E28), with the chosen root reshaping the input
  of the pattern step (E32 to E36).
- **The root-and-pattern chain is what puts the word-level model ahead of BPE (E50).**
  Taking it out and keeping the word memory and the letter decoder costs 0.057 on all
  text (1.259, the level of BPE 32k), 0.13 on rare words and 0.24 on words with an unseen
  root–pattern pair. With every word spelled by the letter decoder the model scores
  1.277. The char model reaches the slot model's score without any of these parts, at
  3.8 times the forward FLOPs. One seed per model and one letter decoder size; the model
  without the chain was not given the slot model's parameter count.
- **More text helps on the kind of text that is added (E51).** The whole training text
  has 3.6 times the tokens of the 20M set, and all of the addition is classical. At the
  same 5,000 steps both models get better on the classical val documents (slot by 0.066,
  char by 0.040) and worse on the modern ones (by 0.087 and 0.110), whose share of the
  training text falls from 4.8% to 1.3%. On all val text the slot model gains 0.023 and
  the char model nothing. Most of the gain is on text that is not shared word for word
  with the training documents. One seed each, and 1.1 passes over the text.
- **What did not help:** the letters of every word as input (E3); a root head that ignores
  the pattern, and mixes of two root heads (E7 to E9, E11, E13, E15); a second root head
  (E27); the pattern transforming the root's input vector (E31); another learning rate
  for the subword baselines (E43). Writing the root as its radicals gave small gains on
  unseen pairs in some settings (E10, E12, E14); writing the pattern gave more and
  replaced them.
- **Every model overfits this text.** Train BPC is 0.76 to 0.84 at 5,000 steps, against
  1.20 to 1.29 on val. Weight decay 0.8 helped both models (1.299 to 1.282 for the slot
  model, 1.216 to 1.194 for the char model). On the whole text, where 5,000 steps are 1.1
  passes in place of 4.1, it is 0.83 and 0.87 against 1.18 and 1.20 (E51).
- **Seeds:** the char model's three seeds span 0.012, the slot model's two 0.001 and the
  subword models' two 0.003 to 0.004. Smaller differences are not results.

**Choosing the next experiment (ADR-004):** the run records in `reports/m1` are also
replayed as discovery trees, one per data split, to score exploration policies offline
(Dream-RSI, arXiv 2609.14858), with SimpleTES's RPUCG selector (arXiv 2604.19341) among
them. `uv run arllm explore plan` names the configurations the next batch should start
from; `uv run arllm explore improve` re-scores the policies after each batch. Round 3
keeps `rpucg:lam=0.1,gamma=0.8` (replay value 0.310 against 0.300 for greedy, two worlds
of 23 and 33 attempts; [report](reports/explore/round_03.md)). Runs on the rebuilt slot
data (`slots_v2`, E38) sit in the tree of the original full split, since their val BPC
compares directly. See
[docs/design/exploration.md](docs/design/exploration.md).
Literature reviews that feed the experiment list are in [reports/](reports/).

## Related work

- **MorphBPE** (Asgari et al., arXiv 2502.00894): BPE whose merges never cross a morpheme
  boundary. Used here as a baseline, with this project's own prefix | stem | suffix split
  in place of the paper's segmenters, so it is the paper's algorithm and not its tokenizer.
  The paper states that the method is under a US provisional patent application.
- **Semitic Root Encoding** (Hatch and Richardson, ArabicNLP 2025): a root token and a
  template token per stem, tested on machine translation. The nearest design to the slot.
- **SPLINTER** (Gazit et al., arXiv 2503.14433): rearranges Hebrew, Arabic and Malay words
  so the root letters sit together before subword tokenization.
- **Factored language models for Arabic** (speech recognition, about 2003–2010): words as
  bundles of root, pattern and affix features, before neural models.
- **Morphemes Without Borders** (Alakeel et al., arXiv 2603.15773): finds that a
  tokenizer's fit to root-and-pattern morphology does not predict how well an LLM generates
  morphology. Evidence against the bet above.

These were found by web search and read as summaries, not in full.

## Setup

Windows or Linux, Python managed by [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --group dev
uv run pytest
```

Optional extras:

```powershell
uv sync --group dev --extra morph   # CAMeL Tools (analyzer)
uv sync --group dev --extra train   # PyTorch (models)
```

## Reproducing M1

First download Tashkeela with `scripts/fetch.py <source_id> <url>`, using the source
recorded in `data/licenses.yaml`. Then build the slot arrays, train both models, and compare
them word by word:

```powershell
uv run --extra morph --extra train python scripts/build_slots.py
```

```powershell
uv run --extra train python scripts/train_m1.py --model slot --wd 0.8 --speller tf --marginal
```

That is the early configuration. The best one so far (E38) is:

```powershell
uv run --extra train python scripts/train_m1.py --model slot --steps 5000 --wd 0.8 --order prefix_root_pattern --pattern-head spell --suffix-head spell --speller tf --marginal --canon-aux 0.3 --root-mlp --compose-out mlp --out-drop 0.2
```

`build_slots.py` now writes the corrected roots. The runs up to E37 used slot data built
before the analyzer fixes; E38 used the same command with `--out data/interim/slots_v2`
and trained with `--data data/interim/slots_v2`.

By default `build_slots.py` cuts each training document at 1M tokens and stops at 20M.
E51 used the whole training text (72M tokens; the build took 17 minutes and writes 4.4 GB)
and trained both models with `--data data/interim/slots_v2_all`:

```powershell
uv run --extra morph --extra train python scripts/build_slots.py --out data/interim/slots_v2_all --train-words 1000000000000 --doc-cap 1000000000000
```

Three options take the root-and-pattern parts out, for the ablation of E50: `--spell-only`
has every word written by the letter decoder alone, and `--inputs letters` builds a word's
input vector from its letters alone. With both, nothing from the analyzer reaches the
model:

```powershell
uv run --extra train python scripts/train_m1.py --model slot --steps 5000 --wd 0.8 --speller tf --spell-only --inputs letters --data data/interim/slots_v2
```

`--no-morph` keeps the word memory and the letter decoder and drops only the
root-and-pattern chain: a word the analyzer split is given out by its memory id if it has
one, and spelled otherwise (`--letters gru` lets spelled words show the backbone their
letters in order):

```powershell
uv run --extra train python scripts/train_m1.py --model slot --steps 5000 --wd 0.8 --speller tf --no-morph --letters gru --marginal --canon-aux 0.3 --data data/interim/slots_v2
```

```powershell
uv run --extra train python scripts/train_m1.py --model char --wd 0.8 --accum 3
```

```powershell
uv run --extra train python scripts/compare_m1.py --slot m1_slot_s0 --char m1_char_s0
```

For the subword baselines, tokenize the same text with BPE or MorphBPE and train the
subword model on it:

```powershell
uv run --extra train python scripts/build_bpe.py --out data/interim/bpe/bpe32k
```

```powershell
uv run --extra train python scripts/build_bpe.py --morph --out data/interim/bpe/morph32k
```

```powershell
uv run --extra train python scripts/train_m1.py --model bpe --tokens data/interim/bpe/bpe32k --data data/interim/slots_v2 --steps 5000 --wd 0.8
```

E52 used smaller vocabularies (`--vocab 16000` down to `--vocab 1000`) and trained the 1k
one with a larger backbone as well. E53 trained the slot model with the same three
options (`--d-model 768 --layers 10 --accum 2`) added to its command above:

```powershell
uv run --extra train python scripts/build_bpe.py --vocab 1000 --out data/interim/bpe/bpe1k
```

```powershell
uv run --extra train python scripts/train_m1.py --model bpe --tokens data/interim/bpe/bpe1k --data data/interim/slots_v2 --steps 5000 --wd 0.8 --d-model 768 --layers 10 --accum 2
```

For the held-out pair test (subword runs are scored with `--bpe`), build a separate split with `build_slots.py --out
data/interim/slots_e6 --holdout 0.2`, train with `--data data/interim/slots_e6`, and score
with `scripts/eval_heldout.py`; `scripts/eval_roles.py` splits the cost by character role. Checkpoints go to `data/interim/runs/`; metrics (numbers
only) go to `reports/m1/`. `scripts/report_m1.py` lists every run record in
`reports/m1/runs.md`.

## Layout

| Path | Contents |
|---|---|
| `src/arllm/normalize` | Unicode cleanup, tatweel removal, diacritic ordering, Uthmani mode |
| `src/arllm/data` | Tashkeela and QAC readers, Buckwalter, license registry |
| `src/arllm/morph` | AlKhalil and CAMeL wrappers, chooser, weak-radical recovery, scoring |
| `src/arllm/tokenizer` | Word slots: reversible root split, routes; BPE and MorphBPE for the baselines |
| `src/arllm/model` | Transformer backbone, slot LM, char baseline |
| `src/arllm/explore` | Discovery trees from run records, replay, exploration policies |
| `src/arllm/generator`, `phonetics`, `rhythm` | WordSlot → word, pronunciation, arud (planned) |
| `scripts/` | Download, analyzer scoring, slot and subword building, training, comparisons |
| `configs/` | Data splits, experiment configs, exploration policy state and candidates |
| `docs/adr/` | Architecture decision records |
| `docs/design/` | Design proposals, e.g. the slot network |
| `reports/` | Research reports, analyzer scores, M1 results and findings |
| `data/licenses.yaml` | License registry for every data source |

## Rules

- No data source is downloaded before it has an entry in `data/licenses.yaml`.
- No corpus text, or anything derived from it, is committed.
- Every deterministic component has unit tests, golden tests and a corpus round-trip report.
- Every design choice gets an ADR in `docs/adr/`.
- Every experiment is written up with its numbers, including the ones that did not work.
