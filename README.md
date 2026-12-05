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
كُتُب), so the parts that carry meaning never appear as contiguous substrings. The bet:

1. **Density:** one position per word gives several times fewer positions than BPE, so a
   longer context for the same compute.
2. **Generalization:** a model that knows roots and patterns separately should handle a
   root–pattern combination it has never seen, which a string model has to guess from
   letters.
3. **Vowelling for free:** if the model predicts the pattern, it predicts the diacritics, so
   diacritization becomes a side effect of language modeling.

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
| SOUND | spelled out by a letter decoder | 0.7% |

The model is a decoder-only transformer (pre-norm RMSNorm, SwiGLU, RoPE) with one position
per word. The next word is predicted by a small in-slot chain: route, then pattern, then
root, then affixes, each conditioned on the earlier parts. A word's probability can also be
summed over its other derivations (via memory, or spelled).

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

## Status

**Where it stands (5 December 2026).** The slot model is compared with a char-level model
of the same size on Tashkeela, in bits per character (BPC, lower is better):

| Question | Slot | Char | Basis |
|---|---|---|---|
| All text, 5,000 steps | 1.202 (26 min) | 1.201 (38 min) | means of 2 and 3 seeds; not separated |
| All text, 7,500 steps | 1.182 (39 min) | **1.171** (57 min) | one seed each |
| All text, equal training time (38–39 min) | **1.182** | 1.194 | one seed each |
| Words on root–pattern pairs never seen in training | **2.008** | 2.044 | 3 seeds each, no overlap; old slot data |
| The same test on the rebuilt slot data (E41) | **2.018** | 2.068 | one seed each; other held-out pairs |
| Rare words on seen pairs | 1.733 | **1.664** | 3 seeds each; old slot data |

- The char model is ahead on all text at equal steps; the slot model is ahead at equal
  training time and on root–pattern pairs it has never seen.
- Subword baselines (E42 to E49): a 32k BPE model, which the Phase 1 gate is defined
  against (MEGA_PLAN §6), scores 1.260 on all text and a 32k MorphBPE model 1.236 (two
  seeds each), against 1.202 for the slot model and 1.201 for the char model at the same
  5,000 steps. A sweep of three learning rates (E43) does not improve either number. On
  words on unseen root–pattern pairs (E44, one seed each) BPE scores 2.564 and MorphBPE
  2.740, against 2.018 for the slot model and 2.068 for the char model. Grown to the
  slot model's 75M parameters (E47, one seed each), the best BPE run scores 1.249 and
  the best MorphBPE run 1.224. In forward FLOPs per step (E48) the slot model lies
  between the two BPE sizes and below every MorphBPE run. With 64k tokens (E49, one seed
  each) both get worse: 1.292 and 1.263. Still open for the gate as written: a second
  seed and a learning-rate sweep at 75M.
- Not done yet: a human check of the analyzer on Tashkeela.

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

**Phase 1 prototype (M1):** the slot LM against a char-level model with the same backbone,
both trained on 20M Tashkeela words (25M-parameter backbone, RTX 4090; 5,000 steps unless
the row says otherwise). Val bits per character, lower is better:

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

What we have learned so far:

- **All text.** The first slot models trailed the char model by 0.03–0.04 BPC and trained
  2–5× faster. The changes found on held-out pairs (E17–E28) brought the slot model to 1.212
  (E30), the root-on-context MLP to 1.205 (E33, E36), and slot data rebuilt with the
  corrected analyzer to 1.202 (E38: 1.202 and 1.203).
- **The char baseline has a wide seed spread.** Three seeds give 1.194, 1.206 and 1.203
  (E37); the single run used until then was the best of the three. At 5,000 steps the two
  models are not separated (slot mean 1.202, char mean 1.201).
- **More steps help both, the char model more.** At 7,500 steps the slot model reaches 1.182
  in 39 minutes (E39) and the char model 1.171 in 57 minutes (E40), one seed each. At equal
  steps the char model is 0.012 ahead; at equal training time the slot model is ahead
  (1.182 against 1.194 in 38 minutes).
- Its deficit is generalization, not fit: train BPC is the same for both models.
- The first gains (E1–E5) came from the fallbacks (word memory, letter decoder). The later
  ones (E17–E28) came from the root-and-pattern route itself.
- **Held-out root–pattern pairs:** 1,863 pairs were removed from training (each root and
  pattern still appears in other words), and the models are scored on the 9,043 val words
  built from them. The char model won until E24; the slot model now wins on unseen pairs
  and still trails on all val:

  | Run | Root head | Unseen pairs | All val |
  |---|---|---|---|
  | E6 | given the pattern (default) | 2.25 (letter decoder: 2.20) | 1.33 (1.29) |
  | E7 | root first, then pattern | 2.22 | 1.33 |
  | E7 | ignores the pattern | 2.13 | 1.52 |
  | E8 | learned mix of both | 2.26 (letter decoder: 2.21) | 1.33 (1.29) |
  | E9 | mix trained on a second set of set-aside pairs | 2.25 (2.20) | 1.36 (1.29) |
  | E10 | root written letter by letter (radicals) | 2.18 (2.22) | 1.37 (1.30) |
  | E11 | learned mix of the id and radical heads | 2.26 (2.20) | 1.33 (1.29) |
  | E12 | the same mix, each head trained on its own loss | 2.21 (2.18) | 1.33 (1.28) |
  | E13 | E12, with the mix weight fitted on set-aside pairs | 2.22 (2.20) | 1.36 (1.29) |
  | E14 | E12 over 3 seeds (E6 over 3 seeds: 2.26 (2.20)) | 2.21 (2.18) | 1.33 (1.28) |
  | E15 | id and letter scores added per root, normalized | 2.29 (2.24) | 1.35 (1.30) |
  | E17 | root first, then the pattern spelled letter by letter | **2.09** (2.19) | 1.32 (1.29) |
  | E18 | E17 over 3 seeds (GRU) | **2.09** | 1.32 |
  | E19 | E17 with the transformer letter decoder, plus a loss on the root-and-pattern route | **2.07** | 1.29 |
  | E20 | E19 over 3 seeds (E6 with this decoder over 3 seeds: 2.20) | **2.07** | 1.29 |
  | E21 | E19 with the extra loss weighted 0.3 (0.1: 2.07, 1.28) | **2.05** | **1.28** |
  | E22 | E21 over 3 seeds (weight 0.1: 2.06, 1.27) | **2.05** | **1.27** |
  | E24 | E21 with the suffix also spelled letter by letter (GRU: 2.05, 1.31) | **2.02** | **1.26** |
  | E25 | E24 over 3 seeds | **2.02** | **1.26** |
  | E27 | E24 with a deeper root head (two root heads: 2.01, 1.27) | **2.01** | **1.26** |
  | E28 | prefix first, then root, pattern, suffix (with the deeper root head: 2.00, 1.26) | **2.00** | **1.26** |
  | E29 | E28 with the deeper root head, over 3 seeds | **2.00** | 1.26 |
  | E31 | E29 setup, the pattern also scales the root's input vector (one seed) | **2.00** | 1.26 |
  | E32 | E29 setup, an MLP over context and root before the pattern head (one seed) | 2.02 | **1.25** |
  | E34 | E32 with the root hidden from the MLP on 20% of training words (one seed) | **2.00** | **1.25** |
  | E35 | E34 over 3 seeds | 2.01 | **1.25** |
  | E26 | char model over 3 seeds | 2.04 | **1.25** |

  The root head given the pattern has memorized which roots go with each pattern, so a new
  pair gets little probability. Ignoring the pattern, mixing the two heads, or training the
  mix on set-aside pairs (deleted interpolation) all fail for the same reason: on new-pair
  words both root heads score the true root at or below chance (11–15 bits, uniform is 11.9).
  Writing the root as its radicals (E10) is the first change that helps unseen pairs (−0.07
  with the GRU decoder), but it costs fit on seen roots (+0.04 on all val), and with the
  transformer letter decoder the gain disappears. The id head and the radical head are good at
  different words. Mixing the two heads end to end (E11) fails: the gate goes to the id head
  early and the radical head, starved of gradient, never learns. Training each head on its
  own loss (E12) fixes that and is the first change that helps unseen pairs at no cost
  elsewhere (−0.04 GRU, −0.03 transformer decoder; one seed), but the mix weight cannot tell
  new pairs apart. Fitting it on set-aside pairs (E13) does not help either: the weight is
  set before the root is chosen, so it cannot know the pair is new. Over three seeds (E14)
  the E12 gain holds: −0.047 (GRU) and −0.021 (transformer decoder) on unseen pairs, with a
  seed range under 0.01, and no cost elsewhere. Combining the heads per root (E15) is worse:
  the letter-and-pair scores can pin down a whole root, so they memorize as the id head did.
  Every root head so far scores the true root of a new pair at 10–11.5 bits (uniform: 11.9).
- **Where the gap really is (E16):** splitting the cost by character role shows the slot
  model's root already costs the same as (E6) or less than (E12) the char model's root letters
  on unseen pairs. The char model wins on the pattern (0.47 vs 0.67 BPC), the suffix (0.21 vs
  0.27) and the word boundary, and the pattern gap is the same on seen pairs.
- **Root first, pattern spelled (E17):** picking the root first and then writing the pattern
  letter by letter brings the GRU model to 2.09 on unseen pairs (E6: 2.25, char: 2.04), 80% of
  the gap closed, at no cost elsewhere (one seed). The id pattern head had memorized which
  patterns each root takes. With the transformer letter decoder the gain is lost: marginal
  training moves the mass to spelling the whole word. Over three seeds (E18) the GRU gain
  holds: 2.090 against 2.257 for E6, seed range under 0.01.
- **Fixing the transformer letter decoder (E19):** training stays on the summed probability,
  but the root-and-pattern route's own loss is added to the gradient, so spelling can no
  longer take all the mass. With the spelled pattern this gives 2.07 on unseen pairs, the
  best slot result so far and 0.03 from the char model (one seed). All val costs +0.008,
  because the word memory is used less. The extra loss alone, without the spelled pattern,
  does not help (2.22 vs 2.20). Over three seeds (E20) the gain holds: 2.070 against
  2.202 for E6, seed range 0.012, and all val +0.004, within seed noise. A smaller weight (E21) is
  better everywhere: at 0.3 the model reaches 2.05 on unseen pairs, 0.007 from the char
  model, and 1.275 on all val, the best slot result so far (one seed). At weight 1.0 the
  extra loss was starving the word memory. Over three
  seeds (E22) weight 0.3 gives 2.046 on unseen pairs, level with the char model (2.044),
  and 1.273 on all val (E6: 1.285). Weights 0.1 and 0.3 are within seed noise of each
  other. The remaining gap to the char model is in rare words on seen pairs (1.80 vs
  1.66).
- **What is left (E23):** by character role, the pattern gap on seen pairs is closed (+0.01
  BPC against the char model; it was +0.26). The rest of the gap on rare words is the suffix
  (+0.09), the root (+0.06, now chosen before the pattern) and the route choice
  (+0.04–0.08). On unseen pairs the slot root is 0.14 cheaper than the char model's and
  the pattern 0.14 dearer.
- **Spelled suffix (E24):** writing the suffix letter by letter, like the pattern, helps
  everywhere with both decoders. The best model is at 2.016 on unseen pairs, below the char
  model (2.044), and at 1.263 on all val (char: 1.248; E6: 1.288). Over three seeds (E25)
  it holds: 2.016 on unseen pairs (range 0.005, every seed below the char model's one
  seed) and 1.264 on all val. The gap that remains is in rare words on seen pairs (1.78
  vs 1.66). With three char seeds as well (E26) the result stands: 2.016 against
  2.044 on unseen pairs, ranges 0.005 each and no overlap. The char model keeps its lead
  on all val (1.248 vs 1.264).
- **The root, chosen first (E27):** neither a second, letter-by-letter root head nor a
  deeper root head lowers the root's cost on seen pairs (0.91 vs 0.85 BPC for the char
  model). The second head costs fit on common words (all val +0.007). The deeper head
  gives a small gain elsewhere (all val 1.258, one seed). The root's gap is not a head
  problem: the char model reads the prefix and the pattern's first letters before the
  root, and the slot model does not.
- **Prefix first (E28):** choosing the prefix before the root moves cost from the stem to
  the prefix and saves a little: 2.00 on unseen pairs (E24: 2.016), and rare words on seen
  pairs go from 1.78 to 1.76 with the deeper root head (char: 1.66). The pattern is now
  cheaper than the char model's on seen pairs; the root (0.89 vs 0.85) and the prefix
  (0.20 vs 0.17) are not. All val barely moves (1.258–1.260). One seed. Over three seeds
  (E29) the gain holds on every group: 2.003 on unseen pairs (char: 2.044), 1.757 on rare
  words on seen pairs (char: 1.664) and 1.257 on all val (char: 1.248), with no seed
  overlap against E24.
- **Letting the pattern transform the root's input vector does not help (E31).** Instead of
  adding root and pattern vectors, the pattern also acts on the root's vector: as a gain per
  dimension (2.001 on unseen pairs, 1.753 on rare words on seen pairs, 1.255 all val) or as
  a rank-8 matrix (2.013, 1.754, 1.259). The additive model's three seeds span 1.998–2.006,
  1.755–1.759 and 1.256–1.258, so neither is a measurable gain. One seed each, input side
  only.
- **Letting the root transform the pattern head's input trades unseen pairs for seen ones
  (E32).** An MLP over the context and the chosen root, before the pattern is spelled, cuts
  rare words on seen pairs from 1.757 to 1.724 and all val from 1.257 to 1.249, level with
  the char model (1.248). Unseen pairs rise from 2.003 to 2.017, still below the char model
  (2.044). The whole change is in the pattern cost: the head learns which patterns each root
  takes, which helps on seen pairs and hurts on new ones. One seed. On the full split (E33)
  it gives 1.204 and 1.207 against 1.212 and 1.214 without it.
- **Hiding the root from that MLP on 20% of training words reduces the loss on unseen
  pairs (E34).** Unseen pairs return to 2.005 (additive 2.003, MLP 2.017), rare words on
  seen pairs stay at 1.732 (additive 1.757, MLP 1.724), and all val is 1.247 against 1.248
  for the char model. Hiding it on 50% is no better. Over three seeds (E35): 2.008 on
  unseen pairs (additive 2.003, char 2.044), 1.733 on rare words on seen pairs (additive
  1.757, char 1.664) and 1.249 on all val (additive 1.257, char 1.248). The gain on seen
  pairs has no seed overlap; a small loss on unseen pairs remains. On the full
  split (E36) it gives 1.205 and 1.205, level with 1.204 and 1.207 without hiding: no cost
  and no gain there, so the gain from hiding is only on unseen pairs.
- **Unseen pairs on the rebuilt slot data (E41).** With a held-out split rebuilt after the
  analyzer fixes (1,861 pairs, 8,709 val words), the slot model scores 2.018 on unseen
  pairs against 2.068 for the char model, one seed each. The char model keeps its lead on
  rare words on seen pairs (1.650 against 1.716) and the two are level on all val (1.242
  against 1.243).
- **Subword baselines (E42).** With the same backbone and the same text per step, a 32k
  BPE model reaches 1.262 and a 32k MorphBPE model 1.235 (merges kept inside this
  project's prefix | stem | suffix split). MorphBPE is 0.027 better than BPE; the slot
  model (1.202) is 0.033 below MorphBPE. One seed each. All four models fit the train
  text about equally (train BPC 0.76–0.84); the difference is on val.
- **Learning-rate sweep for the subword baselines (E43).** At half and at double the
  learning rate, BPE gives 1.262 and 1.270 and MorphBPE 1.242 and 1.246, so neither
  improves on E42 and the gaps to the slot model stay as they were. One seed per run;
  weight decay, vocabulary size and parameter count are not varied.
- **Subword baselines on unseen pairs (E44).** With tokenizers and models rebuilt on the
  held-out split, BPE scores 2.564 and MorphBPE 2.740 on words whose root–pattern pair
  was never in training, against 2.018 for the slot model and 2.068 for the char model.
  Not seeing a pair costs the slot model 0.70 bits per character, the char model 0.75,
  BPE 1.16 and MorphBPE 1.37. MorphBPE is worse than BPE here, although better
  everywhere else. One seed each.
- **Why MorphBPE is behind BPE on unseen pairs (E45).** A token-by-token breakdown of
  the E44 models, no new training. With an unseen pair, every token after a word's first
  costs about 8 bits in both models, against 3 to 4 when the pair was seen. MorphBPE
  spends about one token per word on the affixes alone, and gets that back only when the
  stem is a token it knows: its net against BPE is a gain of 0.03 bits per character on
  seen pairs and a loss of 0.18 on unseen ones. This is a breakdown, not a tested cause.
- **Second seed for the subword baselines (E46).** Seed 1 gives 1.257 for BPE and 1.237
  for MorphBPE, 0.003–0.004 from seed 0. On the means the slot model (1.202) is 0.034
  below MorphBPE (1.236) and 0.058 below BPE (1.260), with no overlap between seeds.
  Parameter counts still differ, so this is not yet the gate comparison.
- **Subword baselines at equal parameters (E47).** With the backbone grown so the model
  has about 75M parameters like the slot model, in a deeper and a wider shape, BPE
  reaches 1.249 and 1.252 and MorphBPE 1.233 and 1.224. The slot model (1.202) stays
  0.022 below the best MorphBPE run and 0.047 below the best BPE run. One seed and one
  learning rate per run.
- **FLOPs per training step (E48).** Counted for the forward pass, the slot model uses
  2,376 GFLOPs per step. The BPE models use 0.73 times that at 41.6M parameters and 1.28
  to 1.35 times at 75M; the MorphBPE models 1.11 to 2.07 times; the char model 3.83
  times. No subword run reaches the slot model's score at any of these. The counter was
  checked by hand on the BPE model; for the slot model its two GRU layers, which the
  counter does not see, are counted from their shapes (9% of its total).
- **64k tokens for the subword baselines (E49).** With 64,000 tokens BPE scores 1.292
  and MorphBPE 1.263, each about 0.03 worse than at 32k, seven or more times the seed
  range. BPE 64k uses 0.93 times the slot model's forward FLOPs, the closest subword
  run. For both tokenizers the smaller vocabulary is better, and the char model is
  better than all four subword runs. One seed each; no vocabulary below 32k was tried.

The full log of runs and findings is in [reports/m1/e1_findings.md](reports/m1/e1_findings.md).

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

For the held-out pair test (subword runs are scored with `--bpe`), build a separate split with `build_slots.py --out
data/interim/slots_e6 --holdout 0.2`, train with `--data data/interim/slots_e6`, and score
with `scripts/eval_heldout.py`; `scripts/eval_roles.py` splits the cost by character role. Checkpoints go to `data/interim/runs/`; metrics (numbers
only) go to `reports/m1/`.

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
