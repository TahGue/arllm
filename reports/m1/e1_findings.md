# M1 experiment log, E1 onward

One section per experiment, in the order they were run, each with its numbers and what it
does not show. Started on 2026-11-28 as the notes for E1 and the weight-decay runs, hence
the file name. A one-paragraph summary of each experiment and an index of this folder are
in [README.md](README.md).

For the first sections: tables in [e1_compare.md](e1_compare.md); the same data, backbone
(25.2M), 5,000 steps and val set as M1 ([findings.md](findings.md)); two seeds per chain
order.

## E1: chain order (root → pattern vs pattern → root)

| Order | root | pattern | root + pattern | Val BPC |
|---|---|---|---|---|
| pattern → root (M1), s0 / s1 | 0.285 / 0.286 | 0.382 / 0.381 | 0.667 / 0.667 | 1.299 / 1.298 |
| root → pattern, s0 / s1 | 0.492 / 0.492 | 0.172 / 0.173 | 0.664 / 0.665 | 1.297 / 1.298 |

**The hypothesis is rejected.** Given the root, the pattern becomes cheap (0.38 → 0.17 BPC),
but the root, now predicted blind, gets dearer by the same amount (0.29 → 0.49). The joint
cost of the stem is about 0.665 bits per character in both orders, and no MORPH group
(seen or unseen pairs) moves by more than seed noise.

The M1 finding "the pattern is the largest cost" was an attribution artifact: by the chain
rule both orders model the same joint distribution, and here the two heads learn it equally
well. What costs bits is choosing the stem from context, not the order of the choice.
Ordering is therefore not a lever; the stem-choice cost has to come down through better
context (input representation, E2/E3) or more compute.

## Structural generalization (seen vs unseen root–pattern pairs)

MORPH words in val, split by what training saw (M1 order, s0; char = d=768 baseline):

| MORPH group | Share of chars | Slot | Char 768 | Slot − char |
|---|---|---|---|---|
| pair unseen (root and pattern each seen) | 0.9% | 3.209 | 2.967 | +0.24 |
| pair seen, word unseen (new affixes) | 4.8% | 2.315 | 2.055 | +0.26 |
| word seen, not in memory | 19.1% | 1.631 | 1.451 | +0.18 |
| word seen, in memory | 44.5% | 0.990 | 0.913 | +0.08 |

- **The slot model does not generalize better than the char model on any group, including
  the novel root–pattern pairs where factoring should help most.** Its relative deficit is
  8–13% in every group (8% on novel pairs, 13% on new affix combinations, 8% on frequent
  words); nothing narrows the gap for unseen structure.
- No val word has a root that is absent from train (the root vocabulary is built from train;
  unknown roots fall back to SOUND), so "root unseen" is empty.
- Novel pairs are rare (0.9% of characters), so even a large win there would barely move
  total BPC. Measuring structural generalization properly needs a held-out pair set
  (hold out chosen root–pattern pairs from train while their roots and patterns stay
  represented), as proposed in review.

## Train/val gap

Eval mode, same scoring; train = 1,024 random slot windows (256 char windows) from the whole
train file.

| Model | Train BPC | Val BPC | Gap |
|---|---|---|---|
| Slot, pattern → root (s0 / s1) | 0.798 / 0.797 | 1.299 / 1.298 | 0.50 |
| Slot, root → pattern (s0 / s1) | 0.797 / 0.796 | 1.297 / 1.298 | 0.50 |
| Char, same backbone | 0.800 | 1.216 | 0.42 |
| Char, d=768 | 0.768 | 1.197 | 0.43 |

**This is the most important result of the round.** On training text the slot model and
the same-backbone char model are equally good (0.80 BPC). The slot model's entire val deficit
is generalization: its gap is 0.50 against 0.42. It does not fit worse; it transfers worse.

The 0.46 gap read from the round-2 training log was real (an earlier version of this table
used the first train document only, which is unusually hard at 1.46 BPC, and wrongly showed
a negative gap). Four epochs over 20M words overfit both models, and the slot model more.

A likely reason: 44M of the slot model's 70M parameters are lookup tables and heads
(30k memory ids, 3.8k roots, 2.7k suffix combinations), which can memorize word-level
regularities of the training books, while the char model must route everything through
the shared backbone. The tables only being tuned on train words, and the backbone seeing no
letters of MORPH/MEMORY words, both point the same way.

## Weight decay (round 1: table decay; round 2: overall decay with table decay 0)

| Run | Val BPC |
|---|---|
| baseline wd 0.1, table wd 0.1 (s0 / s1) | 1.299 / 1.298 |
| table wd 0 (s0 / s1) | 1.300 / 1.303 |
| table wd 0, wd 0.4 (s0) | 1.290 |
| table wd 0, wd 0.8 (s0) | **1.282** |
| table wd 0, wd 1.6 (s0) | 1.293 |
| table wd 0.1, wd 0.8 (s0 / s1) | **1.282 / 1.286** |
| table wd 0.8, wd 0.8 (s0) | 1.300 |
| table wd 0.1, wd 0.8, residual dropout 0.1 (s0) | 1.288 |
| table wd 0.1, wd 0.8, residual dropout 0.2 (s0) | 1.289 |

Small table decay (0 or 0.1) makes no difference; large table decay (0.8) cancels the gain.
**Inner-matrix decay 0.8 is confirmed on two seeds:** −0.017 (s0) and −0.013 (s1) against
the baseline of the same seed, mean −0.015 BPC, about ten times the seed spread (0.001). It
is the new default for slot runs (`--wd 0.8`, table wd stays 0.1).

**Residual dropout does not help at 4 epochs.** With wd 0.8 it raises train BPC
(0.835 → 0.866 → 0.890 at dropout 0 / 0.1 / 0.2) and val BPC by 0.006–0.007. Gao et al.'s
gain came at 120 epochs; at 4 epochs dropout only slows fitting. Revisit it if runs grow to
many more epochs (report T1.4).

## Stability pack, learning rate, and the char baseline at wd 0.8 (round 3)

All runs: wd 0.8, table wd 0.1, seed 0, 5,000 steps. "Pack" = QK-norm + zero-initialized
attention/MLP output projections + logit soft cap 15 on every head (modded-nanogpt records
#5/#18; report run 4).

| Run | Val BPC | Train BPC (last 100 steps) |
|---|---|---|
| slot, lr 1.5e-3 (reference) | 1.282 | 0.835 |
| slot, pack, lr 1.5e-3 | **1.280** | 0.825 |
| slot, lr 3e-3 | 1.290 | 0.865 |
| slot, pack, lr 3e-3 | 1.283 | 0.850 |
| slot, pack, lr 6e-3 | 1.311 | 0.903 |
| **char, same backbone, wd 0.8** | **1.194** | 0.833 |

- **The pack is neutral** (−0.002, inside the seed spread of these runs). It makes a higher
  learning rate safer (3e-3: 1.290 without, 1.283 with) but does not make it better.
- **Higher learning rates hurt.** The report's guess that 1.5e-3 is too low (Wen et al.'s
  4e-3–8e-3 at 130M+) does not hold here; keep 1.5e-3.
- **The char model gains more from wd 0.8 than the slot model:** 1.216 → 1.194 (−0.022)
  against −0.015 for slot. The 25M char model now matches the 57M d=768 char model at
  wd 0.1 (1.196). **The slot-vs-char gap is 0.088, not smaller than before (0.083).** Better
  regularization helps both models and does not close the gap, so the deficit is not just
  under-regularized tables.

Current best recipe: slot 1.280 (pack) / 1.282, char 1.194, both at wd 0.8 and lr 1.5e-3.

## E3: the letters of every word as input (round 4)

`--letters`: `sound` (M1, only SOUND words show their letters), `mean` (every input word
adds the mean of its letter embeddings), `ngram` (every input word adds the mean of hashed
letter 1–4-gram embeddings, 32k buckets, BLT / over-encoding style). wd 0.8, lr 1.5e-3.

| Letters | Val BPC (s0 / s1) | pattern | root | memory |
|---|---|---|---|---|
| sound (reference) | 1.282 / 1.286 | 0.378 / 0.377 | 0.279 / 0.281 | 0.268 / 0.272 |
| mean | 1.285 | 0.378 | 0.281 | 0.270 |
| ngram | 1.283 / 1.285 | 0.377 / 0.377 | 0.280 / 0.280 | 0.272 / 0.272 |

**No effect on any component.** Showing the backbone the letters of every input word,
even with 16.8M parameters of n-gram tables, changes nothing beyond seed noise. The input
parts already identify each word exactly (root + pattern + affixes, or a memory id), so the
letters add no information about the context. And if the tables generalized badly *as
inputs*, shared letter n-grams should have helped rare words; they did not.

So the slot deficit is on the **output side**: choosing among large softmax tables (memory
30k, root 3.8k, pattern 2.6k, suffix 2.7k) versus the char model's sequence of small,
shared letter choices. Candidates that act there: score a word by summing over its
derivations (MORPH and MEMORY can both produce a frequent word; slot BPC currently charges
only the canonical one), output heads that share structure (radical-factored roots, a
letter-level decoder for every word, as in HAT), and fewer, better-regularized output rows.

## E4: canonical-derivation penalty and training on the sum over derivations (round 5)

A word string usually has several derivations in the slot model: a MORPH word that is also
in the 30k memory can come out as its memory id, and any MORPH or MEMORY word can be spelled
by the speller. Slot BPC so far scored only the canonical one. `--marginal` trains on
−log Σ p(derivation) instead (the derivation becomes latent); `scripts/eval_marginal.py`
measures the penalty on trained checkpoints. wd 0.8, lr 1.5e-3.

**Penalty of models trained on the canonical derivation** (they never trained the memory
head or speller on MORPH words):

| Run | Canonical BPC | Marginal BPC | Penalty |
|---|---|---|---|
| M1 (wd 0.1) | 1.2992 | 1.2936 | 0.0056 |
| wd 0.8 | 1.2819 | 1.2765 | 0.0054 |
| wd 0.8 + letter n-grams | 1.2834 | 1.2778 | 0.0056 |

**Training on the marginal:**

| Run | Val BPC (s0 / s1) |
|---|---|
| canonical, wd 0.8 | 1.282 / 1.286 |
| **marginal, wd 0.8** | **1.250 / 1.257** |
| char, same backbone, wd 0.8 | 1.194 |

**The largest single gain so far: −0.030 BPC on both seeds.** The slot-vs-char gap falls
from 0.088 to 0.060. Training costs about 1.7× more time per step (the speller now runs on
every word: 734 s vs 430 s).

Where the probability goes (`scripts/route_posterior.py`, val, share of each word's
probability by derivation, s0):

| Words | n | Canonical | Via memory id | Via speller |
|---|---|---|---|---|
| wd 0.8 canonical model: MORPH in memory | 77,183 | 1.00 | 0.00 | 0.00 |
| wd 0.8 canonical model: MORPH not in memory | 37,478 | 0.96 | — | 0.04 |
| **marginal model: MORPH in memory** | 77,183 | **0.11** | **0.89** | 0.01 |
| marginal model: MORPH not in memory | 37,478 | 0.87 | — | 0.13 |
| marginal model: MEMORY | 113,968 | 0.93 | — | 0.07 |

**Given the choice, the model abandons the root–pattern factorization for frequent
words** and predicts them as whole memory ids (89%). It keeps the factorization for rare
rooted words (87%) and spells the rest. The canonical components in the eval log rise
(route 0.11 → 0.26, pattern 0.38 → 0.54 BPC) because the canonical path no longer carries
those words, not because the model got worse.

This sharpens the project's question: morphology is worth its cost only where whole-word
memory runs out, the long tail. The next tests are (1) a larger memory (does the MORPH share
keep shrinking?), (2) the held-out root–pattern pair split, where only MORPH or the speller
can produce the word, and (3) a letter-level decoder for every word (HAT), since the
speller already takes 7–13% of the mass with a small GRU.

## E5: a transformer letter decoder in place of the GRU speller (round 6)

`--speller tf`: a HAT-style local decoder. The slot state, projected to d=256, is the
prefix; 3 causal transformer layers then spell the word letter by letter (2M parameters,
the GRU had 0.6M). Trained on the sum over derivations (`--marginal`), wd 0.8.

| Run | Val BPC (s0 / s1) | Time per run |
|---|---|---|
| marginal, GRU speller | 1.250 / 1.257 | 12 min |
| **marginal, transformer speller** | **1.227 / 1.237** | 21 min |
| char, same backbone, wd 0.8 | 1.194 | 38 min |

**Another −0.022 BPC on both seeds; the gap to the char model is now 0.038** (from 0.088
before E4). Where the probability goes now (s0):

| Words | Canonical | Via memory id | Via speller |
|---|---|---|---|
| MORPH in memory | 0.09 | 0.87 | 0.04 |
| MORPH not in memory | 0.65 | — | **0.35** (GRU: 0.13) |
| MEMORY | 0.87 | — | 0.13 (GRU: 0.07) |

With a better speller the model spells a third of the rare rooted words instead of
building them from root and pattern. The trend across E3–E5 is consistent: every gain came
from letting the model fall back on whole words (memory) or letters (speller), and the
root–pattern route keeps losing share. What it still carries, about two thirds of rare
rooted words, is where it beats a letter decoder, and is the place to measure morphology's
value directly (held-out root–pattern pairs). The slot model still trains about 2× faster
than the char model with this speller.

## What this changes

1. Drop chain order as a lever; keep `pattern_root` as the default (no difference).
2. The slot model's deficit is generalization, not fit, and it is broad (every MORPH group),
   not concentrated in the pattern head. Next, in this order:
   - **Less memorization, cheaply:** one epoch or less of data (more Tashkeela/other text,
     or fewer steps), dropout, and the wd 0.8 second seed. If the slot gap closes faster
     than the char gap, the representation was not the problem.
   - **E3 (letters of every word):** sharing the char embedding across all words gives
     rare words a representation built from shared parts instead of a table row.
   - **E2 (composition)** after E3, at matched parameters and FLOPs.
3. Build a held-out root–pattern pair split before claiming anything about structural
   generalization.

## E6: held-out root–pattern pairs (seed 0, 5000 steps, wd 0.8)

`build_slots.py --holdout 0.2` removes 20% of eligible root–pattern pairs from the train
text: 1,863 pairs, 553k train tokens (2.7%). Every root and pattern stays in train through
other words. Eligible pairs occur in val, have 20–2000 train tokens, a root with 50+ other
tokens and a pattern with 20+ other roots. 9,043 val words are built on a held-out pair
(none in the word memory, 99.6% routed MORPH). Each model is compared with the same model
trained on the full split, which saw these pairs (`reports/m1/e6_heldout.md`, BPC):

| Words | slot tf+marginal | full-data control | slot GRU | control | char | control |
|---|---|---|---|---|---|---|
| held-out pairs | 2.203 | 1.368 | 2.253 | 1.433 | **2.044** | 1.318 |
| other rare MORPH | 1.822 | 1.803 | 1.819 | 1.808 | 1.660 | 1.647 |
| all val | 1.288 | 1.227 | 1.327 | 1.276 | 1.248 | 1.195 |

**Root + pattern does not generalize to unseen pairs better than letters do.** Never
having seen the pair costs the char model +0.73 bits per char on those words, the slot
models +0.82 (GRU) and +0.84 (tf). The slot–char gap on these words is 0.16, the same as
on other rare rooted words, and up from 0.05 when the pairs were seen. (Most of the rise in
all-val BPC is these words: they are about 5% of val characters.)

**Where it breaks: the root head.** Per component on the held-out words (GRU, bits per
char, held out vs control): root 1.160 vs 0.527, pattern 0.663 vs 0.560, suffix 0.271 vs
0.174, prefix 0.124 vs 0.100. With the `pattern_root` chain the root is predicted given the
pattern, and that softmax has learned which roots go with each pattern; a root never seen
with this pattern gets little probability. Three quarters of the extra cost is there.

In the tf+marginal model the letter decoder rescues part of it (spelled share 0.37 on
held-out words; canonical alone would cost 2.959), but the char model still spells them
better.

What this suggests next (cheapest first):

1. **Root head blind to the pattern** (predict root and pattern each from the context, or
   the root first): the product of two marginals gives an unseen pair its fair share. Test
   on the same split; `root_pattern` order is free to try.
2. **Root as radicals** (a small decoder over the 3–4 root letters, or radical
   embeddings tied with the letter table), so a rare root shares parameters with others.
3. **Pair dropout in training**: sometimes hide the pattern from the root head, so the
   root head learns a context-only fallback.

Single seed; the split also removes words from the train text (the same for both models).

## E7: root head blind to the pattern (held-out split, seed 0)

Same split and settings as E6; only the order of the root and pattern heads changes
(`--order`). `independent` predicts root and pattern each from the context alone
(`reports/m1/e7_heldout.md`, BPC):

| Model | Order | held-out pairs | other rare MORPH | all val |
|---|---|---|---|---|
| slot GRU | pattern → root (E6) | 2.253 | 1.819 | 1.327 |
| slot GRU | root → pattern | 2.223 | 1.820 | 1.326 |
| slot GRU | independent | **2.125** | 2.074 | 1.518 |
| slot tf + marginal | pattern → root (E6) | 2.203 | 1.822 | 1.288 |
| slot tf + marginal | independent | 2.177 | 1.866 | 1.299 |
| char | — | **2.044** | 1.660 | 1.248 |

**A trade-off, not a fix.** Independent heads give unseen pairs their fair share (−0.13 on
held-out words for the GRU model), but they throw away what the pair tells: which patterns
a root takes is a strong constraint, and losing it costs +0.26 on other rare rooted words
and +0.19 on all val. Root first is a small free gain (−0.03 on held-out, the same
elsewhere). With the letter decoder, the independent model hands more words to the speller
(spelled share 0.55 on held-out words, 0.37 before), and overall it is slightly worse.
The char model still wins on unseen pairs by 0.08 or more.

What would keep both: **interpolate** the conditional and the independent root
distribution, p(root | pattern, ctx) = λ·p_cond + (1−λ)·p_ctx, with λ learned per slot
(classic back-off). Seen pairs keep the sharp conditional; unseen pairs fall back to the
context-only root. The other open route is roots as radicals, so a root's probability
shares parameters with roots that look like it.

## E8: learned mix of the two root heads (held-out split, seed 0)

`--order mix`: p(root) = λ·p(root | pattern, ctx) + (1−λ)·p(root | ctx), λ = σ(w·[ctx +
pattern]) learned per word (`reports/m1/e8_heldout.md`, BPC):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU, pattern → root (E6) | 2.253 | 1.819 | 1.327 |
| slot GRU, independent (E7) | 2.125 | 2.074 | 1.518 |
| slot GRU, mix | 2.258 | 1.820 | 1.329 |
| slot tf + marginal (E6) | 2.203 | 1.822 | 1.288 |
| slot tf + marginal, mix | 2.210 | 1.824 | 1.290 |
| char | 2.044 | 1.660 | 1.248 |

**No change: the mix learns to trust the conditional head everywhere.** Mean weight on
the conditional head is 0.91 on held-out-pair words and 0.85 on other rooted words (GRU;
tf: 0.88 and 0.89). The weight cannot tell an unseen pair from a seen one, because in
training every pair it is scored on is a seen pair, and the conditional head is always the
better choice there. A back-off weight has to be fitted on events the conditional model
has not seen.

Next, the classic fix (deleted interpolation, Jelinek–Mercer): set aside a second group of
pairs in train whose words train only the mix weight (and the context-only head), never the
conditional head. Then the weight sees, in training, what an unseen pair looks like.

## E9: back-off trained by deleted interpolation (seed 0)

`build_slots.py --holdout 0.2 --devpairs 0.2` (same held-out pairs and train text as E6)
flags a second group of 1,863 pairs, 551k train words, as dev pairs. With `--order backoff`
those words give the pattern-conditioned root head no gradient, so to it they look unseen,
while the mix weight and the context-only root head train on them. The mix weight also sees
both heads' entropies (`reports/m1/e9_heldout.md`, BPC):

| Model | held-out pairs | dev pairs | other rare MORPH | all val |
|---|---|---|---|---|
| slot GRU (E6) | 2.253 | 1.417 | 1.843 | 1.327 |
| slot GRU, mix (E8) | 2.258 | 1.416 | 1.844 | 1.329 |
| slot GRU, back-off | 2.250 | 1.813 | 1.848 | 1.355 |
| slot tf + marginal (E6) | 2.203 | 1.375 | 1.843 | 1.288 |
| slot tf + marginal, back-off | 2.198 | 1.437 | 1.842 | 1.292 |
| char (E6) | 2.044 | 1.319 | 1.680 | 1.248 |

**No gain on held-out pairs, and a loss on the dev pairs themselves.** The reason is in
the two root heads (mean −log₂ p of the true root, GRU back-off model, MORPH words):

| Words | weight on conditional | conditional head | context-only head |
|---|---|---|---|
| held-out pairs | 0.83 | 11.3 bits | 14.7 bits |
| dev pairs | 0.76 | 11.8 bits | 9.9 bits |
| other | 0.81 | 4.4 bits | 12.5 bits |

A uniform guess over the 3,835 roots costs 11.9 bits. **On held-out-pair words, both root
heads are at or below chance**, so no mix of them can help. The context-only head is good
only on dev pairs, whose words it has seen in the text. The entropy features do not tell the
groups apart either (weight 0.81–0.83 everywhere).

This closes the "which head" question (E7–E9). The problem is not the chain order or the
back-off: a root predicted as one id from a 3,835-way table does not generalize to contexts
it was not trained in. The char model predicts the same root one letter at a time, sharing
letter statistics across all roots. That is the case for **roots as radicals**: predict the
root as a short sequence of its 3–4 consonants (or factor its id over radical positions),
so an unseen pair gets the letter-level generalization that the char model has.

## E10: roots written as radicals

`--root-head radicals`: instead of picking the root as one id out of 3,835, a small GRU
writes its consonants one at a time, then `<end>`, from the same input as the id head
(context + pattern). Letter statistics are shared across all roots. The distribution is not
normalized over the root vocabulary (mass can go to letter strings that are not roots), so
its root cost is an upper bound. Same held-out split as E6, seed 0, 5000 steps
([e10_heldout.md](e10_heldout.md)):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU (E6) | 2.253 | 1.819 | 1.327 |
| slot GRU, radicals | **2.184** | 1.950 | 1.370 |
| slot tf + marginal (E6) | 2.203 | 1.822 | 1.288 |
| slot tf + marginal, radicals | 2.215 | 1.841 | 1.296 |
| char (E6) | 2.044 | 1.660 | 1.248 |

- **GRU model: the first change that helps held-out pairs without giving it all back.**
  −0.069 on held-out pairs, but +0.131 on other rare MORPH words and +0.043 on all val. The
  same trade as the pattern-blind head of E7 (2.125 / 2.074 / 1.518), at about a third of
  its cost on seen words.
- **tf + marginal model: no gain.** The radical head is weaker than the id head on seen
  words (canonical alone 3.98 vs 2.96 BPC on held-out pairs), so the model moves its mass to
  the letter decoder (spelled share 0.37 → 0.76) and ends up where it started.
- The gap to the char model on held-out pairs is still 0.14 BPC.

Spelling the root helps generalization a little, but costs fit on roots the model has seen.
The two heads are complementary: the id head is strong on seen roots, the radical head on
unseen pairs. Candidates for next: normalize the radical head over the root vocab (it now
wastes mass on non-roots), or a product/mix of the id and radical heads.

## E11: the id and radical root heads, mixed

`--root-head both`: p(root) = σ(g)·p_id(root) + (1−σ(g))·p_rad(root), with g learned per
word from the root head's input, trained on the mixed likelihood end to end. Same split,
seed 0, 5000 steps ([e11_heldout.md](e11_heldout.md)):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU (E6) | 2.253 | 1.819 | 1.327 |
| slot GRU, radicals (E10) | 2.184 | 1.950 | 1.370 |
| slot GRU, both | 2.261 | 1.819 | 1.331 |
| slot tf + marginal (E6) | 2.203 | 1.822 | 1.288 |
| slot tf + marginal, radicals (E10) | 2.215 | 1.841 | 1.296 |
| slot tf + marginal, both | 2.196 | 1.820 | 1.285 |
| char (E6) | 2.044 | 1.660 | 1.248 |

**The mix collapsed onto the id head.** Mean weight on the id head and mean −log₂ p of the
true root under each head (MORPH words, val):

| Model | Words | weight on id | id head | radical head |
|---|---|---|---|---|
| GRU, both | held-out pairs | 1.000 | 11.2 bits | 28.0 bits |
| GRU, both | other | 1.000 | 3.6 bits | 28.1 bits |
| tf, both | held-out pairs | 1.000 | 11.0 bits | 20.8 bits |
| tf, both | other | 1.000 | 8.1 bits | 21.9 bits |

The id head learns faster, the gate moves to it early, and from then on the radical head
gets almost no gradient (its share of the gradient is scaled by 1−σ(g) ≈ 0), so it never
learns; it ends far worse than in E10, where it scored alone. The models are therefore E6
again (GRU 2.261 vs 2.253, tf 2.196 vs 2.203: within noise).

A mixture trained end to end lets the stronger component starve the other one. The fix is
to train each head on its own loss (so the radical head becomes as good as in E10) and to
learn the gate on top, with the heads' log-probs detached for the gate: the same idea as
deleted interpolation, where the mixing weight is fitted separately from the components.

## E12: the mix, with each head trained on its own loss

`--root-head split`: the same mix as E11, but the id head and the radical head are each
trained on their own NLL, and the gate is trained on the mixed NLL with both heads'
log-probs detached. The scored value is still the exact mixed NLL. Same split, seed 0,
5000 steps ([e12_heldout.md](e12_heldout.md)):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU (E6) | 2.253 | 1.819 | 1.327 |
| slot GRU, radicals (E10) | 2.184 | 1.950 | 1.370 |
| slot GRU, split | 2.210 | 1.815 | 1.331 |
| slot tf + marginal (E6) | 2.203 | 1.822 | 1.288 |
| slot tf + marginal, radicals (E10) | 2.215 | 1.841 | 1.296 |
| slot tf + marginal, split | **2.177** | **1.812** | **1.284** |
| char (E6) | 2.044 | 1.660 | 1.248 |

Mean weight on the id head and mean −log₂ p of the true root under each head (MORPH words):

| Model | Words | weight on id | id head | radical head |
|---|---|---|---|---|
| GRU, split | held-out pairs | 0.88 | 11.1 bits | 10.2 bits |
| GRU, split | other | 0.85 | 3.6 bits | 4.1 bits |
| tf, split | held-out pairs | 0.96 | 10.7 bits | 10.6 bits |
| tf, split | other | 0.96 | 7.9 bits | 9.2 bits |

- **The first root-head change that helps held-out pairs at no cost elsewhere.** GRU −0.043
  on held-out pairs with other words unchanged; tf −0.026 on held-out pairs and the best
  slot model on all val so far (1.284). One seed only, so the gains are not yet shown to be
  above seed noise.
- Training each head on its own loss fixed the starvation: the radical head is now nearly as
  good as the id head on seen roots and a bit better on new pairs (10.2 vs 11.1 bits).
- **The gate cannot tell new pairs apart** (0.88 vs 0.85 on the id head; 0.96 everywhere for
  tf), so the radical head's advantage on new pairs is mostly not used. Both heads are still
  close to chance (11.9 bits) on these words; the char model's lead (0.13 BPC) remains.

Next: fit the gate on set-aside dev pairs (as in E9), so it sees what a new pair looks like,
and repeat the best runs over more seeds.

## E13: the split mix, with the gate fitted on dev pairs

E12's mix, trained on the E9 split: words from the 1,863 dev pairs stay in the train text but
train only the gate, never the id or radical head, so to both heads they look like new
pairs. Same held-out pairs, seed 0, 5000 steps ([e13_heldout.md](e13_heldout.md)):

| Model | held-out pairs | dev pairs | other rare MORPH | all val |
|---|---|---|---|---|
| slot GRU (E6) | 2.253 | 1.417 | 1.843 | 1.327 |
| slot GRU, split (E12) | 2.210 | 1.420 | 1.838 | 1.331 |
| slot GRU, split + dev gate | 2.220 | 2.034 | 1.833 | 1.359 |
| slot tf + marginal (E6) | 2.203 | 1.375 | 1.843 | 1.288 |
| slot tf + marginal, split (E12) | 2.177 | 1.368 | 1.834 | 1.284 |
| slot tf + marginal, split + dev gate | 2.196 | 1.444 | 1.831 | 1.289 |
| char (E6) | 2.044 | 1.319 | 1.680 | 1.248 |

| Model | Words | weight on id | id head | radical head |
|---|---|---|---|---|
| GRU, split + dev gate | held-out pairs | 0.79 | 11.4 bits | 10.5 bits |
| GRU, split + dev gate | dev pairs | 0.76 | 11.7 bits | 11.2 bits |
| GRU, split + dev gate | other | 0.77 | 3.4 bits | 3.8 bits |
| tf, split + dev gate | all three groups | 0.94 | 11.0 / 11.3 / 7.8 bits | 10.8 / 11.0 / 9.4 bits |

**No gain, and the dev-pair words themselves get worse** (they no longer train the heads).
The gate moves a little toward the radicals overall (GRU 0.85 → 0.77 on the id head) but is
still the same for every group. That is structural: the gate is computed before the root
is chosen, from the context and the pattern, and whether a pair is new depends on the root.
A per-word gate cannot know it is facing a new pair, however it is trained. Getting more
out of the radical head needs a per-root combination (for example, multiplying the two
heads' probabilities and renormalizing over the root vocabulary), not a better gate.

The gate line (E8, E9, E11–E13) is closed. E12 stays the best root head; it still needs
more seeds to show its gain is real.

## E14: seeds for E12

E6 and E12 retrained with seeds 1 and 2 (same held-out split, 5000 steps), so each has
seeds 0–2 ([e14_heldout_gru.md](e14_heldout_gru.md), [e14_heldout_tf.md](e14_heldout_tf.md)).
Mean over the three seeds, with the range (max − min):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU (E6) | 2.257 (0.007) | 1.821 (0.005) | 1.330 (0.006) |
| slot GRU, split (E12) | **2.210** (0.005) | 1.816 (0.006) | 1.329 (0.003) |
| slot tf + marginal (E6) | 2.202 (0.003) | 1.820 (0.004) | 1.285 (0.005) |
| slot tf + marginal, split (E12) | **2.180** (0.008) | 1.812 (0.005) | 1.284 (0.001) |
| char (E6, seed 0) | 2.044 | 1.660 | 1.248 |

- **The E12 gain on held-out pairs is real:** −0.047 for GRU and −0.021 for tf, against a
  seed range of under 0.01. Every E12 seed beats every E6 seed on held-out pairs.
- Other rare MORPH words improve slightly (−0.005 / −0.007, about the size of the seed
  range); all val is unchanged. So the gain comes at no cost.
- The gap to the char model on held-out pairs is still 0.14–0.17 BPC: E12 closes about a
  quarter of it for GRU and a seventh for tf.

## E15: id and letter scores combined per root

`--root-head product`: root logit = id logit + letter score, softmax over the 3,835 roots
(exact NLL, no mass on non-roots). The letter score is a linear score, from the root head's
input, for each radical at its position (including the length, via `<end>`) and for each
adjacent radical pair. The letter score is also trained on its own (softmax of the letter
score alone), as in E12. Same split, seed 0, 5000 steps ([e15_heldout.md](e15_heldout.md)):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU (E6) | 2.253 | 1.819 | 1.327 |
| slot GRU, split (E12) | **2.210** | 1.815 | 1.331 |
| slot GRU, product | 2.289 | 1.835 | 1.347 |
| slot tf + marginal (E6) | 2.203 | 1.822 | 1.288 |
| slot tf + marginal, split (E12) | **2.177** | 1.812 | 1.284 |
| slot tf + marginal, product | 2.237 | 1.827 | 1.300 |
| char (E6) | 2.044 | 1.660 | 1.248 |

**Worse than E6 everywhere.** Mean −log₂ p of the true root (MORPH words):

| Model | Words | product | letter score alone | id logits alone |
|---|---|---|---|---|
| GRU, product | held-out pairs | 11.4 bits | 11.8 bits | 13.1 bits |
| GRU, product | other | 3.6 bits | 4.2 bits | 13.2 bits |
| tf, product | held-out pairs | 11.4 bits | 11.7 bits | 12.2 bits |
| tf, product | other | 8.3 bits | 8.9 bits | 11.9 bits |

The letter score does almost all the work on seen words (4.2 bits alone, vs 13 for the id
logits), so it has become the root head, and it memorizes just as the id head did: two
adjacent pairs pin down a trilateral root, so the position-and-pair features are a full root
table in disguise. On held-out pairs it is worse than E12's small radical GRU (11.8 vs 10.2
bits), which had less capacity to memorize. Letter features that generalize need to be
coarser than the root itself (single radicals only, or letter classes), or to come from a
model with less capacity.

E12 stays the best root head (3 seeds, E14). On held-out pairs every root head tried so far
(E6–E15) scores the true root at 10–11.5 bits against 11.9 for a uniform guess: the context
barely constrains which root comes in a new pair, for any of them.

## E16: where the char model wins, by character role

`scripts/eval_roles.py` ([e16_roles.md](e16_roles.md)). Each character of a MORPH word gets a
role from its split: prefix, root letter, pattern letter, pattern mark (a diacritic in the
stem), suffix, or the boundary after the word. The char model's cost is summed by role, the
slot model's canonical cost by part. Bits per character of the group's text (seed 0, GRU slot
models; the tf + marginal models put a third of their mass on spelling, so their canonical
parts are not comparable):

| Held-out pairs (86k chars) | prefix | root | pattern (letters + marks) | suffix | boundary / route | total |
|---|---|---|---|---|---|---|
| char | 0.138 | 1.165 | **0.468** (0.235 + 0.233) | **0.209** | 0.062 | 2.042 |
| slot GRU (E6) | 0.125 | 1.165 | 0.666 | 0.273 | 0.080 | 2.309 |
| slot GRU, split (E12) | 0.125 | **1.103** | 0.668 | 0.277 | 0.082 | 2.255 |

| Other rare MORPH (319k chars) | prefix | root | pattern (letters + marks) | suffix | boundary / route | total |
|---|---|---|---|---|---|---|
| char | 0.171 | 0.853 | **0.405** (0.235 + 0.170) | **0.191** | 0.040 | 1.660 |
| slot GRU (E6) | 0.154 | 0.659 | 0.669 | 0.278 | 0.081 | 1.840 |
| slot GRU, split (E12) | 0.156 | **0.644** | 0.672 | 0.281 | 0.081 | 1.835 |

**The gap is not in the root.** On held-out pairs the slot model's root costs the same as
the char model's root letters (E6: 1.165 both), and E12's root is cheaper (1.103). On other
rare words the slot root is much cheaper (0.65 vs 0.85). E6–E15 were all aimed at the root,
the one part where the slot model is already level or ahead.

**The gap is the pattern** (+0.20 BPC on held-out pairs, +0.26 on other rare words), then the
suffix (+0.06/+0.09) and the route (+0.02/+0.04). The pattern gap is the same on new and seen
pairs, so it is not about generalization to new pairs. The slot model picks the pattern as
one of 2,594 ids before it knows the root; the char model writes the pattern's letters and
marks one at a time, each after the root letters before it. Pattern variants that differ in
one mark (full vs partial diacritization is common in Tashkeela) share nothing in a flat id
table.

Next: work on the pattern head, e.g. predict the root first and then write the pattern's
letters and marks with a small decoder conditioned on the root, or factor the pattern into
its skeleton and its marks.

## E17: root first, then the pattern spelled

`--order root_pattern --pattern-head spell`: the root is picked first (id head, from the
context), then a small GRU writes the pattern one character at a time (letters, marks, and
digits for the root slots, then `<end>`), started from the context + root state. Same split,
seed 0, 5000 steps ([e17_heldout.md](e17_heldout.md), [e17_roles.md](e17_roles.md)):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU (E6) | 2.253 | 1.819 | 1.327 |
| slot GRU, split root head (E12) | 2.210 | 1.815 | 1.331 |
| slot GRU, root first (E7) | 2.223 | 1.820 | 1.326 |
| slot GRU, root first + spelled pattern | **2.088** | 1.824 | **1.321** |
| slot tf + marginal (E6) | 2.203 | 1.822 | 1.288 |
| slot tf + marginal, split root head (E12) | 2.177 | 1.812 | 1.284 |
| slot tf + marginal, root first | 2.192 | 1.817 | 1.286 |
| slot tf + marginal, root first + spelled pattern | 2.190 | 1.816 | 1.285 |
| char (E6) | 2.044 | 1.660 | 1.248 |

By role (GRU, canonical derivation, bits per character):

| Held-out pairs | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| char (root letters; pattern letters + marks) | 0.138 | 1.165 | 0.468 | 0.209 | 0.062 | 2.042 |
| slot GRU, root first (E7) | 0.123 | 1.011 | 0.792 | 0.273 | 0.080 | 2.279 |
| slot GRU, root first + spelled pattern | 0.123 | 1.013 | **0.643** | 0.273 | 0.079 | 2.131 |

| Other rare MORPH | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|
| char | 0.171 | 0.853 | 0.405 | 0.191 | 0.040 | 1.660 |
| slot GRU, root first (E7) | 0.153 | 0.916 | 0.411 | 0.280 | 0.081 | 1.842 |
| slot GRU, root first + spelled pattern | 0.153 | 0.919 | 0.413 | 0.281 | 0.081 | 1.848 |

- **GRU: the biggest gain on held-out pairs so far, −0.165 vs E6** (−0.135 vs root first
  alone), closing 80% of the gap to the char model (0.209 → 0.044), at no cost on other words
  and the best GRU all-val score (1.321). One seed.
- With the root first, the pattern given the root costs the same as the char model's pattern
  characters on seen pairs (0.41 vs 0.405). On new pairs the id pattern head has memorized
  which patterns each root takes (0.792); spelling the pattern cuts that to 0.643. The same
  memorization the root head showed in E6, now on the other side, and here letter-level
  sharing works.
- With the root first, the root costs less than the char model's root letters on held-out
  pairs (1.01 vs 1.17), but more on other rare words (0.92 vs 0.85).
- **tf + marginal: no gain**, the same failure as E10. The spelled pattern starts slower, the
  marginal training moves the mass to the letter decoder (spelled share 0.36 → 0.70), and the
  canonical route starves (canonical alone 2.91 → 4.04 BPC on held-out pairs).
- What remains of the gap on held-out pairs (GRU): pattern +0.18, suffix +0.06, route +0.02,
  against a root that is 0.15 cheaper.

Next: seeds for the GRU result; keep the canonical route from starving under marginal training
(train it on its own loss too, as E12 did for the root heads), so tf can use the spelled
pattern.

## E18: seeds for E17 (GRU)

E17's GRU model retrained with seeds 1 and 2 ([e18_heldout_seeds.md](e18_heldout_seeds.md)).
Mean over seeds 0–2, range in brackets:

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot GRU (E6) | 2.257 (0.007) | 1.821 (0.005) | 1.330 (0.006) |
| slot GRU, split root head (E12) | 2.210 (0.005) | 1.816 (0.006) | 1.329 (0.003) |
| slot GRU, root first + spelled pattern (E17) | **2.090** (0.009) | 1.825 (0.002) | **1.322** (0.001) |
| char (E6, seed 0) | 2.044 | 1.660 | 1.248 |

**The E17 gain holds: −0.167 on held-out pairs** against a seed range under 0.01, and
−0.008 on all val; other rare MORPH words are +0.004, within seed noise. The gap to the char
model on held-out pairs is 0.046 (was 0.213).

## E19: canonical aux loss for the transformer letter decoder

With the transformer letter decoder, marginal training lets the spelled route take most of the
mass (E17: spelled share 0.70 on held-out pairs, canonical alone 4.04), so the root and
pattern heads get little gradient. `--canon-aux 1.0` keeps the marginal NLL as the loss
value and adds the canonical NLL to the gradient. One seed
([e19_heldout.md](e19_heldout.md)):

| Model | held-out pairs | other rare MORPH | all val | canonical share (held-out) | canonical alone (held-out) |
|---|---|---|---|---|---|
| slot tf (E6) | 2.203 | 1.822 | 1.288 | 0.63 | 2.959 |
| slot tf + aux (E19 control) | 2.217 | 1.821 | 1.301 | 0.86 | 2.296 |
| slot tf, root first + spelled pattern (E17) | 2.190 | 1.816 | **1.285** | 0.30 | 4.041 |
| slot tf, root first + spelled pattern + aux (E19) | **2.073** | **1.814** | 1.293 | 0.87 | 2.148 |
| slot GRU, root first + spelled pattern (E17) | 2.088 | 1.824 | 1.321 | 0.91 | 2.137 |
| char (E6) | 2.044 | 1.660 | 1.248 | — | — |

**The aux loss recovers the spelled-pattern gain with the transformer letter decoder:
2.073 on held-out pairs (E17 tf: 2.190, E6 tf: 2.203), the best slot result so far, 0.029
from the char model.** The canonical route takes back the mass (share 0.30 → 0.87) and its
own cost on held-out pairs falls from 4.04 to 2.15, the same as the GRU model's. The cost
is +0.008 on all val against E17 tf (1.293 vs 1.285): the aux loss also pulls mass away
from the word memory (memory share on all words 0.28 → 0.05), where the transformer
decoder had been using it. On the E6 setup the aux loss alone does not help (2.217 vs
2.203, all val +0.013): the gain needs the spelled pattern head, which gives the canonical
route something to generalize with. Next: seeds, and a smaller aux weight to win back the
all-val cost.

## E20: seeds for E19 (transformer letter decoder)

E19's root first + spelled pattern + aux model retrained with seeds 1 and 2
([e20_heldout_seeds.md](e20_heldout_seeds.md)). Mean over seeds 0–2, range in brackets:

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot tf (E6) | 2.202 (0.003) | 1.820 (0.004) | **1.285** (0.005) |
| slot tf, root first + spelled pattern + aux (E19) | **2.070** (0.012) | **1.815** (0.006) | 1.289 (0.006) |
| char (E6, seed 0) | 2.044 | 1.660 | 1.248 |

**The E19 gain holds: −0.132 on held-out pairs** against a seed range of 0.012, and −0.005
on other rare MORPH words. All val is +0.004, about the size of the seed range. The
canonical share on held-out pairs is 0.87–0.88 for every seed. The gap to the char model on
held-out pairs is 0.026 (E6 tf: 0.158).

## E21: weight of the canonical aux loss

E19's model (tf letter decoder, root first + spelled pattern) with `--canon-aux` 0.3 and
0.1 instead of 1.0. One seed ([e21_heldout.md](e21_heldout.md)):

| aux weight | held-out pairs | other rare MORPH | all val | canonical share (held-out) | memory share (all) |
|---|---|---|---|---|---|
| 0 (E17) | 2.190 | 1.816 | 1.285 | 0.30 | 0.28 |
| 0.1 | 2.066 | **1.799** | **1.275** | 0.78 | 0.17 |
| 0.3 | **2.051** | 1.804 | **1.275** | 0.83 | 0.11 |
| 1.0 (E19) | 2.073 | 1.814 | 1.293 | 0.87 | 0.05 |
| char (E6) | 2.044 | 1.660 | 1.248 | — | — |

**A smaller weight is better everywhere.** At 0.3 the model is at 2.051 on held-out pairs,
0.007 from the char model, and at 1.275 on all val, the best slot result so far (E6 tf:
1.288) and −0.018 against weight 1.0. The all-val cost of E19 was the aux loss pulling mass
off the word memory; at 0.1–0.3 the memory keeps a share of 0.11–0.17 and the canonical
route still gets enough gradient. The differences between 0.1 and 0.3 are within the seed
range of E20 (0.012 on held-out pairs), so the choice between them needs seeds.

## E22: seeds for the canonical aux weight

E21's models retrained with seeds 1 and 2
([e22_heldout_seeds.md](e22_heldout_seeds.md)). Mean over seeds 0–2, range in brackets;
all rows use the tf letter decoder:

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| E6 | 2.202 (0.003) | 1.820 (0.004) | 1.285 (0.005) |
| root first + spelled pattern, aux 0.1 | 2.056 (0.019) | **1.799** (0.000) | **1.271** (0.009) |
| root first + spelled pattern, aux 0.3 | **2.046** (0.008) | 1.803 (0.004) | 1.273 (0.005) |
| root first + spelled pattern, aux 1.0 (E19) | 2.070 (0.012) | 1.815 (0.006) | 1.289 (0.006) |
| char (E6, seed 0) | 2.044 | 1.660 | 1.248 |

**At weight 0.3 the slot model matches the char model on held-out pairs: 2.046 against
2.044** (one char seed), −0.156 against E6. Both small weights beat 1.0 on every group by
more than the seed ranges. 0.1 and 0.3 are not separated: 0.010 apart on held-out pairs
(ranges 0.019 and 0.008) and 0.002 on all val. 0.3 is the default from here on for its
smaller spread. All val improves by 0.012 against E6, so the remaining gap to the char
model is 0.025 on all val, and it sits in the other rare MORPH words (1.80 against 1.66).

## E23: where the remaining gap is, by character role

`eval_roles.py` on the best models ([e23_roles.md](e23_roles.md)). Slot rows are the
canonical derivation alone, so the tf model's totals are above its summed score (1.896
against 1.804 on other rare MORPH words; the letter decoder covers the rest). Slot minus
char, bits per character; the char model's pattern is letters + marks, its counterpart of
the route is the word boundary:

| Group | Model | prefix | root | pattern | suffix | route | total |
|---|---|---|---|---|---|---|---|
| other rare MORPH | GRU, root first + spelled pattern (E17) | −0.018 | +0.066 | +0.008 | +0.090 | +0.041 | +0.188 |
| other rare MORPH | tf, the same + aux 0.3 (E21) | −0.018 | +0.062 | +0.018 | +0.094 | +0.080 | +0.236 |
| held-out pairs | GRU, root first + spelled pattern (E17) | −0.015 | −0.152 | +0.175 | +0.064 | +0.017 | +0.089 |
| held-out pairs | tf, the same + aux 0.3 (E21) | −0.017 | −0.137 | +0.143 | +0.066 | +0.062 | +0.118 |

- **On seen pairs the pattern gap is closed** (+0.01–0.02; it was +0.26 for E6 in E16). What
  is left is the **suffix** (+0.09, the largest part), the **root** (+0.06: chosen first, it
  no longer sees the pattern, while the char model reads the pattern's letters as it goes)
  and the **route** (+0.04–0.08).
- **On held-out pairs** the slot root is 0.14–0.15 cheaper than the char model's root
  letters, and the pattern is still 0.14–0.18 dearer; the two cancel, which is why the
  totals are level.
- The suffix costs the slot model 0.28 on both groups against 0.19–0.21 for the char
  model. It is still a flat id head, like the pattern head before E17.

Next: spell the suffix letter by letter, as E17 did for the pattern.

## E24: spelled suffix head

`--suffix-head spell`: the suffix is written character by character (letters and marks,
then `<end>`) by a small GRU from the context + root + pattern + prefix state, instead of
picked from the 2,630-way table. Like the spelled pattern it is an upper bound. Added to
the E17 GRU model and to the E21 tf model (aux 0.3). One seed
([e24_heldout.md](e24_heldout.md), [e24_roles.md](e24_roles.md)):

| Model | held-out pairs | other rare MORPH | all val | suffix cost (held-out / other) |
|---|---|---|---|---|
| GRU, root first + spelled pattern (E17) | 2.088 | 1.824 | 1.321 | 0.273 / 0.281 |
| GRU, + spelled suffix (E24) | 2.048 | 1.797 | 1.310 | 0.234 / 0.250 |
| tf, root first + spelled pattern, aux 0.3 (E21) | 2.051 | 1.804 | 1.275 | 0.275 / 0.285 |
| tf, + spelled suffix (E24) | **2.016** | **1.780** | **1.263** | 0.237 / 0.257 |
| char (E6) | 2.044 | 1.660 | 1.248 | 0.209 / 0.191 |

**Spelling the suffix helps every group with both decoders: −0.035 to −0.040 on held-out
pairs, −0.024 to −0.027 on other rare MORPH words, −0.011 to −0.012 on all val.** The tf
model is at 2.016 on held-out pairs, 0.028 below the char model, more than the seed ranges
seen so far (0.008–0.012; one seed here, one char seed). All val is 1.263, 0.015 from the
char model (E6 tf: 1.288). By role only the suffix moved (−0.03 to −0.04); about a third of
its gap to the char model is closed on seen pairs and more than half on held-out pairs.
Root, pattern, prefix and route are unchanged.

## E25: seeds for the spelled suffix head

E24's tf model retrained with seeds 1 and 2
([e25_heldout_seeds.md](e25_heldout_seeds.md)). Mean over seeds 0–2, range in brackets;
all slot rows use the tf letter decoder:

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| E6 | 2.202 (0.003) | 1.820 (0.004) | 1.285 (0.005) |
| root first + spelled pattern, aux 0.3 (E21) | 2.046 (0.008) | 1.803 (0.004) | 1.273 (0.005) |
| + spelled suffix (E24) | **2.016** (0.005) | **1.779** (0.006) | **1.264** (0.002) |
| char (E6, seed 0) | 2.044 | 1.660 | 1.248 |

**The E24 gain holds: −0.030 on held-out pairs, −0.024 on other rare MORPH words and
−0.009 on all val**, each several times the seed range. Every seed of the slot model
(2.014–2.019) is below the char model's 2.044 on held-out pairs; the char model has one
seed, so its own spread is not known. Against E6 the slot model is now −0.186 on held-out
pairs and −0.021 on all val. The remaining gap to the char model is 0.016 on all val, and
it is in the rare words on seen pairs (1.78 against 1.66).

## E26: char model seeds

The char model retrained with seeds 1 and 2, same settings as seed 0
([e26_heldout_seeds.md](e26_heldout_seeds.md)). Mean over seeds 0–2, range in brackets:

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| slot tf, root first + spelled pattern + spelled suffix, aux 0.3 (E24) | **2.016** (0.005) | 1.779 (0.006) | 1.264 (0.002) |
| char | 2.044 (0.005) | **1.664** (0.008) | **1.248** (0.005) |

**Seed against seed, the slot model is 0.028 below the char model on held-out pairs**, with
no overlap: slot 2.014–2.019, char 2.042–2.047. This is the generalization target of the
plan (a root–pattern combination never seen in training) met for the first time. The char
model keeps its lead on the rest: +0.115 for the slot model on other rare MORPH words and
+0.016 on all val, both far outside the seed ranges.

## E27: the root under root-first order

Two changes to the root head of the E24 tf model, where the root is chosen first from the
context alone: `--root-head split` (id table mixed with the radical speller, each trained
on its own loss, as E12) and `--root-mlp` (a residual MLP before the id table). One seed
([e27_heldout.md](e27_heldout.md), [e27_roles.md](e27_roles.md)):

| Model | held-out pairs | other rare MORPH | all val | root cost (held-out / other) |
|---|---|---|---|---|
| E24 (seed 0; 3-seed range 0.005 / 0.006 / 0.002) | 2.016 | 1.780 | 1.263 | 1.021 / 0.914 |
| + split root head | 2.010 | 1.784 | 1.270 | 1.004 / 0.906 |
| + root MLP | 2.012 | **1.773** | **1.258** | 1.019 / 0.913 |
| char (E6) | 2.044 | 1.660 | 1.248 | 1.165 / 0.853 |

**Neither closes the root gap on seen pairs** (0.91 against 0.85 for the char model).
- The split head lowers the root cost a little on both groups (−0.017 and −0.008) but
  all val is +0.007, outside the seed range: the radical speller costs fit on common
  words, as in E10.
- The MLP leaves the root cost where it was (−0.001), so the root is not limited by the
  depth of its head. It is −0.005 on all val and −0.007 on other rare MORPH words, through
  small gains on pattern and suffix; that is 2–3 times the E24 seed range for all val and
  needs seeds before it counts.

So the root's extra cost on seen pairs is not a head problem. What the char model has and
the slot model lacks at that point is the start of the pattern: it reads the prefix and the
pattern's leading letters (the مَ of مَفْعُول) before the first radical.

## E28: prefix before the root

`--order prefix_root_pattern`: route → prefix → root → pattern → suffix. The prefix is
chosen from the context alone; the root and the spelled pattern both see it. On the E24 tf
model, with and without the root MLP of E27. One seed
([e28_heldout.md](e28_heldout.md), [e28_roles.md](e28_roles.md)):

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| E24 (seed 0; 3-seed range 0.005 / 0.006 / 0.002) | 2.016 | 1.780 | 1.263 |
| E24 + root MLP (E27) | 2.012 | 1.773 | 1.258 |
| prefix first | **1.999** | 1.773 | 1.260 |
| prefix first + root MLP | 2.004 | **1.757** | **1.258** |
| char (E6) | 2.044 | 1.660 | 1.248 |

Canonical cost by part on other rare MORPH words (char model: prefix 0.171, root 0.853,
pattern 0.405, suffix 0.191):

| Model | prefix | root | pattern | suffix |
|---|---|---|---|---|
| E24 | 0.153 | 0.914 | 0.426 | 0.257 |
| prefix first | 0.201 | 0.902 | 0.380 | 0.252 |
| prefix first + root MLP | 0.202 | 0.889 | 0.381 | 0.253 |

- **The cost moves from the stem to the prefix and a little is saved.** The prefix is
  +0.05 dearer without the root and pattern to lean on; the pattern is −0.045 (now below
  the char model's 0.405 on seen pairs) and the root −0.012 to −0.025.
- Net: −0.017 on held-out pairs and −0.007 on other rare MORPH words without the MLP;
  −0.023 on other rare MORPH words with it, the largest move on that group since E24.
  All val is −0.003 to −0.005, at the edge of the seed range.
- The root still costs 0.89–0.90 against 0.85, and the prefix now 0.20 against 0.17: the
  char model writes both more cheaply. One seed; the two variants are not separated.

## E29: seeds for prefix first + root MLP

E28's prefix first + root MLP model retrained with seeds 1 and 2
([e29_heldout_seeds.md](e29_heldout_seeds.md)). Mean over seeds 0–2, range in brackets;
slot rows use the tf letter decoder:

| Model | held-out pairs | other rare MORPH | all val |
|---|---|---|---|
| E24 | 2.016 (0.005) | 1.779 (0.006) | 1.264 (0.002) |
| prefix first + root MLP (E28) | **2.003** (0.008) | 1.757 (0.004) | 1.257 (0.002) |
| char | 2.044 (0.005) | **1.664** (0.008) | **1.248** (0.005) |

**The E28 gain holds on all three groups: −0.014 on held-out pairs, −0.022 on other rare
MORPH words, −0.007 on all val**, with no overlap between the two models' seeds on any
group. Against the char model the slot model is now −0.041 on held-out pairs and +0.009
on all val (E6 tf: +0.158 and +0.037). The gap that remains is the rare words on seen
pairs, +0.093.

## E30: the best slot model on the full split

The E28 model (prefix first, spelled pattern and suffix, root MLP, tf letter decoder,
marginal training with aux 0.3) trained on the full M1 split, where no pairs are held out.
Val bits per character:

| Model | seed 0 | seed 1 | mean |
|---|---|---|---|
| slot tf, marginal (E5, the previous best) | 1.227 | 1.237 | 1.232 |
| slot, E28 setup (E30) | **1.212** | **1.214** | **1.213** |
| char (R2) | 1.194 | — | — |

**−0.019 against E5, with both new seeds below both old ones.** The gap to the char model
on the full split goes from 0.038 to 0.019 (one char seed). The changes were found on
held-out pairs, and they carry over to ordinary text. Train time is unchanged, 20–26
minutes against 38 for the char model.

## E31: the pattern as a transformation of the root's vector

So far a root-and-pattern word enters the backbone as a sum: root vector + pattern vector
+ prefix vector + suffix vector. E31 lets the pattern also act on the root's vector
(`--compose`), on the input side only:

- `film`: a gain per dimension, root × (1 + g_pattern). +1.3M parameters.
- `lowrank`: a rank-8 matrix per pattern, root + U_p V_pᵀ root. +21M parameters.

Both start as the identity and keep the pattern's added vector. E28 setup with the root
MLP, held-out split, one seed each ([e31_heldout.md](e31_heldout.md),
[e31_roles.md](e31_roles.md)):

| Model | Unseen pairs | Other rare MORPH | All val |
|---|---|---|---|
| additive (E29, seeds 0 / 1 / 2) | 2.004 / 1.998 / 2.006 | 1.757 / 1.759 / 1.755 | 1.258 / 1.256 / 1.257 |
| film, seed 0 | 2.001 | 1.753 | 1.255 |
| lowrank, seed 0 | 2.013 | 1.754 | 1.259 |
| char (E26 mean) | 2.044 | 1.664 | 1.248 |

**No measurable gain.** The gain per dimension is 0.001–0.002 below the best additive
seed on two groups and inside the seed range on unseen pairs; that is too small to call
with one seed. The low-rank matrix is 0.007 above the worst additive seed on unseen pairs
and costs 21M parameters. By role the costs are the same to 0.003, except the pattern on
unseen pairs with film (0.536 against 0.548).

Reading: on the input side the backbone can already learn the interaction of root and
pattern from their sum, through its own layers, so a transformation before the first
layer adds little. The idea is not tested on the output side, where the pattern is chosen
given the root and the root's vector is added to the context.

Note on E27–E30: the root MLP's last layer was meant to start at zero, but the general
weight initialisation runs afterwards and overwrites it (std 0.02). The numbers stand;
the head just does not start as the identity.

## E32: the root as a transformation of the pattern head's input

The output-side version of E31. The pattern is chosen after the root, from the context
vector (with the prefix) plus the root's vector. E32 lets the chosen root also act on the
context vector (`--compose-out`):

- `film`: a gain per dimension, context × (1 + g_root) + root vector. +2.0M parameters.
- `mlp`: context + root vector + MLP([context, root vector]). +1.6M parameters.

Both start as the additive model. E28 setup with the root MLP, held-out split, one seed
each ([e32_heldout.md](e32_heldout.md), [e32_roles.md](e32_roles.md)):

| Model | Unseen pairs | Other rare MORPH | All val |
|---|---|---|---|
| additive (E29, seeds 0 / 1 / 2) | 2.004 / 1.998 / 2.006 | 1.757 / 1.759 / 1.755 | 1.258 / 1.256 / 1.257 |
| film, seed 0 | 2.027 | 1.737 | 1.250 |
| mlp, seed 0 | 2.017 | **1.724** | **1.249** |
| char (E26 mean) | 2.044 | 1.664 | 1.248 |

**A trade: seen pairs get cheaper, unseen pairs get dearer.** With the MLP, rare words on
seen pairs drop by 0.033 and all val by 0.008, both far outside the additive seed range
(0.004 and 0.002 wide); all val is now level with the char model (1.249 against 1.248).
Unseen pairs rise by 0.011–0.019 (mlp) and 0.021–0.029 (film), also outside the seed
range, but stay below the char model.

By role the whole change is in the pattern (canonical route, bits per char):

| Model | pattern, unseen pairs | pattern, seen pairs |
|---|---|---|
| additive (E28 seed 0) | 0.548 | 0.381 |
| film | 0.576 | 0.355 |
| mlp | 0.554 | **0.340** |
| char (letters + marks) | 0.468 | 0.405 |

Reading: a root-specific transformation lets the pattern head learn which patterns each
root takes. That is real knowledge for pairs seen in training, and it is wrong for a pair
never seen: the head has learned that this root does not take this pattern. The additive
head could store less of that, so it was better on unseen pairs and worse on seen ones.
The MLP is the better of the two on both sides. On ordinary text almost all words are on
seen pairs, so the MLP should help on the full split; that is not measured yet. One seed.

## E33: the root-on-context MLP on the full split

The E32 MLP (`--compose-out mlp`) added to the E30 model and trained on the full M1 split,
where no pairs are held out. Val bits per character:

| Model | seed 0 | seed 1 | mean |
|---|---|---|---|
| slot, E28 setup (E30) | 1.212 | 1.214 | 1.213 |
| + MLP over context and root before the pattern head (E33) | **1.204** | **1.207** | **1.206** |
| char (R2) | 1.194 | — | — |

**−0.007 against E30, with both new seeds below both old ones.** The gain is in the
pattern, as on the held-out split: its canonical cost falls from 0.154 to 0.137–0.138
bits per char of all val text, and the root is unchanged (0.461 to 0.459). The gap to the
char model goes from 0.019 to 0.012 (one char seed). Train time is 27–29 minutes against
20–26 for E30 and 38 for the char model; the two E30 runs already differed by 6 minutes,
so part of that is machine noise.

The cost found in E32 remains: on root–pattern pairs never seen in training this model is
0.01–0.02 worse than the additive one, while still better than the char model.

## E34: hiding the root from the MLP on a share of training words

E32's MLP made seen pairs cheaper and unseen pairs dearer. `--out-drop p` zeroes the
root's vector in the MLP's input on a random share p of training words, so the MLP also
learns a correction that does not depend on the root. At test time the root is always
shown. Held-out split, one seed each ([e34_heldout.md](e34_heldout.md),
[e34_roles.md](e34_roles.md)):

| Model | Unseen pairs | Other rare MORPH | All val |
|---|---|---|---|
| additive (E29, seeds 0 / 1 / 2) | 2.004 / 1.998 / 2.006 | 1.757 / 1.759 / 1.755 | 1.258 / 1.256 / 1.257 |
| MLP (E32) | 2.017 | **1.724** | 1.249 |
| MLP, root hidden on 20% | 2.005 | 1.732 | **1.247** |
| MLP, root hidden on 50% | 2.008 | 1.734 | 1.249 |
| char (E26 mean) | 2.044 | 1.664 | 1.248 |

**Hiding the root on 20% of words removes the loss on unseen pairs and keeps three
quarters of the gain on seen ones.** Unseen pairs are back inside the additive seed range
(2.005), rare words on seen pairs keep 0.025 of the 0.033 gain, and all val is 1.247, the
first slot model at the char model's level on this split (1.248). 50% is no better than
20% on any group. The pattern's canonical cost on unseen pairs is 0.546 (additive 0.548,
MLP 0.554) and on seen pairs 0.347 (0.381, 0.340). One seed; the differences between 20%
and E32 on all val (0.002) are inside seed noise.

## E35: seeds for the MLP with the root hidden on 20% of words

Seeds 1 and 2 of the E34 model, scored with seed 0 against the additive seeds and the
char seeds ([e35_heldout_seeds.md](e35_heldout_seeds.md)):

| Model | Unseen pairs | Other rare MORPH | All val |
|---|---|---|---|
| additive (E29), seeds 0 / 1 / 2 | 2.004 / 1.998 / 2.006 | 1.757 / 1.759 / 1.755 | 1.258 / 1.256 / 1.257 |
| MLP, root hidden on 20%, seeds 0 / 1 / 2 | 2.005 / 2.007 / 2.012 | 1.732 / 1.735 / 1.731 | 1.247 / 1.249 / 1.250 |
| char, seeds 0 / 1 / 2 | 2.044 / 2.042 / 2.047 | 1.660 / 1.665 / 1.668 | 1.248 / 1.246 / 1.251 |
| means: additive / MLP 20% / char | 2.003 / 2.008 / 2.044 | 1.757 / 1.733 / 1.664 | 1.257 / 1.249 / 1.248 |

**The gain on seen pairs holds; the loss on unseen pairs is reduced, not removed.** Rare
words on seen pairs: −0.024, with no seed overlap. All val: −0.008, no overlap, and level
with the char model (1.249 against 1.248, the seed ranges overlap). Unseen pairs: +0.005
on the mean, with two of the three seeds above the additive range. E34's single seed
(2.005) was the best of the three, so "removes the loss" was too strong. The slot model
still beats the char model on unseen pairs by 0.036.

## E36: the MLP with the root hidden on 20% of words, on the full split

The E33 model with `--out-drop 0.2` (E34/E35), trained on the full M1 split, where no
pairs are held out. Val bits per character:

| Model | seed 0 | seed 1 | mean |
|---|---|---|---|
| slot, E28 setup (E30) | 1.212 | 1.214 | 1.213 |
| + MLP over context and root before the pattern head (E33) | 1.204 | 1.207 | 1.206 |
| + root hidden from the MLP on 20% of training words (E36) | 1.205 | 1.205 | 1.205 |
| char (R2) | 1.194 | — | — |

**Level with E33: hiding the root costs nothing on the full split, and gains nothing
there.** The two E36 seeds (1.2046, 1.2050) lie between the two E33 seeds (1.2040, 1.2071);
the 0.001 difference in means is smaller than the 0.003 between the E33 seeds. The pattern's
canonical cost is the same, 0.138 and 0.137 bits per char of all val text against 0.138 and
0.137 for E33 (E30: 0.154, 0.155), and the root is unchanged (0.460 against 0.459). Against
E30 the gain is −0.008, with both seeds below both E30 seeds. The gap to the char model
stays at 0.011 (one char seed). Train time is 20 and 25 minutes, inside the 20–29 minute
range of the E30 and E33 runs.

So the 20% version is the one to keep: on the full split it scores the same as E33, and on
the held-out split (E35, three seeds) it loses less on unseen pairs, 2.008 against 2.017
for the MLP without hiding (one seed) and 2.003 for the additive model. This split has no
unseen-pair measurement of its own; that part rests on E35.

## E37: two more seeds of the char model on the full split

Every full-split comparison so far (E30, E33, E36) set two slot seeds against one char run,
R2 at 1.194. Seeds 1 and 2 of the same char model (`--model char --steps 5000 --wd 0.8
--accum 3`), same data. Val bits per character:

| Model | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| char (R2, E37) | 1.194 | 1.206 | 1.203 | 1.201 |
| slot, E36 | 1.205 | 1.205 | — | 1.205 |
| slot, E33 | 1.204 | 1.207 | — | 1.206 |
| slot, E30 | 1.212 | 1.214 | — | 1.213 |

**The single char run was the best of three. The gap to the best slot model is 0.004 in
means, not 0.011, and it is inside the char model's own seed spread.** The three char seeds
span 0.012 (1.1943, 1.2060, 1.2025); both E36 seeds (1.2046, 1.2050) lie inside that range,
below char seed 1 and above seeds 0 and 2. With three char seeds and two slot seeds this
cannot separate the two models: the slot model is not shown to be worse, and not shown to
be equal either. The E30 model (1.212, 1.214) is still above all three char seeds.

The earlier statements of the gap (0.019 after E30, 0.012 after E33, 0.011 after E36) were
all measured against seed 0 and overstate it by about 0.007. The char model's seed spread
(0.012) is also much wider than the slot model's (0.000–0.003 between two seeds), so more
char seeds move the comparison more than more slot seeds would. Each char run takes 38
minutes.

## E38: the best slot model on slot data rebuilt with the corrected analyzer

A model check of 300 Tashkeela words (`reports/analyzer_scores/tashkeela_annotation_claude.md`)
found analyzer errors that were then fixed: bare بن given the root بين, the word's
diacritics ignored when choosing among AlKhalil's analyses, and a few rules around the
chooser. The slot data was rebuilt with the corrected analyzer into `data/interim/slots_v2`
(`build_slots.py --out data/interim/slots_v2`); the text, the split and the scored
characters (1,523,998) are the same as in `data/interim/slots`, only the roots differ.

What changed in the data: 2.3% of training words (465,954 of 20.1M) have another root. The
largest changes are بين to بني on 196,304 words (بن), صلي to صلو on 74,863 (صلّى), صور to صير
on 8,388 (صار) and سنو to سنن on 8,099. Roots go from 3,835 to 4,044, patterns from 2,594
to 2,547, suffixes from 2,722 to 2,563. The share of val words on the root-and-pattern
route goes from 49.07% to 48.55% (train: 55.06% in both).

The E36 configuration, unchanged, trained on the new data (`--data data/interim/slots_v2`).
Val bits per character:

| Model | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| slot, E36, old slot data | 1.205 | 1.205 | — | 1.205 |
| slot, E38, rebuilt slot data | **1.202** | **1.203** | — | **1.202** |
| char (R2, E37) | 1.194 | 1.206 | 1.203 | 1.201 |

**−0.003 against E36, with both new seeds (1.2017, 1.2025) below both old ones (1.2046,
1.2050).** The gain is in the root: its canonical cost falls from 0.461 and 0.460 to 0.453
and 0.453 bits per char of all val text. Prefix (0.112 to 0.110), suffix (0.100 to 0.096)
and route (0.121 to 0.119) fall a little; the word memory rises from 0.281–0.284 to
0.290–0.292, as more val words go to it. The pattern is unchanged (0.138 to 0.137). Train
time is 26 minutes for both seeds.

Against the char model the mean gap is 0.001 (1.202 against 1.201), with both slot seeds
inside the char seeds' range (1.194–1.206). As in E37, two slot seeds and three char seeds
do not separate the models.

What this does not show: the gain is measured on one configuration and two seeds, and the
analyzer fixes were developed on a 300-word sample judged by a model, not by hand. The
held-out split was rebuilt too (`data/interim/slots_e6_v2`: 1,861 held-out pairs, 8,722 val
words, against 1,863 and 9,055), but its pairs are drawn from the new roots, so no model
has been scored on it yet and the E6–E35 held-out numbers do not carry over to it.

## E39: 7,500 steps instead of 5,000, on both versions of the slot data

`arllm explore plan` (ADR-004) named the two configurations to start from: E38 and E36. It
does not say what to change; the change was chosen by hand. At 5,000 steps the slot model
trains in 20–26 minutes against 38 for the char model, so both configurations were run
with `--steps 7500`, everything else unchanged, one seed each. The schedule keeps its shape
(200 warmup steps, the last 20% of steps decay to zero). Val bits per character:

| Model | steps | seed 0 | train time |
|---|---|---|---|
| slot, E36, old slot data | 5,000 | 1.205 | 20 min |
| slot, E39, old slot data | 7,500 | **1.185** | 37 min |
| slot, E38, rebuilt slot data | 5,000 | 1.202 | 26 min |
| slot, E39, rebuilt slot data | 7,500 | **1.182** | 39 min |
| char (R2, E37; seeds 1.194, 1.206, 1.203) | 5,000 | 1.194 | 38 min |

**−0.019 on both versions of the data (1.2046 to 1.1852, 1.2017 to 1.1823). Both runs are
below all three char seeds, at about the char model's training time.** The best is 1.182,
0.012 below the best char seed and 0.019 below the char mean.

The rebuilt data keeps its lead at the longer schedule: 0.003 at 5,000 steps (two seeds
each) and 0.003 at 7,500 (one seed each).

Where the 0.019 comes from, on the rebuilt data (bits per char of all val text, 5,000 to
7,500 steps): memory 0.290 to 0.285, pattern 0.137 to 0.131, root 0.453 to 0.448, suffix
0.096 to 0.093, sound 0.063 to 0.061, route 0.119 to 0.118, prefix 0.110 to 0.110. Every
part falls a little; no single part carries it.

What this does not show:

- **It is not a like-for-like win over the char model.** The char model has only been
  trained for 5,000 steps. The comparison here is at about equal training time, not equal
  steps, and a char model given more steps would improve too. That run has not been made.
- One seed per run. The slot model's seed spread has been 0.000–0.003 so far, far below
  0.019, but the char spread of 0.012 is the size of the gap to the best char seed.
- Nothing here is on the held-out split, old or rebuilt.
- Val BPC at intermediate steps is not comparable between schedules (the 7,500-step runs
  are at 1.28–1.30 at step 5,000, before their decay starts).

## E40: the char model at 7,500 steps

E39 compared slot models at 7,500 steps with char models at 5,000. The char model (R2:
`--model char --wd 0.8 --accum 3`) with `--steps 7500`, seed 0. Val bits per character,
seed 0 everywhere:

| Model | 5,000 steps | 7,500 steps | gain | train time at 7,500 |
|---|---|---|---|---|
| char | 1.194 | **1.171** | −0.024 | 57 min |
| slot, rebuilt slot data (E38, E39) | 1.202 | 1.182 | −0.019 | 39 min |
| slot, old slot data (E36, E39) | 1.205 | 1.185 | −0.019 | 37 min |

**At equal steps the char model is ahead again: 1.171 against 1.182, a gap of 0.012.** The
char model gains more from the extra steps (0.024) than the slot model does (0.019), so the
seed-0 gap grows from 0.007 at 5,000 steps to 0.012 at 7,500.

The E39 result stands as an equal-time statement only: the slot model at 7,500 steps
(1.182, 39 min) beats the char model at 5,000 steps (1.194, 38 min, the best of three
seeds). At 7,500 steps the char model takes 57 minutes, 1.5 times the slot model's time.

What this does not show:

- One seed per model at 7,500 steps. At 5,000 steps char seed 0 was the best of three
  (1.194, 1.206, 1.203); the same may hold here, so 0.012 could overstate the gap. The char
  seed spread at 5,000 steps (0.012) is as large as the gap.
- Whether either model is near its limit: both still gain about 0.02 from 50% more steps.
- Nothing here is on the held-out split.

## E41: unseen root–pattern pairs on the rebuilt slot data

The held-out split rebuilt with the corrected analyzer (`data/interim/slots_e6_v2`: 1,861
pairs held out, 540,885 train tokens removed, 8,709 val words on those pairs). The E34
slot configuration and the char model, trained on it for 5,000 steps, seed 0 each. The
controls are models trained on the full rebuilt split, which saw the pairs
([e41_heldout.md](e41_heldout.md)). Bits per character on the same words:

| Model | Unseen pairs | Other rare MORPH | All val |
|---|---|---|---|
| slot, held-out split (E41) | **2.018** | 1.716 | 1.243 |
| char, held-out split (E41) | 2.068 | **1.650** | 1.242 |
| slot, full split (E38, seeds 0 / 1): saw the pairs | 1.322 / 1.327 | 1.699 / 1.697 | 1.202 / 1.203 |
| char, full split (R2): saw the pairs | 1.318 | 1.640 | 1.195 |

**On the rebuilt data the slot model is 0.050 ahead of the char model on unseen pairs
(2.018 against 2.068), one seed each.** On the old data the gap was 0.036 over three seeds
(2.008 against 2.044, E35). The two splits hold out different pairs, so the levels do not
compare; what repeats is the direction and roughly the size.

The rest is as before: the char model is ahead on rare words on seen pairs (1.650 against
1.716) and the two are level on all val (1.242 against 1.243). Never having seen a pair
costs the slot model 0.69 bits per char on those words (1.32 to 2.02) and the char model
0.75 (1.32 to 2.07).

What this does not show: one seed per model. On the old split the seed ranges on unseen
pairs were 0.005–0.007 for both models, a tenth of this gap, but that was other data.

## E42: subword baselines, BPE and MorphBPE at 32k tokens

The Phase 1 gate (MEGA_PLAN §6) is against a 32k BPE model; until now the only baseline was
the char model. Two tokenizers were trained on the train words of the full split
(`scripts/build_bpe.py`, `src/arllm/tokenizer/bpe.py`), both with 32,000 tokens:

- **BPE**: merges learned over whole words.
- **MorphBPE** (Asgari et al., arXiv 2502.00894): the same algorithm, but merges are
  learned inside morphemes only; encoding applies the merges to the whole word with no
  segmenter. The morphemes here are this project's own prefix | stem | suffix split of
  the words on the root-and-pattern route (55% of train words; 6.6M of them in two parts,
  4.2M in three); every other word is one morpheme. The paper segments with Farasa and
  treebank data, which have no entry in `data/licenses.yaml`, so this is the paper's
  algorithm on our segmentation, not its tokenizer. The paper used 96k tokens for Arabic.

| Tokenizer | tokens per word, train | tokens per word, val | chars per token, train |
|---|---|---|---|
| BPE 32k | 1.21 | 1.33 | 6.06 |
| MorphBPE 32k | 1.80 | 1.75 | 4.07 |

The model is the char model with a 32k token table (`train_m1.py --model bpe`): the same
25.2M backbone, a tied input and output table of 16.4M, 41.6M parameters in all (slot: 75.5M,
char: 25.4M). The context covers 1,536 characters of train text as for the char model (254
tokens for BPE, 377 for MorphBPE), batch 78, so each step sees the same amount of text as
the other models. 5,000 steps, `--wd 0.8`, seed 0, the same text and split
(`data/interim/slots_v2`). Val bits per character:

| Model | Val BPC | Train time |
|---|---|---|
| BPE 32k (E42) | 1.262 | 13 min |
| MorphBPE 32k (E42) | 1.235 | 19 min |
| slot (E38, seeds 0 / 1) | 1.202 / 1.203 | 26 min |
| char (seeds 0 / 1 / 2) | 1.194 / 1.206 / 1.203 | 38 min |

**MorphBPE is 0.027 better than BPE at the same vocabulary size, and both are behind the
slot and char models: the slot model is 0.033 below MorphBPE and 0.060 below BPE.** The
subword models train fastest, because they have the fewest positions per step.

The ordering follows how much of the word's structure the model is given: BPE, then
morpheme-bounded BPE, then the slot.

What this does not show:

- **The subword baselines are not tuned.** They use the settings chosen for the other
  models. MEGA_PLAN asks for a learning-rate sweep of three values for the BPE baseline;
  that has not been run, and neither has another weight decay or vocabulary size.
- Train BPC at the end is 0.78 for both subword models, against 0.76 for the slot model
  and 0.84 for the char model. All four fit the train text about equally and differ on
  val, so the subword models' deficit is in generalization, as the slot model's was
  against the char model.
- One seed each.
- Parameter counts differ (41.6M against 75.5M for the slot model and 25.4M for the char
  model). The plan asks for equal parameters including embeddings; that comparison is not
  made here.
- Nothing on the held-out split: the subword models have no per-word scoring yet
  (`eval_heldout.py` knows only slot and char models).
- MorphBPE with a clitic segmenter, as in the paper, could differ from this version.

## E43: learning-rate sweep for the subword baselines

MEGA_PLAN §6 asks for a learning-rate sweep of three values for the BPE baseline. E42 used
1.5e-3, the rate of the other models. Here both subword models are also trained at half and
at double that rate; everything else is as in E42 (32k tokens, 5,000 steps, `--wd 0.8`,
seed 0, `data/interim/slots_v2`). Val bits per character:

| Learning rate | BPE 32k | MorphBPE 32k |
|---|---|---|
| 7.5e-4 | **1.2616** | 1.2418 |
| 1.5e-3 (E42) | 1.2618 | **1.2348** |
| 3e-3 | 1.2696 | 1.2464 |

**The learning rate does not close the gap.** The best BPE run is 1.262 (7.5e-4 and 1.5e-3
are equal to the third decimal) and the best MorphBPE run is 1.235, the E42 value. The
spread across the three rates is 0.008 for BPE and 0.012 for MorphBPE. The slot model
(1.202 / 1.203, E38) stays 0.033 below the best MorphBPE run and 0.059 below the best BPE
run; MorphBPE stays 0.027 below BPE, and is ahead of BPE at each of the three rates.

Train BPC at the end falls with the rate (0.76 at 7.5e-4, 0.78 at 1.5e-3, 0.81 at 3e-3 for
both tokenizers) while val does not follow it.

What this does not show:

- One seed per run. For MorphBPE the three rates differ by no more than 0.012, and the
  seed range of a subword model has not been measured (char: 0.012 over three seeds; slot:
  0.001 over two), so the order of the three rates is not established. The gap to the slot
  model is about three times that size.
- The sweep covers the learning rate only. Weight decay, dropout, vocabulary size (the plan
  also names a 64k variant) and training length are as in E42.
- Parameter counts still differ (41.6M against 75.5M slot, 25.4M char); the plan's gate
  asks for equal parameters and equal FLOPs, and for two seeds.
- Nothing on the held-out split, as in E42.

## E44: the subword baselines on unseen root–pattern pairs

The E41 test with the subword models added. Both tokenizers were rebuilt on the train words
of the held-out split (`build_bpe.py --data data/interim/slots_e6_v2`), so neither the
tokenizer nor the model saw a word on a held-out pair, and a 32k BPE and a 32k MorphBPE
model were trained on it as in E42 (5,000 steps, `--wd 0.8`, learning rate 1.5e-3, seed 0).
`eval_heldout.py` now scores subword runs (`--bpe`): a word's bits are the bits of its
tokens. The controls are the E42 models, which saw the pairs
([e44_heldout.md](e44_heldout.md)). Bits per character on the same 8,709 words:

| Model | Unseen pairs | Other rare MORPH | All val |
|---|---|---|---|
| slot, held-out split (E41) | **2.018** | 1.716 | 1.243 |
| char, held-out split (E41) | 2.068 | **1.650** | 1.242 |
| BPE 32k, held-out split (E44) | 2.564 | 1.854 | 1.337 |
| MorphBPE 32k, held-out split (E44) | 2.740 | 1.830 | 1.328 |
| slot, full split (E38 seed 0): saw the pairs | 1.322 | 1.699 | 1.202 |
| char, full split (R2): saw the pairs | 1.318 | 1.640 | 1.195 |
| BPE 32k, full split (E42): saw the pairs | 1.400 | 1.848 | 1.262 |
| MorphBPE 32k, full split (E42): saw the pairs | 1.366 | 1.817 | 1.235 |

**On unseen pairs both subword models are far behind: BPE is 0.55 and MorphBPE 0.72 bits
per character above the slot model (2.018), one seed each.** The slot and char models are
0.05 apart. Never having seen a pair costs the slot model 0.70 on those words, the char
model 0.75, BPE 1.16 and MorphBPE 1.37.

MorphBPE is worse than BPE on unseen pairs (2.740 against 2.564), although it is better on
every other group and on the same words when the pairs were seen (1.366 against 1.400).
E45 looks at why. On the held-out split its tokenizer uses 1.77 tokens per word on
val, the same as on train; the BPE tokenizer uses 1.35 on val against 1.19 on train.

The held-out words are 2.7% of train tokens, yet the subword models lose 0.075 (BPE) and
0.093 (MorphBPE) on all val by not seeing them, against 0.041 for the slot model and 0.047
for the char model.

What this does not show:

- One seed per model, and the subword models at one learning rate (E43 found no better one
  on the full split).
- The subword tokenizers are rebuilt for the held-out split, so the E44 and E42 subword
  models differ in tokenizer as well as in training text.
- A word's first token carries the space before it, so under a subword model the cost of
  ending a word falls on the next word; under the char model it falls on the word itself.
  This favours the subword models on any group of words, and they are still behind here.
- Parameter counts differ as in E42.

## E45: why MorphBPE is behind BPE on unseen pairs

No new training: the four subword models of E44 scored token by token on the held-out
words (`scripts/heldout_tokens.py`, [e45_heldout_tokens.md](e45_heldout_tokens.md)). Bits
are per character of the held-out words, so the columns add up to the E44 numbers.

| Model | Tokens per word | One-token words | First token | Later tokens | Bits per later token |
|---|---|---|---|---|---|
| BPE, pairs unseen | 2.59 | 0.0% | 1.246 | 1.318 | 8.0 |
| MorphBPE, pairs unseen | 3.10 | 0.3% | 1.088 | 1.653 | 7.6 |
| BPE, pairs seen | 1.93 | 35.0% | 1.051 | 0.349 | 3.7 |
| MorphBPE, pairs seen | 2.47 | 9.0% | 0.871 | 0.494 | 3.3 |

When the pair is unseen no word is one token any more, and every token after the first
costs about 8 bits in both models, against 3 to 4 when the pair was seen. MorphBPE cuts
these words into half a token more than BPE (3.10 against 2.59). Its first token is cheaper
by 0.16 (0.18 on seen pairs), but its later tokens cost 0.335 more.

The same tokens by where they lie in the word's prefix | stem | suffix split (tokens per
word: bits per character):

| Model | Tokens holding stem letters | Tokens of prefix or suffix letters only |
|---|---|---|
| BPE, pairs unseen | 2.43: 2.453 | 0.17: 0.110 |
| MorphBPE, pairs unseen | 2.14: 2.343 | 0.96: 0.397 |
| BPE, pairs seen | 1.79: 1.338 | 0.14: 0.063 |
| MorphBPE, pairs seen | 1.40: 1.116 | 1.08: 0.249 |

**MorphBPE pays for the affixes as tokens of their own, about one per word, and gets that
back only when the stem is a token it knows.** On seen pairs its affix tokens cost 0.19
more than BPE's and its stem tokens 0.22 less, a net gain of 0.03. On unseen pairs the stem
has to be put together from pieces under both tokenizers; MorphBPE's stem tokens are then
only 0.11 cheaper, while its affix tokens cost 0.29 more, a net loss of 0.18. BPE spends
almost nothing on affixes because half of its tokens on these words cross a boundary
(0.42 prefix + stem and 0.82 stem + suffix per word), so the affix comes with a piece of
the stem.

The affix tokens are also dearer after an unseen stem: MorphBPE spends 0.261 on suffix
tokens when the pair is unseen against 0.107 when it was seen, for about the same number
of tokens (0.70 and 0.76 per word).

What this does not show:

- This is a breakdown of the E44 numbers, not a test of a cause. No tokenizer was changed
  to check it.
- One seed per model, as in E44.
- The split into prefix, stem and suffix is this project's own, the one MorphBPE's merges
  were bounded by.

## E46: a second seed for the subword baselines

The E42 runs repeated with seed 1 (32k tokens, 5,000 steps, `--wd 0.8`, learning rate
1.5e-3, full split `data/interim/slots_v2`). Val bits per character:

| Model | Seed 0 | Seed 1 | Mean | Range |
|---|---|---|---|---|
| BPE 32k | 1.2618 | 1.2574 | 1.260 | 0.004 |
| MorphBPE 32k | 1.2348 | 1.2374 | 1.236 | 0.003 |
| slot (E38) | 1.2017 | 1.2025 | 1.202 | 0.001 |
| char (three seeds: 1.194 / 1.206 / 1.203) | | | 1.201 | 0.012 |

**The E42 order holds with two seeds and no overlap: slot 1.202, MorphBPE 1.236, BPE
1.260.** The slot model is 0.034 below MorphBPE and 0.058 below BPE on the means; MorphBPE
is 0.024 below BPE. The two seeds of each subword model are 0.003–0.004 apart, a tenth of
those gaps.

This also dates the E43 sweep: the runs at 3e-3 were 0.008 (BPE) and 0.012 (MorphBPE)
above the 1.5e-3 runs, two to four times the seed range found here, and MorphBPE at 7.5e-4
was 0.007 above. BPE at 7.5e-4 and at 1.5e-3 are within the seed range of each other.

What this does not show:

- Two seeds per subword model give a range, not a spread; the char model's three seeds
  are 0.012 apart.
- The MEGA_PLAN §6 gate asks for equal parameters and equal FLOPs. Parameters are still
  41.6M (subword) against 75.5M (slot) and 25.4M (char), so the gate comparison is not made.
- The held-out runs of E44 have one seed each.

## E47: the subword baselines at the slot model's parameter count

MEGA_PLAN §6 asks for the comparison at equal parameters, embeddings included. The slot
model has 75.5M; the subword models of E42 have 41.6M. Here the subword backbone is grown
to about 75M in two shapes, deeper (`--layers 19`, 76.2M) and wider (`--d-model 768
--layers 7`, 74.1M). Everything else is as in E42: 32k tokens, 5,000 steps, `--wd 0.8`,
learning rate 1.5e-3, seed 0, full split. Val bits per character:

| Model | Parameters | Val BPC | Train BPC, last step | Train time |
|---|---|---|---|---|
| BPE 32k, 512 × 8 (E42) | 41.6M | 1.262 | 0.78 | 13 min |
| BPE 32k, 512 × 19 | 76.2M | 1.249 | 0.75 | 20 min |
| BPE 32k, 768 × 7 | 74.1M | 1.252 | 0.74 | 17 min |
| MorphBPE 32k, 512 × 8 (E42) | 41.6M | 1.235 | 0.78 | 19 min |
| MorphBPE 32k, 512 × 19 | 76.2M | 1.233 | 0.76 | (166 min, see below) |
| MorphBPE 32k, 768 × 7 | 74.1M | **1.224** | 0.75 | 24 min |
| slot (E38, seeds 0 / 1) | 75.5M | **1.202** / 1.203 | 0.76 | 26 min |

**At equal parameters the slot model is still ahead: 0.022 below the best MorphBPE run
(1.224) and 0.047 below the best BPE run (1.249), one seed per subword run.** The extra 34M
parameters buy the subword models 0.010–0.013; the two-seed range of the smaller subword
models was 0.003–0.004 (E46). The gaps at 41.6M were 0.034 and 0.058.

The bigger subword models fit the train text a little better (0.74–0.76 against 0.78) and
gain less than that on val.

Which shape is better differs by tokenizer: deeper for BPE (by 0.003, within the seed
range), wider for MorphBPE (by 0.009).

What this does not show:

- One seed per run, and one learning rate. The rate was chosen for the 8-layer models; a
  19-layer model may want another one, and no sweep was run at this size.
- Equal FLOPs, which the plan also asks for, are not measured. Train time is the only cost
  recorded: the 75M subword models take 17–24 min against 26 min for the slot model.
- The 19-layer MorphBPE run took 166 min, seven times what its size predicts (the 19-layer
  BPE run took 20). The cause was not examined; the likely one is that its 377-token
  context did not fit in GPU memory. Its val score is unaffected, its time is not a
  measurement of the model.
- The char model has 25.4M parameters and has not been grown.
- Nothing on the held-out split at this size.

## E48: FLOPs per training step

MEGA_PLAN §6 asks for the comparison at equal FLOPs as well as equal parameters. No new
training: each checkpoint is given one batch of its training size under torch's
`FlopCounterMode` (`scripts/flops_m1.py`, [e48_flops.md](e48_flops.md)). The count is the
forward pass only, two FLOPs per multiply-add in matrix products, linear layers and
attention. Every model sees about 120,000 characters of text per step.

| Model | Parameters | Positions per step | GFLOPs per step | Relative to slot | Val BPC |
|---|---|---|---|---|---|
| slot (E38) | 75.5M | 16,384 | 2,376 | 1.00 | **1.202** |
| BPE 32k, 512 × 8 (E42) | 41.6M | 19,812 | 1,729 | 0.73 | 1.262 |
| BPE 32k, 768 × 7 (E47) | 74.1M | 19,812 | 3,045 | 1.28 | 1.252 |
| BPE 32k, 512 × 19 (E47) | 76.2M | 19,812 | 3,213 | 1.35 | 1.249 |
| MorphBPE 32k, 512 × 8 (E42) | 41.6M | 29,406 | 2,625 | 1.11 | 1.235 |
| MorphBPE 32k, 768 × 7 (E47) | 74.1M | 29,406 | 4,598 | 1.94 | 1.224 |
| MorphBPE 32k, 512 × 19 (E47) | 76.2M | 29,406 | 4,910 | 2.07 | 1.233 |
| char | 25.4M | 119,808 | 9,101 | 3.83 | 1.201 (mean of 3) |

**No subword run reaches the slot model's score at any FLOP count tried, up to twice the
slot model's.** The slot model's FLOPs lie between the two BPE sizes (0.73 and 1.28
times), which score 1.262 and 1.252. The MorphBPE runs all use more FLOPs than the slot
model (1.11 to 2.07 times) and score 1.224 to 1.235.

The char model reaches the slot model's score with 3.8 times the FLOPs and a third of the
parameters.

Per slot the slot model costs 145M FLOPs, of which the backbone is 55M; the rest is the
heads and the letter decoders. A BPE token costs 87M at 8 layers.

**How the count was checked.** For the 8-layer BPE model the counter equals a hand count
from the weight shapes (87.3M per token: twice the 25.2M backbone weights and the 16.4M
output table, plus attention). For the slot model the forward pass was read operation by
operation. Everything in it is a linear layer, a matrix product or attention, which the
counter counts, except the two GRU layers that spell the pattern and the suffix. Those
are counted from their shapes (three gates, a product with the input and one with the
state, 16 letter positions per rooted word) and add 201 GFLOPs per step, 9% of the slot
total. The first version of this table left them out and gave the slot model 2,174.

What this does not show:

- Forward pass only; the backward pass and the optimizer are not counted. Embedding
  lookups, normalization, activations, softmax and the loss are not counted either, for
  any model.
- The slot model's total was not recomputed by hand; only its list of operations was
  checked against what the counter covers.
- FLOPs do not explain train time: the slot model takes 26 min against 13 for the 8-layer
  BPE model, twice the time for 1.37 times the FLOPs. The slot model's heads work on many
  small batches of varying size; this was not profiled.
- There is no subword run at exactly the slot model's FLOPs; the comparison is with runs
  on either side.
- Seeds, learning rate and the missing 64k variant are as in E46 and E47: two seeds at
  41.6M, one seed and no sweep at 75M.

## E49: 64k tokens for the subword baselines

MEGA_PLAN §6 names one more baseline, a 64k BPE model (run B1, "vocab sensitivity"). Both
tokenizers were rebuilt with 64,000 tokens on the train words of the full split, and one
model was trained on each with the E42 settings: the same 25.2M backbone, 5,000 steps,
`--wd 0.8`, learning rate 1.5e-3, seed 0. MorphBPE at 64k is an addition; the plan asks
for BPE only. FLOPs are counted as in E48, relative to the slot model's 2,376 GFLOPs per
step.

| Model | Tokens per word, train / val | Parameters | Val BPC | Train BPC, last step | GFLOPs per step | Train time |
|---|---|---|---|---|---|---|
| BPE 32k (E42, seed 0; two seeds 1.260) | 1.21 / 1.33 | 41.6M | 1.262 | 0.78 | 1,729 (0.73) | 13 min |
| BPE 64k | 1.12 / 1.23 | 57.9M | 1.292 | 0.77 | 2,204 (0.93) | 21 min |
| MorphBPE 32k (E42, seed 0; two seeds 1.236) | 1.80 / 1.75 | 41.6M | 1.235 | 0.78 | 2,625 (1.11) | 19 min |
| MorphBPE 64k | 1.75 / 1.69 | 57.9M | 1.263 | 0.79 | 3,489 (1.47) | 34 min (see below) |
| slot (E38, seeds 0 / 1) | 1 | 75.5M | **1.202** / 1.203 | 0.76 | 2,376 (1.00) | 26 min |

**Doubling the vocabulary makes both subword models worse, by 0.030 (BPE) and 0.028
(MorphBPE), seven and eleven times the seed ranges found at 32k (0.004 and 0.003).** The
slot model is 0.090 below BPE 64k and 0.061 below MorphBPE 64k. The 64k models fit the train text as
well as the 32k ones (0.77–0.79); the loss is on val.

BPE 64k is the subword run closest to the slot model in forward FLOPs (0.93 times), which
E48 did not have. It scores 1.292.

For both tokenizers the smaller vocabulary is better, at both vocabulary sizes MorphBPE
(shorter tokens) is better than BPE, and the char model (1.201) is better than all four.
MorphBPE 64k (1.263) is level with BPE 32k (1.260).

The MorphBPE 64k run did not fit in the card's 24 GB with the batch in one piece (367
tokens of context, a 64k output table): the first attempt ran at 3.4 to 4.8 seconds per
step and was stopped at step 2,400. The run reported here has each batch of 78 in two
halves (`--accum 2`), the same step computed in two parts. Its val scores at steps 500
to 2,000 are within 0.004 of the stopped run's (1.4099 against 1.4128 at step 2,000). Its
34 minutes include the cost of the split and are not comparable with the other times.

What this does not show:

- One seed and one learning rate per 64k run. The rate is the one chosen at 32k (E43).
- No vocabulary smaller than 32k was tried. The trend above suggests that a smaller one
  could be a stronger baseline than the 32k the gate names; that is not tested.
- Nothing on the held-out split at 64k.
- The text is 20M training words. A larger vocabulary has fewer examples per token here
  than it would on more text.

## E50: the slot model without its root-and-pattern parts

The best slot model writes the pattern and the suffix letter by letter and can spell any
whole word, so it was open how much of its score comes from the root-and-pattern parts and
how much a word-level backbone with a letter decoder reaches without them. Three models
answer this. Each keeps the slot model's backbone (25.2M parameters, 256 words of context,
batch 64), its letter decoder (a transformer of 3 layers and width 256, started from the
word's backbone state) and the settings of E38 (5,000 steps, `--wd 0.8`, seed 0), and
takes parts away:

- **Memory + letters** (`--no-morph --letters gru --marginal --canon-aux 0.3`). The
  root-and-pattern chain is removed and the rest is kept. A word is given out by its
  memory id if it is one of the 30,000 most frequent training words, and spelled by the
  letter decoder otherwise. A memory word can also be spelled, and the two ways are summed
  as in the slot model. The backbone sees a memory word by its id and a spelled word
  through its letters, read in both directions by a GRU. Nothing from the analyzer is
  used. 89.0% of training words are given out by id and 11.0% are spelled (81.8% and 18.2%
  on val).
- **Letters out, ids in** (`--spell-only`). Every word is spelled by the letter decoder;
  no root, pattern, affix or memory head exists. The backbone still sees each word as the
  slot model does, by its route and its root, pattern, affix and memory ids.
- **Letters out, letters in** (`--spell-only --inputs letters`). The same, and the
  backbone sees each word only through its letters (the GRU above). Nothing from the
  analyzer is used.

The chain was moved into its own method for this. The saved slot model of E38 scores
exactly as recorded after the move (1.201678).

### All text

Models trained on the full split. FLOPs are counted as in E48, relative to the slot model.

| Model | Parameters | Val BPC | Train BPC, last step | GFLOPs per step | Train time |
|---|---|---|---|---|---|
| slot (E38, seeds 0 / 1) | 75.5M | **1.202** / 1.203 | 0.76 | 2,376 (1.00) | 26 min |
| memory + letters | 59.8M | 1.259 | 0.80 | 2,165 (0.91) | 30 min |
| letters out, ids in | 48.2M | 1.277 | 0.87 | 1,655 (0.70) | 13 min |
| letters out, letters in | 29.1M | 1.306 | 0.92 | 1,831 (0.77) | 21 min |
| char (seed 0; three seeds 1.201) | 25.4M | 1.194 | 0.83 | 9,101 (3.83) | 38 min |
| BPE 32k (E42, seed 0; two seeds 1.260) | 41.6M | 1.262 | 0.78 | 1,729 (0.73) | 13 min |
| MorphBPE 32k (E42, seed 0; two seeds 1.236) | 41.6M | 1.235 | 0.78 | 2,625 (1.11) | 19 min |

**Without the root-and-pattern chain the model scores 1.259, 0.057 worse than the slot
model and level with BPE 32k (1.260).** With every word spelled it scores 1.277 (0.075
worse than the slot model), and 1.306 when the backbone also sees only letters (0.104
worse). Each step is many times the seed ranges measured so far (0.001 for the slot model,
0.004 for BPE). The three models also fit the training text less well than the slot model
(0.80 to 0.92 against 0.76), so the loss is not only on val.

The same val words by how the slot data routes them, for the models above (bits per
character; the same words for every model):

| Group | Words | Share of characters | slot | memory + letters | letters out, ids in | letters out, letters in | char | BPE 32k | MorphBPE 32k |
|---|---|---|---|---|---|---|---|---|---|
| MORPH, word in memory | 75,965 | 44.2% | **0.868** | 0.905 | 0.956 | 0.982 | 0.907 | 0.910 | 0.886 |
| MORPH, word not in memory | 37,495 | 25.0% | 1.672 | 1.811 | 1.797 | 1.835 | **1.612** | 1.810 | 1.771 |
| MEMORY | 115,186 | 28.1% | 1.153 | 1.167 | 1.170 | 1.193 | **1.149** | 1.183 | 1.153 |
| SOUND | 5,060 | 2.7% | 2.815 | 2.889 | 2.847 | 2.887 | **2.510** | 2.780 | 2.843 |
| all words | 233,706 | 100% | 1.202 | 1.259 | 1.277 | 1.306 | **1.195** | 1.262 | 1.235 |

Of the 0.057 between the slot model and memory + letters, 0.034 comes from MORPH words
that are not in the memory, which the model without the chain has to spell (1.811 against
1.672), 0.017 from MORPH words that are in the memory (0.905 against 0.868), and 0.006
from the words the slot model also gives out by memory id or spells. On MORPH words in the
memory the slot model is ahead of every other model in the table; on words not in the
memory the char model is ahead of it by 0.06. Memory + letters is within 0.005 of BPE 32k
on both MORPH groups.

Between model kinds the groups are not cut at exactly the same place: the cost of ending a
word falls on that word for the char model and on the next word for the subword models
(E44). The slot model and the three models of this experiment are cut alike.

### Unseen root–pattern pairs

The same three models trained on the held-out split of E41 (1,861 root–pattern pairs
removed from training), scored on the same val words as E41 and E44. Full table:
`reports/m1/e50_heldout.md`.

| Model trained without the pairs | Unseen pairs (8,709 words) | Rare words on seen pairs (31,849) | All words (233,706) |
|---|---|---|---|
| slot (E41) | **2.018** | 1.716 | 1.243 |
| memory + letters | 2.261 | 1.847 | 1.315 |
| letters out, ids in | 2.300 | 1.849 | 1.330 |
| letters out, letters in | 2.314 | 1.884 | 1.360 |
| char (E41) | 2.068 | **1.650** | **1.242** |
| BPE 32k (E44) | 2.564 | 1.854 | 1.337 |
| MorphBPE 32k (E44) | 2.740 | 1.830 | 1.328 |

The same words under the models trained on the full split, which saw the pairs:

| Model trained with the pairs | Unseen pairs | Rare words on seen pairs | All words |
|---|---|---|---|
| slot (E38) | 1.322 | 1.699 | 1.202 |
| memory + letters | 1.414 | 1.838 | 1.259 |
| letters out, ids in | 1.452 | 1.830 | 1.277 |
| letters out, letters in | 1.484 | 1.866 | 1.306 |
| char | **1.318** | **1.640** | **1.195** |
| BPE 32k (E42) | 1.400 | 1.848 | 1.262 |
| MorphBPE 32k (E42) | 1.366 | 1.817 | 1.235 |

**On words with an unseen root–pattern pair the three models score 2.26 to 2.31: 0.24 to
0.30 worse than the slot model, 0.19 to 0.25 worse than the char model, and 0.25 to 0.30
better than BPE.** All three spell these words (none is in the memory once its pair is
removed from training). On rare words whose pair was seen, the model without the chain is
0.13 worse than the slot model (1.847 against 1.716) and within 0.01 of BPE (1.854).

### What follows

- With the word memory, the letter decoder, the summed derivations and the training
  settings held the same, the root-and-pattern chain is worth 0.057 on all text, 0.13 on
  rare words and 0.24 on words with an unseen pair. It is what moves the word-level model
  from the level of BPE 32k (1.259) to the level of the char model (1.202 against 1.201).
- A word-level backbone with this letter decoder alone does not reach the slot model. The
  reading given before this experiment, that the working model is mostly a word-level
  backbone with a letter decoder, is not supported.
- The word memory adds less than the chain: 0.018 between letters out, ids in and memory +
  letters. These two models also differ in what the backbone sees, so this is not a clean
  measure of the memory alone.
- Ids as input are worth 0.029 when every word is spelled (1.277 against 1.306), at 19M
  more parameters.

What this does not show:

- One seed per model. The differences are 0.018 to 0.104; the seed ranges measured for
  other models at these settings are 0.001 to 0.012.
- One letter decoder, of 3 layers and width 256 (2.7M parameters). A larger decoder
  was not tried, so the result is what the chain adds over a decoder of this size. The
  char model, which spends its whole backbone on every character, is level with the slot
  model on all text and ahead of it on rare words.
- No equal-parameter version. The slot model has 15.7M more parameters than memory +
  letters, in the tables, heads and small networks of the chain. A model without the
  chain given the same count (a larger memory or decoder) was not tried.
- The chain is removed on both sides at once: its heads on the output side and the root,
  pattern and affix ids on the input side. Which side carries the 0.057 is not separated.
- Memory + letters shows the backbone the letters of spelled words through a GRU read in
  both directions; the slot model shows the letters of its SOUND words as a mean of letter
  vectors. The slot model was not rerun with the GRU; its SOUND words are 2.2% of val
  words.
- Memory + letters used 22.5 GB of the card's 24 GB and took 30 and 33 minutes; its time
  is a single run close to the memory limit and is not a speed measurement.
- None of the plan's ablations F1 to F5 is this one (F2 removes the word memory and keeps
  the chain). They remain open.
- The roots are the analyzer's (about 95% right on the Quranic corpus, not checked by a
  person on this text), 20M training words, val of 23 documents, as in every experiment
  here.

## E51: the whole training text in place of 20M words

Every run so far was trained on 20.1M tokens of the Tashkeela training documents. Here the
slot model of E38 and the char model are trained on all of them, with nothing else changed:
5,000 steps, `--wd 0.8`, seed 0, the same batch and context.

### The data

`build_slots.py` reads the training documents in the order of their ids, cuts each at 1M
tokens and stops at 20M. The 20M set is therefore the first 300 documents: all 268 modern
ones (973,179 tokens) and the first 32 of the 80 classical ones, 10 of them cut at 1M
tokens. The whole text (`--train-words` and `--doc-cap` set above the size of the corpus,
written to `data/interim/slots_v2_all`) adds the 7.1M tokens that were cut away and the
other 48 classical documents (44.9M tokens). Everything added is classical.

| | 20M set (`slots_v2`) | Whole text (`slots_v2_all`) |
|---|---|---|
| Training documents | 300 | 348 |
| Training tokens | 20,143,922 | 72,151,368 |
| Training characters | 147.4M | 530.2M |
| Modern text, share of the tokens | 4.8% | 1.3% |
| Passes over the text in 5,000 steps | 4.1 | 1.1 |
| Roots / patterns / prefixes / suffixes | 4,044 / 2,547 / 115 / 2,563 | 4,591 / 3,280 / 144 / 3,715 |
| Word memory | 30,000 | 30,000 |
| Train routes: root and pattern / memory / spelled | 55.1% / 44.4% / 0.6% | 54.7% / 44.9% / 0.5% |
| Val routes | 48.6% / 49.3% / 2.2% | 48.6% / 49.2% / 2.2% |
| Slot model parameters | 75.5M | 78.7M |

A token is an Arabic word or one non-Arabic character; the split file counts 67.6M words in
the same documents. Val is unchanged: the same 23 documents, each cut at 30,000 tokens,
233,911 tokens in all. 17 of them are modern (28% of the val characters) and 6 are
classical (72%).

In 5,000 steps a model sees 81.9M word positions, which is 4.1 passes over the 20M set
and 1.1 over the whole text. The classical text gets about the same number of positions
either way (78M and 81M), spread over 3.7 times as much text (71.2M tokens against
19.2M). The modern text is seen 3.6 times less often (1.1M positions against 4.0M).

The build took 17 minutes; 355,000 word forms were new to the analyzer. The memory size
(30,000 words) and the lowest count for a root, pattern or affix to get an id (5) were
kept. The routing of val barely changes: every val word on the root-and-pattern route
stays on it, 173 spelled words join it, 846 memory words become spelled words (the 30,000
most frequent words are now more classical) and 663 go the other way. 81.1% of val words
have a memory id, against 81.8%.

### Results

Val BPC on all val text, and on the modern and the classical val documents apart (the
same words for every model; for the 20M models these two columns are seed 0):

| Model | Training text | Parameters | Val BPC | Modern val documents | Classical val documents | Train BPC, last 100 steps | Train time |
|---|---|---|---|---|---|---|---|
| slot (E38, seeds 0 / 1) | 20M | 75.5M | 1.202 / 1.203 | 1.538 | 1.071 | 0.76 | 26 min |
| slot | whole | 78.7M | **1.179** | 1.624 | **1.005** | 0.83 | 37 min (see below) |
| char (seed 0; three seeds 1.201) | 20M | 25.4M | 1.194 | **1.512** | 1.071 | 0.83 | 38 min |
| char | whole | 25.4M | 1.196 | 1.622 | 1.032 | 0.87 | 39 min |

**With the whole text the slot model scores 1.179, 0.023 better than on 20M words; the
char model scores 1.196, 0.002 worse. The slot model is 0.018 ahead at equal steps, one
seed each.** On the 20M set the two were level (1.202 and 1.201 as means of two and three
seeds; the char model's seeds span 0.012, the slot model's 0.001).

The number for all val text hides two opposite moves. **Both models get better on the
classical val documents (the slot model by 0.066, the char model by 0.040) and worse on
the modern ones (by 0.087 and 0.110).** In bits per character of all val text that is
0.047 and 0.029 gained on classical text, and 0.024 and 0.031 lost on modern text. The
slot model gains more where both gain and loses less where both lose. On the classical
documents it is now 0.026 ahead of the char model (they were level); on the modern ones
the two are now level (the char model was 0.026 ahead).

Train BPC over the last 100 steps is 0.83 and 0.87, against 0.76 and 0.83 on the 20M set.
With 1.1 passes about a third of the positions in those steps are new to the model, against
2% on the 20M set. The gap to val is 0.35 and 0.32, against 0.44 and 0.36.

By document, with the share of each document's Arabic words that lie in a run of 8 words
also found in the training text (explained in the next section):

| Classical val document | Tokens | In a shared run, 20M / whole | slot, 20M → whole | char, 20M → whole |
|---|---|---|---|---|
| الآحاد والمثاني | 30,000 | 24.8% / 36.7% | 1.278 → 1.139 | 1.250 → 1.150 |
| البحر الرائق شرح كنز الدقائق | 30,000 | 5.0% / 20.0% | 0.978 → 0.919 | 0.996 → 0.952 |
| العناية شرح الهداية | 30,000 | 8.3% / 27.9% | 0.909 → 0.874 | 0.934 → 0.916 |
| طلبة الطلبة | 30,000 | 4.1% / 5.4% | 1.270 → 1.155 | 1.227 → 1.167 |
| متن سلم الوصول إلى علم الأصول | 3,798 | 0.3% / 0.3% | 2.067 → 2.137 | 1.954 → 2.031 |
| معين الحكام فيما يتردد بين الخصمين من الأحكام | 29,796 | 6.6% / 65.6% | 0.908 → 0.883 | 0.933 → 0.924 |

Five of the six get better under both models; the short one gets worse under both. All 17
modern val documents get worse under the char model and 16 under the slot model.

The classical val documents by how the 20M build routes each word:

| Group (classical val documents) | Words | slot, 20M → whole | char, 20M → whole |
|---|---|---|---|
| Root and pattern, word in memory | 62,309 | 0.851 → **0.808** | 0.890 → 0.860 |
| Root and pattern, word not in memory | 22,560 | 1.590 → 1.518 | 1.536 → **1.498** |
| Memory | 66,501 | 0.975 → **0.895** | 0.969 → 0.923 |
| Spelled | 2,224 | 2.793 → 2.307 | 2.377 → **2.089** |
| All | 153,594 | 1.071 → **1.005** | 1.071 → 1.032 |

The slot model gains more than the char model in every group. Which model is ahead in
which group is as in E50: the slot model on words that are in the memory, the char model
on the others.

The slot model's loss by part, in bits per character of all val text: memory 0.290 to
0.275, root 0.453 to 0.443, route 0.119 to 0.114, pattern 0.137 to 0.134, prefix 0.110 to
0.109; suffix and spelled words do not move. These are the parts of each word's main
derivation and add up to 1.268 and 1.234, more than the val BPC, which sums a word's
probability over its derivations.

Val BPC during training:

| Step | slot, 20M | slot, whole | char, 20M | char, whole |
|---|---|---|---|---|
| 1,000 | 1.404 | 1.441 | 1.481 | 1.582 |
| 2,000 | 1.349 | 1.347 | 1.369 | 1.407 |
| 3,000 | 1.309 | 1.337 | 1.337 | 1.359 |
| 4,000 | 1.300 | 1.294 | 1.323 | 1.339 |
| 4,500 | 1.244 | 1.236 | 1.267 | 1.269 |
| 5,000 | 1.202 | 1.179 | 1.194 | 1.196 |

For most of the run the whole-text models are level with or behind their 20M versions.
The slot model is ahead of its own from step 4,000, by 0.007 there and 0.023 at the end;
the char model is within 0.002 of its own from step 4,500. The learning rate falls to
zero over the last 1,000 steps, where all four models gain most, so the result at the
last step depends on this schedule.

### Text shared between val and training documents

Classical books quote one another, and the added documents include a second commentary on
the book that one val document comments on (كنز الدقائق). Some of the gain could come
from val text that is now found word for word in the training text. This was counted: a
val word is in a shared run if it lies inside 8 consecutive Arabic words that also occur
in the training text, compared without diacritics and with punctuation left out.

The share of classical val words in a shared run rises from 9.4% with the 20M set to
30.9% with the whole text (per document in the table above); for modern val words it is
12.6% and 14.5%. Val BPC on the classical val documents by this grouping:

| Classical val text | Share of its characters | slot, 20M → whole | char, 20M → whole |
|---|---|---|---|
| In a run shared with the 20M set | 8.2% | 0.730 → 0.718 | 0.788 → 0.783 |
| In a run shared only with the added text | 22.1% | 0.927 → 0.881 | 0.952 → 0.934 |
| In no shared run | 69.7% | 1.157 → 1.079 | 1.142 → 1.092 |
| All | 100% | 1.071 → 1.005 | 1.071 → 1.032 |

**The gain is not mainly on the shared text.** Of the slot model's 0.066 on classical val
text, 0.055 is on words in no shared run, 0.010 on words whose run is shared only with the
added text and 0.001 on the rest; of the char model's 0.040, 0.035, 0.004 and 0.000. Text
in shared runs is easier for every model, also for the 20M models that never saw the
added documents (0.93 and 0.95 against 1.16 and 1.14).

On the modern val documents, 12.3% of the characters are in runs shared with the 20M set.
They get worse by 0.16 (slot, 0.818 to 0.975) and 0.14 (char, 0.915 to 1.056), more than
the modern text in no shared run (0.08 and 0.11).

### Training time

The slot run took 37 minutes against 26 on the 20M set. The cause is not the model or the
data: forward FLOPs per step are the same (2,377 against 2,376 GFLOPs, counted as in E48;
9,101 for both char models), drawing a batch takes 2.4 ms from either data set, and 300
steps of the same run repeated afterwards went at 32 seconds per 100 steps, against 42 in
the run itself and 30 for the 20M configuration on the same afternoon. The 37 minutes
include some other load on the machine and are not a speed measurement; at 32 seconds per
100 steps the run takes 27 minutes. What the other load was is not known.

### What follows

- Trained on the whole text for the same 5,000 steps, the slot model is ahead of the char
  model on all val text (1.179 against 1.196); on the 20M set the two were level at 5,000
  steps. The lead is on the classical val documents (1.005 against 1.032); on the modern
  ones the two are level.
- 3.7 times as much classical text at the same number of training positions is worth
  0.066 to the slot model and 0.040 to the char model on classical val text. Most of that
  is on text that is not shared word for word with the training documents.
- Both models lose about 0.1 on modern val text when its share of the training text falls
  from 4.8% to 1.3%. Modern text is 28% of the val characters, so the val number depends
  on the mix of the training text as well as on its amount.

What this does not show:

- One seed per model. The 0.018 between the two models is 1.5 times the char model's seed
  range on the 20M set (0.012, three seeds); the 0.023 the slot model gains is many times
  its own (0.001, two seeds).
- One schedule: 5,000 steps, which is 1.1 passes. On the 20M set the char model moved
  ahead with 7,500 steps (1.171 against 1.182, E39 and E40); a longer run on the whole
  text was not made, and the whole-text models are behind their 20M versions for most of
  these 5,000 steps.
- The amount of text and its mix change together. A run with the whole classical text and
  the modern text kept at its former share of the positions was not made, so the 0.023
  and the 0.002 are not the effect of more text alone.
- Val is 23 documents, 6 of them classical, and at least one of those comments on a book
  that an added training document also comments on. The count of shared 8-word runs finds
  only text repeated word for word; how close the val documents are to the added ones in
  subject and wording is not measured.
- Whether the gap that remains between train and val comes from text the model has seen
  before or from the difference between documents is not separated.
- The memory size, the lowest count for an id, weight decay and dropout are the ones
  chosen on the 20M set. The slot model has 3.2M more parameters than on the 20M set,
  from the larger tables.
- No subword baseline, none of the E50 models and no held-out split on the whole text.
- The slot run's time is not a measurement (above).
- The roots are the analyzer's (about 95% right on the Quranic corpus, not checked by a
  person on this text), now also for the 355,000 word forms it had not seen.

## E52: BPE with smaller vocabularies

E49 found that 64k tokens are worse than 32k for both subword tokenizers and noted that no
vocabulary below 32k had been tried. Here the BPE tokenizer is rebuilt with 16,000, 8,000,
4,000, 2,000 and 1,000 tokens on the train words of the full split (the builder of E42: 460
single symbols, which are the characters of the text and 256 byte values, and merges for
the rest), and one model is trained on each with the E42 settings: the same 25.2M
backbone, a context of as many tokens as cover 1,536 characters, batch 78, 5,000 steps,
`--wd 0.8`, learning rate 1.5e-3, seed 0. FLOPs are counted as in E48, relative to the
slot model's 2,376 GFLOPs per step.

### All text

| Model | Tokens per word, train / val | Context, tokens | Parameters | Val BPC | Train BPC, last step | GFLOPs per step | Train time |
|---|---|---|---|---|---|---|---|
| BPE 64k (E49) | 1.12 / 1.23 | 236 | 57.9M | 1.292 | 0.77 | 2,204 (0.93) | 21 min |
| BPE 32k (E42, seed 0; two seeds 1.260) | 1.21 / 1.33 | 254 | 41.6M | 1.262 | 0.78 | 1,729 (0.73) | 13 min |
| BPE 16k | 1.33 / 1.47 | 279 | 33.4M | 1.243 | 0.80 | 1,551 (0.65) | 10 min |
| BPE 8k | 1.50 / 1.65 | 314 | 29.3M | 1.231 | 0.81 | 1,559 (0.66) | 9 min |
| BPE 4k | 1.72 / 1.86 | 360 | 27.2M | 1.221 | 0.82 | 1,694 (0.71) | 9 min |
| BPE 2k (seeds 0 / 1) | 2.03 / 2.13 | 425 | 26.2M | 1.217 / 1.221 | 0.82 | 1,967 (0.83) | 10 min |
| BPE 1k (seeds 0 / 1) | 2.54 / 2.57 | 534 | 25.7M | 1.212 / 1.209 | 0.82 | 2,503 (1.05) | 12 min |
| slot (E38, seeds 0 / 1) | 1 | 256 | 75.5M | **1.202** / 1.203 | 0.76 | 2,376 (1.00) | 26 min |
| char (three seeds 1.194, 1.206, 1.203) | 7.3 / 6.5 | 1,536 | 25.4M | 1.201 | 0.83 | 9,101 (3.83) | 38 min |

A word here is a slot: an Arabic word or one non-Arabic character.

**BPE gets better as the vocabulary shrinks, from 1.292 at 64k to 1.210 at 1k (mean of two
seeds). The slot model (1.202) is 0.008 ahead of BPE 1k, where it was 0.058 ahead of BPE
32k.** The steps from each size to its half are 0.032, 0.017, 0.012, 0.010, 0.002 and 0.009 (on the means where
there are two seeds). The two seeds of BPE 1k (1.212, 1.209) and of the slot model (1.202,
1.203) do not overlap; the closest pair is 0.006 apart. The two seeds of BPE 2k (1.217,
1.221) span the BPE 4k run (1.221), so 2k and 4k are not separated; 1k is below both.

The char model is where this line ends: it is the same model on the single symbols, with
no merges at all, and scores 1.201. BPE 1k has 540 merges.

Train BPC goes the other way. The larger the vocabulary, the better the model fits the
training text (0.77 at 64k, 0.82 at 1k) and the worse it does on val.

Forward FLOPs are lowest at 8k and 16k (0.66 and 0.65 times the slot model's). Above that the output
table costs more, below that the sequences get longer. **BPE 1k is the BPE model at the
slot model's FLOPs (1.05 times): 1.210 against 1.202.** It trains in 12 minutes against
26.

The slot model has 0.83 of BPE 32k's positions on the training text, 0.49 of BPE 2k's and
0.39 of BPE 1k's (0.75, 0.47 and 0.39 on val).

### Which words gain

The val words by how the slot data routes them (models of the table above, seed 0; bits
per character; the same words for every model):

| Group | Words | Share of characters | BPE 64k | BPE 32k | BPE 16k | BPE 8k | BPE 4k | BPE 2k | BPE 1k | slot | char |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MORPH, word in memory | 75,965 | 44.2% | 0.915 | 0.910 | 0.912 | 0.911 | 0.910 | 0.915 | 0.912 | **0.868** | 0.907 |
| MORPH, word not in memory | 37,495 | 25.0% | 1.907 | 1.810 | 1.753 | 1.716 | 1.682 | 1.660 | 1.647 | 1.672 | **1.612** |
| MEMORY | 115,186 | 28.1% | 1.178 | 1.183 | 1.169 | 1.166 | 1.165 | 1.171 | 1.171 | 1.153 | **1.149** |
| SOUND | 5,060 | 2.7% | 2.960 | 2.780 | 2.727 | 2.661 | 2.621 | 2.546 | 2.517 | 2.815 | **2.510** |
| all words | 233,706 | 100% | 1.292 | 1.262 | 1.243 | 1.231 | 1.221 | 1.217 | 1.212 | 1.202 | **1.195** |

**The vocabulary size matters mostly for the words outside the 30,000 most frequent.** On
the two groups of frequent words BPE hardly moves with the size (0.910 to 0.915, and
1.165 to 1.183). On root-and-pattern words that are not in the memory it goes from 1.907
to 1.647, and on spelled words from 2.960 to 2.517.

BPE 1k is ahead of the slot model on the rare words (1.647 against 1.672, and 2.517
against 2.815) and behind it on the frequent ones (0.912 against 0.868, and 1.171 against
1.153). The char model is ahead of both on the rare words.

Between model kinds the groups are not cut at exactly the same place: the cost of ending a
word falls on the next word for the subword models and on the word itself for the char
model (E44).

### Unseen root–pattern pairs

BPE 1k, 2k and 4k trained on the held-out split of E41 (tokenizers rebuilt on its train
words), scored on the same val words as E41 and E44. Full table:
`reports/m1/e52_heldout.md`.

| Model trained without the pairs | Unseen pairs (8,709 words) | Rare words on seen pairs (31,849) | All words (233,706) |
|---|---|---|---|
| slot (E41) | **2.018** | 1.716 | 1.243 |
| char (E41) | 2.068 | **1.650** | **1.242** |
| BPE 1k | 2.148 | 1.682 | 1.262 |
| BPE 2k | 2.165 | 1.699 | 1.267 |
| BPE 4k | 2.254 | 1.726 | 1.280 |
| BPE 32k (E44) | 2.564 | 1.854 | 1.337 |

The same words under the models trained on the full split, which saw the pairs:

| Model trained with the pairs | Unseen pairs | Rare words on seen pairs | All words |
|---|---|---|---|
| slot (E38) | 1.322 | 1.699 | 1.202 |
| char | **1.318** | **1.640** | **1.195** |
| BPE 1k | 1.337 | 1.677 | 1.212 |
| BPE 2k | 1.338 | 1.690 | 1.217 |
| BPE 4k | 1.349 | 1.712 | 1.221 |
| BPE 8k | 1.362 | 1.750 | 1.231 |
| BPE 16k | 1.379 | 1.787 | 1.243 |
| BPE 32k (E42) | 1.400 | 1.848 | 1.262 |

**On words with an unseen root–pattern pair the slot model is 0.13 ahead of BPE 1k (2.018
against 2.148); against BPE 32k it was 0.55.** The char model (2.068) lies between the
two. On rare words whose pair was seen, BPE 1k (1.682) is ahead of the slot model (1.716)
and behind the char model (1.650).

On all words of this split BPE 1k is 0.019 behind the slot model, against 0.010 on the
full split (seed 0 of each).

### A larger BPE model, and a longer run

Three more runs give the best small vocabularies what the slot model has more of: FLOPs,
parameters, or training time.

| Model | Parameters | Steps | Val BPC | Train BPC, last step | GFLOPs per step | Forward FLOPs of the whole run | Train time |
|---|---|---|---|---|---|---|---|
| slot (E38, seeds 0 / 1) | 75.5M | 5,000 | 1.202 / 1.203 | 0.76 | 2,376 (1.00) | 1.00 | 26 min |
| BPE 1k, 512 × 8 (seeds 0 / 1) | 25.7M | 5,000 | 1.212 / 1.209 | 0.82 | 2,503 (1.05) | 1.05 | 12 min |
| BPE 2k, 512 × 10 | 32.5M | 5,000 | 1.211 | 0.81 | 2,442 (1.03) | 1.03 | 12 min |
| BPE 1k, 768 × 10 | 71.6M | 5,000 | **1.175** | 0.77 | 6,643 (2.80) | 2.80 | 26 min |
| BPE 1k, 512 × 8, 10,000 steps | 25.7M | 10,000 | 1.179 | 0.77 | 2,503 (1.05) | 2.11 | 25 min |
| slot, 7,500 steps (E39) | 75.5M | 7,500 | 1.182 | 0.72 | 2,376 (1.00) | 1.50 | 39 min |
| char (three seeds 1.194, 1.206, 1.203) | 25.4M | 5,000 | 1.201 | 0.83 | 9,101 (3.83) | 3.83 | 38 min |
| char, 7,500 steps (E40) | 25.4M | 7,500 | 1.171 | 0.80 | 9,101 (3.83) | 5.75 | 57 min |

One seed where one number is given. The FLOPs of the whole run are GFLOPs per step times
steps, relative to the slot model's 5,000-step run. The 768 × 10 run has each batch in two
halves (`--accum 2`), like the char runs' three.

- **At the slot model's FLOPs the slot model is ahead by 0.008 to 0.009.** Two more layers
  bring BPE 2k from 1.219 (two seeds) to 1.211 at 1.03 times the slot model's FLOPs, the
  same score as BPE 1k with 8 layers at 1.05 times. Both are behind the slot model's 1.202.
- **At the slot model's parameter count BPE 1k is ahead by 0.027.** With a backbone of
  width 768 and 10 layers the model has 71.6M parameters, nearly all in the backbone, and
  scores 1.175. It uses 2.80 times the slot model's forward FLOPs and the same 26 minutes.
  At 32k tokens, growing the model to about 75M parameters gained 0.010 for BPE and 0.012
  for MorphBPE, with the better of two shapes each (E47). Here it gains 0.035, with the
  one shape tried.
- **In the slot model's training time BPE 1k is ahead by 0.023.** The 8-layer model runs
  10,000 steps in 25 minutes and scores 1.179. That is 2.11 times the slot model's
  forward FLOPs.
- **Per FLOP the slot model is not behind; per minute it is.** Ordered by the FLOPs of the
  whole run: slot 1.202 at 1.00, BPE 1.210 at 1.05, slot 1.182 at 1.50, BPE 1.179 at 2.11
  and 1.175 at 2.80. No BPE run reaches the score of a slot run with fewer FLOPs than
  that run. But the slot model does 7.6 thousand GFLOPs of forward pass per second of
  training, against 16.9 for BPE 1k, 21.7 for the 768 × 10 model and 20.0 for the char
  model. Where its time goes was not measured.

The larger BPE 1k model on the held-out split, with the models of the tables above:

| Model trained without the pairs | Parameters | Unseen pairs (8,709 words) | Rare words on seen pairs (31,849) | All words (233,706) |
|---|---|---|---|---|
| slot (E41) | 75.4M | **2.018** | 1.716 | 1.243 |
| char (E41) | 25.4M | 2.068 | 1.650 | 1.242 |
| BPE 1k, 512 × 8 | 25.7M | 2.148 | 1.682 | 1.262 |
| BPE 1k, 768 × 10 | 71.6M | 2.145 | **1.635** | **1.231** |

**The larger backbone gives 0.003 on words with an unseen root–pattern pair: 2.145
against 2.148 for the small one. The slot model stays 0.13 ahead there (2.018), and the
BPE model uses 2.8 times its FLOPs.** On the rest the larger BPE model is ahead: 1.635 against 1.716
on rare words whose pair was seen (the char model: 1.650), and 1.231 against 1.243 on
all words of this split.

Trained with the pairs, the larger BPE model scores 1.287 on the same words (slot 1.322,
char 1.318, BPE 1k 1.337). The difference between a model that never saw the pairs and
one that did is 0.70 for the slot model, 0.75 for the char model, 0.81 for BPE 1k and
0.86 for the larger BPE 1k. The two models of each line are trained on different
splits, the held-out one with 2.7% fewer tokens.

The val words by group for these models (full split, seed 0):

| Group | Share of characters | slot | BPE 1k | BPE 2k, 512 × 10 | BPE 1k, 768 × 10 | BPE 1k, 10,000 steps | char |
|---|---|---|---|---|---|---|---|
| MORPH, word in memory | 44.2% | **0.868** | 0.912 | 0.909 | 0.883 | 0.884 | 0.907 |
| MORPH, word not in memory | 25.0% | 1.672 | 1.647 | 1.649 | **1.590** | 1.593 | 1.612 |
| MEMORY | 28.1% | 1.153 | 1.171 | 1.171 | **1.147** | 1.156 | 1.149 |
| SOUND | 2.7% | 2.815 | 2.517 | 2.541 | **2.429** | 2.449 | 2.510 |
| all words | 100% | 1.202 | 1.212 | 1.211 | **1.176** | 1.180 | 1.195 |

The slot model stays ahead of every model on root-and-pattern words that are in the
memory (0.868 against 0.883), 44% of the characters. The larger and the longer-trained
BPE 1k are ahead of it on the other three groups.

### What follows

- The 32k BPE that the plan names is a weak baseline on this text. The best BPE vocabulary
  found is the smallest one tried, 1,000 tokens, and the char model, which has no merges,
  is better still with the same backbone and steps (1.201 against 1.210).
- Against BPE 1k the plan's condition "BPC no higher than BPE at equal parameters and at
  equal FLOPs" holds at equal FLOPs, by 0.008 with two seeds each, and does not hold at
  equal parameters, where the slot model is 0.027 behind (one seed). The BPE model of equal
  parameters uses 2.8 times the slot model's FLOPs. Which baseline the gate is read
  against is open decision D8 in MEGA_PLAN §14.
- What no BPE run takes away is the slot model's lead on words with an unseen root–pattern
  pair: 0.13, the same against the small and the large BPE 1k. On root-and-pattern words
  that are in the memory it is also ahead of every model here.
- In a second of training the slot model does 0.35 to 0.45 times the forward FLOPs of BPE
  1k, of the 768 × 10 model and of the char model. That is why the comparison at equal
  FLOPs and the one at equal training time give opposite answers.
- Against BPE 1k the slot model has 0.39 of the positions, and 0.49 against BPE 2k. The
  plan's density target (half of BPE's positions or fewer) is met against these and not
  against the 32k BPE it names (0.83). This belongs to open decision D7.

What this does not show:

- Two seeds for BPE 1k and BPE 2k with 8 layers; one seed for every other new run. That
  includes the 768 × 10 model (the 0.027), the 10,000-step run (the 0.023), the 10-layer
  BPE 2k and all held-out runs. The seed ranges measured for BPE are 0.003 to 0.004.
- The slot model was not given the larger backbone or the 10,000 steps. There is no slot
  run at 2.8 times its FLOPs, and its longest run is 7,500 steps (1.182 in 39 minutes,
  E39). Whether the slot model gains as much from a larger backbone as BPE 1k does is not
  known.
- One shape for the model of equal parameters (768 × 10) and one for the model of equal
  FLOPs (BPE 2k, 512 × 10), both chosen before the runs. No learning-rate sweep at these
  vocabularies or sizes; 1.5e-3 comes from the sweep at 32k (E43).
- Nothing between 1,000 tokens and the char model's 462 symbols, so where the line turns,
  if it does, is not known.
- MorphBPE below 32k was not tried. At 32k and 64k it was ahead of BPE.
- Parameters are counted in total. The slot model has 25.2M of its 75.5M in the backbone
  and the rest in tables and heads; the 768 × 10 BPE model has 70.8M of 71.6M in the
  backbone.
- Training times are single runs. Where the slot model's time goes was not profiled, so
  how much of its 0.35 to 0.45 is the model and how much the code is not known. The
  768 × 10 runs have each batch in two halves.
- Every subword model sees 1,536 characters of context and the slot model 256 words, as
  in E42.
- The 20M-word set only. On the whole training text the slot model gained 0.023 and the
  char model nothing (E51); no BPE model was trained on it.
- Unseen pairs are scored in bits per character on one held-out split, one seed per model,
  as in E41 and E44.
- The roots are the analyzer's (about 95% right on the Quranic corpus, not checked by a
  person on this text); val is 23 documents.

## E53: the slot model with the larger backbone

E52 gave BPE 1k a backbone of width 768 and 10 layers, and it scored 1.175 against the
slot model's 1.202. The slot model had not been run with that backbone. Here it is: the
slot model of E38 with `--d-model 768 --layers 10` and every other setting as before
(5,000 steps, `--wd 0.8`, learning rate 1.5e-3, seed 0, the letter decoder at 3 layers and
width 256), on the full split and on the held-out split of E41. Each batch is in two
halves (`--accum 2`), as for the larger BPE 1k; the run uses 18 GB of GPU memory.

### All text

| Model | Backbone | Parameters | Val BPC | Train BPC, last step | GFLOPs per step | Train time |
|---|---|---|---|---|---|---|
| slot (E38, seeds 0 / 1) | 512 × 8 | 75.5M | 1.202 / 1.203 | 0.76 | 2,376 (1.00) | 26 min |
| slot | 768 × 10 | 146.5M | 1.185 | 0.72 | 4,481 (1.89) | 27 min |
| BPE 1k (E52, seeds 0 / 1) | 512 × 8 | 25.7M | 1.212 / 1.209 | 0.82 | 2,503 (1.05) | 12 min |
| BPE 1k (E52) | 768 × 10 | 71.6M | **1.175** | 0.77 | 6,643 (2.80) | 26 min |
| char (three seeds 1.194, 1.206, 1.203) | 512 × 8 | 25.4M | 1.201 | 0.83 | 9,101 (3.83) | 38 min |

One seed for each 768 × 10 model.

**With the 768 × 10 backbone for both, BPE 1k is 0.010 ahead of the slot model (1.175
against 1.185). With the 512 × 8 backbone the slot model was 0.008 ahead.** The larger
backbone gives the slot model 0.017 and BPE 1k 0.035, counted from the two-seed means of
the small models.

- The two larger models have the same backbone and the same training time (27 and 26
  minutes). The slot model uses 0.67 of BPE 1k's forward FLOPs (1.89 against 2.80 times
  the small slot model's) and has 2.05 times its parameters. Outside the backbone the slot
  model has 75.7M parameters, where the small one has 50.3M: its tables and heads grow
  with the width.
- For the slot model more steps were a better use of FLOPs than the larger backbone. 7,500
  steps with the small backbone score 1.182 at 1.50 times the FLOPs (E39, 39 minutes); the
  larger backbone scores 1.185 at 1.89 times (27 minutes). One seed each.
- Ordered by the forward FLOPs of the whole run: slot 1.202 at 1.00, BPE 1.210 at 1.05,
  slot 1.182 at 1.50, slot 1.185 at 1.89, BPE 1.179 at 2.11 and 1.175 at 2.80. As in E52,
  no BPE run reaches the score of a slot run with fewer FLOPs than that run, and no slot
  run reaches the two best BPE scores.

### Training time

The larger slot model takes the same time per step as the small one (0.320 s against
0.313). Part of that is the batch split. A 300-step timing of the small slot model with
the batch in two halves (not kept as a run) took 75 s, against 93 s for the same steps of
E38 with the batch in one piece and 95 s for the larger model. So the split makes the
small model 19% faster per step, and the larger backbone then costs 27%. At 75 s per 300
steps, 5,000 steps of the small model would take 21 minutes; that run was not made.

In a second of training the larger slot model does 14.0 thousand GFLOPs of forward pass,
against 7.6 for the small one with the batch in one piece and 21.7 for the larger BPE 1k.

### Which words gain

Full split, seed 0, bits per character, the same words for every model:

| Group | Share of characters | slot 512 × 8 | slot 768 × 10 | BPE 1k 512 × 8 | BPE 1k 768 × 10 | char |
|---|---|---|---|---|---|---|
| MORPH, word in memory | 44.2% | 0.868 | **0.855** | 0.912 | 0.883 | 0.907 |
| MORPH, word not in memory | 25.0% | 1.672 | 1.642 | 1.647 | **1.590** | 1.612 |
| MEMORY | 28.1% | 1.153 | **1.140** | 1.171 | 1.147 | 1.149 |
| SOUND | 2.7% | 2.815 | 2.831 | 2.517 | **2.429** | 2.510 |
| all words | 100% | 1.202 | 1.185 | 1.212 | **1.176** | 1.195 |

**BPE 1k gains about twice as much as the slot model in each of the three large groups,
and on spelled words the slot model does not gain.** The slot model gains 0.013 on
root-and-pattern words in the memory, 0.030 on those not in it and 0.013 on MEMORY
words, and loses 0.016 on spelled words. BPE 1k gains 0.029, 0.057, 0.024 and 0.088.

The larger slot model is still ahead on the two groups of frequent words (0.855 against
0.883, and 1.140 against 1.147), which are 72% of the characters. It is behind on the two
groups of rare words (1.642 against 1.590, and 2.831 against 2.429).

In the slot model the letters of a word are written by the letter decoder, which stayed
at 3 layers and width 256. In BPE 1k the backbone itself reads and writes the pieces of a
word, at 2.5 positions per word. Whether a larger letter decoder would give the slot model
more of the gain was not tested.

### Unseen root–pattern pairs

Both larger models trained on the held-out split of E41 and scored on its val words. Full
table: `reports/m1/e53_heldout.md`.

| Model trained without the pairs | Backbone | Unseen pairs (8,709 words) | Rare words on seen pairs (31,849) | All words (233,706) |
|---|---|---|---|---|
| slot (E41) | 512 × 8 | **2.018** | 1.716 | 1.243 |
| slot | 768 × 10 | 2.032 | 1.687 | **1.229** |
| BPE 1k (E52) | 512 × 8 | 2.148 | 1.682 | 1.262 |
| BPE 1k (E52) | 768 × 10 | 2.145 | **1.635** | 1.231 |
| char (E41) | 512 × 8 | 2.068 | 1.650 | 1.242 |

**The larger backbone helps neither model on words with an unseen root–pattern pair: the
slot model goes from 2.018 to 2.032 and BPE 1k from 2.148 to 2.145. The slot model stays
ahead there, by 0.11 with the larger backbone and 0.13 with the small one.** On rare words
whose pair was seen BPE 1k is 0.05 ahead with the larger backbone (1.635 against 1.687).
On all words of this split the two larger models are level (1.229 and 1.231).

Trained with the pairs, the larger slot model scores 1.291 on the same words and the
larger BPE 1k 1.287 (small models: 1.322 and 1.337). The difference between a model that
never saw the pairs and one that did is 0.74 for the larger slot model and 0.86 for the
larger BPE 1k (small models: 0.70 and 0.81).

### What follows

- The slot model's lead over BPE 1k with the 512 × 8 backbone does not carry over to the
  larger one. With 768 × 10 for both, BPE 1k is 0.010 ahead on all text in the same
  training time, with 1.5 times the slot model's FLOPs and half its parameters.
- No slot run is ahead of a BPE 1k run with as many parameters: BPE 1k at 71.6M (1.175) is
  ahead of the slot model at 75.5M (1.202) and at 146.5M (1.185). At equal FLOPs the slot
  model is ahead where it was measured, at the small size (1.202 against 1.210); there is
  no BPE run at the larger slot model's 1.89 times.
- What stays at both sizes: the slot model's lead on words with an unseen root–pattern
  pair (0.13 and 0.11) and on frequent words, and fewer forward FLOPs for the same
  backbone.
- A larger backbone is not where the slot model gains most. More steps gave it as much for
  fewer FLOPs, and the larger backbone gave BPE 1k twice as much.

What this does not show:

- One seed for every 768 × 10 run, slot and BPE, on both splits. The 0.010 is larger than
  the seed ranges measured with the 512 × 8 backbone (slot 0.001, BPE 0.003 to 0.004), but
  there is no second seed at this size.
- One shape, and the settings of the small slot model: learning rate, weight decay, the
  share of hidden roots and the weight of the canonical derivation were chosen for 512 × 8
  and not swept here.
- The letter decoder and the word memory were not made larger.
- The two larger models are equal in backbone and training time, not in FLOPs or
  parameters. No slot model was run at 2.80 times the FLOPs, and no BPE model at 146.5M
  parameters.
- 5,000 steps. The larger slot model fits the training text more closely than the small
  one (train BPC 0.72 against 0.76) and was not run longer.
- The timing with the batch in two halves is 300 steps of the small model. Its 26 minutes
  and its 1.202 are with the batch in one piece.
- The 20M-word set only. On the whole training text the slot model gained 0.023 (E51); no
  BPE model and no larger model was trained on it.
- Unseen pairs are scored in bits per character on one held-out split, one seed per model.
- The roots are the analyzer's (about 95% right on the Quranic corpus, not checked by a
  person on this text); val is 23 documents.
