# M1 findings (2026-11-28)

> The first write-up of M1, kept as written. Its numbers are superseded: the later
> experiments are in [e1_findings.md](e1_findings.md) and the current status is in the
> [project README](../../README.md).

Tables: [README.md](README.md) (scores), [compare.md](compare.md) (per-word split).
Setup: 20.1M Tashkeela training words (300 documents), 234k val words (23 documents), one
seed, the same 25.2M-parameter backbone, the same text per step (about 120k characters), and
5,000 steps (about 4 epochs).

## Result

| | Val BPC | Train time |
|---|---|---|
| Char LM, same backbone (25.4M params) | 1.216 | 38 min |
| Char LM, same total params (57.0M, d=768) | **1.196** | 64 min |
| Slot LM (M1, 69.7M params, 25.2M backbone) | 1.299 | **7 min** |

**At equal steps and an equal backbone, M1 loses to the character model by 0.08 BPC (7%).**
It trains about 5× faster because it has one position per word instead of about 7.3. The
MEGA_PLAN §1 goal "BPC ≤ char/BPE at equal params and equal FLOPs" is not met yet. Equal
FLOPs is untested: the char model used about 5× more compute.

## Where it loses (per word, same characters for both models)

| Words | Share of chars | Slot | Char |
|---|---|---|---|
| Rooted, frequent | 44.5% | 0.990 | **0.923** |
| Rooted, rare (not in the 30k memory) | 24.8% | 1.820 | **1.654** |
| Function words, punctuation, irregular | 27.9% | **1.151** | 1.163 |
| Spelled out (SOUND) | 2.9% | 2.978 | **2.447** |

- **Morphology does not help yet, even on rare rooted words**, the group where it should
  help most.
- The slot model is slightly better only on function words, where one memory id is a good
  unit.
- **The pattern is the largest cost** (0.38 BPC of 1.30). M1 predicts the pattern, which
  carries all the vowels, *before* the root. So it must choose the vowelling (e.g. فَعَلَ vs
  فَعِلَ vs فَعُلَ) without knowing which root it is vowelling. The char model always sees the
  consonants it has just written before choosing a vowel.
- SOUND words are rare (2%) but costly; the small GRU speller is weaker than a
  full-context char model.

## Likely causes, each a cheap next experiment (a slot run is about 7 min)

1. **Chain order:** root → pattern → affixes instead of pattern → root. Vowels are
   then conditioned on the root. This directly tests the cause above.
2. **Equal compute:** a slot model with about 5× the FLOPs (bigger backbone or more steps)
   against the same char model. This is the fair comparison MEGA_PLAN §2.9 asks for.
3. **Hear every word:** add the pooled character embedding for every input word, not
   only SOUND words (design §2.6). The backbone currently never sees the letters of a
   MORPH or MEMORY word.
4. **Canonical-derivation penalty:** slot BPC is an upper bound. Probability the model puts
   on other analyses of the same string, or on combinations that spell nothing, is lost.
   Latent analysis (design §2.4) removes this. Measure how much it costs first.
5. **Analyzer noise:** about 5% of roots are wrong, so the root/pattern split is noisy
   exactly where it matters.

## Caveats

- One seed, one data size, one val set of 23 documents.
- The char model's val curve is noisy (1.300 at step 3000, then 1.353 at step 3500).
- The parameter-matched char model (d=768) gains 0.02 BPC over the smaller one in every word
  group; the conclusions above hold against both.
