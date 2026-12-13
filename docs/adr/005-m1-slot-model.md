# ADR-005: The M1 slot model as built

- **Status:** accepted for the M1 prototype (records choices already made in E1 to E38; to be
  revisited when the rule-based generator exists)
- **Date:** 2026-12-05
- **Plan reference:** MEGA_PLAN §2.1–§2.5, §3.3, §14 (decisions A, B, C, D and F)

## Context
MEGA_PLAN §14 lists six decisions to be written as ADRs. Only the script modes (E, ADR-002)
were. The M1 prototype was built before the Phase 0 gate and before the generator, and
its experiments changed several of those decisions. The reasons are in
`reports/m1/e1_findings.md`, one section per experiment; this record states what the
current best model (run `e38_v2_outdrop02`) does, so that the plan, the README and the
code can be checked against one page.

## Options
For each point the plan's version was the starting option; the alternatives were tried as
experiments and are named below with the experiment that decided.

## Decision

**1. How a word is cut (plan §3.6 asked for a generator).** There is no generator. Each
diacritized word is cut around the letters of its root (`arllm.tokenizer.slots.split`):
the prefix is the longest chain of proclitics before the root, the pattern is the rest up
to the last root letter with each root letter replaced by its position, and the suffix is
the last root letter's marks and everything after it. Joining the parts gives the word
back, always. The root comes from the analyzer of ADR-001, one root per written word.

**2. Tokens.** A token is an Arabic word (letters and marks) or one non-Arabic character.
Each token is one slot.

**3. Routes (plan decision C).** A word takes the root-and-pattern route (MORPH) when it
has a root, the cut exists, and its root, pattern, prefix and suffix each occur at least 5
times in the training text. Otherwise it takes the memory route if it is one of the 30,000
most frequent training words, and otherwise it is spelled letter by letter (SOUND). A
frequent regular word therefore keeps the root-and-pattern route, as the plan asked. The
spelled route writes letters, not sound units; the phonetic converter does not exist yet.

**4. The chain inside a slot (plan decision A).** Autoregressive, never independent heads.
The order is route, prefix, root, pattern, suffix. The plan's order was pattern, then root,
then affixes.

- Prefix and root are chosen from tables. The root table sits behind a residual MLP (E27).
- The pattern and the suffix are written one character at a time by small GRUs, not chosen
  from tables (E17, E24). The pattern table had memorized which patterns go with each
  root; writing the pattern instead gained 0.17 bits per character on unseen root–pattern
  pairs (E18, three seeds).
- The prefix comes before the root (E28).
- An MLP over the context and the chosen root feeds the pattern step; the root is hidden
  from it on 20% of training words (E32 to E36).

**5. Which probability is trained and reported (plan decision B).** The plan fixed one
canonical analysis per word and scored that. M1 keeps one canonical cut per word but trains
on, and reports, the probability of the word summed over the three ways the model can
produce it: root and pattern, a memory entry, or the whole word written by the letter
decoder (`--marginal`, E4). The canonical derivation's own loss is added to the gradient
with weight 0.3, so that spelling does not take all the mass (E19 to E22). The whole-word
letter decoder is a 3-layer transformer of width 256 (E5).

**6. Text form for bits per character (plan decision D).** Tokens joined by single spaces,
one newline per document. Every model is scored on the same val text; each run record
gives the share of its characters that was scored (more than 99.8% in every run compared).

**7. Case endings (plan decision F).** In the suffix, as the plan recommended: the suffix
starts at the last root letter's marks.

## Consequences
- **Vocabulary sizes are not the plan's.** On the rebuilt slot data: 4,044 roots, 2,547
  patterns, 115 prefixes, 2,563 suffixes, 30,000 memory words. The plan expected about
  10,000 roots, 1,000 to 2,000 patterns and about 150 suffixes. The pattern here is a
  piece of the written word, not a grammatical وزن, and the suffix carries the last
  radical's vowel together with the endings.
- **Route shares:** 55% root and pattern, 44% memory, 0.6% spelled on the training text.
  The plan's gate asks for 70% root and pattern.
- **Every result depends on the analyzer's roots:** about 95% right on the Quranic corpus,
  not checked by a person on Tashkeela.
- **Pattern and suffix as table entries, the centre of the original design, are not used
  by the best model.** What remains of the factoring is the prefix and the root.
- **What the chain adds was measured afterwards (E50).** The same model without the
  chain, with the word memory and the letter decoder kept, scores 1.259 against 1.202
  on all text and 2.261 against 2.018 on words with an unseen root–pattern pair. One
  seed each, one letter decoder size.
- When the generator exists, points 1, 3 and 7 are decided again, and the pattern can
  become a grammatical one.
