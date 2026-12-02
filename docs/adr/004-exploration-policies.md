# ADR-004: Exploration policies over the experiment history

- **Status:** proposed
- **Date:** 2026-12-02
- **Plan reference:** MEGA_PLAN §10.1 (evaluation), §10.3 (infra)

## Context
M1 has run 38 experiments (101 run records in `reports/m1`). Which result to build on
next, how many variants to run in parallel, when to confirm with more seeds and when to
stop a line have so far been decided by hand. Each run costs 7–64 GPU minutes, so a bad
choice costs about as much as a run.

Two recent methods give that choice an explicit, testable form:

- **SimpleTES** (Ye et al., "Evaluation-driven Scaling for Scientific Discovery", arXiv
  2604.19341, Apr 2026) splits an evaluator budget N = C × L × K into parallel chains C,
  refinement depth L and local candidates K, and picks the history a new attempt builds on
  with RPUCG: U_i + λ·p_i·√((1 + |S|)/(1 + n_i)), U_i = max(r_i, γ·max over children U_j).
- **Dream-RSI** (Zheng et al., "Recursive Self-Improvement through Evolving Worlds", arXiv
  2609.14858, Sep 2026) treats past discovery trees as worlds to replay. A candidate
  exploration policy is scored offline on every recorded tree (a quality–calls
  hypervolume over budget preferences ρ, minus a penalty on rounds per call), an LLM
  rewrites the policy code, and the best candidate, the current one included, is
  redeployed online.

## Options
1. Keep choosing by hand. No cost, but nothing is learned from 38 experiments about how
   to explore.
2. Bayesian optimization over `train_m1.py` arguments. Needs a fixed search space; most
   of our gains came from new code paths (spelled pattern, prefix first), not from
   argument values.
3. Dream-RSI replay over our own history, with SimpleTES RPUCG as one of the policies.
   The training script and the person or agent writing each experiment stay unchanged;
   only the choice of *where to branch, how wide, and when to stop* becomes code.

## Decision
Option 3, in `src/arllm/explore`:

- `tree.py` builds one discovery tree per data split from `reports/m1/*.json`. Seed
  replicates merge into one node (mean BPC, summed time). A node's parent is the earlier
  configuration with the fewest differing arguments (ties: the most recent); arguments
  missing from older records are not counted. The first configuration on a split is the
  root. Score = root BPC − node BPC, floored at 0. Runs on slot data rebuilt from the
  same text and split (`slots_v2`, listed in `COMPARABLE_DATA`) join the tree of the
  original split, because the scored characters are the same; the data folder counts
  as one argument (`slot_data`), so E38 hangs under E36. The rebuilt held-out split
  (`slots_e6_v2`) is a tree of its own: its held-out pairs are drawn again.
- `replay.py` is the Dream-RSI simulator and value: W workers, batches of at most W
  picks, ρ ∈ {0, 0.25, 0.5, 0.75, 1}, V = hypervolume − λ · mean(rounds / calls).
  Two changes for this project: any revealed node may be extended (our history branches
  from inner nodes), and a node may be picked several times per batch (SimpleTES's K).
- `policies.py` has `greedy` (the starting policy π₁), `breadth`, `rpucg` (SimpleTES) and
  `dream` (a β-scheduled grid controller), plus policy files with `make_policy()`.
- `improve.py` runs one offline round and records it in `configs/explore/state.json`;
  `plan` gives the next batch on a split. CLI: `arllm explore tree|replay|improve|plan`.

Defaults: W = 2, λ = 0.1, trees with at least 5 configurations (`slots`, `slots_e6`).

## Consequences
- Every new run record grows the replay pool; `arllm explore improve` after each batch
  closes the loop. Round 1 (2026-12-02) keeps `rpucg:lam=0.1,gamma=0.8`
  (V = 0.322 against 0.313 for greedy): see `reports/explore/round_01.md`. Round 2, with
  E38 added to the `slots` tree, keeps it (0.321 against 0.311).
- **Replay can only reveal what was tried.** A policy that would have branched somewhere
  we never went gets no credit for it, and picking a node with no recorded child wastes
  the slot. Values compare policies on *our* past choices; they are not an estimate of
  online gain. The paper has the same limitation.
- Inferred parents are a guess from argument differences. Code changes that add no new
  argument are invisible, and a run can hang under the wrong parent. If that matters,
  record the parent explicitly in each run record (a `parent` field) and prefer it.
- Round 3 adds the two E39 runs, the first batch started from `arllm explore plan`, and
  keeps the same policy (0.310 against 0.300 for greedy).
- Two worlds of 23 and 33 attempts are a small pool: differences under about 0.01 in V
  should not decide anything.
- Not yet used: the val curves inside each record (every 500 steps) would let a policy
  stop a weak run early; that is the natural next policy feature.
