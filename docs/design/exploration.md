# Exploration loop: SimpleTES selection with Dream-RSI policy improvement

Decision record: [ADR-004](../adr/004-exploration-policies.md). Code: `src/arllm/explore`.

The training script and the way each experiment is written stay as they are. What becomes
code is the *exploration policy*: which recorded configuration(s) the next batch starts
from, how many variants each gets, and when to stop a line of work.

```
          ┌──────────── online ────────────┐        ┌──────────── offline ───────────┐
policy ─► arllm explore plan  ─► run E39…  ─► reports/m1/*.json ─► arllm explore improve
  ▲        (next batch: W picks)   (unchanged)   (history grows)     (replay every tree,
  │                                                                   keep argmax V)
  └───────────────────────── configs/explore/state.json ◄─────────────────────┘
```

## Commands

```powershell
uv run arllm explore tree                 # the discovery trees inferred from reports/m1
uv run arllm explore replay               # replay value of the built-in policies
uv run arllm explore replay rpucg:lam=0.3,gamma=0.7 configs/explore/policies/my_policy.py
uv run arllm explore improve              # one offline round; writes reports/explore/round_NN.md
uv run arllm explore plan                 # next batch on the latest split, current policy
uv run arllm explore plan --split slots_e6 --workers 3 --rho 1
```

Common options: `--workers` (W, experiments in parallel; default 2), `--lam` (penalty on
rounds per call; 0.1), `--min-nodes` (smallest tree to replay; 5), `--model` (`slot`, or
`all` to include char runs), `--reports`, `--state`.

ρ is the budget preference: 0 stops as soon as progress stalls, 1 keeps spending for
quality. Each policy maps ρ to its own stopping rule.

## Policies

| Spec | What it does |
|---|---|
| `greedy` | Extend the W best configurations (cycling if fewer). π₁, the starting policy. |
| `breadth` | Extend the least-tried configurations first. |
| `rpucg:lam=…,gamma=…` | SimpleTES RPUCG: value propagated from children with decay γ, plus a λ-weighted bonus for good but rarely extended nodes. |
| `dream:beta=…` | Dream-RSI-style controller: a grid of new branches from the root plus refinements of open branches; branches close when they stall and fall behind. One scalar β sets patience, closing margin and the number of open branches. |
| `path/to/file.py` | Any file defining `make_policy()`. |

## Writing a new policy (the Dream-RSI rewrite step)

In the paper, a policy-development agent reads the replay traces of the current and
earlier policies and rewrites the policy code. Here that agent is whoever runs the round,
for example Claude Code. A prompt that works:

> Read `reports/explore/round_NN.md` (the leaderboard and the winner's traces) and
> `src/arllm/explore/policies.py`. Find where the current policy wastes calls or stops
> too early or too late in the traces. Write one new policy to
> `configs/explore/policies/<name>.py` following `rpucg_diverse.py`: `make_policy()`
> returns an object with `name`, `reset(rho, workers)` and `select(view)`; `select`
> returns at most `view.workers` node ids from `view.legal()`, or `[]` to stop. Use only
> the `View` (it hides unrevealed nodes). Then run `uv run arllm explore improve` and
> report whether the new policy was kept.

Rules for policy files: no imports from outside `arllm` and the standard library, no
reading `reports/` directly (the `View` is all a policy may know), and deterministic
output for the same view.

## Caveats

See ADR-004: replay only reveals what was tried, parents are inferred from argument
differences, and two small worlds make V noisy below about 0.01.
