"""The Dream-RSI loop at the level of this project's experiments (ADR-004).

Online, the current policy proposes which configurations the next batch of experiments
should start from (:func:`plan`); a person or a coding agent runs them, unchanged, and
their records land in ``reports/m1``. Offline, candidate policies are scored by replay on
every recorded tree and the best one, the current policy included, becomes the new
current policy (:func:`improve`). Because the current policy is always a candidate, the
mean replay value never goes down from one round to the next.

New candidates come from a policy-development agent (an LLM such as Claude Code) that
reads the traces in the round report and writes a new policy file into
``configs/explore/policies/``, or from parameter variants of the built-ins.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from arllm.explore.policies import get_policy
from arllm.explore.replay import RHOS, Policy, Score, View, policy_value
from arllm.explore.tree import DiscoveryTree

DEFAULT_CANDIDATES: tuple[str, ...] = (
    "greedy",
    "breadth",
    "rpucg",
    "rpucg:lam=0.1,gamma=0.8",
    "rpucg:lam=1,gamma=0.9",
    "dream:beta=0.3",
    "dream:beta=0.5",
    "dream:beta=1",
)
DEFAULT_POLICY = "greedy"  # π_1: the hand-designed starting policy


@dataclass
class Candidate:
    spec: str
    policy: Policy
    value: float
    scores: list[Score]


def candidate_specs(
    current: str, policy_dir: Path | None, extra: Sequence[str] = DEFAULT_CANDIDATES
) -> list[str]:
    """The current policy first, then built-in variants, then policy files; no repeats."""
    specs = [current, *extra]
    if policy_dir is not None and policy_dir.is_dir():
        specs += [str(p) for p in sorted(policy_dir.glob("*.py")) if not p.name.startswith("_")]
    return list(dict.fromkeys(specs))


def evaluate(
    specs: Sequence[str],
    trees: Sequence[DiscoveryTree],
    workers: int = 2,
    lam: float = 0.1,
    rhos: Sequence[float] = RHOS,
) -> list[Candidate]:
    """Replay value of every candidate, best first. Ties keep the earlier spec, so the
    current policy (listed first) is only replaced by a strictly better one."""
    out = []
    for spec in specs:
        policy = get_policy(spec)
        value, scores = policy_value(policy, trees, workers, rhos, lam)
        out.append(Candidate(spec, policy, value, scores))
    order = {c.spec: i for i, c in enumerate(out)}
    return sorted(out, key=lambda c: (-round(c.value, 12), order[c.spec]))


def load_state(path: Path) -> dict[str, object]:
    if path.exists():
        state: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
        return state
    return {"current": DEFAULT_POLICY, "rounds": []}


def improve(
    trees: Sequence[DiscoveryTree],
    state_path: Path,
    policy_dir: Path | None = None,
    extra: Sequence[str] = DEFAULT_CANDIDATES,
    workers: int = 2,
    lam: float = 0.1,
    today: dt.date | None = None,
) -> tuple[list[Candidate], dict[str, object]]:
    """One offline round: score the candidates, keep the argmax, record it in the state."""
    state = load_state(state_path)
    current = str(state["current"])
    ranked = evaluate(candidate_specs(current, policy_dir, extra), trees, workers, lam)
    chosen = ranked[0]
    before = next(c for c in ranked if c.spec == current)
    rounds = state.setdefault("rounds", [])
    assert isinstance(rounds, list)
    rounds.append(
        {
            "date": (today or dt.date.today()).isoformat(),
            "trees": {t.name: t.attempts for t in trees},
            "workers": workers,
            "lam": lam,
            "previous": current,
            "previous_value": round(before.value, 6),
            "chosen": chosen.spec,
            "chosen_value": round(chosen.value, 6),
            "candidates": {c.spec: round(c.value, 6) for c in ranked},
        }
    )
    state["current"] = chosen.spec
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return ranked, state


def render_report(
    ranked: Sequence[Candidate], trees: Sequence[DiscoveryTree], round_no: int, previous: str
) -> str:
    """Markdown for one round: leaderboard, per-tree values, and the winner's traces."""
    names = [t.name for t in trees]
    lines = [
        f"# Exploration policy round {round_no}",
        "",
        f"Replay worlds: {', '.join(f'{t.name} ({t.attempts} attempts)' for t in trees)}. "
        f"Previous policy: `{previous}`; chosen: `{ranked[0].spec}`.",
        "",
        "V is the Dream-RSI replay value: quality–calls hypervolume over ρ ∈ {0, 0.25, 0.5, "
        "0.75, 1} minus λ · rounds per call, averaged over the worlds. Higher is better.",
        "",
        "| Policy | V | " + " | ".join(names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for c in ranked:
        per = {s.tree: s.value for s in c.scores}
        lines.append(
            f"| `{c.spec}` | {c.value:.4f} | " + " | ".join(f"{per[n]:.3f}" for n in names) + " |"
        )
    lines += ["", f"## Traces of `{ranked[0].spec}`", ""]
    lines.append("Per ρ: calls, normalized quality a, rounds, and the batches in order.")
    for score in ranked[0].scores:
        lines += ["", f"### {score.tree}", ""]
        for t in score.traces:
            batches = " → ".join("[" + ", ".join(b) + "]" for b in t.batches) or "(stopped)"
            lines.append(
                f"- ρ={t.rho:g}: {t.calls} calls, a={t.quality:.2f}, {t.rounds} rounds: {batches}"
            )
    return "\n".join(lines) + "\n"


@dataclass
class Suggestion:
    node: str
    count: int  # how many new experiments to start from it in this batch
    metric: float
    score: float
    changes: dict[str, tuple[object, object]]  # parent value → own value; None: not recorded
    runs: tuple[str, ...]


def online_view(tree: DiscoveryTree, workers: int, rho: float) -> View:
    """Everything recorded is revealed; any configuration can be extended again."""
    order = sorted(tree.nodes, key=lambda n: tree.nodes[n].order)
    return View(
        root=tree.root,
        order=order,
        parent={n: tree.nodes[n].parent for n in order},
        score={n: tree.nodes[n].score for n in order},
        config={n: dict(tree.nodes[n].config) for n in order},
        exhausted=set(),
        picks={n: len(tree.nodes[n].children) for n in order},
        round=0,
        rho=rho,
        workers=workers,
    )


def plan(
    policy: Policy, tree: DiscoveryTree, workers: int = 2, rho: float = 0.5
) -> list[Suggestion]:
    """The next batch the policy would run on this split: the online step of Dream-RSI."""
    policy.reset(rho, workers)
    batch = policy.select(online_view(tree, workers, rho))[:workers]
    counts: dict[str, int] = {}
    for node in batch:
        counts[node] = counts.get(node, 0) + 1
    out = []
    for node, count in counts.items():
        n = tree.nodes[node]
        parent = tree.nodes[n.parent].config if n.parent else {}
        changes = {
            k: (parent.get(k), v) for k, v in n.config.items() if n.parent and parent.get(k) != v
        }
        out.append(Suggestion(node, count, n.metric, n.score, changes, n.runs))
    return out
