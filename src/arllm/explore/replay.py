"""Dream-RSI replay simulator and replay value (ADR-004).

A recorded discovery tree is a world an exploration policy can "dream" in. Replay starts
from the root alone and, round after round, asks the policy for a batch of at most W nodes
to extend. Extending a node reveals its earliest recorded child that is still hidden; a
node with nothing left to reveal is marked exhausted and the slot is wasted. Nothing is
retrained, so a policy is scored on the whole history in milliseconds.

Differences from the paper (Zheng et al., arXiv 2609.14858, §3–4):

- Any revealed node may be extended, not only the root and the leaves, because this
  project's history branches from inner nodes (E7 and E10–E15 all start from E6).
- The same node may appear several times in one batch; each copy reveals another child.
  This is SimpleTES's "K candidates from one parent".

The value of a policy on one tree is the paper's: a quality–cost hypervolume over the
budget preferences ρ, minus a penalty on sequential rounds per call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from arllm.explore.tree import DiscoveryTree

RHOS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass
class View:
    """What a policy may see: the revealed part of the tree, nothing hidden.

    The same class serves online planning, where everything recorded is revealed and
    nothing is exhausted (any node can be extended by running a new experiment).
    """

    root: str
    order: list[str]  # revealed node ids, in reveal order
    parent: dict[str, str | None]
    score: dict[str, float]
    config: dict[str, dict[str, object]]
    exhausted: set[str]
    picks: dict[str, int]  # times each node was selected
    round: int
    rho: float  # budget preference: 0 = stop early and save calls, 1 = spend for quality
    workers: int

    def children(self, node_id: str) -> list[str]:
        return [n for n in self.order if self.parent[n] == node_id]

    def legal(self) -> list[str]:
        return [n for n in self.order if n not in self.exhausted]

    def best(self) -> str:
        return max(self.order, key=lambda n: (self.score[n], -self.order.index(n)))

    def branch(self, node_id: str) -> str:
        """The root's child that ``node_id`` descends from (the root for the root)."""
        node = node_id
        while (p := self.parent[node]) is not None and p != self.root:
            node = p
        return node

    @property
    def calls(self) -> int:
        return len(self.order) - 1


class Policy(Protocol):
    """An exploration policy. ``select`` returns the batch to extend; [] means stop."""

    name: str

    def reset(self, rho: float, workers: int) -> None: ...

    def select(self, view: View) -> list[str]: ...


@dataclass
class Trace:
    """One replay rollout."""

    policy: str
    tree: str
    rho: float
    batches: list[list[str]] = field(default_factory=list)
    revealed: list[str] = field(default_factory=list)  # non-root nodes, in reveal order
    rounds: int = 0
    best: float = 0.0  # best revealed score
    quality: float = 0.0  # a = clip(best / S, 0, 1)
    seconds: float = 0.0  # recorded training time of the revealed nodes

    @property
    def calls(self) -> int:
        return len(self.revealed)


def _view(
    tree: DiscoveryTree,
    order: list[str],
    exhausted: set[str],
    picks: dict[str, int],
    rnd: int,
    rho: float,
    workers: int,
) -> View:
    return View(
        root=tree.root,
        order=list(order),
        parent={n: tree.nodes[n].parent for n in order},
        score={n: tree.nodes[n].score for n in order},
        config={n: dict(tree.nodes[n].config) for n in order},
        exhausted=set(exhausted),
        picks=dict(picks),
        round=rnd,
        rho=rho,
        workers=workers,
    )


def replay(
    policy: Policy, tree: DiscoveryTree, rho: float, workers: int = 4, max_rounds: int = 50
) -> Trace:
    """Run ``policy`` on the recorded ``tree`` without retraining anything."""
    policy.reset(rho, workers)
    order = [tree.root]
    hidden = {nid: list(n.children) for nid, n in tree.nodes.items()}  # creation order
    exhausted: set[str] = set()
    picks: dict[str, int] = {}
    trace = Trace(policy=policy.name, tree=tree.name, rho=rho)
    revealed = {tree.root}

    while trace.rounds < max_rounds and len(order) < len(tree):
        view = _view(tree, order, exhausted, picks, trace.rounds, rho, workers)
        if not view.legal():
            break
        batch = [n for n in policy.select(view) if n in revealed and n not in exhausted]
        batch = batch[:workers]
        if not batch:
            break
        trace.rounds += 1
        trace.batches.append(batch)
        new: list[str] = []
        for node in batch:
            picks[node] = picks.get(node, 0) + 1
            if hidden[node]:
                new.append(hidden[node].pop(0))
            else:
                exhausted.add(node)
        for node in new:  # the batch runs concurrently: reveal after all picks
            order.append(node)
            revealed.add(node)
            trace.revealed.append(node)

    trace.best = max(tree.nodes[n].score for n in order)
    trace.quality = min(1.0, max(0.0, trace.best / tree.best_score)) if tree.best_score else 0.0
    trace.seconds = sum(tree.nodes[n].cost for n in trace.revealed)
    return trace


def pareto(points: Sequence[tuple[int, float]]) -> list[tuple[int, float]]:
    """Nondominated (calls, quality) points: fewer calls and higher quality are better.
    Sorted by calls, with quality strictly rising; points of quality 0 add nothing."""
    front: list[tuple[int, float]] = []
    for n, a in sorted(points, key=lambda p: (p[0], -p[1])):
        if a > (front[-1][1] if front else 0.0):
            front.append((n, a))
    return front


def hypervolume(points: Sequence[tuple[int, float]], budget: int) -> float:
    """(1/B) Σ_j (ā_j − ā_{j−1})(B − n̄_j) over the Pareto front, ā_0 = 0."""
    if budget <= 0:
        return 0.0
    total, prev = 0.0, 0.0
    for n, a in pareto(points):
        total += (a - prev) * max(0, budget - n)
        prev = a
    return total / budget


@dataclass
class Score:
    """Replay value of one policy on one tree, with the traces behind it."""

    policy: str
    tree: str
    value: float
    hypervolume: float
    penalty: float
    traces: list[Trace]


def replay_value(
    policy: Policy,
    tree: DiscoveryTree,
    workers: int = 4,
    rhos: Sequence[float] = RHOS,
    lam: float = 0.1,
    max_rounds: int = 50,
) -> Score:
    """V_i = hypervolume − λ · mean over ρ (with calls > 0) of rounds / calls."""
    traces = [replay(policy, tree, rho, workers, max_rounds) for rho in rhos]
    hv = hypervolume([(t.calls, t.quality) for t in traces], tree.attempts)
    ratios = [t.rounds / t.calls for t in traces if t.calls > 0]
    penalty = lam * sum(ratios) / len(rhos)
    return Score(policy.name, tree.name, hv - penalty, hv, penalty, traces)


def policy_value(
    policy: Policy,
    trees: Sequence[DiscoveryTree],
    workers: int = 4,
    rhos: Sequence[float] = RHOS,
    lam: float = 0.1,
    max_rounds: int = 50,
) -> tuple[float, list[Score]]:
    """V^m: the mean replay value over all recorded trees."""
    scores = [replay_value(policy, t, workers, rhos, lam, max_rounds) for t in trees]
    return (sum(s.value for s in scores) / len(scores) if scores else 0.0), scores
