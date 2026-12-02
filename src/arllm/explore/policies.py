"""Exploration policies: which experiments to extend next, and when to stop (ADR-004).

A policy sees a :class:`~arllm.explore.replay.View` and returns a batch of at most W node
ids; each id means "run one more experiment that starts from this configuration". An empty
batch stops exploration. Every policy reads the budget preference ρ (0: save experiments,
1: spend them for quality) and maps it to its own stopping rule.

Built-in policies:

- ``greedy``: extend the W best configurations. The hand-designed starting policy.
- ``breadth``: extend the least-tried configurations first. Pure exploration.
- ``rpucg``: SimpleTES's history selector (Ye et al., arXiv 2604.19341): RPUCG(i) =
  U_i + λ·p_i·√((1 + |S|)/(1 + n_i)), U_i = max(r_i, γ·max over children U_j).
- ``dream``: a Dream-RSI-style controller (Zheng et al., arXiv 2609.14858): a grid plan of
  new branches and refinements per round, branches closed when they fall behind, and all
  thresholds set by one scalar β.

New policies are Python files that define ``make_policy()``; see
``configs/explore/policies/`` and docs/design/exploration.md.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from arllm.explore.replay import Policy, View


def patience(rho: float, low: int = 1, high: int = 5) -> int:
    """Rounds without improvement before stopping: ``low`` at ρ = 0, ``high`` at ρ = 1."""
    return low + round(min(1.0, max(0.0, rho)) * (high - low))


class StaleCounter:
    """Counts consecutive rounds in which the best revealed score did not rise."""

    def __init__(self) -> None:
        self.best = -math.inf
        self.stale = 0

    def update(self, view: View) -> int:
        best = view.score[view.best()]
        if best > self.best + 1e-12:
            self.best, self.stale = best, 0
        elif view.round > 0:
            self.stale += 1
        return self.stale


def _top(nodes: list[str], key: Callable[[str], tuple[float, ...]], k: int) -> list[str]:
    """The ``k`` best nodes by ``key``. With fewer than ``k`` nodes the ranking is cycled,
    so the best ones get several candidates in the batch (SimpleTES's K)."""
    ranked = sorted(nodes, key=key, reverse=True)
    return [ranked[i % len(ranked)] for i in range(k)] if ranked else []


class GreedyPolicy:
    """Extend the W best-scoring configurations; stop after ``patience(ρ)`` flat rounds."""

    def __init__(self, low: int = 1, high: int = 5) -> None:
        self.name = "greedy" if (low, high) == (1, 5) else f"greedy:low={low},high={high}"
        self.low, self.high = low, high
        self.counter = StaleCounter()
        self.limit = 1

    def reset(self, rho: float, workers: int) -> None:
        self.counter = StaleCounter()
        self.limit = patience(rho, self.low, self.high)

    def select(self, view: View) -> list[str]:
        if self.counter.update(view) >= self.limit:
            return []
        order = view.order
        return _top(view.legal(), lambda n: (view.score[n], order.index(n)), view.workers)


class BreadthPolicy:
    """Extend the least-tried configurations first (ties: higher score, then newer)."""

    def __init__(self, low: int = 1, high: int = 5) -> None:
        self.name = "breadth" if (low, high) == (1, 5) else f"breadth:low={low},high={high}"
        self.low, self.high = low, high
        self.counter = StaleCounter()
        self.limit = 1

    def reset(self, rho: float, workers: int) -> None:
        self.counter = StaleCounter()
        self.limit = patience(rho, self.low, self.high)

    def select(self, view: View) -> list[str]:
        if self.counter.update(view) >= self.limit:
            return []
        order = view.order
        return _top(
            view.legal(),
            lambda n: (-view.picks.get(n, 0), view.score[n], order.index(n)),
            view.workers,
        )


def rpucg_scores(view: View, lam: float, gamma: float) -> dict[str, float]:
    """SimpleTES RPUCG score of every revealed node.

    r_i is the node's score divided by the best revealed score (so λ means the same on
    every tree), U_i propagates a child's value back to its parent with decay γ, p_i is
    the node's score percentile and n_i how often it has been extended.
    """
    best = max(view.score.values())
    r = {n: (view.score[n] / best if best > 0 else 0.0) for n in view.order}
    value: dict[str, float] = {}
    for node in reversed(view.order):  # children are revealed after their parents
        kids = [value[c] for c in view.children(node)]
        value[node] = max([r[node]] + [gamma * u for u in kids])
    ranked = sorted(r.values())
    total = sum(view.picks.values())
    out = {}
    for node in view.order:
        pct = sum(1 for x in ranked if x <= r[node]) / len(ranked)
        bonus = math.sqrt((1 + total) / (1 + view.picks.get(node, 0)))
        out[node] = value[node] + lam * pct * bonus
    return out


class RPUCGPolicy:
    """SimpleTES history selection: the W highest RPUCG scores each round."""

    def __init__(self, lam: float = 0.5, gamma: float = 0.8, low: int = 1, high: int = 5) -> None:
        self.name = f"rpucg:lam={lam:g},gamma={gamma:g}"
        if (low, high) != (1, 5):
            self.name += f",low={low},high={high}"
        self.lam, self.gamma, self.low, self.high = lam, gamma, low, high
        self.counter = StaleCounter()
        self.limit = 1

    def reset(self, rho: float, workers: int) -> None:
        self.counter = StaleCounter()
        self.limit = patience(rho, self.low, self.high)

    def select(self, view: View) -> list[str]:
        if self.counter.update(view) >= self.limit:
            return []
        scores = rpucg_scores(view, self.lam, self.gamma)
        order = view.order
        return _top(view.legal(), lambda n: (scores[n], order.index(n)), view.workers)


@dataclass(frozen=True)
class GridPlan:
    branch_count: int  # new branches to open from the root this round
    refine_count: int  # extensions of open branches this round


class DreamPolicy:
    """A Dream-RSI-style controller with one scalar β (0 < β ≤ 1).

    Each round it plans a grid: open a new branch from the root while fewer than
    ``max_open`` branches are open, and spend the other workers refining the best node of
    each open branch, best branch first, wrapping round so the leading branch gets several
    candidates (SimpleTES's K). A branch closes when it has gone ``patience`` rounds
    without improving and trails the global best by more than ``margin``. β sets all
    three thresholds through :meth:`schedule`: a larger β explores longer and wider.
    """

    def __init__(self, beta: float = 0.5) -> None:
        self.name = f"dream:beta={beta:g}"
        self.beta = beta
        self.counter = StaleCounter()
        self.limit, self.margin, self.max_open = 1, 0.0, 1
        self.branch_best: dict[str, float] = {}
        self.branch_stale: dict[str, int] = {}
        self.closed: set[str] = set()

    def schedule(self, rho: float) -> tuple[int, float, int]:
        """(patience, margin as a fraction of the best score, max open branches)."""
        drive = self.beta * (0.5 + rho)  # 0 … 1.5β
        return 1 + round(4 * drive), 0.1 + 0.4 * drive, 1 + round(2 * drive)

    def reset(self, rho: float, workers: int) -> None:
        self.counter = StaleCounter()
        self.limit, self.margin, self.max_open = self.schedule(rho)
        self.branch_best, self.branch_stale, self.closed = {}, {}, set()

    def plan_grid(self, view: View, open_branches: list[str]) -> GridPlan:
        can_open = view.root in view.legal() and len(open_branches) < self.max_open
        branch = 1 if can_open else 0
        return GridPlan(branch, view.workers - branch)

    def _update_branches(self, view: View) -> list[str]:
        best_of: dict[str, float] = {}
        for node in view.order:
            if node != view.root:
                b = view.branch(node)
                best_of[b] = max(best_of.get(b, 0.0), view.score[node])
        top = max(best_of.values(), default=0.0)
        for b, s in best_of.items():
            if s > self.branch_best.get(b, -1.0) + 1e-12:
                self.branch_best[b], self.branch_stale[b] = s, 0
            else:
                self.branch_stale[b] = self.branch_stale.get(b, 0) + 1
            behind = top - s > self.margin * top
            if self.branch_stale[b] >= self.limit and behind:
                self.closed.add(b)
        legal = set(view.legal())
        alive = [
            b
            for b in best_of
            if b not in self.closed
            and any(n in legal and view.branch(n) == b for n in view.order if n != view.root)
        ]
        return sorted(alive, key=lambda b: -best_of[b])

    def select(self, view: View) -> list[str]:
        stale = self.counter.update(view)
        open_branches = self._update_branches(view)
        if stale >= self.limit or (not open_branches and view.root not in view.legal()):
            return []
        plan = self.plan_grid(view, open_branches)
        batch = [view.root] * plan.branch_count
        legal = set(view.legal())
        heads = []
        for b in open_branches:
            nodes = [n for n in view.order if n in legal and n != view.root and view.branch(n) == b]
            heads.append(max(nodes, key=lambda n: (view.score[n], view.order.index(n))))
        for i in range(plan.refine_count if heads else 0):
            batch.append(heads[i % len(heads)])
        return batch


BUILTINS: dict[str, Callable[..., Policy]] = {
    "greedy": GreedyPolicy,
    "breadth": BreadthPolicy,
    "rpucg": RPUCGPolicy,
    "dream": DreamPolicy,
}


def load_policy_file(path: Path) -> Policy:
    """Load a policy from a Python file that defines ``make_policy() -> Policy``."""
    spec = importlib.util.spec_from_file_location(f"arllm_policy_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load policy file {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    make = getattr(module, "make_policy", None)
    if make is None:
        raise ValueError(f"{path} does not define make_policy()")
    policy: Policy = make()
    if not getattr(policy, "name", None):
        policy.name = path.stem
    return policy


def _number(text: str) -> float | int:
    value = float(text)
    return int(value) if value.is_integer() and "." not in text and "e" not in text else value


def get_policy(spec: str) -> Policy:
    """A policy from a spec: a built-in name with optional parameters (``rpucg``,
    ``rpucg:lam=1,gamma=0.9``, ``dream:beta=0.7``) or the path of a policy file."""
    if spec.endswith(".py"):
        return load_policy_file(Path(spec))
    name, _, params = spec.partition(":")
    if name not in BUILTINS:
        raise ValueError(f"unknown policy {name!r}; built-ins: {', '.join(BUILTINS)}")
    kwargs = {}
    for item in filter(None, params.split(",")):
        key, _, value = item.partition("=")
        kwargs[key.strip()] = _number(value.strip())
    return BUILTINS[name](**kwargs)
