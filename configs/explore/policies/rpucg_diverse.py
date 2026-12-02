"""Example candidate policy: RPUCG with at most one pick per branch while others are open.

This file is the template for policies written by the policy-development agent in the
Dream-RSI loop (docs/design/exploration.md). A policy file defines ``make_policy()``,
which returns an object with ``name``, ``reset(rho, workers)`` and ``select(view)``.
``arllm explore improve`` replays every file in this folder next to the built-ins and
keeps the policy with the highest replay value.

Idea: plain RPUCG spends a whole batch inside the leading branch. Here each round first
takes the best node of each branch, best branch first, then fills the remaining workers
with plain RPUCG order.
"""

from __future__ import annotations

from arllm.explore.policies import StaleCounter, patience, rpucg_scores
from arllm.explore.replay import View


class DiverseRPUCG:
    def __init__(self, lam: float = 0.1, gamma: float = 0.8) -> None:
        self.name = "rpucg_diverse"
        self.lam, self.gamma = lam, gamma
        self.counter = StaleCounter()
        self.limit = 1

    def reset(self, rho: float, workers: int) -> None:
        self.counter = StaleCounter()
        self.limit = patience(rho)

    def select(self, view: View) -> list[str]:
        if self.counter.update(view) >= self.limit:
            return []
        scores = rpucg_scores(view, self.lam, self.gamma)
        ranked = sorted(view.legal(), key=lambda n: (scores[n], view.order.index(n)), reverse=True)
        if not ranked:
            return []
        batch: list[str] = []
        seen: set[str] = set()
        for node in ranked:
            branch = view.branch(node)
            if branch not in seen:
                seen.add(branch)
                batch.append(node)
        i = 0
        while len(batch) < view.workers:
            batch.append(ranked[i % len(ranked)])
            i += 1
        return batch[: view.workers]


def make_policy() -> DiverseRPUCG:
    return DiverseRPUCG()
