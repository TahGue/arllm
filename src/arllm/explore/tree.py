"""Discovery trees built from the experiment history (ADR-004).

Every finished run writes ``reports/m1/<run>.json`` with its arguments and its val curve.
This module turns that history into Dream-RSI discovery trees: one tree per data split
(runs on different splits are not comparable), one node per configuration (seed
replicates are merged), and each node hangs under the earlier configuration it differs
from least. The first configuration on a split is the root: the starting point that every
later attempt improves on.

Scores follow the Dream-RSI convention, larger is better and the root scores 0: a node's
score is how many val BPC it saves against the root, floored at 0.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

# Arguments that do not change what is being tried.
IGNORED_ARGS = frozenset({"name", "seed", "data", "eval_every"})
DEFAULT_DATA = "data/interim/slots"
# Slot data rebuilt from the same text and split: the scored characters are the same, so
# val BPC compares directly and the runs belong in the tree of the original data. The
# rebuilt held-out split (slots_e6_v2) is not listed: its held-out pairs are drawn again.
COMPARABLE_DATA: dict[str, str] = {"slots_v2": "slots"}
_SEED = re.compile(r"_s\d+$")
_PHASE = re.compile(r"^(m1|r|e)(\d*)")
_PHASE_RANK = {"m1": 0, "r": 1, "e": 2}


@dataclass(frozen=True)
class Run:
    """One training run, as recorded in ``reports/m1/<name>.json``."""

    name: str
    args: Mapping[str, object]
    metric: float  # final val BPC, lower is better
    seconds: float  # training time of the run
    curve: tuple[tuple[int, float], ...] = ()  # (step, val BPC)

    @property
    def stem(self) -> str:
        """The run name without its seed suffix: seed replicates share it."""
        return _SEED.sub("", self.name)

    @property
    def split(self) -> str:
        """The data split the run was trained and scored on (last path component)."""
        data = str(self.args.get("data", DEFAULT_DATA)).replace("\\", "/").rstrip("/")
        return data.rsplit("/", 1)[-1]

    @property
    def model(self) -> str:
        return str(self.args.get("model", "slot"))

    @property
    def world(self) -> str:
        """The tree the run belongs to: its split, or the split its data is a rebuild of."""
        return COMPARABLE_DATA.get(self.split, self.split)

    def config(self) -> dict[str, object]:
        """What is being tried. ``slot_data`` names the data folder, so a run on rebuilt
        data differs from the same arguments on the original data by one entry."""
        config = {k: v for k, v in self.args.items() if k not in IGNORED_ARGS}
        config["slot_data"] = self.split
        return config


def order_key(name: str) -> tuple[int, int, str]:
    """Creation order of a run from its name: m1_* runs, then r1–r5, then E1, E2, ..."""
    m = _PHASE.match(name)
    if not m:
        return (9, 0, name)
    return (_PHASE_RANK[m.group(1)], int(m.group(2) or 0), name)


def load_runs(report_dir: Path) -> list[Run]:
    """Read every run record in ``report_dir`` that has a val curve, in creation order."""
    runs = []
    for path in sorted(report_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or not record.get("log") or "args" not in record:
            continue
        log = record["log"]
        curve = tuple(
            (int(e["step"]), float(e["bpc_nll"])) for e in log if "bpc_nll" in e and "step" in e
        )
        if not curve:
            continue
        runs.append(
            Run(
                name=str(record.get("name", path.stem)),
                args=dict(record["args"]),
                metric=curve[-1][1],
                seconds=float(log[-1].get("seconds", 0.0)),
                curve=curve,
            )
        )
    runs.sort(key=lambda r: order_key(r.name))
    return runs


def config_distance(a: Mapping[str, object], b: Mapping[str, object]) -> int:
    """Number of arguments set in both configurations that differ.

    Arguments missing from one side (added to the training script later) are not
    counted: their old value is the default, which the record does not say.
    """
    return sum(1 for k in a.keys() & b.keys() if a[k] != b[k])


@dataclass
class Node:
    id: str
    parent: str | None
    order: int  # creation order inside the tree; the root is 0
    metric: float  # mean final val BPC over the seeds
    score: float  # larger is better; root 0
    cost: float  # training seconds summed over the seeds
    runs: tuple[str, ...]
    config: dict[str, object]
    children: list[str] = field(default_factory=list)


@dataclass
class DiscoveryTree:
    name: str
    nodes: dict[str, Node]
    root: str

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def attempts(self) -> int:
        """B in Dream-RSI: evaluated nodes besides the root."""
        return len(self.nodes) - 1

    @property
    def best_score(self) -> float:
        """S in Dream-RSI: the best recorded score in the tree."""
        return max(n.score for n in self.nodes.values())

    def best(self) -> Node:
        return max(self.nodes.values(), key=lambda n: (n.score, -n.order))

    def path(self, node_id: str) -> list[str]:
        """Node ids from the root down to ``node_id``."""
        out = [node_id]
        while (parent := self.nodes[out[-1]].parent) is not None:
            out.append(parent)
        return out[::-1]

    def depth(self, node_id: str) -> int:
        return len(self.path(node_id)) - 1


def build_tree(name: str, runs: Iterable[Run]) -> DiscoveryTree:
    """One discovery tree from runs on one split, given in creation order."""
    groups: dict[str, list[Run]] = {}
    for run in runs:
        groups.setdefault(run.stem, []).append(run)
    if not groups:
        raise ValueError(f"no runs for tree {name!r}")

    nodes: dict[str, Node] = {}
    root = ""
    for order, (stem, reps) in enumerate(groups.items()):
        config = reps[0].config()
        metric = sum(r.metric for r in reps) / len(reps)
        parent: str | None = None
        if nodes:
            # Closest earlier configuration; ties go to the most recent one.
            parent = min(
                nodes.values(), key=lambda n: (config_distance(config, n.config), -n.order)
            ).id
        else:
            root = stem
        nodes[stem] = Node(
            id=stem,
            parent=parent,
            order=order,
            metric=metric,
            score=0.0,
            cost=sum(r.seconds for r in reps),
            runs=tuple(r.name for r in reps),
            config=config,
        )
        if parent is not None:
            nodes[parent].children.append(stem)

    ref = nodes[root].metric
    for node in nodes.values():
        node.score = max(0.0, ref - node.metric) if math.isfinite(node.metric) else 0.0
    return DiscoveryTree(name=name, nodes=nodes, root=root)


def build_trees(
    runs: Iterable[Run], model: str | None = "slot", min_nodes: int = 3, require_gain: bool = True
) -> dict[str, DiscoveryTree]:
    """One tree per data split; runs on a rebuild of a split (``COMPARABLE_DATA``) join
    that split's tree. ``model`` keeps only runs of that model (None keeps all).
    Splits with fewer than ``min_nodes`` configurations, or (``require_gain``) where
    nothing ever beat the root, are dropped: replay on them says nothing."""
    by_split: dict[str, list[Run]] = {}
    for run in runs:
        if model is None or run.model == model:
            by_split.setdefault(run.world, []).append(run)
    trees = {}
    for split, split_runs in by_split.items():
        tree = build_tree(split, split_runs)
        if len(tree) >= min_nodes and (tree.best_score > 0 or not require_gain):
            trees[split] = tree
    return trees


def render_tree(tree: DiscoveryTree) -> str:
    """Indented text view: id, val BPC, score, number of seeds."""
    lines: list[str] = []

    def walk(node_id: str, depth: int) -> None:
        n = tree.nodes[node_id]
        lines.append(
            f"{'  ' * depth}{n.id}  bpc={n.metric:.4f}  score={n.score:+.4f}  seeds={len(n.runs)}"
        )
        for child in n.children:
            walk(child, depth + 1)

    walk(tree.root, 0)
    return "\n".join(lines)
