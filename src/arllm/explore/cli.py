"""``arllm explore``: discovery trees, replay, policy improvement and the next batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from arllm.explore.improve import DEFAULT_CANDIDATES, improve, load_state, plan, render_report
from arllm.explore.policies import get_policy
from arllm.explore.replay import policy_value
from arllm.explore.tree import DiscoveryTree, build_trees, load_runs, order_key, render_tree

REPORTS = Path("reports/m1")
STATE = Path("configs/explore/state.json")
POLICY_DIR = Path("configs/explore/policies")
OUT = Path("reports/explore")


def add_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--reports", type=Path, default=REPORTS, help="folder of run records")
    common.add_argument("--model", default="slot", help="keep runs of this model ('all': all)")
    common.add_argument("--min-nodes", type=int, default=5, help="smallest tree to replay on")
    common.add_argument("--workers", type=int, default=2, help="experiments run in parallel (W)")
    common.add_argument("--lam", type=float, default=0.1, help="penalty on rounds per call (λ)")
    common.add_argument("--state", type=Path, default=STATE, help="current policy and history")

    p = sub.add_parser("explore", help="Exploration policies over the experiment history")
    cmd = p.add_subparsers(dest="explore_command", required=True)

    t = cmd.add_parser("tree", parents=[common], help="Print the discovery tree of each split")
    t.add_argument("--split", help="only this split")

    r = cmd.add_parser("replay", parents=[common], help="Replay value of policies")
    r.add_argument("policies", nargs="*", help="policy specs or files (default: built-ins)")

    i = cmd.add_parser("improve", parents=[common], help="One offline round: keep the best")
    i.add_argument("--policy-dir", type=Path, default=POLICY_DIR)
    i.add_argument("--candidates", nargs="*", default=list(DEFAULT_CANDIDATES))
    i.add_argument("--out", type=Path, default=OUT, help="where the round report goes")

    n = cmd.add_parser("plan", parents=[common], help="The next batch the current policy picks")
    n.add_argument("--split", help="split to plan on (default: the most recent one)")
    n.add_argument("--policy", help="policy spec (default: the current one in --state)")
    n.add_argument("--rho", type=float, default=0.5, help="0: save experiments, 1: quality")


def _trees(args: argparse.Namespace) -> dict[str, DiscoveryTree]:
    model = None if args.model == "all" else args.model
    runs = load_runs(args.reports)
    if args.explore_command == "plan":  # any split can be planned on, even a new one
        return build_trees(runs, model=model, min_nodes=1, require_gain=False)
    return build_trees(runs, model=model, min_nodes=args.min_nodes)


def _latest(tree: DiscoveryTree) -> tuple[int, int, str]:
    """Order key of the newest run in a tree: plan on the split worked on last."""
    return max(order_key(r) for n in tree.nodes.values() for r in n.runs)


def run(args: argparse.Namespace) -> int:
    trees = _trees(args)
    if not trees:
        print(f"no discovery trees found in {args.reports}")
        return 1
    cmd = args.explore_command

    if cmd == "tree":
        for name, tree in trees.items():
            if args.split in (None, name):
                print(f"== {name}: {tree.attempts} attempts, best {tree.best().id}")
                print(render_tree(tree))
        return 0

    if cmd == "replay":
        specs = args.policies or list(DEFAULT_CANDIDATES)
        print(f"{'policy':32} {'V':>8}  " + "  ".join(f"{n:>10}" for n in trees))
        for spec in specs:
            value, scores = policy_value(
                get_policy(spec), list(trees.values()), args.workers, lam=args.lam
            )
            per = "  ".join(f"{s.value:>10.4f}" for s in scores)
            print(f"{spec:32} {value:>8.4f}  {per}")
        return 0

    if cmd == "improve":
        previous = str(load_state(args.state)["current"])
        ranked, state = improve(
            list(trees.values()),
            args.state,
            args.policy_dir,
            args.candidates,
            args.workers,
            args.lam,
        )
        rounds = state["rounds"]
        assert isinstance(rounds, list)
        args.out.mkdir(parents=True, exist_ok=True)
        report = args.out / f"round_{len(rounds):02d}.md"
        report.write_text(
            render_report(ranked, list(trees.values()), len(rounds), previous), "utf-8"
        )
        print(f"current policy: {state['current']} (V={ranked[0].value:.4f}); report: {report}")
        return 0

    if cmd == "plan":
        spec = args.policy or str(load_state(args.state)["current"])
        name = args.split or max(trees, key=lambda k: _latest(trees[k]))
        if name not in trees:
            print(f"unknown split {name!r}; have {', '.join(trees)}")
            return 1
        tree = trees[name]
        batch = plan(get_policy(spec), tree, args.workers, args.rho)
        print(
            f"policy {spec} on {name} (best so far: {tree.best().id}, "
            f"bpc {tree.best().metric:.4f}), W={args.workers}, ρ={args.rho:g}"
        )
        if not batch:
            print("the policy stops here: no experiment is worth its cost at this ρ")
        for s in batch:
            print(
                f"- start {s.count} experiment(s) from {s.node} (bpc {s.metric:.4f}, "
                f"runs {', '.join(s.runs)}); its own change: {json.dumps(s.changes)}"
            )
        return 0
    return 1
