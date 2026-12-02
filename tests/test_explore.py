from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from arllm.cli import main
from arllm.explore.improve import evaluate, improve, plan, render_report
from arllm.explore.policies import (
    BreadthPolicy,
    DreamPolicy,
    GreedyPolicy,
    RPUCGPolicy,
    get_policy,
    patience,
    rpucg_scores,
)
from arllm.explore.replay import View, hypervolume, pareto, replay, replay_value
from arllm.explore.tree import (
    Run,
    build_tree,
    build_trees,
    config_distance,
    load_runs,
    order_key,
)

REPO = Path(__file__).resolve().parents[1]


def run(name: str, bpc: float, data: str = "data/interim/slots", **args: object) -> Run:
    return Run(name=name, args={"model": "slot", "data": data, **args}, metric=bpc, seconds=60.0)


def write_record(folder: Path, name: str, bpc: float, **args: object) -> None:
    record = {
        "name": name,
        "args": {"model": "slot", "name": name, "seed": 0, **args},
        "log": [
            {"bpc_nll": bpc + 0.1, "step": 500, "seconds": 30.0},
            {"bpc_nll": bpc, "step": 1000, "seconds": 60.0},
        ],
    }
    (folder / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


def small_tree() -> list[Run]:
    """root(1.30) ─ a(1.28) ─ a2(1.25)
    └ b(1.31) ─ b2(1.20)   (the best result hides behind a bad step)"""
    return [
        run("e1_root_s0", 1.30, lr=1, wd=0),
        run("e2_a_s0", 1.28, lr=2, wd=0),
        run("e3_b_s0", 1.31, lr=1, wd=1),
        run("e4_a2_s0", 1.25, lr=3, wd=0),
        run("e5_b2_s0", 1.20, lr=1, wd=2),
    ]


def test_order_key_sorts_phases_and_numbers() -> None:
    names = ["e10_x_s0", "e2_x_s0", "r3_x_s0", "m1_slot_s0", "e1_x_s0"]
    assert sorted(names, key=order_key) == [
        "m1_slot_s0",
        "r3_x_s0",
        "e1_x_s0",
        "e2_x_s0",
        "e10_x_s0",
    ]


def test_config_distance_ignores_missing_keys() -> None:
    assert config_distance({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 9}) == 1
    assert config_distance({"a": 1}, {"c": 2}) == 0


def test_build_tree_merges_seeds_and_infers_parents() -> None:
    runs = [*small_tree(), run("e5_b2_s1", 1.22, lr=1, wd=2)]
    tree = build_tree("slots", runs)
    assert tree.root == "e1_root"
    assert tree.nodes["e5_b2"].runs == ("e5_b2_s0", "e5_b2_s1")
    assert tree.nodes["e5_b2"].metric == pytest.approx(1.21)
    assert tree.nodes["e5_b2"].cost == 120.0
    assert tree.nodes["e2_a"].parent == "e1_root"
    assert tree.nodes["e4_a2"].parent == "e2_a"  # lr 3 is one change from a, two from root
    assert tree.nodes["e5_b2"].parent == "e3_b"  # ties go to the most recent node
    assert tree.nodes["e1_root"].score == 0.0
    assert tree.nodes["e3_b"].score == 0.0  # worse than the root is floored at 0
    assert tree.best().id == "e5_b2"
    assert tree.attempts == 4
    assert tree.path("e5_b2") == ["e1_root", "e3_b", "e5_b2"]


def test_load_runs_and_split_trees(tmp_path: Path) -> None:
    write_record(tmp_path, "e1_root_s0", 1.30, lr=1, data="data/interim/slots")
    write_record(tmp_path, "e2_a_s0", 1.28, lr=2, data="data\\interim\\slots")
    write_record(tmp_path, "e3_c_s0", 1.40, lr=1, data="data/interim/other")
    write_record(tmp_path, "e4_char_s0", 1.10, lr=1, model="char")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")
    runs = load_runs(tmp_path)
    assert [r.name for r in runs] == ["e1_root_s0", "e2_a_s0", "e3_c_s0", "e4_char_s0"]
    assert runs[0].curve == ((500, pytest.approx(1.4)), (1000, 1.3))
    trees = build_trees(runs, min_nodes=2)
    assert list(trees) == ["slots"]  # Windows paths are the same split; char runs dropped
    assert len(build_trees(runs, model=None, min_nodes=1, require_gain=False)) == 2


def test_rebuilt_data_joins_the_tree_of_the_original() -> None:
    runs = [
        run("e1_root_s0", 1.30, lr=1, wd=0),
        run("e2_a_s0", 1.28, lr=2, wd=0),
        run("e3_b_s0", 1.29, lr=1, wd=1),
        run("e4_a_v2_s0", 1.27, data="data/interim/slots_v2", lr=2, wd=0),
        run("e5_held_s0", 1.50, data="data/interim/slots_e6_v2", lr=2, wd=0),
    ]
    trees = build_trees(runs, min_nodes=1, require_gain=False)
    assert set(trees) == {"slots", "slots_e6_v2"}  # the rebuilt held-out split stays apart
    node = trees["slots"].nodes["e4_a_v2"]
    assert node.parent == "e2_a"  # same arguments, other data: one change from a
    assert node.config["slot_data"] == "slots_v2"
    assert trees["slots"].best().id == "e4_a_v2"


def test_replay_greedy_follows_the_best_branch() -> None:
    tree = build_tree("t", small_tree())
    trace = replay(GreedyPolicy(), tree, rho=1.0, workers=1)
    assert trace.revealed[0] == "e2_a"  # extending the root reveals its first child
    assert set(trace.revealed) == {"e2_a", "e3_b", "e4_a2", "e5_b2"}
    assert trace.quality == 1.0
    assert all(len(b) <= 1 for b in trace.batches)
    # At ρ = 0 greedy stops after one flat round and never finds b2.
    cheap = replay(GreedyPolicy(), tree, rho=0.0, workers=1)
    assert cheap.calls < trace.calls
    assert cheap.quality < 1.0


def test_replay_marks_exhausted_nodes_and_allows_repeats() -> None:
    tree = build_tree("t", small_tree())

    class RootTwice:
        name = "root-twice"

        def reset(self, rho: float, workers: int) -> None:
            pass

        def select(self, view: View) -> list[str]:
            return [view.root, view.root, view.root] if view.root in view.legal() else []

    trace = replay(RootTwice(), tree, rho=1.0, workers=3)
    assert trace.batches[0] == ["e1_root"] * 3
    assert trace.revealed == ["e2_a", "e3_b"]  # the root has two children; the third pick is lost
    assert trace.rounds == 1  # the root is exhausted after round 1, so the policy has to stop


def test_pareto_and_hypervolume() -> None:
    points = [(5, 0.5), (3, 0.5), (8, 1.0), (9, 0.9), (0, 0.0)]
    assert pareto(points) == [(3, 0.5), (8, 1.0)]
    # (0.5 − 0)·(10 − 3) + (1.0 − 0.5)·(10 − 8), divided by B = 10
    assert hypervolume(points, 10) == pytest.approx((3.5 + 1.0) / 10)
    assert hypervolume([], 10) == 0.0


def test_replay_value_penalizes_rounds_per_call() -> None:
    tree = build_tree("t", small_tree())
    score = replay_value(GreedyPolicy(), tree, workers=1, lam=0.0)
    with_penalty = replay_value(GreedyPolicy(), tree, workers=1, lam=1.0)
    assert score.penalty == 0.0
    assert with_penalty.value < score.value
    assert with_penalty.hypervolume == pytest.approx(score.hypervolume)
    assert len(score.traces) == 5


def test_rpucg_propagates_child_value_to_parent() -> None:
    view = View(
        root="r",
        order=["r", "a", "b"],
        parent={"r": None, "a": "r", "b": "a"},
        score={"r": 0.0, "a": 0.0, "b": 1.0},
        config={"r": {}, "a": {}, "b": {}},
        exhausted=set(),
        picks={"r": 1, "a": 1},
        round=1,
        rho=0.5,
        workers=1,
    )
    s = rpucg_scores(view, lam=0.0, gamma=0.5)
    assert s == {"b": 1.0, "a": 0.5, "r": 0.25}
    explore = rpucg_scores(view, lam=1.0, gamma=0.5)
    assert explore["b"] - 1.0 == pytest.approx(math.sqrt(3))  # percentile 1, never picked


def test_policies_respect_workers_and_stop() -> None:
    tree = build_tree("t", small_tree())
    for policy in (GreedyPolicy(), BreadthPolicy(), RPUCGPolicy(), DreamPolicy(beta=0.5)):
        for rho in (0.0, 1.0):
            trace = replay(policy, tree, rho=rho, workers=2)
            assert all(1 <= len(b) <= 2 for b in trace.batches)
            assert trace.rounds < 50


def test_patience_and_policy_specs(tmp_path: Path) -> None:
    assert (patience(0.0), patience(0.5), patience(1.0)) == (1, 3, 5)
    p = get_policy("rpucg:lam=1,gamma=0.9")
    assert isinstance(p, RPUCGPolicy) and (p.lam, p.gamma) == (1, 0.9)
    assert get_policy("dream:beta=0.3").name == "dream:beta=0.3"
    with pytest.raises(ValueError, match="unknown policy"):
        get_policy("nope")
    example = REPO / "configs" / "explore" / "policies" / "rpucg_diverse.py"
    assert get_policy(str(example)).name == "rpucg_diverse"
    bad = tmp_path / "bad.py"
    bad.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="make_policy"):
        get_policy(str(bad))


def test_improve_keeps_current_on_ties_and_records_rounds(tmp_path: Path) -> None:
    trees = [build_tree("t", small_tree())]
    state = tmp_path / "state.json"
    ranked, saved = improve(trees, state, extra=["greedy:low=1,high=5", "breadth"], workers=1)
    assert saved["current"] == ranked[0].spec
    assert json.loads(state.read_text(encoding="utf-8"))["current"] == ranked[0].spec
    # Same policy under two specs: the first listed (the current one) wins the tie.
    tied = evaluate(["greedy", "greedy:low=1,high=5"], trees, workers=1)
    assert tied[0].spec == "greedy"
    _, again = improve(trees, state, extra=[], workers=1)
    rounds = again["rounds"]
    assert isinstance(rounds, list) and len(rounds) == 2
    assert rounds[1]["previous"] == ranked[0].spec
    report = render_report(ranked, trees, 1, "greedy")
    assert "# Exploration policy round 1" in report and "ρ=" in report


def test_plan_fills_the_batch_from_the_best_node() -> None:
    tree = build_tree("t", small_tree())
    batch = plan(GreedyPolicy(), tree, workers=3, rho=0.5)
    assert sum(s.count for s in batch) == 3
    assert batch[0].node == "e5_b2"
    assert batch[0].changes == {"wd": (1, 2)}


def test_cli_explore(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for i, (name, lr) in enumerate([("e1_root_s0", 1), ("e2_a_s0", 2), ("e3_b_s0", 3)]):
        write_record(tmp_path, name, 1.30 - 0.01 * i, lr=lr)
    common = ["--reports", str(tmp_path), "--min-nodes", "2", "--state", str(tmp_path / "s.json")]
    assert main(["explore", "tree", *common]) == 0
    assert "e2_a" in capsys.readouterr().out
    assert main(["explore", "replay", *common, "greedy"]) == 0
    assert "greedy" in capsys.readouterr().out
    out = tmp_path / "out"
    assert main(["explore", "improve", *common, "--candidates", "breadth", "--out", str(out)]) == 0
    assert (out / "round_01.md").exists()
    assert main(["explore", "plan", *common, "--workers", "1"]) == 0
    assert "start 1 experiment(s) from e3_b" in capsys.readouterr().out


def test_real_history_builds_trees() -> None:
    reports = REPO / "reports" / "m1"
    if not reports.is_dir():
        pytest.skip("no run records")
    trees = build_trees(load_runs(reports), min_nodes=5)
    assert "slots_e6" in trees
    assert trees["slots_e6"].best().metric < trees["slots_e6"].nodes[trees["slots_e6"].root].metric
