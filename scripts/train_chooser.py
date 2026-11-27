"""Train and evaluate the AlKhalil candidate chooser (ADR-001).

Usage (after scripts/build_qac_analyses.py):
    uv run --extra morph python scripts/train_chooser.py

Training words: every QAC verse that contains no word of either evaluation sample
(seed 0 = data/interim/qac_sample_1000.tsv, seed 1 = data/interim/qac_sample_dev_seed1.tsv).
Writes reports/analyzer_scores/chooser.md (scores and weights only).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from arllm.morph import alkhalil
from arllm.morph.chooser import Chooser, Record, is_correct
from arllm.morph.scoring import Scores, normalize_lemma

INTERIM = Path("data/interim")
SAMPLES = {
    "seed 0 (tuning)": INTERIM / "qac_sample_1000.tsv",
    "seed 1 (unseen)": INTERIM / "qac_sample_dev_seed1.tsv",
}


def hybrid(rec: Record, analyses: list[alkhalil.Analysis]) -> alkhalil.Analysis | None:
    """The rule-based hybrid from scripts/score_alkhalil.py, for comparison."""
    if not analyses:
        return None
    camel = rec["camel"]
    if not camel["analyzable"]:
        return alkhalil.pick_priority(analyses)
    rooted = bool(camel["top_root"])
    same = [a for a in analyses if bool(alkhalil.root_of(a)) == rooted] or analyses
    target = normalize_lemma(camel["top_lex"])
    matches = [a for a in same if normalize_lemma(a.get("lemma", "")) == target]
    return alkhalil.pick_priority(matches or same)


def main() -> int:
    records: list[Record] = [
        json.loads(line)
        for line in (INTERIM / "qac_analyses_words.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    alk: dict[str, list[alkhalil.Analysis]] = json.loads(
        (INTERIM / "qac_analyses_alkhalil.json").read_text(encoding="utf-8")
    )
    by_loc = {r["loc"]: r for r in records}
    evals: dict[str, list[str]] = {}
    for name, path in SAMPLES.items():
        with path.open(encoding="utf-8") as f:
            evals[name] = [r["location"] for r in csv.DictReader(f, delimiter="\t")]
    held_verses = {
        tuple(int(x) for x in loc.split(":")[:2]) for locs in evals.values() for loc in locs
    }
    train = [r for r in records if (r["chapter"], r["verse"]) not in held_verses]

    t0 = time.time()
    choosers = {
        "chooser (with token memory)": Chooser(use_token_memory=True).fit(train, alk),
        "chooser (no token memory)": Chooser(use_token_memory=False).fit(train, alk),
    }
    fit_s = time.time() - t0

    methods = ["CAMeL, `#` resolved", "AlKhalil priority", "rule hybrid", *choosers]
    table: dict[str, dict[str, Scores]] = {m: {} for m in [*methods, "ceiling"]}
    for name, locs in evals.items():
        sc = {m: Scores(strict=True) for m in table}
        for loc in locs:
            rec = by_loc[loc]
            analyses = alk.get(rec["alk_token"], [])
            ok = bool(analyses)
            any_roots: list[str | None] = [alkhalil.root_of(a) for a in analyses]
            picks: dict[str, alkhalil.Analysis | None] = {
                "AlKhalil priority": alkhalil.pick_priority(analyses) if ok else None,
                "rule hybrid": hybrid(rec, analyses),
                **{m: ch.choose(rec, analyses) for m, ch in choosers.items()},
            }
            for m, pick in picks.items():
                sc[m].add(rec["gold_root"], alkhalil.root_of(pick) if pick else "", any_roots, ok)
            camel = rec["camel"]
            sc["CAMeL, `#` resolved"].add(
                rec["gold_root"], camel["top_root"], camel["any_roots"], camel["analyzable"]
            )
            best = next((a for a in analyses if is_correct(rec, a)), None)
            sc["ceiling"].add(
                rec["gold_root"], alkhalil.root_of(best) if best else "", any_roots, ok
            )
        for m in table:
            table[m][name] = sc[m]

    def cell(s: Scores) -> str:
        c = s.counts
        allw = c["root_top"] + c["no_root_agree"]
        return (
            f"{s.summary()['root_top_%']}% | {s.summary()['no_root_agree_%']}% | "
            f"{round(100 * allw / c['words'], 1)}%"
        )

    names = list(evals)
    md = [
        "# Learned chooser over AlKhalil candidates",
        "",
        f"- Training: {len(train):,} QAC words from verses containing no evaluation word "
        f"({len(records) - len(train):,} words held out). Fit time {fit_s:.1f} s for both models.",
        "- Each cell: **root, exact letters** (words with a gold root) | no-root agreement "
        "(words without) | **all words right**.",
        "- *ceiling* = a correct candidate exists among AlKhalil's analyses.",
        "- *token memory* = how often the same input form had this root in training verses. It "
        "helps on repeated Quranic text and should be read as an upper estimate for new text.",
        "",
        "| Method | " + " | ".join(f"{n}: root / no-root / all" for n in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for m in table:
        label = f"**{m}**" if m.startswith("chooser") else m
        md.append(f"| {label} | " + " | ".join(cell(table[m][n]) for n in names) + " |")
    md += ["", "## Weights", ""]
    for m, ch in choosers.items():
        w = sorted(ch.weights().items(), key=lambda kv: -abs(kv[1]))
        md.append(f"- {m}: " + ", ".join(f"`{k}` {v:+}" for k, v in w))
    md.append("")
    out = Path("reports/analyzer_scores/chooser.md")
    out.write_text("\n".join(md), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
