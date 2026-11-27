"""Score a filled Tashkeela annotation sheet (from scripts/make_tashkeela_annotation.py).

Usage:
    uv run python scripts/score_tashkeela_annotation.py [path/to/sheet.csv]

The default sheet is data/interim/annotation/tashkeela_roots_300.csv.

Sheet rules: `verdict` is y (predicted_root is right), n (wrong: write the right root in
`correct_root`, or "-" if the word has no root), or skip (unclear; left out). Empty = not
done yet. Writes reports/analyzer_scores/tashkeela_annotation.md (scores only, no text).
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from arllm.morph.scoring import roots_equal

DEFAULT = Path("data/interim/annotation/tashkeela_roots_300.csv")


def same(gold: str, pred: str) -> bool:
    if gold == "-" or pred == "-":
        return gold == pred
    return roots_equal(gold, pred, strict=True)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    c: Counter[str] = Counter()
    problems = []
    for r in rows:
        v = r["verdict"].strip().lower()
        if not v:
            c["todo"] += 1
            continue
        if v == "skip":
            c["skipped"] += 1
            continue
        if v == "y":
            gold = r["predicted_root"]
        elif v == "n":
            gold = r["correct_root"].strip()
            if not gold:
                problems.append(r["id"])
                continue
        else:
            problems.append(r["id"])
            continue
        kind = "function word" if gold == "-" else "has root"
        for group in ("all", r["part"], kind, f"{r['part']} / {kind}"):
            c[f"{group}|n"] += 1
            c[f"{group}|chooser"] += same(gold, r["predicted_root"])
            c[f"{group}|camel"] += same(gold, r["camel_root"])
            c[f"{group}|in_candidates"] += same(gold, r["predicted_root"]) or any(
                same(gold, x) for x in r["other_candidates"].split()
            )

    groups = ["all", "classical", "msa", "has root", "function word",
              "classical / has root", "msa / has root"]  # fmt: skip

    def pct(g: str, k: str) -> str:
        n = c[f"{g}|n"]
        return f"{100 * c[f'{g}|{k}'] / n:.1f}%" if n else "-"

    md = [
        f"# Tashkeela hand-check: root accuracy ({path.name})",
        "",
        f"Checked {c['all|n']} words, skipped {c['skipped']}, not done {c['todo']}"
        + (f", unreadable verdicts on ids {', '.join(problems)}" if problems else "")
        + ". Predictions were shown to the annotator, so errors may be under-counted.",
        "",
        "| Group | Words | Chooser (accepted analyzer) | CAMeL, `#` resolved "
        "| Right root among AlKhalil candidates |",
        "|---|---|---|---|---|",
        *[
            f"| {g} | {c[f'{g}|n']} | {pct(g, 'chooser')} | {pct(g, 'camel')} | "
            f"{pct(g, 'in_candidates')} |"
            for g in groups
        ],
        "",
    ]
    out = Path("reports/analyzer_scores/tashkeela_annotation.md")
    out.write_text("\n".join(md), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
