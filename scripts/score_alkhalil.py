"""Score AlKhalil Morpho Sys 2 against the QAC gold sample (ADR-001).

Usage:
    uv run python scripts/score_alkhalil.py [--sample data/interim/qac_sample_1000.tsv] [--tag dev]

Needs: the official source extracted to data/raw/alkhalil/extracted/ and a JDK (javac/java).
The batch driver scripts/alkhalil/AlKhalilBatch.java is compiled into data/interim/alkhalil_build.

Two ways to pick one analysis per word:
- **priority**: AlKhalil alone; highest `priority`, ties go to the first listed. AlKhalil has
  no in-context disambiguation.
- **hybrid**: the AlKhalil analysis whose lemma matches CAMeL's in-context lemma (from
  scripts/score_camel.py's per-word file for the same sample), else the priority choice.

Writes reports/analyzer_scores/alkhalil2{_tag}.md (scores only) and
data/interim/alkhalil2{_tag}_errors.tsv (contains QAC words; not committed).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from arllm.data import qac
from arllm.morph.scoring import Scores, normalize_lemma
from arllm.normalize.uthmani import to_imlai_candidates

SRC = Path("data/raw/alkhalil/extracted/AlkhalilMorphSys2/src")
BUILD = Path("data/interim/alkhalil_build")
DRIVER = Path("scripts/alkhalil/AlKhalilBatch.java")
NO_ROOT = {"", "-", "#"}
FIELDS = ["priority", "root", "lemma", "stem", "pattern_stem", "pattern_lemma", "pos", "voweled"]


def build() -> None:
    if (BUILD / "AlKhalilBatch.class").exists():
        return
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["javac", "-encoding", "UTF-8", "-nowarn", "-sourcepath", str(SRC), "-d", str(BUILD),
         str(DRIVER)],
        check=True,
    )  # fmt: skip


def analyze(tokens: list[str]) -> list[list[dict[str, str]]]:
    sep = ";" if sys.platform == "win32" else ":"
    proc = subprocess.run(
        ["java", "-Xmx4g", "-Dfile.encoding=UTF-8", "-cp", f"{BUILD}{sep}{SRC}", "AlKhalilBatch"],
        input="\n".join(tokens) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out: list[list[dict[str, str]]] = [[] for _ in tokens]
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2 or parts[1] == "-1":
            continue
        out[int(parts[0])].append(dict(zip(FIELDS, parts[2:10], strict=False)))
    return out


def _prio(a: dict[str, str]) -> float:
    try:
        return float(a.get("priority", "0"))
    except ValueError:
        return 0.0


def pick_priority(analyses: list[dict[str, str]]) -> dict[str, str]:
    best = max(range(len(analyses)), key=lambda i: (_prio(analyses[i]), -i))
    return analyses[best]


# Convention mapping: AlKhalil gives the divine name no root; QAC (and CAMeL) give it اله.
DIVINE_NAME_POS = "اسم الجلالة"
DIVINE_NAME_ROOT = "اله"


def root_of(a: dict[str, str]) -> str:
    if a.get("pos", "").startswith(DIVINE_NAME_POS):
        return DIVINE_NAME_ROOT
    r = a.get("root", "")
    return "" if r in NO_ROOT else r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--qac", type=Path, default=Path("data/raw/qac/quranic-corpus-morphology-0.4.txt")
    )
    ap.add_argument("--sample", type=Path, default=Path("data/interim/qac_sample_1000.tsv"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    with args.sample.open(encoding="utf-8") as f:
        sample = [r["location"] for r in csv.DictReader(f, delimiter="\t")]
    words = {w.location: w for w in qac.read(args.qac) if w.location in set(sample)}

    camel_lex: dict[str, str] = {}
    camel_rooted: dict[str, bool] = {}  # False: CAMeL says function word / no root
    camel_file = Path(f"data/interim/camel_msa_r13{suffix}_errors.tsv")
    if camel_file.exists():
        with camel_file.open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                camel_lex[r["location"]] = r["camel_lex"]
                camel_rooted[r["location"]] = bool(r["camel_root"])

    build()
    cands = {loc: to_imlai_candidates(words[loc].form) for loc in sample}
    tokens = sorted({c for cs in cands.values() for c in cs})
    t0 = time.time()
    results = dict(zip(tokens, analyze(tokens), strict=True))
    elapsed = time.time() - t0

    by_mode = {"priority": Scores(strict=True), "hybrid": Scores(strict=True)}
    lemma: Counter[str] = Counter()
    outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    hybrid_used = 0
    rows = []
    for loc in sample:
        w = words[loc]
        tok = next((c for c in cands[loc] if results[c]), cands[loc][0] if cands[loc] else "")
        analyses = results.get(tok, [])
        ok = bool(analyses)
        any_roots: list[str | None] = [root_of(a) for a in analyses]
        top = pick_priority(analyses) if ok else {}
        hyb = top
        target = normalize_lemma(camel_lex.get(loc, ""))
        if ok and loc in camel_rooted:
            # Keep AlKhalil analyses that agree with CAMeL on "has a root", then on the lemma.
            same_kind = [a for a in analyses if bool(root_of(a)) == camel_rooted[loc]] or analyses
            matches = [a for a in same_kind if normalize_lemma(a.get("lemma", "")) == target]
            hyb = pick_priority(matches or same_kind)
            hybrid_used += bool(matches)
        outs = {}
        for mode, choice in (("priority", top), ("hybrid", hyb)):
            outs[mode] = by_mode[mode].add(w.root, root_of(choice) if ok else "", any_roots, ok)
            outcomes[mode][outs[mode]] += 1
        if w.lemma:
            lemma["gold"] += 1
            gold = {normalize_lemma(c) for c in to_imlai_candidates(w.lemma)}
            lemma["priority"] += normalize_lemma(top.get("lemma", "")) in gold
            lemma["hybrid"] += normalize_lemma(hyb.get("lemma", "")) in gold
        rows.append([loc, w.form, tok, w.root or "", root_of(top), root_of(hyb),
                     hyb.get("lemma", ""), hyb.get("pattern_stem", ""), str(len(analyses)),
                     outs["priority"], outs["hybrid"]])  # fmt: skip

    out_err = Path(f"data/interim/alkhalil2{suffix}_errors.tsv")
    with out_err.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["location", "qac_form", "input", "gold_root", "root_priority", "root_hybrid",
                     "lemma_hybrid", "pattern_stem_hybrid", "n_analyses", "outcome_priority",
                     "outcome_hybrid"])  # fmt: skip
        wr.writerows(rows)

    p, h = by_mode["priority"].summary(), by_mode["hybrid"].summary()
    c = by_mode["priority"].counts
    n_an = [int(r[8]) for r in rows]

    def pct(k: str) -> float:
        return round(100 * lemma[k] / lemma["gold"], 1) if lemma["gold"] else 0.0

    md = [
        f"# AlKhalil Morpho Sys 2 on the QAC gold sample ({args.sample.name})",
        "",
        "- Analyzer: official AlKhalil Morpho Sys 2 source (2024-02-03), run locally through "
        "`scripts/alkhalil/AlKhalilBatch.java`.",
        f"- Gold: {c['words']} QAC v0.4 words, {c['gold_root']} with a root, "
        f"{c['gold_no_root']} without. Input: v0 Uthmani→Imla'i converter, undiacritized.",
        "- AlKhalil writes every radical (no `#`), so all root scores are exact-letter scores.",
        "- Convention mapping: AlKhalil's اسم الجلالة (no root) is scored as root اله, as QAC "
        "tags it.",
        "- **hybrid** = among AlKhalil analyses that agree with CAMeL's in-context choice on "
        "whether the word has a root, the one whose lemma matches CAMeL's lemma "
        f"({hybrid_used} of {c['words']} words), else the highest priority.",
        "",
        "| Metric | AlKhalil (priority) | Hybrid (CAMeL context) |",
        "|---|---|---|",
        f"| **Root, top analysis, exact letters** | **{p['root_top_%']}%** | "
        f"**{h['root_top_%']}%** |",
        f"| Root, top analysis (weak letters merged) | {p['root_top_lenient_%']}% | "
        f"{h['root_top_lenient_%']}% |",
        f"| Root in any analysis, exact letters | {p['root_any_%']}% | {h['root_any_%']}% |",
        f"| Words without a root where AlKhalil also gives none | {p['no_root_agree_%']}% | "
        f"{h['no_root_agree_%']}% |",
        f"| Lemma, top analysis (undiacritized) | {pct('priority')}% | {pct('hybrid')}% |",
        f"| Words with no analysis at all | {p['no_analysis_%']}% | {h['no_analysis_%']}% |",
        "",
        f"Analyses per word: median {sorted(n_an)[len(n_an) // 2]}, max {max(n_an)}. "
        f"({len(tokens)} distinct tokens analyzed in {elapsed:.1f} s; too few to measure speed.)",
        "",
        "Outcomes (priority): "
        + ", ".join(f"{k} {v}" for k, v in outcomes["priority"].most_common()),
        "",
        "Outcomes (hybrid): " + ", ".join(f"{k} {v}" for k, v in outcomes["hybrid"].most_common()),
        "",
    ]
    out_md = Path(f"reports/analyzer_scores/alkhalil2{suffix}.md")
    out_md.write_text("\n".join(md), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
