"""Score CAMeL Tools (morphology-db-msa-r13 + MLE disambiguator) against the QAC gold sample.

Usage:
    uv run --extra morph python scripts/score_camel.py \
        --qac data/raw/qac/quranic-corpus-morphology-0.4.txt \
        --sample data/interim/qac_sample_1000.tsv

Each sample word is disambiguated in the context of its whole verse. Input is the QAC
Uthmani form converted to undiacritized Imla'i with the v0 converter (first candidate the
analyzer can analyze). Writes:
    reports/analyzer_scores/camel_msa_r13.md   aggregate scores (committable)
    data/interim/camel_msa_r13_errors.tsv      per-word outcomes (contains QAC words; not committed)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from arllm.data import qac
from arllm.morph.scoring import CAMEL_CONTENT_POS, Scores, normalize_lemma
from arllm.morph.weak_radicals import WeakRadicalTable
from arllm.normalize.uthmani import to_imlai_candidates

NO_ROOT_VALUES = {"", "NTWS", "PUNC", "DIGIT", "FOREIGN", "None"}


def main() -> int:
    warnings.filterwarnings("ignore")
    from camel_tools.disambig.mle import MLEDisambiguator
    from camel_tools.morphology.analyzer import Analyzer
    from camel_tools.morphology.database import MorphologyDB

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--qac", type=Path, default=Path("data/raw/qac/quranic-corpus-morphology-0.4.txt")
    )
    ap.add_argument("--sample", type=Path, default=Path("data/interim/qac_sample_1000.tsv"))
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. 'dev'")
    args = ap.parse_args()

    with args.sample.open(encoding="utf-8") as f:
        sample = {r["location"]: r for r in csv.DictReader(f, delimiter="\t")}
    verses: dict[tuple[int, int], list[qac.Word]] = defaultdict(list)
    for w in qac.read(args.qac):
        verses[(w.chapter, w.verse)].append(w)
    needed = sorted({tuple(int(x) for x in loc.split(":")[:2]) for loc in sample})

    db = MorphologyDB.builtin_db()
    analyzer = Analyzer(db)
    mle = MLEDisambiguator.pretrained()

    t_table = time.time()
    weak = WeakRadicalTable().build(
        (str(e.get("root", "")), str(e.get("lex", "")), str(e.get("diac", "")))
        for entries in db.stem_hash.values()
        for _, e in entries
    )
    weak_path = Path("data/interim/camel_msa_r13_weak_radicals.json")  # GPL-derived: not committed
    weak_path.parent.mkdir(parents=True, exist_ok=True)
    weak.to_json(weak_path)
    t_table = time.time() - t_table

    scores = Scores()
    exact = Scores(strict=True)  # '#' must be resolved to the right letter
    unresolved = 0
    lemma = Counter[str]()
    outcomes = Counter[str]()
    rows: list[list[str]] = []
    t0 = time.time()
    n_tokens = 0
    for ch, vs in needed:
        words = verses[(ch, vs)]
        tokens, analyzable = [], []
        for w in words:
            cands = to_imlai_candidates(w.form)
            pick = next((c for c in cands if analyzer.analyze(c)), cands[0] if cands else "")
            tokens.append(pick)
            analyzable.append(bool(analyzer.analyze(pick)))
        n_tokens += len(tokens)
        for w, tok, ok, dw in zip(words, tokens, analyzable, mle.disambiguate(tokens), strict=True):
            if w.location not in sample:
                continue
            top = dw.analyses[0].analysis if dw.analyses else {}
            top_root = str(top.get("root", "")) if ok else ""
            if top_root in NO_ROOT_VALUES or top.get("pos") not in CAMEL_CONTENT_POS:
                top_root = ""  # function words get pseudo-roots in CAMeL; QAC gives none
            all_an = analyzer.analyze(tok)
            any_roots = [str(a.get("root", "")) for a in all_an]
            outcome = scores.add(w.root, top_root, any_roots, ok)
            fixed_top = weak.resolve(top_root, str(top.get("lex", ""))) if top_root else ""
            unresolved += "#" in fixed_top
            fixed_any = [
                weak.resolve(str(a.get("root", "")), str(a.get("lex", ""))) for a in all_an
            ]
            exact_outcome = exact.add(w.root, fixed_top, fixed_any, ok)
            outcomes[outcome] += 1
            if w.lemma_bw:
                lemma["gold"] += 1
                gold_lemmas = {normalize_lemma(c) for c in to_imlai_candidates(w.lemma or "")}
                if normalize_lemma(str(top.get("lex", ""))) in gold_lemmas:
                    lemma["top"] += 1
            stem = w.stem
            rows.append(
                [w.location, w.form, tok, w.root or "", top_root, fixed_top,
                 str(top.get("lex", "")), str(top.get("pattern", "")),
                 stem.tag if stem else "", outcome, exact_outcome]
            )  # fmt: skip
    elapsed = time.time() - t0

    suffix = f"_{args.tag}" if args.tag else ""
    out_err = Path(f"data/interim/camel_msa_r13{suffix}_errors.tsv")
    out_err.parent.mkdir(parents=True, exist_ok=True)
    with out_err.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["location", "qac_form", "input", "gold_root", "camel_root",
                     "resolved_root", "camel_lex", "camel_pattern", "qac_pos", "outcome",
                     "exact_outcome"])  # fmt: skip
        wr.writerows(rows)

    s = scores.summary()
    c = scores.counts
    e = exact.summary()
    pos_wrong = Counter(r[8] for r in rows if r[9] in ("wrong_root", "no_analysis"))
    exact_fail = Counter(r[10] for r in rows if r[9] == "ok" and r[10] != "ok")
    with_hash = sum(1 for r in rows if "#" in r[4])
    lemma_pct = round(100 * lemma["top"] / lemma["gold"], 1) if lemma["gold"] else 0.0
    md = [
        f"# CAMeL Tools on the QAC gold sample ({args.sample.name})",
        "",
        "- Analyzer: CAMeL Tools 1.6.0, `morphology-db-msa-r13`, MLE disambiguator "
        "`disambig-mle-calima-msa-r13`, each word disambiguated in its verse.",
        "- Gold: 1,000 QAC v0.4 words (seed 0), "
        f"{c['gold_root']} with a root, "
        f"{c['gold_no_root']} without.",
        "- Input: Uthmani form converted to undiacritized Imla'i with the **v0 converter** "
        "(`arllm.normalize.uthmani`). Conversion errors count against the analyzer here.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Root, top analysis (`#` matches any weak/hamza radical) | **{s['root_top_%']}%** |",
        f"| Top roots containing `#` (weak radical not identified) | {s['root_top_wildcard_%']}% |",
        f"| Root, top analysis (weak letters merged) | {s['root_top_lenient_%']}% |",
        f"| Root in any analysis (upper bound for a better disambiguator) | {s['root_any_%']}% |",
        f"| Root in any analysis (weak letters merged) | {s['root_any_lenient_%']}% |",
        "| **Root, top analysis, exact letters (`#` resolved, ADR-001)** | "
        f"**{e['root_top_%']}%** |",
        f"| Root in any analysis, exact letters | {e['root_any_%']}% |",
        f"| Top roots still containing `#` after resolution | {unresolved} of {with_hash} |",
        f"| Words without a root where CAMeL also gives none | {s['no_root_agree_%']}% |",
        f"| Lemma, top analysis (undiacritized) | {lemma_pct}% |",
        f"| Words with no analysis at all | {s['no_analysis_%']}% |",
        f"| Speed (analyze + disambiguate, verse context) | {n_tokens / elapsed:,.0f} words/s |",
        "",
        "Outcomes: " + ", ".join(f"{k} {v}" for k, v in outcomes.most_common()),
        "",
        "Right with `#` but wrong after resolution: "
        + (", ".join(f"{k} {v}" for k, v in exact_fail.most_common()) or "none")
        + f". Weak-radical table built from {len(weak.by_lex):,} (root, lemma) pairs "
        f"in {t_table:.1f} s (`arllm.morph.weak_radicals`).",
        "",
        "Wrong or missing root by QAC part of speech: "
        + ", ".join(f"{k} {v}" for k, v in pos_wrong.most_common(10)),
        "",
        "Pattern accuracy is not measured: QAC has no pattern (wazn) tags.",
        "",
        "Scoring notes: CAMeL writes `#` for any weak or hamza radical, so it never says which "
        "of و/ي/ء a root has; `#` is scored as matching any of them. Function words (CAMeL POS "
        "outside nouns, adjectives and verbs) count as 'no root', as in QAC.",
        "",
    ]
    out_md = Path(f"reports/analyzer_scores/camel_msa_r13{suffix}.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
