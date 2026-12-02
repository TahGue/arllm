"""Build a hand-check sheet of Tashkeela words with predicted roots (ADR-001 caveat).

Usage:
    uv run --extra morph python scripts/make_tashkeela_annotation.py [--classical 200] [--msa 100]

Samples words from the Tashkeela *val* split (test stays untouched), runs the accepted
analyzer (AlKhalil candidates + CAMeL context + chooser without token memory, trained on all
QAC) and writes a CSV for a human to check:

    data/interim/annotation/tashkeela_roots_<n>.csv   (UTF-8 with BOM, opens in Excel)

It contains Tashkeela text, which may not be redistributed: keep it in data/interim/, never
commit or publish it. Score the filled sheet with scripts/score_tashkeela_annotation.py.

AlKhalil and CAMeL get the undiacritized word (as the chooser was trained); the word's own
diacritics then rule out the AlKhalil analyses they contradict.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from dataclasses import asdict
from pathlib import Path

from arllm.data import tashkeela
from arllm.morph import alkhalil
from arllm.morph.camel import CamelRunner
from arllm.morph.chooser import Chooser
from arllm.normalize import normalize, strip_tashkeel

INTERIM = Path("data/interim")
ARABIC_WORD = re.compile(r"^[ء-غف-ْٰٱ]+$")
WINDOW = 12  # words of context on each side


def pick_words(docs: list[tashkeela.Document], n: int, rng: random.Random) -> list[dict[str, str]]:
    """n random Arabic word positions: a document uniformly, then a word uniformly within it.

    Balancing by document keeps one long book from dominating the sample.
    """
    by_doc: dict[str, list[list[str]]] = {}
    for d in docs:
        for line in d.lines():
            toks = normalize(line).split()
            if any(ARABIC_WORD.match(t) for t in toks):
                by_doc.setdefault(d.doc_id, []).append(toks)
    weights = {
        doc: [sum(1 for t in toks if ARABIC_WORD.match(t)) for toks in lines]
        for doc, lines in by_doc.items()
    }
    doc_ids = sorted(by_doc)
    out = []
    seen: set[tuple[str, int, int]] = set()
    while len(out) < n:
        doc_id = rng.choice(doc_ids)
        li = rng.choices(range(len(by_doc[doc_id])), weights=weights[doc_id])[0]
        toks = by_doc[doc_id][li]
        idxs = [i for i, t in enumerate(toks) if ARABIC_WORD.match(t)]
        wi = rng.choice(idxs)
        if (doc_id, li, wi) in seen:
            continue
        seen.add((doc_id, li, wi))
        lo, hi = max(0, wi - WINDOW), min(len(toks), wi + WINDOW + 1)
        out.append({"doc_id": doc_id, "window": toks[lo:hi], "target": wi - lo})  # type: ignore[dict-item]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classical", type=int, default=200)
    ap.add_argument("--msa", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    split = json.loads(Path("configs/splits/tashkeela_v0.3.json").read_text(encoding="utf-8"))
    val = {d for d, s in split["splits"].items() if s == "val"}
    docs = [d for d in tashkeela.documents() if d.doc_id in val]
    items = [
        {**it, "part": "classical"}
        for it in pick_words(
            [d for d in docs if d.part is tashkeela.Part.CLASSICAL], args.classical, rng
        )
    ] + [
        {**it, "part": "msa"}
        for it in pick_words([d for d in docs if d.part is tashkeela.Part.MSA], args.msa, rng)
    ]

    print("training chooser on all QAC words (no token memory)...")
    records = [
        json.loads(x)
        for x in (INTERIM / "qac_analyses_words.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    alk_qac = json.loads((INTERIM / "qac_analyses_alkhalil.json").read_text(encoding="utf-8"))
    chooser = Chooser(use_token_memory=False).fit(records, alk_qac)

    print("analyzing sample...")
    camel = CamelRunner()
    bare_windows = [[strip_tashkeel(t) for t in it["window"]] for it in items]
    tokens = [bw[it["target"]] for bw, it in zip(bare_windows, items, strict=True)]  # type: ignore[index]
    alk = dict(zip(sorted(set(tokens)), alkhalil.analyze(sorted(set(tokens))), strict=True))

    rows = []
    for n, (it, bw, tok) in enumerate(zip(items, bare_windows, tokens, strict=True), start=1):
        t = it["target"]
        cw = camel.verse(bw)[t]  # type: ignore[index]
        rec = {"gold_root": "", "alk_token": tok, "camel": asdict(cw)}
        analyses = alk.get(tok, [])
        chosen = chooser.choose_root(rec, analyses, word=it["window"][t])  # type: ignore[index]
        alts = []
        for a in analyses:
            r = alkhalil.root_of(a) or "-"
            if r not in alts and r != (chosen or "-"):
                alts.append(r)
        win = list(it["window"])  # type: ignore[arg-type]
        word = win[t]  # type: ignore[index]
        win[t] = f"«{word}»"  # type: ignore[index]
        rows.append({
            "id": n,
            "part": it["part"],
            "doc": it["doc_id"],
            "context": " ".join(win),
            "word": word,
            "predicted_root": chosen or "-",
            "camel_root": cw.top_root.replace(".", "") or "-",
            "other_candidates": " ".join(alts[:6]),
            "verdict": "",
            "correct_root": "",
            "notes": "",
        })  # fmt: skip

    out_dir = INTERIM / "annotation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"tashkeela_roots_{len(rows)}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
