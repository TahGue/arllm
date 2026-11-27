"""Analyze every QAC word with CAMeL (in verse context) and AlKhalil; cache for the chooser.

Usage:
    uv run --extra morph python scripts/build_qac_analyses.py

Writes (all under the gitignored data/interim/, since they contain QAC words):
    qac_analyses_words.jsonl   one line per word: gold + CAMeL in-context result + AlKhalil token
    qac_analyses_alkhalil.json  AlKhalil analyses per distinct input token
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from arllm.data import qac
from arllm.morph import alkhalil
from arllm.morph.camel import CamelRunner
from arllm.normalize.uthmani import to_imlai_candidates

QAC = Path("data/raw/qac/quranic-corpus-morphology-0.4.txt")
OUT = Path("data/interim")


def main() -> int:
    t0 = time.time()
    verses: dict[tuple[int, int], list[qac.Word]] = defaultdict(list)
    for w in qac.read(QAC):
        verses[(w.chapter, w.verse)].append(w)
    cands = {w.location: to_imlai_candidates(w.form) for ws in verses.values() for w in ws}
    tokens = sorted({c for cs in cands.values() for c in cs})
    print(f"{sum(map(len, verses.values()))} words, {len(tokens)} distinct candidate tokens")

    alk = dict(zip(tokens, alkhalil.analyze(tokens), strict=True))
    print(f"AlKhalil done in {time.time() - t0:.0f}s")

    camel = CamelRunner()
    with (OUT / "qac_analyses_words.jsonl").open("w", encoding="utf-8") as f:
        for i, ((ch, vs), ws) in enumerate(sorted(verses.items())):
            ctoks = [
                next((c for c in cands[w.location] if camel.analyzable(c)), cands[w.location][0])
                for w in ws
            ]
            for w, cw in zip(ws, camel.verse(ctoks), strict=True):
                cs = cands[w.location]
                alk_tok = next((c for c in cs if alk[c]), cs[0] if cs else "")
                rec = {
                    "loc": w.location,
                    "chapter": ch,
                    "verse": vs,
                    "gold_root": w.root or "",
                    "gold_lemma": w.lemma or "",
                    "camel": asdict(cw),
                    "alk_token": alk_tok,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 1000 == 0:
                print(f"  verse {i}/{len(verses)} ({time.time() - t0:.0f}s)")
    (OUT / "qac_analyses_alkhalil.json").write_text(
        json.dumps({t: a for t, a in alk.items() if a}, ensure_ascii=False), encoding="utf-8"
    )
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
