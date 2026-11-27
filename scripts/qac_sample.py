"""Sample words from the Quranic Arabic Corpus with their gold root (for ADR-001).

Usage:
    uv run python scripts/qac_sample.py data/raw/qac/quranic-corpus-morphology-0.4.txt \
        --n 1000 --out data/interim/qac_sample_1000.tsv

Output columns: location, form (Arabic, Uthmani), root (Arabic, empty if none), lemma (Buckwalter),
segments (Buckwalter, '+'-joined). Analyzer candidates are scored against this file.

The output is an extract of QAC, whose terms forbid distributing changed copies, so it goes
to the gitignored data/interim/ folder. Never commit it; commit only scores computed from it.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from arllm.data import qac


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/interim/qac_sample.tsv"))
    args = ap.parse_args()

    words = list(qac.read(args.path))
    rng = random.Random(args.seed)
    sample = sorted(
        rng.sample(words, min(args.n, len(words))), key=lambda w: (w.chapter, w.verse, w.index)
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("location\tform\troot\tlemma_bw\tsegments_bw\n")
        for w in sample:
            segs = "+".join(s.form_bw for s in w.segments)
            f.write(f"{w.location}\t{w.form}\t{w.root or ''}\t{w.lemma_bw or ''}\t{segs}\n")

    with_root = sum(1 for w in sample if w.root)
    print(
        f"{len(words)} words in corpus; wrote {len(sample)} ({with_root} with a root) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
