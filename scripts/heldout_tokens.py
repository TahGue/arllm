"""E45: how do the subword models tokenize and score words on unseen root–pattern pairs?

Usage (after eval_heldout.py's runs exist):
    uv run --extra train python scripts/heldout_tokens.py --split data/interim/slots_e6_v2 \
        --bpe e44_bpe32k_heldout_s0 e44_morphbpe32k_heldout_s0 e42_bpe32k_s0 e42_morphbpe32k_s0

For each subword run and each group of val words: tokens per word, the share of words that
are one token, and the bits spent on the word's first token and on its later tokens. Words
are also split by their number of tokens, and the tokens of the held-out words by where
they lie in the word's prefix | stem | suffix split.

Writes reports/m1/e45_heldout_tokens.md (numbers only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from arllm.tokenizer import bpe
from arllm.tokenizer.slots import Route
from compare_m1 import load, per_position, token_ctx
from train_m1 import SlotData, TokenData


@torch.no_grad()
def token_nll(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per val token of a subword run: -log p (NaN if unscored) and its length in
    characters without the space; and word_off."""
    a = torch.load(Path("data/interim/runs") / name / "model.pt", map_location="cpu",
                   weights_only=False)["args"]  # fmt: skip
    td = Path(a["tokens"])
    model, _ = load(name, {})
    nll = per_position(model, TokenData(td / "val.npz"), token_ctx(a)[0], 16)["nll"]
    del model
    z = np.load(td / "val.npz")
    tokens = json.loads((td / "tokenizer.json").read_text(encoding="utf-8"))["tokens"]
    length = np.array([bpe.n_chars(s.replace(bpe.MARK, "")) for s in tokens])[z["ids"]]
    return nll, length, z["word_off"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/interim/slots_e6_v2")
    ap.add_argument("--bpe", nargs="+", required=True)
    ap.add_argument("--out", default="reports/m1/e45_heldout_tokens.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    split = Path(args.split)
    sval = SlotData(split / "val.npz")
    z = np.load(split / "val.npz")
    held = z["heldout"].astype(bool)
    route = sval.cols["route"]
    rare = (route == Route.MORPH) & (sval.cols["memory"] < 0) & ~held
    ln2 = math.log(2)

    runs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    toks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    valid = route != Route.EOD
    for name in args.bpe:
        nll, length, off = token_nll(name)
        toks[name] = (nll, length, off)
        assert len(off) == sval.n + 1, "val text differs between splits"
        n_tok = np.diff(off)
        first = nll[off[:-1]]
        csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(nll))])
        bad = np.concatenate([[0], np.cumsum(np.isnan(nll))])
        total = csum[off[1:]] - csum[off[:-1]]
        total[(bad[off[1:]] - bad[off[:-1]]) > 0] = np.nan
        runs[name] = (n_tok, first, total)
        valid &= np.isfinite(total)

    groups = {
        "held-out pairs": held,
        "other MORPH, not in memory": rare,
        "all words": np.ones_like(held),
    }
    md = [
        "# Tokens of the subword models on held-out pairs (val)",
        "",
        "Bits per character of the group's words, split into the bits of each word's first "
        "token and of its later tokens. The same words for every run.",
    ]
    for g, mask in groups.items():
        m = mask & valid
        chars = int(sval.nchar[m].sum())
        md += [
            "",
            f"## {g} ({int(m.sum()):,} words)",
            "",
            "| Run | tokens per word | one-token words | first token | later tokens | sum | "
            "bits per later token |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, (n_tok, first, total) in runs.items():
            later = total[m].sum() - first[m].sum()
            n_later = int((n_tok[m] - 1).sum())
            md.append(
                f"| `{name}` | {n_tok[m].mean():.2f} | {100 * (n_tok[m] == 1).mean():.1f}% | "
                f"{first[m].sum() / chars / ln2:.3f} | {later / chars / ln2:.3f} | "
                f"{total[m].sum() / chars / ln2:.3f} | {later / max(n_later, 1) / ln2:.2f} |"
            )
    m0 = held & valid
    md += [
        "",
        "## Held-out pairs by number of tokens",
        "",
        "Share of the held-out words, and bits per character of those words.",
        "",
        "| Run | 1 token | 2 tokens | 3 tokens | 4 or more |",
        "|---|---|---|---|---|",
    ]
    for name, (n_tok, _, total) in runs.items():
        cells = []
        for k in (1, 2, 3, 4):
            m = m0 & ((n_tok == k) if k < 4 else (n_tok >= 4))
            chars = max(int(sval.nchar[m].sum()), 1)
            cells.append(f"{100 * m.sum() / m0.sum():.1f}%: {total[m].sum() / chars / ln2:.3f}")
        md.append(f"| `{name}` | " + " | ".join(cells) + " |")
    # Where the tokens of the held-out words lie in prefix | stem | suffix.
    vocab = json.loads((split / "vocab.json").read_text(encoding="utf-8"))
    n_pre = np.array([len(s) for s in vocab["prefix"]])[sval.cols["prefix"]]
    n_suf = np.array([len(s) for s in vocab["suffix"]])[sval.cols["suffix"]]
    places = ("in prefix", "prefix + stem", "in stem", "stem + suffix", "in suffix",
              "prefix + stem + suffix")  # fmt: skip
    chars0 = int(sval.nchar[m0].sum())
    md += [
        "",
        "## Tokens of the held-out words by place in the word",
        "",
        "Tokens per word, then bits per character of the held-out words spent on them. A token "
        "is in the stem if all its characters are; `prefix + stem` crosses that boundary.",
        "",
        "| Run | " + " | ".join(places) + " |",
        "|" + "---|" * (len(places) + 1),
    ]
    for name, (nll, length, off) in toks.items():
        count, bits = np.zeros(len(places)), np.zeros(len(places))
        for i in np.flatnonzero(m0).tolist():
            ln = length[off[i] : off[i + 1]]
            ends = np.cumsum(ln)
            p, s = int(n_pre[i]), int(ends[-1] - n_suf[i])
            for a, b, x in zip(ends - ln, ends, nll[off[i] : off[i + 1]], strict=True):
                if b <= p:
                    k = 0
                elif a >= s:
                    k = 4
                elif a >= p and b <= s:
                    k = 2
                elif a < p and b > s:
                    k = 5
                else:
                    k = 1 if a < p else 3
                count[k] += 1
                bits[k] += x
        cells = [f"{c / m0.sum():.2f}: {b / chars0 / ln2:.3f}"
                 for c, b in zip(count, bits, strict=True)]  # fmt: skip
        md.append(f"| `{name}` | " + " | ".join(cells) + " |")
    md.append("")
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
