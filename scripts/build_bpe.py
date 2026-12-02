"""Tokenize the M1 text with BPE or MorphBPE for the subword baselines.

Usage (after build_slots.py):
    uv run --extra train python scripts/build_bpe.py --out data/interim/bpe/bpe32k
    uv run --extra train python scripts/build_bpe.py --morph --out data/interim/bpe/morph32k

The words are read back from the slot arrays (--data), so the text is exactly the text the
slot and char models are trained and scored on: tokens joined by single spaces, one newline
per document. The tokenizer is trained on the train words only.

With --morph the merges are learned inside morphemes only (MorphBPE, arXiv 2502.00894). The
morphemes are this project's own split of a word around its root: prefix | stem | suffix,
for the words on the root-and-pattern route; every other word is one morpheme. The paper
uses a clitic segmenter (Farasa, treebanks), which this project has no license entry for, so
this is MorphBPE's algorithm on our segmentation, not a reproduction of its tokenizer.

Writes train.npz and val.npz (ids, nchar: characters of text per token, word_off: first
token of every slot) plus tokenizer.json and stats.json. Everything written is derived from
Tashkeela text and stays in data/interim/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from arllm.tokenizer import bpe
from arllm.tokenizer.slots import Route

EOW, BYTE0 = 1, 2
CHAR0 = BYTE0 + 256


def read_words(path: Path, chars: list[str]) -> tuple[list[str], np.ndarray, np.lib.npyio.NpzFile]:
    """The distinct words of a split and, per slot, the index of its word (-1: end of doc)."""
    z = np.load(path)
    sound, off, route = z["sound"], z["sound_off"], z["route"]
    types: dict[bytes, int] = {}
    words: list[str] = []
    index = np.full(len(route), -1, np.int64)
    for i in range(len(route)):
        if route[i] == Route.EOD:
            continue
        key = sound[off[i] : off[i + 1] - 1].tobytes()
        t = types.get(key)
        if t is None:
            ids = np.frombuffer(key, np.int16)
            raw = bytearray()
            for c in ids.tolist():
                raw.extend(chars[c - CHAR0].encode("utf-8") if c >= CHAR0 else bytes([c - BYTE0]))
            t = types[key] = len(words)
            words.append(raw.decode("utf-8"))
        index[i] = t
    return words, index, z


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/interim/slots_v2", help="slot arrays folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=32_000)
    ap.add_argument("--morph", action="store_true", help="MorphBPE: merges inside morphemes")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((data / "vocab.json").read_text(encoding="utf-8"))
    t0 = time.time()

    split: dict[str, tuple[list[str], np.ndarray, np.lib.npyio.NpzFile]] = {
        s: read_words(data / f"{s}.npz", vocab["chars"]) for s in ("train", "val")
    }
    words, index, z = split["train"]
    counts = np.bincount(index[index >= 0], minlength=len(words))
    freqs = {w: int(c) for w, c in zip(words, counts, strict=True)}
    print(f"train: {len(words):,} distinct words, read in {time.time() - t0:.0f} s", flush=True)

    segments: dict[str, list[str]] | None = None
    seg_stats: Counter[int] = Counter()
    if args.morph:
        segments = {}
        morph = np.flatnonzero(z["route"] == Route.MORPH)
        prefix_id, suffix_id = z["prefix"], z["suffix"]  # an npz member is read on each access
        # The split is a function of the word, so one slot per word type is enough.
        _, first = np.unique(index[morph], return_index=True)
        for i in morph[first].tolist():
            w = words[index[i]]
            pre = vocab["prefix"][prefix_id[i]]
            suf = vocab["suffix"][suffix_id[i]]
            stem = w[len(pre) : len(w) - len(suf)]
            assert w == pre + stem + suf and stem, (w, pre, suf)
            parts = [p for p in (pre, stem, suf) if p]
            segments[w] = parts
            seg_stats[len(parts)] += freqs[w]

    tok = bpe.train(freqs, args.vocab, segments)
    print(f"tokenizer: {len(tok):,} tokens, {len(tok.merges):,} merges, "
          f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
    (out / "tokenizer.json").write_text(
        json.dumps({"alphabet": tok.alphabet, "merges": tok.merges, "tokens": tok.tokens},
                   ensure_ascii=False),
        encoding="utf-8",
    )  # fmt: skip

    tok_chars = np.array([bpe.n_chars(t) for t in tok.tokens], np.int8)
    newline = tok.tokens.index(bpe.NEWLINE)
    stats: dict[str, object] = {
        "args": vars(args),
        "vocab": len(tok),
        "merges": len(tok.merges),
        "morph_words_by_morphemes": dict(sorted(seg_stats.items())),
    }
    for s, (ws, idx, zz) in split.items():
        enc = [tok.encode_word(w) for w in ws]
        lens = np.array([len(e) for e in enc], np.int64)
        n_tok = np.where(idx >= 0, lens[np.maximum(idx, 0)], 1)
        word_off = np.concatenate([[0], np.cumsum(n_tok)])
        ids = np.empty(int(word_off[-1]), np.int32)
        for i, t in enumerate(idx.tolist()):
            a = word_off[i]
            if t < 0:
                ids[a] = newline
            else:
                ids[a : a + len(enc[t])] = enc[t]
        nchar = tok_chars[ids].copy()
        # The first word of a document has no space before it in the text.
        doc_start = np.concatenate([[0], np.flatnonzero(idx < 0)[:-1] + 1])
        nchar[word_off[doc_start]] -= 1
        text_chars = int(zz["n_chars"])
        assert int(nchar.sum()) == text_chars, (int(nchar.sum()), text_chars)
        np.savez(out / f"{s}.npz", ids=ids, nchar=nchar, word_off=word_off,
                 n_chars=np.array(text_chars))  # fmt: skip
        n_words = int((idx >= 0).sum())
        stats[s] = {
            "tokens": len(ids),
            "words": n_words,
            "chars": text_chars,
            "tokens_per_word": round((len(ids) - (len(idx) - n_words)) / n_words, 4),
            "chars_per_token": round(text_chars / len(ids), 4),
            "byte_tokens": int(sum(bpe.is_byte_symbol(tok.tokens[i]) for i in np.unique(ids))),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
