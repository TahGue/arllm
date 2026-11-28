"""Turn Tashkeela train/val text into word-slot arrays for the M1 slot LM.

Usage:
    uv run --extra morph --extra train python scripts/build_slots.py [--train-words 20000000]

Steps:
1. Read train and val documents (configs/splits/tashkeela_v0.3.json), normalize, tokenize.
2. Root of every distinct undiacritized word with the accepted analyzer (ADR-001: AlKhalil
   candidates + CAMeL features + chooser trained on all QAC). CAMeL's MLE disambiguator does
   not use context, so the analysis is a function of the word and is cached per word in
   data/interim/slots/token_roots.json.
3. Split each diacritized word around its root (arllm.tokenizer.slots), build vocabularies
   from train counts, assign a route per word (MORPH / MEMORY / SOUND).
4. Write numpy arrays for the slot LM and a character stream of the same text for the char
   baseline. Both are scored on the same text form: tokens joined by single spaces, one
   newline per document.

Everything written contains or is derived from Tashkeela text and stays in data/interim/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from arllm.data import tashkeela
from arllm.normalize import normalize, strip_tashkeel
from arllm.tokenizer.slots import Route, split, tokenize

INTERIM = Path("data/interim")
OUT = INTERIM / "slots"
PAD, EOW, BYTE0 = 0, 1, 2
CHAR0 = BYTE0 + 256


def is_arabic_word(tok: str) -> bool:
    return len(tok) > 1 or "ء" <= tok <= "ۓ"


def read_split(doc_ids: list[str], cap: int, total: int) -> list[list[str]]:
    docs = {d.doc_id: d for d in tashkeela.documents()}
    out: list[list[str]] = []
    n = 0
    for doc_id in doc_ids:
        toks: list[str] = []
        for line in docs[doc_id].lines():
            toks.extend(tokenize(normalize(line)))
            if len(toks) >= cap:
                break
        toks = toks[:cap]
        out.append(toks)
        n += len(toks)
        if n >= total:
            break
    return out


def analyze_roots(bare: list[str]) -> dict[str, str]:
    """Root per undiacritized word ("" = no root), cached across runs."""
    cache_path = OUT / "token_roots.json"
    cache: dict[str, str] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )
    todo = [t for t in bare if t not in cache]
    print(f"roots: {len(bare):,} distinct words, {len(todo):,} to analyze", flush=True)
    if todo:
        from arllm.morph import alkhalil
        from arllm.morph.camel import CamelRunner
        from arllm.morph.chooser import Chooser

        records = [
            json.loads(x)
            for x in (INTERIM / "qac_analyses_words.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        alk_qac = json.loads((INTERIM / "qac_analyses_alkhalil.json").read_text(encoding="utf-8"))
        chooser = Chooser(use_token_memory=False).fit(records, alk_qac)
        del records, alk_qac
        camel = CamelRunner()
        t0 = time.time()
        step = 50_000
        for i in range(0, len(todo), step):
            chunk = todo[i : i + step]
            for tok, analyses in zip(chunk, alkhalil.analyze(chunk), strict=True):
                cw = camel.verse([tok])[0]
                rec = {"gold_root": "", "alk_token": tok, "camel": asdict(cw)}
                pick = chooser.choose(rec, analyses)
                cache[tok] = alkhalil.root_of(pick) if pick else ""
            done = min(i + step, len(todo))
            rate = done / (time.time() - t0)
            print(f"  {done:,}/{len(todo):,} ({rate:.0f} words/s)", flush=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def char_ids(text: str, table: dict[str, int]) -> list[int]:
    out: list[int] = []
    for ch in text:
        if ch in table:
            out.append(table[ch])
        else:
            out.extend(BYTE0 + b for b in ch.encode("utf-8"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-words", type=int, default=20_000_000)
    ap.add_argument("--doc-cap", type=int, default=1_000_000, help="max tokens per train doc")
    ap.add_argument("--val-doc-cap", type=int, default=30_000)
    ap.add_argument("--memory", type=int, default=30_000)
    ap.add_argument("--min-freq", type=int, default=5)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    OUT.mkdir(parents=True, exist_ok=True)

    split_cfg = json.loads(Path("configs/splits/tashkeela_v0.3.json").read_text(encoding="utf-8"))
    ids = {s: sorted(d for d, v in split_cfg["splits"].items() if v == s) for s in ("train", "val")}
    t0 = time.time()
    data = {
        "train": read_split(ids["train"], args.doc_cap, args.train_words),
        "val": read_split(ids["val"], args.val_doc_cap, 10**12),
    }
    for s, docs in data.items():
        print(f"{s}: {len(docs)} docs, {sum(map(len, docs)):,} tokens", flush=True)
    print(f"read in {time.time() - t0:.0f} s", flush=True)

    surfaces = sorted({t for docs in data.values() for d in docs for t in d})
    arabic = [w for w in surfaces if is_arabic_word(w)]
    roots = analyze_roots(sorted({strip_tashkeel(w) for w in arabic}))

    train_freq: Counter[str] = Counter(t for d in data["train"] for t in d)
    splits = {}
    for w in arabic:
        r = roots.get(strip_tashkeel(w), "")
        s = split(w, r) if r else None
        if s is not None:
            splits[w] = (r, s)

    part_counts: dict[str, Counter[str]] = {
        k: Counter() for k in ("root", "pattern", "prefix", "suffix")
    }
    for w, (r, s) in splits.items():
        f = train_freq.get(w, 0)
        for k, v in (
            ("root", r),
            ("pattern", s.pattern),
            ("prefix", s.prefix),
            ("suffix", s.suffix),
        ):
            part_counts[k][v] += f
    vocab = {
        k: {v: i for i, (v, n) in enumerate(c.most_common()) if n >= args.min_freq}
        for k, c in part_counts.items()
    }
    memory = {w: i for i, (w, _) in enumerate(train_freq.most_common(args.memory))}
    chars = sorted({ch for w in train_freq for ch in w} | {" ", "\n"})
    char_table = {ch: CHAR0 + i for i, ch in enumerate(chars)}

    def encode(w: str) -> tuple[int, int, int, int, int, int]:
        mem = memory.get(w, -1)
        if w in splits:
            r, s = splits[w]
            p = (vocab["root"].get(r), vocab["pattern"].get(s.pattern),
                 vocab["prefix"].get(s.prefix), vocab["suffix"].get(s.suffix))  # fmt: skip
            if None not in p:
                return (Route.MORPH, *p, mem)  # type: ignore[return-value]
        if mem >= 0:
            return (Route.MEMORY, -1, -1, -1, -1, mem)
        return (Route.SOUND, -1, -1, -1, -1, -1)

    codes = {w: encode(w) for w in surfaces}
    stats: dict[str, object] = {"args": vars(args), "vocab": {k: len(v) for k, v in vocab.items()}}
    stats["vocab"]["memory"] = len(memory)  # type: ignore[index]
    stats["vocab"]["chars"] = CHAR0 + len(chars)  # type: ignore[index]
    for s, docs in data.items():
        cols: list[list[int]] = [[] for _ in range(6)]
        sound: list[int] = []
        sound_off: list[int] = []
        text_ids: list[int] = []
        n_chars = 0
        route_n: Counter[int] = Counter()
        for d in docs:
            for w in d:
                c = codes[w]
                for col, v in zip(cols, c, strict=True):
                    col.append(v)
                route_n[c[0]] += 1
                sound_off.append(len(sound))
                sound.extend([*char_ids(w, char_table), EOW])
            for col, v in zip(cols, (Route.EOD, -1, -1, -1, -1, -1), strict=True):
                col.append(v)
            sound_off.append(len(sound))
            sound.append(EOW)
            text = " ".join(d) + "\n"
            text_ids.extend(char_ids(text, char_table))
            n_chars += len(text)
        sound_off.append(len(sound))
        np.savez(
            OUT / f"{s}.npz",
            route=np.array(cols[0], np.int8),
            root=np.array(cols[1], np.int32),
            pattern=np.array(cols[2], np.int32),
            prefix=np.array(cols[3], np.int32),
            suffix=np.array(cols[4], np.int32),
            memory=np.array(cols[5], np.int32),
            sound=np.array(sound, np.int16),
            sound_off=np.array(sound_off, np.int64),
            chars=np.array(text_ids, np.int16),
            n_chars=np.array(n_chars),
        )
        total = sum(route_n.values())
        stats[s] = {
            "docs": len(docs),
            "tokens": total,
            "chars": n_chars,
            "routes_%": {
                Route(k).name: round(100 * v / total, 2) for k, v in sorted(route_n.items())
            },
        }
    (OUT / "vocab.json").write_text(
        json.dumps({**{k: list(v) for k, v in vocab.items()}, "memory": list(memory),
                    "chars": chars}, ensure_ascii=False),
        encoding="utf-8",
    )  # fmt: skip
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
