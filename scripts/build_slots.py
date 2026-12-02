"""Turn Tashkeela train/val text into word-slot arrays for the M1 slot LM.

Usage:
    uv run --extra morph --extra train python scripts/build_slots.py [--train-words 20000000]

Steps:
1. Read train and val documents (configs/splits/tashkeela_v0.3.json), normalize, tokenize.
2. Root of every distinct word with the accepted analyzer (ADR-001: AlKhalil candidates +
   CAMeL features + chooser trained on all QAC). AlKhalil and CAMeL see the undiacritized
   word; the word's own diacritics then rule out the AlKhalil analyses they contradict.
   CAMeL's MLE disambiguator does not use context, so the analysis is a function of the
   written word and is cached per word in data/interim/slots/word_roots.json. (Up to E37 the
   root was a function of the undiacritized word, cached in token_roots.json.)
3. Split each diacritized word around its root (arllm.tokenizer.slots), build vocabularies
   from train counts, assign a route per word (MORPH / MEMORY / SOUND).
4. Write numpy arrays for the slot LM and a character stream of the same text for the char
   baseline. Both are scored on the same text form: tokens joined by single spaces, one
   newline per document.

With --holdout F (E6, structural generalization): a fraction F of eligible root–pattern
pairs is removed from the train text (every word built on the pair, with any affixes), while
each root and each pattern stays in train through other words. Eligible pairs occur in val,
have 20–2000 train tokens, a root with at least 50 train tokens in other patterns and a
pattern with at least 20 other roots. Val keeps its words and flags them in ``heldout``.
Write such a split to its own --out folder.

With --devpairs F as well (E9, deleted interpolation): a further fraction F of eligible pairs,
disjoint from the held-out ones, stays in the train text but is flagged ``devpair`` in train
and val. The slot LM can then train a back-off weight on those words without letting the
pattern-conditioned root head learn them, so the weight sees what an unseen pair looks like.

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
from typing import Any

import numpy as np

from arllm.data import tashkeela
from arllm.normalize import normalize, strip_tashkeel
from arllm.tokenizer.slots import Route, split, tokenize

INTERIM = Path("data/interim")
OUT = INTERIM / "slots"  # --out replaces it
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


def analyze_roots(words: list[str]) -> dict[str, str]:
    """Root per word as written ("" = no root), cached across runs.

    AlKhalil and CAMeL see the undiacritized word; the chooser then scores only the AlKhalil
    analyses that the word's own diacritics allow. The cache is keyed by the written word.
    """
    from arllm.morph.chooser import FIXED_ROOTS

    cache_path = OUT / "word_roots.json"
    cache: dict[str, str] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )
    by_bare: dict[str, list[str]] = {}
    for w in words:
        if w not in cache:
            by_bare.setdefault(strip_tashkeel(w), []).append(w)
    todo = sorted(by_bare)
    n_words = sum(map(len, by_bare.values()))
    print(
        f"roots: {len(words):,} distinct words, {n_words:,} to analyze "
        f"({len(todo):,} undiacritized forms)",
        flush=True,
    )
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
                memo: dict[tuple[int, ...], str] = {}  # same surviving analyses, same root
                for w in by_bare[tok]:
                    kept = alkhalil.filter_by_diacritics(w, analyses)
                    key = tuple(id(a) for a in kept)
                    if key not in memo:
                        memo[key] = chooser.choose_root(rec, kept)
                    cache[w] = memo[key]
            done = min(i + step, len(todo))
            rate = done / (time.time() - t0)
            print(f"  {done:,}/{len(todo):,} ({rate:.0f} forms/s)", flush=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    for w in words:  # words cached before a FIXED_ROOTS entry was added
        fixed = FIXED_ROOTS.get(strip_tashkeel(w))
        if fixed is not None:
            cache[w] = fixed
    return cache


def pick_holdout(
    splits: dict[str, tuple[str, Any]],
    train_freq: Counter[str],
    val_docs: list[list[str]],
    frac: float,
    seed: int,
    dev_frac: float = 0.0,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Held-out and dev root–pattern pairs (see the module docstring for eligibility)."""
    pair_n: Counter[tuple[str, str]] = Counter()
    for w, (r, s) in splits.items():
        if train_freq.get(w, 0):
            pair_n[(r, s.pattern)] += train_freq[w]
    root_n: Counter[str] = Counter()
    pat_roots: Counter[str] = Counter()
    for (r, p), n in pair_n.items():
        root_n[r] += n
        pat_roots[p] += 1
    in_val = {(splits[t][0], splits[t][1].pattern) for d in val_docs for t in d if t in splits}
    eligible = sorted(
        (r, p)
        for (r, p), n in pair_n.items()
        if (r, p) in in_val and 20 <= n <= 2000 and root_n[r] - n >= 50 and pat_roots[p] - 1 >= 20
    )
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(eligible), size=round(frac * len(eligible)), replace=False)
    print(f"holdout: {len(eligible):,} eligible pairs", flush=True)
    rest = np.setdiff1d(np.arange(len(eligible)), pick)
    dev = rng.choice(rest, size=round(dev_frac * len(eligible)), replace=False)
    return {eligible[i] for i in pick}, {eligible[i] for i in dev}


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
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--holdout", type=float, default=0.0, help="fraction of eligible pairs")
    ap.add_argument("--holdout-seed", type=int, default=0)
    ap.add_argument("--devpairs", type=float, default=0.0, help="fraction of eligible pairs")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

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
    roots = analyze_roots(arabic)

    train_freq: Counter[str] = Counter(t for d in data["train"] for t in d)
    splits = {}
    for w in arabic:
        r = roots.get(w, "")
        s = split(w, r) if r else None
        if s is not None:
            splits[w] = (r, s)

    held: set[tuple[str, str]] = set()
    dev: set[tuple[str, str]] = set()
    holdout_stats: dict[str, object] = {}
    if args.holdout > 0:
        held, dev = pick_holdout(
            splits, train_freq, data["val"], args.holdout, args.holdout_seed, args.devpairs
        )
        before = sum(map(len, data["train"]))
        data["train"] = [
            [t for t in d if t not in splits or (splits[t][0], splits[t][1].pattern) not in held]
            for d in data["train"]
        ]
        removed = before - sum(map(len, data["train"]))
        train_freq = Counter(t for d in data["train"] for t in d)
        holdout_stats = {"pairs": len(held), "train_tokens_removed": removed, "dev_pairs": len(dev)}
        print(f"holdout: {len(held):,} pairs, {removed:,} train tokens removed", flush=True)
        (out / "heldout_pairs.json").write_text(
            json.dumps(sorted(held), ensure_ascii=False), encoding="utf-8"
        )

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
    if held:
        stats["holdout"] = holdout_stats
    stats["vocab"]["memory"] = len(memory)  # type: ignore[index]
    stats["vocab"]["chars"] = CHAR0 + len(chars)  # type: ignore[index]
    for s, docs in data.items():
        cols: list[list[int]] = [[] for _ in range(6)]
        sound: list[int] = []
        sound_off: list[int] = []
        text_ids: list[int] = []
        n_chars = 0
        route_n: Counter[int] = Counter()
        heldout: list[int] = []
        devpair: list[int] = []
        for d in docs:
            for w in d:
                c = codes[w]
                pair = (splits[w][0], splits[w][1].pattern) if w in splits else None
                heldout.append(int(pair in held))
                devpair.append(int(pair in dev and c[0] == Route.MORPH))
                for col, v in zip(cols, c, strict=True):
                    col.append(v)
                route_n[c[0]] += 1
                sound_off.append(len(sound))
                sound.extend([*char_ids(w, char_table), EOW])
            for col, v in zip(cols, (Route.EOD, -1, -1, -1, -1, -1), strict=True):
                col.append(v)
            heldout.append(0)
            devpair.append(0)
            sound_off.append(len(sound))
            sound.append(EOW)
            text = " ".join(d) + "\n"
            text_ids.extend(char_ids(text, char_table))
            n_chars += len(text)
        sound_off.append(len(sound))
        np.savez(
            out / f"{s}.npz",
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
            heldout=np.array(heldout, np.int8),
            devpair=np.array(devpair, np.int8),
        )
        total = sum(route_n.values())
        stats[s] = {
            "heldout_words": int(sum(heldout)),
            "devpair_words": int(sum(devpair)),
            "docs": len(docs),
            "tokens": total,
            "chars": n_chars,
            "routes_%": {
                Route(k).name: round(100 * v / total, 2) for k, v in sorted(route_n.items())
            },
        }
    (out / "vocab.json").write_text(
        json.dumps({**{k: list(v) for k, v in vocab.items()}, "memory": list(memory),
                    "chars": chars}, ensure_ascii=False),
        encoding="utf-8",
    )  # fmt: skip
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
