"""Where does the char model beat the slot model on held-out root–pattern pairs?

Each MORPH word is prefix + stem + suffix, the stem being the pattern with its digits
replaced by the root's letters. Every character of the word gets a role:

    prefix | root letter | pattern letter | pattern mark (diacritic in the stem) | suffix
    | boundary (the space or newline after the word)

The char model's per-character cost is summed by role. The slot model's canonical cost is
split by part (route, prefix, pattern, root, suffix); its natural counterparts are
route ↔ boundary, prefix ↔ prefix, root ↔ root letters, pattern ↔ pattern letters + marks,
suffix ↔ suffix. All numbers are bits per character of the group's text, so each row sums
to the group's total.

Usage:
    uv run --extra train python scripts/eval_roles.py --slot e6_gru_s0 e12_gru_split_s0 \
        --char e6_char_s0 --out reports/m1/e16_roles.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from arllm.tokenizer.slots import Route
from compare_m1 import is_char_start, load, per_position
from eval_heldout import data_dir
from train_m1 import CharData, SlotData

MARKS = {chr(c) for c in range(0x064B, 0x0653)} | {"ٰ"}
ROLES = ("prefix", "root", "pattern letter", "pattern mark", "suffix", "boundary")
PARTS = ("prefix", "root", "pattern", "suffix", "route")


def roles_of(prefix: str, pattern: str, root: str, suffix: str) -> tuple[str, list[int]]:
    """The word and the role index of each of its characters."""
    word, roles = prefix, [0] * len(prefix)
    for ch in pattern:
        if ch.isdigit():
            word += root[int(ch) - 1]
            roles.append(1)
        else:
            word += ch
            roles.append(3 if ch in MARKS else 2)
    return word + suffix, roles + [4] * len(suffix)


def char_costs(name: str, n_text: int) -> np.ndarray:
    """Per text character: char-model NLL in nats (NaN if unscored)."""
    d = data_dir(name)
    vocab = json.loads((d / "stats.json").read_text(encoding="utf-8"))["vocab"]
    cval = CharData(d / "val.npz")
    model, a = load(name, vocab)
    nll = per_position(model, cval, int(a["char_ctx"]), 16)["nll"]
    del model
    owner = np.cumsum(is_char_start(cval.ids)) - 1
    out = np.bincount(owner, weights=np.nan_to_num(nll), minlength=n_text)
    bad = np.bincount(owner, weights=np.isnan(nll).astype(float), minlength=n_text)
    out[bad > 0] = np.nan
    return out[:n_text]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/interim/slots_e6")
    ap.add_argument("--slot", nargs="+", default=[])
    ap.add_argument("--char", nargs="+", default=[])
    ap.add_argument("--out", default="reports/m1/e16_roles.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    split = Path(args.split)
    voc = json.loads((split / "vocab.json").read_text(encoding="utf-8"))
    z = np.load(split / "val.npz")
    sval = SlotData(split / "val.npz")
    c = sval.cols
    held = z["heldout"].astype(bool)
    morph = c["route"] == Route.MORPH
    groups = {
        "held-out pairs": morph & held,
        "other MORPH, not in memory": morph & ~held & (c["memory"] < 0),
    }
    ends = np.cumsum(sval.nchar)
    n_text = int(ends[-1])
    chars = voc["chars"]

    # Role of every text character of the MORPH words (−1 elsewhere); boundary = role 5.
    role = np.full(n_text, -1, np.int8)
    snd, off = z["sound"], z["sound_off"]
    mism = 0
    for i in np.where(groups["held-out pairs"] | groups["other MORPH, not in memory"])[0]:
        word, rl = roles_of(
            voc["prefix"][c["prefix"][i]], voc["pattern"][c["pattern"][i]],
            voc["root"][c["root"][i]], voc["suffix"][c["suffix"][i]],
        )  # fmt: skip
        ids = snd[off[i] : off[i + 1] - 1]
        if len(ids) != len(word) or "".join(chars[k - 258] for k in ids) != word:
            mism += 1
            continue
        start = ends[i] - sval.nchar[i]
        role[start : start + len(word)] = rl
        role[start + len(word) : ends[i]] = 5
    word_of = np.searchsorted(ends, np.arange(n_text), side="right")

    ln2 = math.log(2)
    md = [
        "# E16: held-out pairs, cost by character role (val)",
        "",
        "Bits per character of each group's text; each row sums to the group total. Slot "
        "models: canonical derivation only (route, prefix, root, pattern, suffix).",
        "",
    ]
    # Character share of each role.
    md += ["| Group | Words | Chars | " + " | ".join(ROLES) + " |", "|" + "---|" * (len(ROLES) + 3)]
    for g, m in groups.items():
        inc = m[word_of] & (role >= 0)
        n = int(inc.sum())
        shares = [f"{(role[inc] == k).sum() / n:.2f}" for k in range(len(ROLES))]
        md.append(f"| {g} | {int(m.sum()):,} | {n:,} | " + " | ".join(shares) + " |")
    md += ["", f"({mism} words skipped: split does not spell the word.)", ""]

    char_cost = {name: char_costs(name, n_text) for name in args.char}
    slot_cost = {}
    for name in args.slot:
        d = data_dir(name)
        vocab = json.loads((d / "stats.json").read_text(encoding="utf-8"))["vocab"]
        model, a = load(name, vocab)
        pp = per_position(model, SlotData(d / "val.npz"), int(a["slot_ctx"]), 32)
        del model
        slot_cost[name] = np.stack([pp[p] for p in PARTS], 1)

    for g, m in groups.items():
        ok = m.copy()
        for v in slot_cost.values():
            ok &= np.isfinite(v).all(1)
        inc = ok[word_of] & (role >= 0)
        for v in char_cost.values():
            bad = np.zeros(len(ok), bool)
            bad[word_of[inc & ~np.isfinite(v)]] = True
            ok &= ~bad
        inc = ok[word_of] & (role >= 0)
        n = int(inc.sum())
        md += [f"## {g} ({int(ok.sum()):,} words, {n:,} chars)", ""]
        md += ["| Model | " + " | ".join(ROLES) + " | total |", "|" + "---|" * (len(ROLES) + 2)]
        for name, v in char_cost.items():
            cells = [v[inc & (role == k)].sum() / n / ln2 for k in range(len(ROLES))]
            md.append(f"| char `{name}` | " + " | ".join(f"{x:.3f}" for x in cells)
                      + f" | {sum(cells):.3f} |")  # fmt: skip
        md += ["", "| Model | " + " | ".join(PARTS) + " | total |", "|" + "---|" * (len(PARTS) + 2)]
        for name, v in slot_cost.items():
            cells = v[ok].sum(0) / n / ln2
            md.append(f"| slot `{name}` | " + " | ".join(f"{x:.3f}" for x in cells)
                      + f" | {cells.sum():.3f} |")  # fmt: skip
        md.append("")
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
