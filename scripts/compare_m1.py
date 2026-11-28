"""Where does each M1 model win? Per-word val loss of the slot LM vs char baselines.

Usage (after scripts/train_m1.py runs):
    uv run --extra train python scripts/compare_m1.py [--char m1_char_s0 m1_char768_s0]

Each character's loss under a char model is charged to the word slot that owns it (a word
owns its trailing space or newline), so both models get a loss per word on the same text.
Words are grouped by the route the slot model uses:

- MORPH, frequent: rooted word that is also in the 30k word memory;
- MORPH, rare: rooted word outside the memory (where morphology should help most);
- MEMORY: function words, punctuation, irregular frequent forms;
- SOUND: everything else, spelled out;
- EOD: end-of-document slots (their newline is charged to the last word).

Writes reports/m1/compare.md (numbers only).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from arllm.model.backbone import BackboneConfig
from arllm.model.slot_lm import CharLM, SlotLM, SlotVocab
from arllm.tokenizer.slots import Route

sys.path.insert(0, str(Path(__file__).parent))
from train_m1 import BYTE0, CHAR0, DATA, CharData, SlotData

RUNS = Path("data/interim/runs")


def load(name: str, vocab: dict[str, int]) -> tuple[torch.nn.Module, dict[str, object]]:
    ck = torch.load(RUNS / name / "model.pt", map_location="cuda", weights_only=False)
    a = ck["args"]
    t = a["slot_ctx"] if a["model"] == "slot" else a["char_ctx"]
    cfg = BackboneConfig(a["d_model"], a["layers"], a["d_model"] // 64, max_len=t)
    if a["model"] == "slot":
        v = vocab
        model: torch.nn.Module = SlotLM(
            SlotVocab(v["root"], v["pattern"], v["prefix"], v["suffix"], v["memory"], v["chars"]),
            cfg,
        )
    else:
        model = CharLM(vocab["chars"], cfg)
    model.load_state_dict(ck["model"])
    return model.cuda().eval(), a


@torch.no_grad()
def per_position(model: torch.nn.Module, data: SlotData | CharData, t: int, bs: int) -> np.ndarray:
    """NLL (nats) of every target position; NaN where not scored."""
    out = np.full(data.n, np.nan)
    starts_all = np.arange(0, data.n - t - 1, t)
    for i in range(0, len(starts_all), bs):
        starts = starts_all[i : i + bs]
        b = data.window(starts, t)
        if isinstance(b, dict):
            b.pop("nchar")
            b = {k: v.cuda() for k, v in b.items()}
        else:
            b = b.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            per = model(b, per_slot=True)["per_slot"].float().cpu().numpy()
        idx = (starts[:, None] + 1 + np.arange(t)[None, :]).reshape(-1)
        out[idx] = per
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", default="m1_slot_s0")
    ap.add_argument("--char", nargs="+", default=["m1_char_s0"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    import json

    vocab = json.loads((DATA / "stats.json").read_text(encoding="utf-8"))["vocab"]
    sval, cval = SlotData(DATA / "val.npz"), CharData(DATA / "val.npz")
    slot_model, sa = load(args.slot, vocab)
    slot_nll = per_position(slot_model, sval, int(sa["slot_ctx"]), 64)  # type: ignore[call-overload]
    del slot_model

    # Owner slot of every char-stream id.
    ids = cval.ids
    starts_char = (ids >= CHAR0) | (
        (ids >= BYTE0) & (ids < BYTE0 + 256) & (((ids - BYTE0) & 0xC0) != 0x80)
    )
    char_index = np.cumsum(starts_char) - 1
    bounds = np.cumsum(sval.nchar)
    owner = np.searchsorted(bounds, char_index, side="right")
    # EOD slots own no characters; the newline before them belongs to the doc's last word.
    assert int(bounds[-1]) == int(starts_char.sum()), "slot and char streams disagree"

    route = sval.cols["route"]
    in_mem = sval.cols["memory"] >= 0
    groups = {
        "MORPH, frequent (in memory)": (route == Route.MORPH) & in_mem,
        "MORPH, rare (not in memory)": (route == Route.MORPH) & ~in_mem,
        "MEMORY": route == Route.MEMORY,
        "SOUND": route == Route.SOUND,
    }
    char_per_slot: dict[str, np.ndarray] = {}
    for name in args.char:
        model, ca = load(name, vocab)
        nll = per_position(model, cval, int(ca["char_ctx"]), 16)  # type: ignore[call-overload]
        del model
        ok = ~np.isnan(nll)
        acc = np.zeros(sval.n)
        cnt = np.zeros(sval.n)
        np.add.at(acc, owner[ok], nll[ok])
        np.add.at(cnt, owner[ok], 1)
        acc[cnt == 0] = np.nan
        # A slot is comparable only if all its chars were scored.
        acc[cnt != sval.nchar] = np.nan
        char_per_slot[name] = acc
    # EOD cost belongs to the document's newline; add it to the slot model's last word.
    eod = np.where(route == Route.EOD)[0]
    slot_word = slot_nll.copy()
    slot_word[eod - 1] += np.nan_to_num(slot_word[eod])
    slot_word[eod] = np.nan

    valid = ~np.isnan(slot_word)
    for v in char_per_slot.values():
        valid &= ~np.isnan(v)
    ln2 = math.log(2)
    rows = []
    total_chars = sval.nchar[valid].sum()
    for g, mask in {"all words": route != Route.EOD, **groups}.items():
        m = mask & valid
        chars = sval.nchar[m].sum()
        row = [g, f"{100 * m.sum() / valid.sum():.1f}%", f"{100 * chars / total_chars:.1f}%"]
        row.append(f"{slot_word[m].sum() / chars / ln2:.3f}")
        for v in char_per_slot.values():
            row.append(f"{v[m].sum() / chars / ln2:.3f}")
        rows.append(row)
    wins: dict[str, list[str]] = defaultdict(list)
    for name, v in char_per_slot.items():
        for g, mask in groups.items():
            m = mask & valid
            wins[name].append(
                f"{g}: slot better on {100 * (slot_word[m] < v[m]).mean():.0f}% of words"
            )
    head = ["Group", "Words", "Chars", f"slot `{args.slot}`", *(f"char `{c}`" for c in args.char)]
    md = [
        "# M1 per-word comparison (val)",
        "",
        "Bits per character within each group; the same words and characters for every model. "
        f"{valid.sum():,} words scored by all models.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(r) + " |" for r in rows),
        "",
        *(f"- `{n}`: " + "; ".join(w) for n, w in wins.items()),
        "",
    ]
    Path("reports/m1/compare.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
