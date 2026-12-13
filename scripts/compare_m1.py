"""Where does each M1 model win? Per-word val loss of slot LMs vs char baselines.

Usage (after scripts/train_m1.py runs):
    uv run --extra train python scripts/compare_m1.py --slot m1_slot_s0 [e1_root_s0 ...] \
        [--char m1_char_s0 m1_char768_s0]

Each character's loss under a char model is charged to the word slot that owns it (a word
owns its trailing space or newline), so all models get a loss per word on the same text.
Words are grouped by the route the slot model uses:

- MORPH, frequent: rooted word that is also in the 30k word memory;
- MORPH, rare: rooted word outside the memory (where morphology should help most);
- MEMORY: function words, punctuation, irregular frequent forms;
- SOUND: everything else, spelled out;
- EOD: end-of-document slots (their newline is charged to the last word).

MORPH words are also split by what training saw (structural generalization vs memorization):

- pair unseen: the root and the pattern each occur in train, but never together;
- root unseen: the root never occurs in train;
- pair seen, word unseen: the stem occurs in train, but not with these affixes;
- word seen, not in memory / in memory.

Several slot models can be compared (e.g. chain orders); each gets a per-component table.
A train-slice score per model shows the train/val gap, measured the same way as val.

Writes reports/m1/compare.md by default (numbers only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from arllm.model.backbone import BackboneConfig
from arllm.model.slot_lm import CharLM, SlotLM, SlotVocab
from arllm.tokenizer.slots import Route

sys.path.insert(0, str(Path(__file__).parent))
from train_m1 import BYTE0, CHAR0, DATA, CharData, SlotData, pattern_chars, radicals, suffix_chars

RUNS = Path("data/interim/runs")
COMPS = ("route", "root", "pattern", "prefix", "suffix")


def token_ctx(a: dict[str, object]) -> tuple[int, int]:
    """Context in tokens and vocabulary size of a subword run, as train_m1.py set them."""
    ts = json.loads((Path(str(a["tokens"])) / "stats.json").read_text(encoding="utf-8"))
    per_token = ts["train"]["chars"] / ts["train"]["tokens"]
    t = int(a["token_ctx"]) or round(int(a["char_ctx"]) / per_token)  # type: ignore[call-overload]
    return t, int(ts["vocab"])


def load(name: str, vocab: dict[str, int]) -> tuple[torch.nn.Module, dict[str, object]]:
    ck = torch.load(RUNS / name / "model.pt", map_location="cuda", weights_only=False)
    a = ck["args"]
    t = a["slot_ctx"] if a["model"] == "slot" else a["char_ctx"]
    if a["model"] == "bpe":
        t, n_tokens = token_ctx(a)
    cfg = BackboneConfig(
        a["d_model"], a["layers"], a["d_model"] // 64, max_len=t,
        qk_norm=a.get("qk_norm", False), softcap=a.get("softcap", 0.0),
    )  # fmt: skip
    if a["model"] == "slot":
        v = vocab
        model: torch.nn.Module = SlotLM(
            SlotVocab(v["root"], v["pattern"], v["prefix"], v["suffix"], v["memory"], v["chars"]),
            cfg,
            order=a.get("order", "pattern_root"),
            letters=a.get("letters", "sound"),
            n_buckets=a.get("n_buckets", 32768),
            marginal=a.get("marginal", False),
            canon_aux=a.get("canon_aux", 0.0),
            speller=a.get("speller", "gru"),
            sp_layers=a.get("sp_layers", 3),
            d_speller=a.get("d_speller", 256),
            root_head=a.get("root_head", "id"),
            root_radicals=radicals(Path(a.get("data", str(DATA))))
            if a.get("root_head", "id") != "id"
            else None,
            pattern_head=a.get("pattern_head", "id"),
            pattern_chars=pattern_chars(Path(a.get("data", str(DATA))))
            if a.get("pattern_head", "id") != "id"
            else None,
            root_mlp=a.get("root_mlp", False),
            compose=a.get("compose", "add"),
            compose_out=a.get("compose_out", "add"),
            out_drop=a.get("out_drop", 0.0),
            suffix_head=a.get("suffix_head", "id"),
            suffix_chars=suffix_chars(Path(a.get("data", str(DATA))))
            if a.get("suffix_head", "id") != "id"
            else None,
            spell_only=a.get("spell_only", False),
            inputs=a.get("inputs", "ids"),
            no_morph=a.get("no_morph", False),
        )
    else:
        model = CharLM(n_tokens if a["model"] == "bpe" else vocab["chars"], cfg)
    # Checkpoints before the chain-order flag named the second head's norm "norm_root".
    state = {k.replace("norm_root.", "norm_second."): v for k, v in ck["model"].items()}
    model.load_state_dict(state)
    return model.cuda().eval(), a


@torch.no_grad()
def sample_bpc(
    model: torch.nn.Module, data: SlotData | CharData, t: int, bs: int, n: int = 1024
) -> float:
    """BPC on n random windows of a data file (eval mode, same scoring as val)."""
    starts = np.random.default_rng(0).integers(0, data.n - t - 1, n)
    nll = chars = 0.0
    for i in range(0, n, bs):
        b = data.window(starts[i : i + bs], t)
        if isinstance(b, dict):
            chars += float(b.pop("nchar")[:, 1:].sum())
            b = {k: v.cuda() for k, v in b.items()}
        else:
            chars += float(is_char_start(b[:, 1:].numpy()).sum())
            b = b.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll += float(model(b)["nll"])
    return nll / chars / math.log(2)


@torch.no_grad()
def per_position(
    model: torch.nn.Module, data: SlotData | CharData, t: int, bs: int
) -> dict[str, np.ndarray]:
    """NLL (nats) of every target position, total ("nll") and per component; NaN if unscored."""
    out: dict[str, np.ndarray] = {}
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
            res = model(b, per_slot=True)
        idx = (starts[:, None] + 1 + np.arange(t)[None, :]).reshape(-1)
        for k, v in res.items():
            if k.startswith("per_"):
                name = "nll" if k == "per_slot" else k[4:]
                arr = out.setdefault(name, np.full(data.n, np.nan))
                arr[idx] = v.float().cpu().numpy()
    return out


def is_char_start(ids: np.ndarray) -> np.ndarray:
    """True for ids that start a character (not a UTF-8 continuation byte)."""
    out: np.ndarray = (ids >= CHAR0) | (
        (ids >= BYTE0) & (ids < BYTE0 + 256) & (((ids - BYTE0) & 0xC0) != 0x80)
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", nargs="+", default=["m1_slot_s0"])
    ap.add_argument("--char", nargs="+", default=["m1_char_s0"])
    ap.add_argument("--out", default="reports/m1/compare.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    vocab = json.loads((DATA / "stats.json").read_text(encoding="utf-8"))["vocab"]
    sval, cval = SlotData(DATA / "val.npz"), CharData(DATA / "val.npz")
    ln2 = math.log(2)

    # ---- what training saw -------------------------------------------------------------
    def keys(c: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
        m = c["route"] == Route.MORPH
        pair = c["root"] * vocab["pattern"] + c["pattern"]
        word = (pair * vocab["prefix"] + c["prefix"]) * vocab["suffix"] + c["suffix"]
        return m, c["root"], pair, word

    strain = SlotData(DATA / "train.npz")  # full train set; freed before the char models
    tm, troot, tpair, tword = keys(strain.cols)
    morph, vroot, vpair, vword = keys(sval.cols)
    root_seen = np.isin(vroot, np.unique(troot[tm]))
    pat_seen = np.isin(sval.cols["pattern"], np.unique(tpair[tm] % vocab["pattern"]))
    pair_seen = np.isin(vpair, np.unique(tpair[tm]))
    word_seen = np.isin(vword, np.unique(tword[tm]))
    del tm, troot, tpair, tword

    # ---- slot models -------------------------------------------------------------------
    route = sval.cols["route"]
    eod = np.where(route == Route.EOD)[0]
    slot_word: dict[str, np.ndarray] = {}
    slot_parts: dict[str, dict[str, np.ndarray]] = {}
    train_bpc: dict[str, float] = {}
    for name in args.slot:
        model, sa = load(name, vocab)
        t = int(sa["slot_ctx"])  # type: ignore[call-overload]
        res = per_position(model, sval, t, 64)
        train_bpc[name] = sample_bpc(model, strain, t, 64)
        del model
        # EOD cost belongs to the document's newline; charge it to the doc's last word.
        for arr in res.values():
            arr[eod - 1] += np.nan_to_num(arr[eod])
            arr[eod] = np.nan
        slot_word[name] = res.pop("nll")
        slot_parts[name] = res

    # ---- char models -------------------------------------------------------------------
    starts_char = is_char_start(cval.ids)
    char_index = np.cumsum(starts_char) - 1
    bounds = np.cumsum(sval.nchar)
    owner = np.searchsorted(bounds, char_index, side="right")
    # EOD slots own no characters; the newline before them belongs to the doc's last word.
    assert int(bounds[-1]) == int(starts_char.sum()), "slot and char streams disagree"
    del strain
    ctrain = CharData(DATA / "train.npz")
    char_word: dict[str, np.ndarray] = {}
    for name in args.char:
        model, ca = load(name, vocab)
        t = int(ca["char_ctx"])  # type: ignore[call-overload]
        nll = per_position(model, cval, t, 16)["nll"]
        train_bpc[name] = sample_bpc(model, ctrain, t, 16, n=256)
        del model
        ok = ~np.isnan(nll)
        acc = np.zeros(sval.n)
        cnt = np.zeros(sval.n)
        np.add.at(acc, owner[ok], nll[ok])
        np.add.at(cnt, owner[ok], 1)
        acc[cnt == 0] = np.nan
        # A slot is comparable only if all its ids were scored.
        ids_per_slot = np.bincount(owner, minlength=sval.n)
        acc[cnt != ids_per_slot] = np.nan
        char_word[name] = acc

    # ---- tables ------------------------------------------------------------------------
    valid = route != Route.EOD
    for v in (*slot_word.values(), *char_word.values()):
        valid &= ~np.isnan(v)
    in_mem = sval.cols["memory"] >= 0
    groups = {
        "MORPH, frequent (in memory)": morph & in_mem,
        "MORPH, rare (not in memory)": morph & ~in_mem,
        "MEMORY": route == Route.MEMORY,
        "SOUND": route == Route.SOUND,
    }
    seen_groups = {
        "pair unseen (root and pattern seen)": morph & ~pair_seen & root_seen & pat_seen,
        "root unseen": morph & ~root_seen,
        "pair seen, word unseen": morph & pair_seen & ~word_seen,
        "word seen, not in memory": morph & word_seen & ~in_mem,
        "word seen, in memory": morph & word_seen & in_mem,
    }
    total_chars = sval.nchar[valid].sum()
    models = {**{f"slot `{n}`": v for n, v in slot_word.items()},
              **{f"char `{n}`": v for n, v in char_word.items()}}  # fmt: skip

    def table(gs: dict[str, np.ndarray], first: str) -> list[str]:
        head = [first, "Words", "Chars", *models]
        rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for g, mask in gs.items():
            m = mask & valid
            chars = max(int(sval.nchar[m].sum()), 1)
            row = [g, f"{int(m.sum()):,}", f"{100 * chars / total_chars:.1f}%"]
            row += [f"{v[m].sum() / chars / ln2:.3f}" for v in models.values()]
            rows.append("| " + " | ".join(row) + " |")
        return rows

    md = [
        "# M1 per-word comparison (val)",
        "",
        "Bits per character within each group; the same words and characters for every model. "
        f"{int(valid.sum()):,} words scored by all models.",
        "",
        *table({"all words": valid, **groups}, "Group"),
        "",
        "## MORPH words by what training saw",
        "",
        "A pair is a root–pattern combination; a word is pair + prefix + suffix.",
        "",
        *table(seen_groups, "MORPH group"),
        "",
        "## Train/val gap (eval mode, same scoring)",
        "",
        "Train: random windows from the whole train file (1,024 slot / 256 char windows). "
        "Val: all scored words.",
        "",
        "| Model | Train BPC | Val BPC | Gap |",
        "|---|---|---|---|",
    ]
    for label, v in models.items():
        name = label.split("`")[1]
        val_bpc = v[valid].sum() / total_chars / ln2
        gap = val_bpc - train_bpc[name]
        md.append(f"| {label} | {train_bpc[name]:.3f} | {val_bpc:.3f} | {gap:.3f} |")
    for name, parts in slot_parts.items():
        md += [
            "",
            f"## Components of slot `{name}` (MORPH words, bits per char)",
            "",
            "| MORPH group | " + " | ".join(COMPS) + " |",
            "|" + "---|" * (len(COMPS) + 1),
        ]
        for g, mask in {"all MORPH": morph, **seen_groups}.items():
            m = mask & valid
            chars = max(int(sval.nchar[m].sum()), 1)
            cells = [f"{np.nan_to_num(parts[c][m]).sum() / chars / ln2:.3f}" for c in COMPS]
            md.append(f"| {g} | " + " | ".join(cells) + " |")
    md.append("")
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
