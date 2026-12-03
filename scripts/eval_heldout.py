"""E6: can root + pattern build words whose root–pattern pair training never saw?

Usage (after build_slots.py --out data/interim/slots_e6 --holdout 0.2 and train_m1.py runs):
    uv run --extra train python scripts/eval_heldout.py --split data/interim/slots_e6 \
        --slot e6_tf_marginal_s0 e5_tf_marginal_s0 --char e6_char_s0 r2_char_wd0.8_s0 \
        [--bpe e44_bpe32k_heldout_s0 e42_bpe32k_s0]

Each model is scored on its own training split's val arrays (the folder in its checkpoint
args); val text is the same in every split, so words line up by position. The held-out flag
comes from --split. Models trained on the full split saw the held-out pairs and are the
control: the rise from control to E6 model is the cost of never having seen the pair.

For slot models, the word's probability is split over its derivations: canonical (root +
pattern + affixes), via the word memory, and spelled by the letter decoder. Each route's own
bits per character on the held-out words say which one carries them.

Writes reports/m1/e6_heldout.md (numbers only).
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
from arllm.tokenizer.slots import Route
from compare_m1 import is_char_start, load
from train_m1 import DATA, CharData, SlotData, TokenData

COMPS = ("route", "pattern", "root", "prefix", "suffix", "memory", "sound")


def data_dir(name: str) -> Path:
    a = torch.load(Path("data/interim/runs") / name / "model.pt", map_location="cpu",
                   weights_only=False)["args"]  # fmt: skip
    return Path(a.get("data", str(DATA)))


@torch.no_grad()
def slot_scores(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Per val slot: -log p of each derivation (canonical, via memory, spelled), and the sum."""
    d = data_dir(name)
    vocab = json.loads((d / "stats.json").read_text(encoding="utf-8"))["vocab"]
    val = SlotData(d / "val.npz")
    model, a = load(name, vocab)
    t = int(a["slot_ctx"])
    routes = np.full((val.n, 3), np.inf)
    starts_all = np.arange(0, val.n - t - 1, t)
    for i in range(0, len(starts_all), 32):
        starts = starts_all[i : i + 32]
        b = val.window(starts, t)
        b.pop("nchar")
        b = {k: v.cuda() for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b, per_slot=True, alts=True)
            inp = {k: v[:, :-1] for k, v in b.items()}
            tgt = {k: v[:, 1:].reshape(-1, *v.shape[2:]) for k, v in b.items()}
            h = model.backbone(model.embed(inp)).reshape(-1, model.cfg.d_model)
            vm, vs = model.alt_logps(h, tgt)
        canon = sum(out[f"per_{c}"].float() for c in COMPS)
        lps = torch.stack([canon, -vm.float(), -vs.float()], 1).cpu().numpy()
        idx = (starts[:, None] + 1 + np.arange(t)[None, :]).reshape(-1)
        routes[idx] = lps
    del model
    # EOD slots cost only their route; charge it to the document's last word.
    eod = np.where(val.cols["route"] == Route.EOD)[0]
    eod = eod[np.isfinite(routes[eod, 0]) & np.isfinite(routes[eod - 1, 0])]
    routes[eod - 1] += routes[eod, :1]
    routes[eod] = np.nan
    total = -np.logaddexp.reduce(-routes, axis=1)
    return routes, total


@torch.no_grad()
def char_scores(name: str, sval: SlotData) -> np.ndarray:
    from compare_m1 import per_position

    d = data_dir(name)
    vocab = json.loads((d / "stats.json").read_text(encoding="utf-8"))["vocab"]
    cval = CharData(d / "val.npz")
    model, a = load(name, vocab)
    nll = per_position(model, cval, int(a["char_ctx"]), 16)["nll"]
    del model
    starts = is_char_start(cval.ids)
    owner = np.searchsorted(np.cumsum(sval.nchar), np.cumsum(starts) - 1, side="right")
    ok = ~np.isnan(nll)
    acc, cnt = np.zeros(sval.n), np.zeros(sval.n)
    np.add.at(acc, owner[ok], nll[ok])
    np.add.at(cnt, owner[ok], 1)
    acc[cnt != np.bincount(owner, minlength=sval.n)] = np.nan
    return acc


@torch.no_grad()
def bpe_scores(name: str, sval: SlotData) -> np.ndarray:
    """Per val slot: -log p of its tokens under a subword model (train_m1.py --model bpe).

    A word's first token carries the space before it, so the cost of ending a word falls on
    the next word here, and on the word itself under the char model.
    """
    from compare_m1 import per_position, token_ctx

    a = torch.load(Path("data/interim/runs") / name / "model.pt", map_location="cpu",
                   weights_only=False)["args"]  # fmt: skip
    td = Path(a["tokens"])
    tval = TokenData(td / "val.npz")
    word_off = np.load(td / "val.npz")["word_off"]
    assert len(word_off) == sval.n + 1, "val text differs between splits"
    model, _ = load(name, {})
    nll = per_position(model, tval, token_ctx(a)[0], 16)["nll"]
    del model
    owner = np.repeat(np.arange(sval.n), np.diff(word_off))
    ok = ~np.isnan(nll)
    acc, cnt = np.zeros(sval.n), np.zeros(sval.n)
    np.add.at(acc, owner[ok], nll[ok])
    np.add.at(cnt, owner[ok], 1)
    acc[cnt != np.diff(word_off)] = np.nan
    # An EOD slot is the document's newline; charge it to the document's last word.
    eod = np.where(sval.cols["route"] == Route.EOD)[0]
    acc[eod - 1] += acc[eod]
    acc[eod] = np.nan
    return acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/interim/slots_e6")
    ap.add_argument("--slot", nargs="+", default=[])
    ap.add_argument("--char", nargs="+", default=[])
    ap.add_argument("--bpe", nargs="+", default=[], help="subword runs (--model bpe)")
    ap.add_argument("--out", default="reports/m1/e6_heldout.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    split = Path(args.split)
    sval = SlotData(split / "val.npz")
    held = np.load(split / "val.npz")["heldout"].astype(bool)
    route = sval.cols["route"]
    z = np.load(split / "val.npz")
    dev = z["devpair"].astype(bool) if "devpair" in z else np.zeros_like(held)
    rare = (route == Route.MORPH) & (sval.cols["memory"] < 0) & ~held & ~dev
    stats = json.loads((split / "stats.json").read_text(encoding="utf-8"))
    ln2 = math.log(2)

    words: dict[str, np.ndarray] = {}
    shares: dict[str, np.ndarray] = {}
    per_route: dict[str, np.ndarray] = {}
    for name in args.slot:
        routes, total = slot_scores(name)
        assert len(total) == sval.n, "val text differs between splits"
        words[f"slot `{name}`"] = total
        per_route[name] = routes
        shares[name] = np.exp(-(routes - total[:, None]))
    for name in args.char:
        words[f"char `{name}`"] = char_scores(name, sval)
    for name in args.bpe:
        words[f"subword `{name}`"] = bpe_scores(name, sval)

    valid = route != Route.EOD
    for v in words.values():
        valid &= np.isfinite(v)
    groups = {
        "held-out pairs": held,
        **({"dev pairs (E9: train text, not the conditional head)": dev} if dev.any() else {}),
        "other MORPH, not in memory": rare,
        "all words": np.ones_like(held),
    }
    h = stats["holdout"]
    md = [
        "# Held-out root–pattern pairs (val)",
        "",
        f"{h['pairs']:,} pairs held out; {h['train_tokens_removed']:,} train tokens removed "
        f"({100 * h['train_tokens_removed'] / (stats['train']['tokens'] + h['train_tokens_removed']):.1f}%). "  # noqa: E501
        "Bits per character; the same words for every model.",
        "",
        "| Group | Words | " + " | ".join(words) + " |",
        "|" + "---|" * (len(words) + 2),
    ]
    for g, mask in groups.items():
        m = mask & valid
        chars = max(int(sval.nchar[m].sum()), 1)
        cells = [f"{v[m].sum() / chars / ln2:.3f}" for v in words.values()]
        md.append(f"| {g} | {int(m.sum()):,} | " + " | ".join(cells) + " |")
    for name, routes in per_route.items():
        md += [
            "",
            f"## Derivations of slot `{name}`",
            "",
            "Share: mean posterior of the route. Alone: bits per char if only that route scored.",
            "",
            "| Group | canonical share | memory share | spelled share | canonical alone | "
            "spelled alone | sum |",
            "|---|---|---|---|---|---|---|",
        ]
        for g, mask in groups.items():
            m = mask & valid
            chars = max(int(sval.nchar[m].sum()), 1)
            sh = shares[name][m].mean(0)
            alone = [routes[m, j] for j in (0, 2)]
            fin = [f"{a[np.isfinite(a)].sum() / chars / ln2:.3f}" if np.isfinite(a).all()
                   else "—" for a in alone]  # fmt: skip
            md.append(
                f"| {g} | {sh[0]:.2f} | {sh[1]:.2f} | {sh[2]:.2f} | {fin[0]} | {fin[1]} | "
                f"{words[f'slot `{name}`'][m].sum() / chars / ln2:.3f} |"
            )
    md.append("")
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
