"""E48: forward FLOPs of one training step for M1 runs (slot, char, subword).

Usage:
    uv run --extra train python scripts/flops_m1.py e38_v2_outdrop02_s0 e42_bpe32k_s0 ...

Each run's checkpoint is loaded and given one batch of the size it was trained with (val
data, the shapes are the same), in training mode, under torch's FlopCounterMode. That
counter counts two FLOPs per multiply-add in matrix products, linear layers and attention;
it does not count embedding lookups, normalization, activations, softmax or the loss, nor
the backward pass. It does not see inside nn.GRU either (the slot model's pattern and suffix
spellers), so those are counted here from their shapes: three gates, each a product with
the input and one with the state, per word and letter position. FLOPs per character use
the run's own characters of text per step.

Writes reports/m1/e48_flops.md (numbers only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import PackedSequence
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).parent))
from arllm.model.slot_lm import n_params
from compare_m1 import load, token_ctx
from train_m1 import DATA, CharData, SlotData, TokenData


def gru_flops(gru: torch.nn.GRU, x: torch.Tensor | PackedSequence) -> int:
    """FLOPs of one GRU layer, two per multiply-add.

    The input is batch-first and padded (every position counted), or packed (only real
    positions). A GRU read in both directions counts twice.
    """
    steps = int(x.batch_sizes.sum()) if isinstance(x, PackedSequence) else x.shape[0] * x.shape[1]
    dirs = 2 if gru.bidirectional else 1
    return 2 * 3 * (gru.input_size + gru.hidden_size) * gru.hidden_size * steps * dirs


@torch.no_grad()
def step_flops(name: str) -> dict[str, float | str]:
    rep = json.loads((Path("reports/m1") / f"{name}.json").read_text(encoding="utf-8"))
    a = rep["args"]
    d = Path(a.get("data", str(DATA)))
    vocab = json.loads((d / "stats.json").read_text(encoding="utf-8"))["vocab"]
    model, _ = load(name, vocab)
    model.train()
    data: SlotData | CharData
    if a["model"] == "slot":
        data, t, bs = SlotData(d / "val.npz"), int(a["slot_ctx"]), int(a["slot_batch"])
    elif a["model"] == "bpe":
        data = TokenData(Path(a["tokens"]) / "val.npz")
        t, bs = token_ctx(a)[0], int(a["token_batch"] or a["char_batch"])
    else:
        data, t, bs = CharData(d / "val.npz"), int(a["char_ctx"]), int(a["char_batch"])
    starts = np.random.default_rng(0).integers(0, data.n - t - 1, size=bs)
    total = gru_total = 0

    def hook(
        mod: torch.nn.Module, inp: tuple[torch.Tensor | PackedSequence, ...], _out: object
    ) -> None:
        nonlocal gru_total
        assert isinstance(mod, torch.nn.GRU) and mod.num_layers == 1 and mod.batch_first
        gru_total += gru_flops(mod, inp[0])

    for mod in model.modules():
        if isinstance(mod, torch.nn.GRU):
            mod.register_forward_hook(hook)
    for chunk in np.array_split(starts, int(a["accum"])):
        b = data.window(chunk, t)
        if isinstance(b, dict):
            b.pop("nchar")
            b = {k: v.cuda() for k, v in b.items()}
        else:
            b = b.cuda()
        with FlopCounterMode(display=False) as fc, torch.autocast("cuda", dtype=torch.bfloat16):
            model(b)
        total += fc.get_total_flops()
        counted = [str(k) for k in fc.get_flop_counts()["Global"]]
        assert not any("rnn" in k or "gru" in k for k in counted), counted
    chars = float(rep["chars_per_step"])
    return {
        "name": name,
        "model": a["model"],
        "params": n_params(model),
        "positions": bs * t,
        "flops": float(total + gru_total),
        "gru": float(gru_total),
        "chars": chars,
        "minutes": rep["log"][-1]["seconds"] / 60,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="reports/m1/e48_flops.md")
    args = ap.parse_args()
    rows = [step_flops(n) for n in args.runs]
    base = float(rows[0]["flops"])
    md = [
        "# Forward FLOPs of one training step",
        "",
        "Two FLOPs per multiply-add in matrix products, linear layers and attention (torch "
        "FlopCounterMode), GRU layers counted from their shapes, "
        "forward pass only, for one batch of the training size. Relative: to the first run.",
        "",
        "| Run | Model | Parameters | Positions per step | GFLOPs per step | of which GRU | "
        "Relative | MFLOPs per character | Train minutes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        f = float(r["flops"])
        md.append(
            f"| `{r['name']}` | {r['model']} | {float(r['params']) / 1e6:.1f}M | "
            f"{int(r['positions']):,} | {f / 1e9:,.0f} | {float(r['gru']) / 1e9:,.0f} | "
            f"{f / base:.2f} | "
            f"{f / float(r['chars']) / 1e6:.2f} | {float(r['minutes']):.0f} |"
        )
    md.append("")
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
