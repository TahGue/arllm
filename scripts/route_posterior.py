"""Which derivation carries each val word's probability? Posterior share per route group.

Usage: uv run --extra train python scripts/route_posterior.py RUN [RUN ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from arllm.tokenizer.slots import Route
from compare_m1 import load
from train_m1 import DATA, SlotData

vocab = json.loads((DATA / "stats.json").read_text(encoding="utf-8"))["vocab"]
val = SlotData(DATA / "val.npz")
for name in sys.argv[1:]:
    model, a = load(name, vocab)
    t = int(a["slot_ctx"])
    acc = {}
    starts_all = np.arange(0, val.n - t - 1, t)
    with torch.no_grad():
        for i in range(0, len(starts_all), 32):
            b = val.window(starts_all[i : i + 32], t)
            b.pop("nchar")
            b = {k: v.cuda() for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b, per_slot=True, alts=True)
                inp = {k: v[:, :-1] for k, v in b.items()}
                tgt = {k: v[:, 1:].reshape(-1, *v.shape[2:]) for k, v in b.items()}
                h = model.backbone(model.embed(inp)).reshape(-1, model.cfg.d_model)
                vm, vs = model.alt_logps(h, tgt)
            # canonical log p, rebuilt from the per-component NLLs
            comp = sum(
                out[f"per_{c}"].float()
                for c in ("route", "pattern", "root", "prefix", "suffix", "memory", "sound")
            )
            lps = torch.stack([-comp, vm.float(), vs.float()], 1)
            post = torch.softmax(lps, 1)
            r = tgt["route"]
            for g, m in {
                "MORPH in memory": (r == Route.MORPH) & (tgt["memory"] >= 0),
                "MORPH not in memory": (r == Route.MORPH) & (tgt["memory"] < 0),
                "MEMORY": r == Route.MEMORY,
            }.items():
                s = acc.setdefault(g, [0.0, 0.0, 0.0, 0])
                p = post[m].sum(0).cpu().numpy()
                s[0] += p[0]
                s[1] += p[1]
                s[2] += p[2]
                s[3] += int(m.sum())
    print(name)
    for g, (c, mm, ss, n) in acc.items():
        print(
            f"  {g:20s} n={n:6d}  canonical {c / n:.2f}  "
            f"via memory {mm / n:.2f}  via speller {ss / n:.2f}"
        )
