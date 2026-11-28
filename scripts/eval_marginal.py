"""Canonical-derivation penalty: val BPC of trained slot models, canonical vs marginal.

Usage:
    uv run --extra train python scripts/eval_marginal.py r2_wd0.8_s0 m1_slot_s0 ...

Slot BPC scores each word by its one canonical derivation (MORPH if the word splits into
in-vocab parts, else MEMORY, else SOUND). The same string can also come out as a memory id
(frequent MORPH words) or be spelled by the speller (any MORPH or MEMORY word). The
marginal BPC sums the probability of all of them; the difference is the penalty paid for
scoring only the canonical one. Prints a table; numbers only, no text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compare_m1 import load
from train_m1 import DATA, SlotData, evaluate


def main() -> int:
    vocab = json.loads((DATA / "stats.json").read_text(encoding="utf-8"))["vocab"]
    val = SlotData(DATA / "val.npz")
    print("| Run | Canonical BPC | Marginal BPC | Penalty |")
    print("|---|---|---|---|")
    for name in sys.argv[1:]:
        model, a = load(name, vocab)
        r = evaluate(model, val, "slot", int(a["slot_ctx"]), 32, "cuda")  # type: ignore[call-overload]
        canon = r["bpc_route"] + sum(
            r[f"bpc_{k}"] for k in ("pattern", "root", "prefix", "suffix", "memory", "sound")
        )
        print(
            f"| {name} | {canon:.4f} | {r['bpc_marginal']:.4f} | {canon - r['bpc_marginal']:.4f} |"
        )
        del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
