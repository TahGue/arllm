"""Summarize M1 runs (reports/m1/*.json) into reports/m1/README.md. Numbers only."""

from __future__ import annotations

import json
from pathlib import Path

PARTS = ("route", "pattern", "root", "prefix", "suffix", "memory", "sound")


def main() -> int:
    runs = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path("reports/m1").glob("*.json"))
    ]
    if not runs:
        print("no runs")
        return 1
    md = [
        "# M1: slot LM vs char baselines (Tashkeela, 20M training words)",
        "",
        "Bits per character on the val split, all on the same text form (tokens joined by single "
        "spaces, one newline per document). Slot-model BPC is the exact NLL of each word's "
        "canonical derivation, so it is an upper bound on its true string BPC.",
        "",
        "| Run | Params (backbone) | Context | Steps | Train time | **Val BPC** |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        last = r["log"][-1]
        a = r["args"]
        ctx = f"{a['slot_ctx']} words" if a["model"] == "slot" else f"{a['char_ctx']} chars"
        md.append(
            f"| {r['name']} | {r['params'] / 1e6:.1f}M ({r['backbone_params'] / 1e6:.1f}M) | {ctx} "
            f"| {last['step']} | {last['seconds'] / 60:.0f} min | **{last['bpc_nll']:.4f}** |"
        )
    slot = [r for r in runs if r["args"]["model"] == "slot"]
    if slot:
        md += ["", "## Where the slot model's bits go (val, bits per character)", ""]
        md += ["| Run | " + " | ".join(PARTS) + " |", "|---" * (len(PARTS) + 1) + "|"]
        for r in slot:
            last = r["log"][-1]
            md.append(
                f"| {r['name']} | " + " | ".join(f"{last[f'bpc_{k}']:.3f}" for k in PARTS) + " |"
            )
        d = slot[0]["data"]
        md += [
            "",
            "## Data",
            "",
            f"- Vocab sizes: {json.dumps(d['vocab'])}",
            f"- Train: {d['train']['tokens']:,} tokens, "
            f"routes {json.dumps(d['train']['routes_%'])}",
            f"- Val: {d['val']['tokens']:,} tokens, routes {json.dumps(d['val']['routes_%'])}",
        ]
    md += ["", "## Learning curves (val BPC)", ""]
    for r in runs:
        md.append(
            f"- {r['name']}: " + ", ".join(f"{x['step']}: {x['bpc_nll']:.3f}" for x in r["log"])
        )
    md.append("")
    Path("reports/m1/README.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
