"""Train the M1 slot LM or the char baseline on the slot arrays from scripts/build_slots.py.

With --model bpe --tokens <folder from build_bpe.py> the char model is trained on subword
tokens instead (BPE or MorphBPE): same backbone, a tied table of the tokenizer's size, and
by default a context of as many tokens as cover --char-ctx characters.

Usage:
    uv run --extra train python scripts/train_m1.py --model slot --steps 2500
    uv run --extra train python scripts/train_m1.py --model char --steps 2500

Both models see about the same amount of text per step (slot: 64 × 256 words; char: 78 ×
1536 characters; ≈ 120k characters each at 7.3 characters per word) and are scored on the
same val text form, so their bits per character (BPC) compare directly. The char model uses
--accum 3 to fit in 24 GB. Checkpoints go to data/interim/runs/ (not
committed); metrics (numbers only) go to reports/m1/<run>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from arllm.model.backbone import BackboneConfig
from arllm.model.slot_lm import (
    COMPOSE,
    COMPOSE_OUT,
    INPUTS,
    LETTERS,
    ORDERS,
    PARTS,
    PATTERN_HEADS,
    ROOT_HEADS,
    SUFFIX_HEADS,
    CharLM,
    SlotLM,
    SlotVocab,
    n_params,
    pattern_char_table,
    root_radical_table,
)
from arllm.tokenizer.slots import Route

DATA = Path("data/interim/slots")
CHAR0, BYTE0 = 258, 2
COLS = ("route", *PARTS, "memory")
MAX_WORD = 96


def radicals(data: Path) -> torch.Tensor:
    """Radical table of the root vocabulary in a slot data folder."""
    roots = json.loads((data / "vocab.json").read_text(encoding="utf-8"))["root"]
    return root_radical_table(roots)


def pattern_chars(data: Path) -> torch.Tensor:
    """Character table of the pattern vocabulary in a slot data folder."""
    patterns = json.loads((data / "vocab.json").read_text(encoding="utf-8"))["pattern"]
    return pattern_char_table(patterns)


def suffix_chars(data: Path) -> torch.Tensor:
    """Character table of the suffix vocabulary in a slot data folder."""
    suffixes = json.loads((data / "vocab.json").read_text(encoding="utf-8"))["suffix"]
    return pattern_char_table(suffixes)


class SlotData:
    def __init__(self, path: Path, limit: int | None = None) -> None:
        """``limit``: keep only the first ``limit`` slots (for cheap train-slice scoring)."""
        z = np.load(path)
        self.cols = {k: z[k][:limit].astype(np.int64) for k in COLS}
        if "devpair" in z:  # E9: pairs the conditional root head must not learn
            self.cols["devpair"] = z["devpair"][:limit].astype(np.int64)
        off = z["sound_off"]
        self.off = off if limit is None else off[: limit + 1]
        self.sound = z["sound"][: int(self.off[-1])].astype(np.int64)
        self.n = len(self.cols["route"])
        lens = np.diff(self.off)
        assert lens.max() <= MAX_WORD, lens.max()
        s = self.sound
        is_char = (s >= CHAR0) | ((s >= BYTE0) & (s < BYTE0 + 256) & (((s - BYTE0) & 0xC0) != 0x80))
        per_slot = np.add.reduceat(is_char.astype(np.int64), self.off[:-1])
        # Each word owns its trailing separator (space, or the document's newline).
        self.nchar = per_slot + (self.cols["route"] != Route.EOD)
        self.text_chars = int(z["n_chars"])

    def window(self, starts: np.ndarray, t: int) -> dict[str, torch.Tensor]:
        idx = starts[:, None] + np.arange(t + 1)[None, :]
        b = {k: torch.from_numpy(v[idx]) for k, v in self.cols.items()}
        lo, ln = self.off[idx], self.off[idx + 1] - self.off[idx]
        width = int(ln.max())
        j = np.arange(width)
        pos = lo[..., None] + j
        mask = j < ln[..., None]
        b["sound"] = torch.from_numpy(
            np.where(mask, self.sound[np.minimum(pos, len(self.sound) - 1)], 0)
        )
        b["nchar"] = torch.from_numpy(self.nchar[idx])
        return b


class CharData:
    def __init__(self, path: Path, limit: int | None = None) -> None:
        z = np.load(path)
        self.ids = z["chars"][:limit].astype(np.int64)
        self.n = len(self.ids)
        self.text_chars = int(z["n_chars"])

    def window(self, starts: np.ndarray, t: int) -> torch.Tensor:
        return torch.from_numpy(self.ids[starts[:, None] + np.arange(t + 1)[None, :]])

    def chars(self, starts: np.ndarray, t: int) -> int:
        """Characters of text behind the scored positions of these windows."""
        return len(starts) * t


class TokenData(CharData):
    """Subword tokens (build_bpe.py): ids, and the characters each token stands for."""

    def __init__(self, path: Path, limit: int | None = None) -> None:
        z = np.load(path)
        self.ids = z["ids"][:limit].astype(np.int64)
        self.nchar = z["nchar"][:limit].astype(np.int64)
        self.n = len(self.ids)
        self.text_chars = int(z["n_chars"])

    def chars(self, starts: np.ndarray, t: int) -> int:
        return int(self.nchar[starts[:, None] + np.arange(1, t + 1)[None, :]].sum())


def to_dev(b: dict[str, torch.Tensor] | torch.Tensor, dev: str) -> object:
    if isinstance(b, dict):
        return {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    return b.to(dev, non_blocking=True)


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: SlotData | CharData, kind: str, t: int, bs: int,
             dev: str) -> dict[str, float]:  # fmt: skip
    model.eval()
    totals: dict[str, float] = defaultdict(float)
    chars = 0
    starts_all = np.arange(0, data.n - t - 1, t)
    for i in range(0, len(starts_all), bs):
        starts = starts_all[i : i + bs]
        b = data.window(starts, t)
        if kind == "slot":
            assert isinstance(b, dict)
            chars += int(b["nchar"][:, 1:].sum())
            b.pop("nchar")
        else:
            chars += data.chars(starts, t)  # type: ignore[union-attr]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(to_dev(b, dev), **({"alts": True} if kind == "slot" else {}))
        for k, v in out.items():
            totals[k] += float(v)
    model.train()
    res = {f"bpc_{k}": totals[k] / chars / math.log(2) for k in totals if k not in ("n_slots",)}
    res["scored_chars"] = chars
    res["scored_fraction"] = chars / data.text_chars
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["slot", "char", "bpe"], required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--slot-ctx", type=int, default=256)
    ap.add_argument("--char-ctx", type=int, default=1536)
    ap.add_argument("--slot-batch", type=int, default=64)
    ap.add_argument("--char-batch", type=int, default=78)
    ap.add_argument("--tokens", default="", help="--model bpe: folder from build_bpe.py")
    ap.add_argument("--token-ctx", type=int, default=0,
                    help="--model bpe: context in tokens (0: as many tokens as --char-ctx "
                    "characters of train text)")  # fmt: skip
    ap.add_argument("--token-batch", type=int, default=0, help="0: --char-batch")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step")
    ap.add_argument("--wd", type=float, default=0.1, help="weight decay of inner matrices")
    ap.add_argument("--table-wd", type=float, default=0.1, help="decay of embeddings/heads")
    ap.add_argument("--dropout", type=float, default=0.0, help="residual dropout")
    ap.add_argument("--qk-norm", action="store_true", help="RMSNorm on queries and keys")
    ap.add_argument("--zero-init", action="store_true", help="zero output projections")
    ap.add_argument("--softcap", type=float, default=0.0, help="logit soft cap (0 = off)")
    ap.add_argument("--letters", choices=LETTERS, default="sound", help="letter input")
    ap.add_argument("--n-buckets", type=int, default=32768, help="n-gram hash buckets")
    ap.add_argument("--speller", choices=["gru", "tf"], default="gru", help="letter decoder")
    ap.add_argument("--root-head", choices=ROOT_HEADS, default="id", help="root head")
    ap.add_argument("--pattern-head", choices=PATTERN_HEADS, default="id", help="pattern head")
    ap.add_argument("--suffix-head", choices=SUFFIX_HEADS, default="id", help="suffix head")
    ap.add_argument("--root-mlp", action="store_true", help="MLP before the root table")
    ap.add_argument("--compose", choices=COMPOSE, default="add", help="pattern acts on root")
    ap.add_argument(
        "--compose-out", choices=COMPOSE_OUT, default="add", help="root acts on context"
    )
    ap.add_argument(
        "--out-drop",
        type=float,
        default=0.0,
        help="share of words with the root hidden from the --compose-out mlp",
    )
    ap.add_argument("--sp-layers", type=int, default=3, help="layers of the tf speller")
    ap.add_argument("--d-speller", type=int, default=256)
    ap.add_argument("--marginal", action="store_true", help="train on sum over derivations")
    ap.add_argument("--canon-aux", type=float, default=0.0, help="with --marginal: weight of "
                    "the canonical NLL added to the gradient")  # fmt: skip
    ap.add_argument("--order", choices=ORDERS, default="pattern_root", help="MORPH chain order")
    ap.add_argument("--spell-only", action="store_true",
                    help="every word written by the letter decoder alone (E50)")  # fmt: skip
    ap.add_argument("--no-morph", action="store_true",
                    help="memory and letter decoder, no root-and-pattern chain (E50)")  # fmt: skip
    ap.add_argument("--inputs", choices=INPUTS, default="ids",
                    help="word input vectors from ids, or from letters alone (E50)")  # fmt: skip
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--data", default=str(DATA), help="slot arrays folder (build_slots --out)")
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    stats = json.loads((Path(args.data) / "stats.json").read_text(encoding="utf-8"))
    v = stats["vocab"]
    name = args.name or f"m1_{args.model}_s{args.seed}"

    if args.model == "slot":
        t, bs = args.slot_ctx, args.slot_batch
        cfg = BackboneConfig(
            args.d_model,
            args.layers,
            args.d_model // 64,
            max_len=t,
            dropout=args.dropout,
            qk_norm=args.qk_norm,
            zero_init=args.zero_init,
            softcap=args.softcap,
        )
        vocab = SlotVocab(
            v["root"], v["pattern"], v["prefix"], v["suffix"], v["memory"], v["chars"]
        )
        model: torch.nn.Module = SlotLM(
            vocab,
            cfg,
            order=args.order,
            letters=args.letters,
            n_buckets=args.n_buckets,
            marginal=args.marginal,
            canon_aux=args.canon_aux,
            speller=args.speller,
            sp_layers=args.sp_layers,
            d_speller=args.d_speller,
            root_head=args.root_head,
            root_radicals=radicals(Path(args.data)) if args.root_head != "id" else None,
            pattern_head=args.pattern_head,
            pattern_chars=pattern_chars(Path(args.data)) if args.pattern_head != "id" else None,
            root_mlp=args.root_mlp,
            compose=args.compose,
            compose_out=args.compose_out,
            out_drop=args.out_drop,
            suffix_head=args.suffix_head,
            suffix_chars=suffix_chars(Path(args.data)) if args.suffix_head != "id" else None,
            spell_only=args.spell_only,
            inputs=args.inputs,
            no_morph=args.no_morph,
        )
        train: SlotData | CharData = SlotData(Path(args.data) / "train.npz")
        val: SlotData | CharData = SlotData(Path(args.data) / "val.npz")
    elif args.model == "bpe":
        td = Path(args.tokens)
        tstats = json.loads((td / "stats.json").read_text(encoding="utf-8"))
        per_token = tstats["train"]["chars"] / tstats["train"]["tokens"]
        t = args.token_ctx or round(args.char_ctx / per_token)
        bs = args.token_batch or args.char_batch
        cfg = BackboneConfig(
            args.d_model,
            args.layers,
            args.d_model // 64,
            max_len=t,
            dropout=args.dropout,
            qk_norm=args.qk_norm,
            zero_init=args.zero_init,
            softcap=args.softcap,
        )
        model = CharLM(tstats["vocab"], cfg)  # the char model with a subword table
        train, val = TokenData(td / "train.npz"), TokenData(td / "val.npz")
        print(f"context {t} tokens ({t * per_token:.0f} chars), batch {bs}")
    else:
        t, bs = args.char_ctx, args.char_batch
        cfg = BackboneConfig(
            args.d_model,
            args.layers,
            args.d_model // 64,
            max_len=t,
            dropout=args.dropout,
            qk_norm=args.qk_norm,
            zero_init=args.zero_init,
            softcap=args.softcap,
        )
        model = CharLM(v["chars"], cfg)
        d = Path(args.data)
        train, val = CharData(d / "train.npz"), CharData(d / "val.npz")
    model.to(dev)
    backbone_params = n_params(model.backbone)  # type: ignore[arg-type]
    print(f"{name}: {n_params(model) / 1e6:.1f}M params ({backbone_params / 1e6:.1f}M backbone)")

    # Three groups: inner matrices (--wd), lookup tables and output heads (--table-wd),
    # and vectors (no decay). Rows of a table only get gradient when their id occurs, so
    # decay shrinks rare roots and memory ids most.
    table_ids = set()
    for mname, m in model.named_modules():
        leaf = mname.rsplit(".", 1)[-1]
        if isinstance(m, torch.nn.Embedding) or (
            isinstance(m, torch.nn.Linear) and leaf.startswith(("head_", "sp_out"))
        ):
            table_ids.add(id(m.weight))
    params = list(model.parameters())
    tables = [p for p in params if id(p) in table_ids]
    matrices = [p for p in params if p.dim() >= 2 and id(p) not in table_ids]
    vectors = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": matrices, "weight_decay": args.wd},
         {"params": tables, "weight_decay": args.table_wd},
         {"params": vectors, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=True,
    )  # fmt: skip
    sizes = [sum(p.numel() for p in g) / 1e6 for g in (matrices, tables, vectors)]
    print("params (M): matrices {:.1f}, tables/heads {:.1f}, vectors {:.2f}".format(*sizes))
    warm, cool = 200, int(0.2 * args.steps)  # warmup-stable-decay schedule

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        if step > args.steps - cool:
            return args.lr * max(0.0, (args.steps - step) / cool)
        return args.lr

    log: list[dict[str, float]] = []
    t0 = time.time()
    run_chars = 0.0
    run_nll = 0.0
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        starts = rng.integers(0, train.n - t - 1, size=bs)
        opt.zero_grad(set_to_none=True)
        for chunk in np.array_split(starts, args.accum):  # gradient accumulation
            b = train.window(chunk, t)
            if isinstance(b, dict):
                run_chars += float(b.pop("nchar")[:, 1:].sum())
            else:
                run_chars += float(train.chars(chunk, t))  # type: ignore[union-attr]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(to_dev(b, dev))
            (out["nll"] / (bs * t)).backward()
            run_nll += float(out["nll"].detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            bpc = run_nll / run_chars / math.log(2)
            el = time.time() - t0
            print(f"step {step + 1} train_bpc {bpc:.4f} lr {lr_at(step):.2e} {el:.0f}s", flush=True)
            run_nll = run_chars = 0.0
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            kind = "slot" if args.model == "slot" else "char"
            ev = evaluate(model, val, kind, t, max(1, bs // args.accum), dev)
            ev.update(step=step + 1, seconds=time.time() - t0)
            log.append(ev)
            print("  val", {k: round(x, 4) for k, x in ev.items()}, flush=True)

    run_dir = Path("data/interim/runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args)}, run_dir / "model.pt")
    rep = {
        "name": name,
        "args": vars(args),
        "params": n_params(model),
        "backbone_params": backbone_params,
        "train_tokens": train.n,
        "chars_per_step": stats["train"]["chars"] / stats["train"]["tokens"] * bs * t
        if args.model == "slot"
        else bs * t
        if args.model == "char"
        else float(train.text_chars / train.n * bs * t),  # type: ignore[union-attr]
        "data": {k: stats[k] for k in ("vocab", "train", "val")},
        "log": log,
    }
    out_path = Path("reports/m1") / f"{name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
