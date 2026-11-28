"""M1 slot LM and the char baseline (docs/design/slot-network.md §5, MEGA_PLAN §2.1–§2.4).

One backbone position per word. The next word is predicted by an in-slot chain:

    route → pattern → root → prefix → suffix      (MORPH)
    route → memory id                             (MEMORY)
    route → characters … <eow>                    (SOUND, small GRU speller)
    route = EOD                                   (end of document)

Each later decision is conditioned on the earlier ones (teacher forcing), so the parts can
never come from different words. The loss is the exact negative log-likelihood of the
canonical derivation of each word, in nats.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from arllm.model.backbone import Backbone, BackboneConfig, init_weights
from arllm.tokenizer.slots import Route

PARTS = ("root", "pattern", "prefix", "suffix")


@dataclass
class SlotVocab:
    root: int
    pattern: int
    prefix: int
    suffix: int
    memory: int
    chars: int  # sound units (PAD, EOW, 256 bytes, then characters)


def _emb(table: nn.Embedding, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Embedding of idx, with -1 meaning "absent" (zero vector)."""
    present = idx >= 0
    return table(idx.clamp(min=0)) * present.unsqueeze(-1), present


class SlotLM(nn.Module):
    def __init__(self, vocab: SlotVocab, cfg: BackboneConfig, d_speller: int = 256) -> None:
        super().__init__()
        d = cfg.d_model
        self.vocab = vocab
        self.cfg = cfg
        self.e_route = nn.Embedding(len(Route), d)
        self.e_part = nn.ModuleDict({k: nn.Embedding(getattr(vocab, k), d) for k in PARTS})
        self.e_mem = nn.Embedding(vocab.memory, d)
        self.e_char = nn.Embedding(vocab.chars, d, padding_idx=0)
        self.backbone = Backbone(cfg)

        self.head_route = nn.Linear(d, len(Route), bias=False)
        self.head_pattern = nn.Linear(d, vocab.pattern, bias=False)
        # Output-side condition embeddings for the chain.
        self.c_pattern = nn.Embedding(vocab.pattern, d)
        self.c_root = nn.Embedding(vocab.root, d)
        self.c_prefix = nn.Embedding(vocab.prefix, d)
        self.norm_root = nn.RMSNorm(d)
        self.norm_prefix = nn.RMSNorm(d)
        self.norm_suffix = nn.RMSNorm(d)
        self.head_root = nn.Linear(d, vocab.root, bias=False)
        self.head_prefix = nn.Linear(d, vocab.prefix, bias=False)
        self.head_suffix = nn.Linear(d, vocab.suffix, bias=False)
        self.head_mem = nn.Linear(d, vocab.memory, bias=False)
        # Speller for SOUND words.
        self.sp_init = nn.Linear(d, d_speller)
        self.sp_emb = nn.Embedding(vocab.chars, d_speller)
        self.sp_gru = nn.GRU(d_speller, d_speller, batch_first=True)
        self.sp_out = nn.Linear(d_speller, vocab.chars, bias=False)
        init_weights(self)

    # ---- input -------------------------------------------------------------------------
    def embed(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        route = b["route"]
        x = self.e_route(route)
        morph = (route == Route.MORPH).unsqueeze(-1)
        for k in PARTS:
            e, _ = _emb(self.e_part[k], b[k])  # type: ignore[arg-type]
            x = x + e * morph
        e, _ = _emb(self.e_mem, b["memory"])
        x = x + e
        sound = b["sound"]  # B×T×L, PAD = 0
        n = (sound > 1).sum(-1, keepdim=True).clamp(min=1)
        pooled = self.e_char(sound).sum(-2) / n
        out: torch.Tensor = x + pooled * (route == Route.SOUND).unsqueeze(-1)
        return out

    # ---- loss --------------------------------------------------------------------------
    def forward(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Sum of NLL (nats) over target slots 1..T, split by component, plus counts."""
        inp = {k: v[:, :-1] for k, v in b.items()}
        tgt = {k: v[:, 1:].reshape(-1, *v.shape[2:]) for k, v in b.items()}
        h = self.backbone(self.embed(inp))
        h = h.reshape(-1, h.shape[-1])
        out: dict[str, torch.Tensor] = {}
        route = tgt["route"]
        out["route"] = F.cross_entropy(self.head_route(h), route, reduction="sum")

        m = route == Route.MORPH
        hm = h[m]
        p, r, a, s = (tgt[k][m] for k in ("pattern", "root", "prefix", "suffix"))
        cp = self.c_pattern(p)
        cr = cp + self.c_root(r)
        ca = cr + self.c_prefix(a)
        out["pattern"] = F.cross_entropy(self.head_pattern(hm), p, reduction="sum")
        out["root"] = F.cross_entropy(self.head_root(self.norm_root(hm + cp)), r, reduction="sum")
        out["prefix"] = F.cross_entropy(
            self.head_prefix(self.norm_prefix(hm + cr)), a, reduction="sum"
        )
        out["suffix"] = F.cross_entropy(
            self.head_suffix(self.norm_suffix(hm + ca)), s, reduction="sum"
        )

        mem = route == Route.MEMORY
        out["memory"] = F.cross_entropy(self.head_mem(h[mem]), tgt["memory"][mem], reduction="sum")

        snd = route == Route.SOUND
        out["sound"] = self.spell_nll(h[snd], tgt["sound"][snd])
        out["nll"] = sum(out.values())  # type: ignore[assignment]
        out["n_slots"] = torch.tensor(route.numel(), device=h.device)
        return out

    def spell_nll(self, h: torch.Tensor, chars: torch.Tensor) -> torch.Tensor:
        """NLL of character sequences (each ends with EOW=1, then PAD=0) given slot states."""
        if h.shape[0] == 0:
            return h.sum() * 0.0
        h0 = torch.tanh(self.sp_init(h)).unsqueeze(0)
        bos = torch.ones_like(chars[:, :1])  # EOW doubles as begin-of-word
        x = self.sp_emb(torch.cat([bos, chars[:, :-1]], dim=1))
        y, _ = self.sp_gru(x.to(h0.dtype), h0)
        logits = self.sp_out(y)
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), chars.reshape(-1), ignore_index=0, reduction="sum"
        )


class CharLM(nn.Module):
    """Character baseline with the same backbone (tied input/output embedding)."""

    def __init__(self, n_chars: int, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(n_chars, cfg.d_model)
        self.backbone = Backbone(cfg)
        init_weights(self)

    def forward(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.backbone(self.emb(ids[:, :-1]))
        logits = h @ self.emb.weight.T
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum"
        )
        return {"nll": nll, "n_slots": torch.tensor(ids[:, 1:].numel(), device=ids.device)}


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
