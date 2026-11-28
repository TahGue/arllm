"""Decoder-only transformer backbone (MEGA_PLAN §3.4): pre-norm RMSNorm, SwiGLU, RoPE, no biases."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class BackboneConfig:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    max_len: int = 2048
    mlp_mult: float = 8 / 3
    dropout: float = 0.0
    qk_norm: bool = False  # RMSNorm on each head's queries and keys
    zero_init: bool = False  # zero the attention and MLP output projections
    softcap: float = 0.0  # cap logits at softcap·tanh(x/softcap); 0 = off


def rope_tables(head_dim: int, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.outer(torch.arange(max_len).float(), inv)
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    t = x.shape[-2]
    c, s = cos[:t].to(x.dtype), sin[:t].to(x.dtype)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        d, hidden = cfg.d_model, int(cfg.d_model * cfg.mlp_mult)
        self.n_heads = cfg.n_heads
        self.norm1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.dropout = cfg.dropout
        self.zero_init = cfg.zero_init
        hd = d // cfg.n_heads
        self.q_norm: nn.Module = nn.RMSNorm(hd) if cfg.qk_norm else nn.Identity()
        self.k_norm: nn.Module = nn.RMSNorm(hd) if cfg.qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, -1).transpose(1, 3).unbind(2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # Dropout on the attention and MLP outputs (residual dropout); none on attention
        # weights, which stopped val loss rising but gave no gain in Gao et al. 2025.
        p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(b, t, d)), p)
        gate, val = self.up(self.norm2(x)).chunk(2, dim=-1)
        out: torch.Tensor = x + F.dropout(self.down(F.silu(gate) * val), p)
        return out


class Backbone(nn.Module):
    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        out: torch.Tensor = self.norm(x)
        return out


def init_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
    for m in module.modules():
        if isinstance(m, Block) and m.zero_init:
            nn.init.zeros_(m.proj.weight)
            nn.init.zeros_(m.down.weight)


def softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """cap·tanh(logits/cap) (Gemma 2, modded-nanogpt); identity when cap is 0."""
    return cap * torch.tanh(logits / cap) if cap > 0 else logits
