"""M1 slot LM and the char baseline (docs/design/slot-network.md §5, MEGA_PLAN §2.1–§2.4).

One backbone position per word. The next word is predicted by an in-slot chain:

    route → pattern → root → prefix → suffix      (MORPH, order="pattern_root")
    route → root → pattern → prefix → suffix      (MORPH, order="root_pattern")
    route → prefix → root → pattern → suffix      (MORPH, order="prefix_root_pattern": the
                        root and the pattern see the prefix, as the char model does)
    route → {root, pattern} → prefix → suffix     (MORPH, order="independent": root and
                                                   pattern each from the context alone)
    route → pattern → root (mixed) → prefix → suffix  (MORPH, order="mix": the root is a
                        learned per-word mix of p(root | pattern, ctx) and p(root | ctx))
    order="backoff": the same mix, trained by deleted interpolation. Words flagged
                        ``devpair`` (pairs set aside in train) give the conditional head no
                        gradient, so to it they look unseen; the mix weight also sees both
                        heads' entropies, a signal of how sure each one is.
    With root_head="radicals" the root is written one radical at a time (small GRU from the
    root head's input state, then <end>), like the letters of a word, so a root in a new
    context shares what is learned about its letters. Mass on radical strings that are not
    roots is wasted, so the root NLL stays an upper bound.
    With root_head="both" the root is a learned per-word mix of the id head and the radical
    head, p = σ(g)·p_id + (1−σ(g))·p_rad: the id head for roots seen with this pattern, the
    radicals for new pairs. Trained end to end, the gate collapses onto the faster id head
    and the radical head starves (E11). root_head="split" scores the same mix, but each head
    is trained on its own loss and the gate on the mix with both heads' log-probs detached.
    Words flagged ``devpair`` train only the gate (neither head learns them), so the gate
    sees what a new pair looks like to both heads.
    With root_head="product" the two are combined per root, not per word: the root logit is
    the id logit plus letter scores (each radical at its position, and each adjacent pair of
    radicals), normalized over the root vocabulary, so the NLL is exact. The letter scores
    are also trained alone (softmax over roots of the letter scores only), so they stand on
    their own for roots the id head has not seen with this pattern.
    The root heads also work with order="root_pattern" (root chosen first, from the context
    alone). root_mlp adds a residual MLP before the root id table.
    With pattern_head="spell" (order="root_pattern" only) the pattern is written one
    character at a time (its letters, its marks, and digits for the root slots, then <end>)
    by a small GRU started from the context + root state, like the char model writes a stem
    after its root letters. Mass on strings that are not patterns is wasted (upper bound).
    With suffix_head="spell" the suffix is written the same way (its letters and marks,
    then <end>) from the context + root + pattern + prefix state. Also an upper bound.
    route → memory id                             (MEMORY)
    route → characters … <eow>                    (SOUND, small GRU speller)
    route = EOD                                   (end of document)

Each later decision is conditioned on the earlier ones (teacher forcing), so the parts can
never come from different words. The loss is the exact negative log-likelihood of the
canonical derivation of each word, in nats.

Two ablations take the root-and-pattern machinery out (E50):

    spell_only=True     every word is written by the letter decoder: route (word or end of
                        document), then its characters. No root, pattern, affix or memory
                        head exists.
    inputs="letters"    a word's input vector is built from its letters alone, by a GRU
                        read in both directions; no root, pattern, affix or memory table,
                        and the route shown to the backbone is only "word" or "end of
                        document". With both options nothing from the analyzer reaches the
                        model: a word-level backbone with letters in and letters out.
    no_morph=True       the word memory and the letter decoder, without the root-and-
                        pattern chain: a word the analyzer split is given out by its
                        memory id if it has one, and spelled otherwise. Use with
                        letters="gru", so that spelled words show the backbone their
                        letters in order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from arllm.model.backbone import Backbone, BackboneConfig, init_weights, softcap
from arllm.tokenizer.slots import Route

PARTS = ("root", "pattern", "prefix", "suffix")
ORDERS = ("pattern_root", "root_pattern", "prefix_root_pattern", "independent", "mix", "backoff")
ROOT_FIRST = ("root_pattern", "prefix_root_pattern")


LETTERS = ("sound", "mean", "ngram", "gru")
"""Which input words show the backbone their letters: only SOUND words (M1), every word
(mean of letter embeddings), every word through hashed letter n-grams, or only SOUND
words, read in order by the letter encoder (a GRU in both directions)."""
NGRAMS = (1, 2, 3, 4)
INPUTS = ("ids", "letters")
"""What a word's input vector is built from: its root, pattern, affix and memory ids (M1),
or its letters alone."""
MORPH_HEADS = (
    "head_pattern", "c_pattern", "c_root", "c_prefix", "norm_second", "norm_prefix",
    "norm_suffix", "head_root", "head_prefix", "head_suffix",
)  # fmt: skip
SPELLERS = ("gru", "tf")
COMPOSE = ("add", "film", "lowrank")
"""How a MORPH word's input vector joins root and pattern: their sum, or the pattern also
acts on the root's vector, as a gain per dimension (film) or a low-rank matrix."""
COMPOSE_RANK = 8
COMPOSE_OUT = ("add", "film", "mlp")
"""How the pattern head's input joins the context and the chosen root: their sum, or the
root also acts on the context vector, as a gain per dimension (film) or through an MLP
over both."""
MAX_LETTERS = 128  # longest spelled word (incl. EOW) the transformer speller accepts
SPELL_CHUNK = 4096


@dataclass
class SlotVocab:
    root: int
    pattern: int
    prefix: int
    suffix: int
    memory: int
    chars: int  # sound units (PAD, EOW, 256 bytes, then characters)


ROOT_HEADS = ("id", "radicals", "both", "split", "product")
MAX_RADICALS = 5  # longest root (4) + <end>
PATTERN_HEADS = ("id", "spell")
SUFFIX_HEADS = ("id", "spell")
MAX_PATTERN = 16  # longest pattern (15) + <end>


def root_radical_table(roots: list[str]) -> torch.Tensor:
    """Root id → radical ids (letters from 2, then <end> = 1, PAD = 0)."""
    letters = sorted({c for r in roots for c in r})
    ix = {c: i + 2 for i, c in enumerate(letters)}
    out = torch.zeros(len(roots), MAX_RADICALS, dtype=torch.long)
    for i, r in enumerate(roots):
        ids = [*(ix[c] for c in r[: MAX_RADICALS - 1]), 1]
        out[i, : len(ids)] = torch.tensor(ids)
    return out


def pattern_char_table(patterns: list[str]) -> torch.Tensor:
    """Pattern (or suffix) id → character ids (from 2, then <end> = 1, PAD = 0)."""
    chars = sorted({c for p in patterns for c in p})
    ix = {c: i + 2 for i, c in enumerate(chars)}
    out = torch.zeros(len(patterns), MAX_PATTERN, dtype=torch.long)
    for i, p in enumerate(patterns):
        ids = [*(ix[c] for c in p[: MAX_PATTERN - 1]), 1]
        out[i, : len(ids)] = torch.tensor(ids)
    return out


def letter_features(rad: torch.Tensor, n_rad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Indicator matrices root → (position, radical) and root → (position, radical pair).

    rad is the root_radical_table (R×MAX_RADICALS, PAD = 0). Returns A_pos
    (MAX_RADICALS·n_rad × R) and A_pair ((MAX_RADICALS−1)·n_rad² × R), so h @ A gives a
    score for every root that is shared across all roots with the same letters.
    """
    n_root, k = rad.shape
    cols = torch.arange(n_root)
    a_pos = torch.zeros(k * n_rad, n_root)
    for i in range(k):
        ok = rad[:, i] > 0
        a_pos[i * n_rad + rad[ok, i], cols[ok]] = 1.0
    a_pair = torch.zeros((k - 1) * n_rad * n_rad, n_root)
    for i in range(k - 1):
        ok = rad[:, i + 1] > 0
        idx = i * n_rad * n_rad + rad[ok, i] * n_rad + rad[ok, i + 1]
        a_pair[idx, cols[ok]] = 1.0
    return a_pos, a_pair


def _emb(table: nn.Embedding, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Embedding of idx, with -1 meaning "absent" (zero vector)."""
    present = idx >= 0
    return table(idx.clamp(min=0)) * present.unsqueeze(-1), present


class SlotLM(nn.Module):
    def __init__(
        self,
        vocab: SlotVocab,
        cfg: BackboneConfig,
        d_speller: int = 256,
        order: str = "pattern_root",
        letters: str = "sound",
        n_buckets: int = 32768,
        marginal: bool = False,
        canon_aux: float = 0.0,
        speller: str = "gru",
        sp_layers: int = 3,
        root_head: str = "id",
        root_radicals: torch.Tensor | None = None,
        pattern_head: str = "id",
        pattern_chars: torch.Tensor | None = None,
        suffix_head: str = "id",
        suffix_chars: torch.Tensor | None = None,
        root_mlp: bool = False,
        compose: str = "add",
        compose_out: str = "add",
        out_drop: float = 0.0,
        spell_only: bool = False,
        inputs: str = "ids",
        no_morph: bool = False,
    ) -> None:
        super().__init__()
        assert inputs in INPUTS, inputs
        assert inputs == "ids" or (letters == "sound" and compose == "add")
        self.inputs = inputs
        # The letter decoder alone: none of the root-and-pattern options applies.
        assert not spell_only or (
            order == "pattern_root"
            and (root_head, pattern_head, suffix_head) == ("id", "id", "id")
            and (compose_out, root_mlp, marginal) == ("add", False, False)
        )
        self.spell_only = spell_only
        # Memory and letters without the chain: no chain option applies either.
        assert not no_morph or (
            not spell_only
            and inputs == "ids"
            and order == "pattern_root"
            and (root_head, pattern_head, suffix_head) == ("id", "id", "id")
            and (compose, compose_out, root_mlp) == ("add", "add", False)
        )
        self.no_morph = no_morph
        assert root_head in ROOT_HEADS, root_head
        assert root_head == "id" or (
            root_radicals is not None and order in ("pattern_root", *ROOT_FIRST)
        )
        self.root_head = root_head
        assert pattern_head in PATTERN_HEADS, pattern_head
        assert pattern_head == "id" or (pattern_chars is not None and order in ROOT_FIRST)
        self.pattern_head = pattern_head
        assert suffix_head in SUFFIX_HEADS, suffix_head
        assert suffix_head == "id" or suffix_chars is not None
        self.suffix_head = suffix_head
        assert speller in SPELLERS, speller
        assert compose in COMPOSE, compose
        self.compose = compose
        assert compose_out in COMPOSE_OUT, compose_out
        assert compose_out == "add" or order in ROOT_FIRST
        self.compose_out = compose_out
        assert out_drop == 0.0 or compose_out == "mlp"
        self.out_drop = out_drop
        self.speller = speller
        self.marginal = marginal
        self.canon_aux = canon_aux
        assert order in ORDERS, order
        assert letters in LETTERS, letters
        self.letters = letters
        self.n_buckets = n_buckets
        d = cfg.d_model
        self.vocab = vocab
        self.order = order
        self.cfg = cfg
        self.e_route = nn.Embedding(len(Route), d)
        self.e_part = nn.ModuleDict({k: nn.Embedding(getattr(vocab, k), d) for k in PARTS})
        self.e_mem = nn.Embedding(vocab.memory, d)
        self.e_char = nn.Embedding(vocab.chars, d, padding_idx=0)
        if letters == "ngram":
            self.e_ngram = nn.Embedding(n_buckets, d)
        if inputs == "letters" or letters == "gru":  # letter encoder: a GRU, both directions
            self.le_emb = nn.Embedding(vocab.chars, d_speller, padding_idx=0)
            self.le_gru = nn.GRU(d_speller, d_speller, batch_first=True, bidirectional=True)
            self.le_out = nn.Linear(2 * d_speller, d)
        self.backbone = Backbone(cfg)

        self.head_route = nn.Linear(d, len(Route), bias=False)
        self.head_pattern = nn.Linear(d, vocab.pattern, bias=False)
        # Output-side condition embeddings for the chain. norm_second normalizes the input
        # of the second head (root for pattern_root, pattern for root_pattern).
        self.c_pattern = nn.Embedding(vocab.pattern, d)
        self.c_root = nn.Embedding(vocab.root, d)
        self.c_prefix = nn.Embedding(vocab.prefix, d)
        self.norm_second = nn.RMSNorm(d)
        self.norm_prefix = nn.RMSNorm(d)
        self.norm_suffix = nn.RMSNorm(d)
        self.head_root = nn.Linear(d, vocab.root, bias=False)
        self.head_prefix = nn.Linear(d, vocab.prefix, bias=False)
        self.head_suffix = nn.Linear(d, vocab.suffix, bias=False)
        self.head_mem = nn.Linear(d, vocab.memory, bias=False)
        if order == "prefix_root_pattern":  # normalizes the root head's input (ctx + prefix)
            self.norm_first = nn.RMSNorm(d)
        if order in ("mix", "backoff"):  # context-only root head and the per-word mix weight
            self.head_root_ctx = nn.Linear(d, vocab.root, bias=False)
            self.head_mix = nn.Linear(d, 1, bias=False)
        if order == "backoff":  # the two heads' entropies as extra inputs to the mix weight
            self.head_mix_ent = nn.Linear(2, 1)
        # Speller for SOUND words.
        self.sp_init = nn.Linear(d, d_speller)
        self.sp_emb = nn.Embedding(vocab.chars, d_speller)
        if speller == "gru":
            self.sp_gru = nn.GRU(d_speller, d_speller, batch_first=True)
        else:  # letter-level transformer decoder with the slot state as prefix (HAT-style)
            self.sp_dec = Backbone(
                BackboneConfig(d_speller, sp_layers, max(1, d_speller // 64), max_len=MAX_LETTERS)
            )
        self.sp_out = nn.Linear(d_speller, vocab.chars, bias=False)
        if root_head in ("both", "split"):
            self.head_mix = nn.Linear(d, 1, bias=False)
        self.root_mlp: nn.Sequential | None = None
        if root_mlp:  # a residual MLP before the root table: more depth for the root choice
            self.root_mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
            nn.init.zeros_(cast(nn.Linear, self.root_mlp[2]).weight)
            nn.init.zeros_(cast(nn.Linear, self.root_mlp[2]).bias)
        if pattern_head == "spell":
            assert pattern_chars is not None
            self.register_buffer("pat_chars", pattern_chars.clone())
            n_pc = int(pattern_chars.max()) + 1
            self.pat_init = nn.Linear(d, d_speller)
            self.pat_emb = nn.Embedding(n_pc, d_speller)
            self.pat_gru = nn.GRU(d_speller, d_speller, batch_first=True)
            self.head_pat = nn.Linear(d_speller, n_pc, bias=False)
        if suffix_head == "spell":
            assert suffix_chars is not None
            self.register_buffer("suf_chars", suffix_chars.clone())
            n_sc = int(suffix_chars.max()) + 1
            self.suf_init = nn.Linear(d, d_speller)
            self.suf_emb = nn.Embedding(n_sc, d_speller)
            self.suf_gru = nn.GRU(d_speller, d_speller, batch_first=True)
            self.head_suf = nn.Linear(d_speller, n_sc, bias=False)
        if root_head == "product":
            assert root_radicals is not None
            n_rad = int(root_radicals.max()) + 1
            a_pos, a_pair = letter_features(root_radicals, n_rad)
            self.register_buffer("a_pos", a_pos, persistent=False)
            self.register_buffer("a_pair", a_pair, persistent=False)
            self.head_pos = nn.Linear(d, a_pos.shape[0], bias=False)
            self.head_pair = nn.Linear(d, a_pair.shape[0], bias=False)
        if root_head in ("radicals", "both", "split"):
            assert root_radicals is not None
            self.register_buffer("root_rad", root_radicals.clone())
            n_rad = int(root_radicals.max()) + 1
            self.rad_init = nn.Linear(d, d_speller)
            self.rad_emb = nn.Embedding(n_rad, d_speller)
            self.rad_gru = nn.GRU(d_speller, d_speller, batch_first=True)
            self.head_rad = nn.Linear(d_speller, n_rad, bias=False)
        init_weights(self)
        # The pattern as a transformation of the root's input vector. Both start as the
        # identity, so the model starts as the additive one.
        if compose_out == "film":
            self.g_root = nn.Embedding(vocab.root, d)
            nn.init.zeros_(self.g_root.weight)
        elif compose_out == "mlp":
            self.out_mlp = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
            nn.init.zeros_(cast(nn.Linear, self.out_mlp[2]).weight)
            nn.init.zeros_(cast(nn.Linear, self.out_mlp[2]).bias)
        if compose == "film":
            self.g_pattern = nn.Embedding(vocab.pattern, d)
            nn.init.zeros_(self.g_pattern.weight)
        elif compose == "lowrank":
            self.u_pattern = nn.Embedding(vocab.pattern, COMPOSE_RANK * d)
            self.v_pattern = nn.Embedding(vocab.pattern, COMPOSE_RANK * d)
            nn.init.zeros_(self.u_pattern.weight)
            nn.init.normal_(self.v_pattern.weight, std=d**-0.5)
        # Modules an ablation never uses are removed, so its parameter count is its own.
        unused = [*(("e_part", "e_mem", "e_char") if inputs == "letters" else ())]
        unused += ("e_char",) if letters == "gru" else ()
        unused += ("e_part",) if no_morph else ()
        unused += MORPH_HEADS if spell_only or no_morph else ()
        unused += ("head_mem",) if spell_only else ()
        for name in unused:
            delattr(self, name)

    # ---- input -------------------------------------------------------------------------
    def whole_words(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """no_morph: a word the analyzer split counts as a whole word, with its memory id
        if it has one and spelled otherwise. Slots of the other routes are unchanged."""
        route = b["route"]
        whole = torch.where(b["memory"] >= 0, int(Route.MEMORY), int(Route.SOUND))
        return {**b, "route": torch.where(route == Route.MORPH, whole, route)}

    def embed(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.no_morph:
            b = self.whole_words(b)
        route = b["route"]
        if self.inputs == "letters":
            word = route != Route.EOD
            kind = torch.where(word, int(Route.SOUND), int(Route.EOD))
            out_l: torch.Tensor = self.e_route(kind) + self.encode_letters(b["sound"], word)
            return out_l
        x = self.e_route(route)
        morph = (route == Route.MORPH).unsqueeze(-1)
        for k in () if self.no_morph else PARTS:
            e, _ = _emb(cast(nn.Embedding, self.e_part[k]), b[k])
            if k == "root" and self.compose != "add":
                e = self.transform_root(e, b["pattern"])
            x = x + e * morph
        e, _ = _emb(self.e_mem, b["memory"])
        x = x + e
        sound = b["sound"]  # B×T×L, PAD = 0
        if self.letters == "gru":  # spelled-out words, their letters read in order
            out_g: torch.Tensor = x + self.encode_letters(sound, route == Route.SOUND)
            return out_g
        n = (sound > 1).sum(-1, keepdim=True).clamp(min=1)
        if self.letters == "ngram":
            out_ng: torch.Tensor = x + self.ngram_pool(sound)
            return out_ng
        pooled = self.e_char(sound).sum(-2) / n
        if self.letters == "sound":  # M1: only spelled-out words show their letters
            pooled = pooled * (route == Route.SOUND).unsqueeze(-1)
        out: torch.Tensor = x + pooled
        return out

    def encode_letters(self, sound: torch.Tensor, word: torch.Tensor) -> torch.Tensor:
        """One vector per word from its letters alone (B×T×L → B×T×d); zero where not a word.

        The last state of a GRU read left to right and of one read right to left, joined
        and projected. Sequences are packed, so padding never enters the GRU.
        """
        s = sound.reshape(-1, sound.shape[-1])
        lens = (s > 0).sum(1)
        ok = word.reshape(-1) & (lens > 0)
        out = self.le_out.weight.new_zeros(s.shape[0], self.cfg.d_model)
        if bool(ok.any()):
            packed = nn.utils.rnn.pack_padded_sequence(
                self.le_emb(s[ok]), lens[ok].cpu(), batch_first=True, enforce_sorted=False
            )
            _, last = self.le_gru(packed)
            v = self.le_out(torch.cat([last[0], last[1]], -1))
            out = out.to(v.dtype).index_put((ok.nonzero().squeeze(1),), v)
        return out.reshape(*sound.shape[:-1], -1)

    def transform_root(self, e: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
        """The root's vector after its pattern acted on it (identity where there is none)."""
        if self.compose == "film":
            g, _ = _emb(self.g_pattern, pattern)
            out: torch.Tensor = e * (1 + g)
            return out
        u, _ = _emb(self.u_pattern, pattern)
        v, _ = _emb(self.v_pattern, pattern)
        u = u.reshape(*u.shape[:-1], COMPOSE_RANK, -1)
        v = v.reshape(*v.shape[:-1], COMPOSE_RANK, -1)
        coef = (v * e.unsqueeze(-2)).sum(-1, keepdim=True)  # one number per rank
        out = e + (u * coef).sum(-2)
        return out

    def ngram_pool(self, sound: torch.Tensor) -> torch.Tensor:
        """Mean of hashed letter 1- to 4-gram embeddings of each word (BLT-style).

        The word is framed by EOW (=1) on both sides, so n-grams at the edges differ from
        those inside. Windows that touch padding are dropped.
        """
        shape = sound.shape[:-1]
        x = F.pad(sound.reshape(-1, sound.shape[-1]), (1, 0), value=1)  # (N, L+1)
        idx, wts = [], []
        for n in NGRAMS:
            if x.shape[1] < n:
                continue
            w = x.unfold(1, n, 1)  # (N, L+2-n, n)
            ok = (w > 0).all(-1)
            h = torch.full_like(w[..., 0], n)
            for k in range(n):
                h = (h * 1_000_003 + w[..., k]) % 2_147_483_647
            idx.append(h % self.n_buckets)
            wts.append(ok.to(torch.float32))
        i, wt = torch.cat(idx, 1), torch.cat(wts, 1)
        wt = wt / wt.sum(1, keepdim=True).clamp(min=1)
        out = F.embedding_bag(i, self.e_ngram.weight, per_sample_weights=wt, mode="sum")
        return out.reshape(*shape, -1)

    # ---- loss --------------------------------------------------------------------------
    def forward(
        self, b: dict[str, torch.Tensor], per_slot: bool = False, alts: bool = False
    ) -> dict[str, torch.Tensor]:
        """Sum of NLL (nats) over target slots 1..T, split by component, plus counts.

        With ``per_slot`` the result also has ``per_slot``: NLL of each target slot (B·T),
        and ``per_<component>``: that component's NLL of each target slot (0 where absent).
        """
        inp = {k: v[:, :-1] for k, v in b.items()}
        tgt = {k: v[:, 1:].reshape(-1, *v.shape[2:]) for k, v in b.items()}
        h = self.backbone(self.embed(inp))
        h = h.reshape(-1, h.shape[-1])
        if self.spell_only:
            return self.forward_spell(h, tgt, per_slot)
        if self.no_morph:
            tgt = self.whole_words(tgt)
        route = tgt["route"]
        cap = self.cfg.softcap
        per = F.cross_entropy(softcap(self.head_route(h).float(), cap), route, reduction="none")
        out: dict[str, torch.Tensor] = {"route": per.sum()}

        if per_slot:
            out["per_route"] = per

        def add(name: str, mask: torch.Tensor, nll: torch.Tensor) -> None:
            nonlocal per
            out[name] = nll.sum()
            where = mask.nonzero().squeeze(1)
            per = per.index_add(0, where, nll.to(per.dtype))
            if per_slot:
                out[f"per_{name}"] = torch.zeros_like(per).index_add(0, where, nll.to(per.dtype))

        if self.no_morph:  # no root-and-pattern chain: its parts cost nothing
            for k in PARTS:
                add(k, route == Route.MORPH, per.new_zeros(0))
        else:
            self.morph_chain(h, tgt, add)
        mem = route == Route.MEMORY
        mem_logits = softcap(self.head_mem(h[mem]).float(), cap)
        add("memory", mem, F.cross_entropy(mem_logits, tgt["memory"][mem], reduction="none"))
        snd = route == Route.SOUND
        add("sound", snd, self.spell_nll(h[snd], tgt["sound"][snd]))
        out["nll"] = per.sum()
        if alts or self.marginal:
            # Every word string can come from several derivations; the canonical one is
            # scored above. Marginal NLL = -log sum over all of them (always <= canonical).
            via_mem, via_sound = self.alt_logps(h, tgt)
            lp = torch.logsumexp(torch.stack([-per, via_mem, via_sound]), 0)
            out["marginal"] = -lp.sum()
            if self.marginal:  # train on the marginal likelihood (latent derivation)
                canon = per
                per = -lp
                out["nll"] = out["marginal"]
                if self.training and self.canon_aux > 0:
                    # Value: the marginal NLL. Gradient adds the canonical NLL, so the
                    # canonical route keeps learning even when spelling takes the mass.
                    aux = self.canon_aux * canon.sum()
                    out["nll"] = out["nll"] + aux - aux.detach()
            if per_slot:
                out["per_marginal"] = -lp
        out["n_slots"] = torch.tensor(route.numel(), device=h.device)
        if per_slot:
            out["per_slot"] = per
        return out

    def morph_chain(
        self,
        h: torch.Tensor,
        tgt: dict[str, torch.Tensor],
        add: Callable[[str, torch.Tensor, torch.Tensor], None],
    ) -> None:
        """NLL of the parts of every MORPH target, in the chain order; each part's NLL
        is handed to ``add`` (name, slot mask, NLL of the masked slots)."""
        route = tgt["route"]
        cap = self.cfg.softcap
        m = route == Route.MORPH
        hm = h[m]
        p, r, a, s = (tgt[k][m] for k in ("pattern", "root", "prefix", "suffix"))
        cp, cr = self.c_pattern(p), self.c_root(r)
        cpr = cp + cr  # both stems known: condition for the affixes
        ca = cpr + self.c_prefix(a)

        def ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(softcap(logits.float(), cap), y, reduction="none")

        dev = tgt["devpair"][m].bool() if self.training and "devpair" in tgt else None
        if self.order == "pattern_root":
            add("pattern", m, ce(self.head_pattern(hm), p))
            hc = self.norm_second(hm + cp)
            add("root", m, self.root_nll(hc, r, dev))
        elif self.order == "root_pattern":
            add("root", m, self.root_nll(hm, r, dev))
            hr = self.norm_second(self.root_on_context(hm, r, cr))
            if self.pattern_head == "spell":
                add("pattern", m, self.pattern_nll(hr, p))
            else:
                add("pattern", m, ce(self.head_pattern(hr), p))
        elif self.order == "prefix_root_pattern":
            ca0 = self.c_prefix(a)
            add("root", m, self.root_nll(self.norm_first(hm + ca0), r, dev))
            hr = self.norm_second(self.root_on_context(hm + ca0, r, cr))
            if self.pattern_head == "spell":
                add("pattern", m, self.pattern_nll(hr, p))
            else:
                add("pattern", m, ce(self.head_pattern(hr), p))
        elif self.order == "mix":
            add("pattern", m, ce(self.head_pattern(hm), p))
            hc = self.norm_second(hm + cp)
            g = self.head_mix(hc).float().squeeze(-1)
            lp_cond = -ce(self.head_root(hc), r)
            lp_ctx = -ce(self.head_root_ctx(hm), r)
            mixed = torch.logaddexp(F.logsigmoid(g) + lp_cond, F.logsigmoid(-g) + lp_ctx)
            add("root", m, -mixed)
        elif self.order == "backoff":
            add("pattern", m, ce(self.head_pattern(hm), p))
            hc = self.norm_second(hm + cp)
            ls_cond = F.log_softmax(softcap(self.head_root(hc).float(), cap), -1)
            ls_ctx = F.log_softmax(softcap(self.head_root_ctx(hm).float(), cap), -1)
            ent = torch.stack([-(ls.exp() * ls).sum(-1) for ls in (ls_cond, ls_ctx)], -1)
            g = (self.head_mix(hc).float() + self.head_mix_ent(ent.detach())).squeeze(-1)
            lp_cond = ls_cond.gather(1, r[:, None]).squeeze(1)
            lp_ctx = ls_ctx.gather(1, r[:, None]).squeeze(1)
            if self.training and "devpair" in tgt:
                dev = tgt["devpair"][m].bool()
                lp_cond = torch.where(dev, lp_cond.detach(), lp_cond)
            mixed = torch.logaddexp(F.logsigmoid(g) + lp_cond, F.logsigmoid(-g) + lp_ctx)
            add("root", m, -mixed)
        else:  # independent: an unseen pair costs only what its root and pattern cost
            add("pattern", m, ce(self.head_pattern(hm), p))
            add("root", m, ce(self.head_root(hm), r))
        hp = hm if self.order == "prefix_root_pattern" else hm + cpr
        add("prefix", m, ce(self.head_prefix(self.norm_prefix(hp)), a))
        hs = self.norm_suffix(hm + ca)
        if self.suffix_head == "spell":
            add("suffix", m, self.suffix_nll(hs, s))
        else:
            add("suffix", m, ce(self.head_suffix(hs), s))

    def forward_spell(
        self, h: torch.Tensor, tgt: dict[str, torch.Tensor], per_slot: bool
    ) -> dict[str, torch.Tensor]:
        """spell_only: each target is "a word" or "end of document"; a word is then written
        character by character by the letter decoder. One derivation per word, so the NLL
        is exact and equals the marginal. The other components are reported as zero."""
        word = tgt["route"] != Route.EOD
        kind = torch.where(word, int(Route.SOUND), int(Route.EOD))
        logits = softcap(self.head_route(h).float(), self.cfg.softcap)
        per_route = F.cross_entropy(logits, kind, reduction="none")
        spelled = self.spell_nll(h[word], tgt["sound"][word]).to(per_route.dtype)
        per_sound = torch.zeros_like(per_route).index_add(0, word.nonzero().squeeze(1), spelled)
        per = per_route + per_sound
        absent = (*PARTS, "memory")
        out = {"route": per_route.sum(), "sound": per_sound.sum(), "nll": per.sum()}
        out.update({k: per.new_zeros(()) for k in absent})
        out["marginal"] = out["nll"]
        out["n_slots"] = torch.tensor(word.numel(), device=h.device)
        if per_slot:
            out.update(per_slot=per, per_marginal=per, per_route=per_route, per_sound=per_sound)
            out.update({f"per_{k}": torch.zeros_like(per) for k in absent})
        return out

    def root_on_context(self, h: torch.Tensor, r: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
        """The pattern head's input: the context vector after the chosen root acted on it."""
        if self.compose_out == "film":
            h = h * (1 + self.g_root(r))
        out: torch.Tensor = h + cr
        if self.compose_out == "mlp":
            seen = cr
            if self.training and self.out_drop > 0:
                # Hide the root from the MLP on a share of words, so the pattern step
                # keeps a path that does not depend on which root it is.
                keep = torch.rand(cr.shape[0], 1, device=cr.device) >= self.out_drop
                seen = cr * keep
            out = out + self.out_mlp(torch.cat([h, seen], -1))
        return out

    def alt_logps(
        self, h: torch.Tensor, tgt: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """log p of each target word through its non-canonical derivations.

        Returns (via MEMORY, via SOUND), -inf where impossible. A MORPH word that is also in
        the 30k memory can come out as its memory id; any MORPH or MEMORY word can be
        spelled. SOUND and EOD slots have no alternative (MEMORY words have no valid MORPH
        split by construction).
        """
        cap = self.cfg.softcap
        route = tgt["route"]
        lr = F.log_softmax(softcap(self.head_route(h).float(), cap), -1)
        neg = torch.full_like(lr[:, 0], float("-inf"))
        if self.spell_only:  # spelling is the only derivation
            return neg, neg
        if self.no_morph:  # only memory words have a second derivation: spelled
            tgt = self.whole_words(tgt)
            route = tgt["route"]
        m = (route == Route.MORPH) & (tgt["memory"] >= 0)
        lm = F.log_softmax(softcap(self.head_mem(h[m]).float(), cap), -1)
        pm = lr[m, int(Route.MEMORY)] + lm.gather(1, tgt["memory"][m, None]).squeeze(1)
        via_mem = neg.index_put((m.nonzero().squeeze(1),), pm)
        s = (route == Route.MORPH) | (route == Route.MEMORY)
        ps = lr[s, int(Route.SOUND)] - self.spell_nll(h[s], tgt["sound"][s])
        via_sound = neg.index_put((s.nonzero().squeeze(1),), ps)
        return via_mem, via_sound

    def letter_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Letter score of every root: radicals at their positions + adjacent radical pairs."""
        a_pos = cast(torch.Tensor, self.a_pos)
        a_pair = cast(torch.Tensor, self.a_pair)
        pos = self.head_pos(h) @ a_pos.to(h.dtype)
        pair = self.head_pair(h) @ a_pair.to(h.dtype)
        return (pos + pair).float()

    def root_nll(
        self, h: torch.Tensor, r: torch.Tensor, dev: torch.Tensor | None = None
    ) -> torch.Tensor:
        """NLL per word of the root under the configured root head, from state h."""
        cap = self.cfg.softcap

        def ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(softcap(logits.float(), cap), y, reduction="none")

        hi = h if self.root_mlp is None else h + self.root_mlp(h)
        if self.root_head == "radicals":
            return self.radical_nll(h, r)
        if self.root_head == "product":
            let = self.letter_logits(h)
            nll = ce(self.head_root(hi).float() + let, r)
            if self.training:  # value: the product NLL; gradient adds letters alone
                alone = ce(let, r)
                nll = nll + alone - alone.detach()
            return nll
        if self.root_head in ("both", "split"):
            g = self.head_mix(h).float().squeeze(-1)
            lp_id = -ce(self.head_root(hi), r)
            lp_rad = -self.radical_nll(h, r)
            mixed = torch.logaddexp(F.logsigmoid(g) + lp_id, F.logsigmoid(-g) + lp_rad)
            if self.root_head == "split":
                # Value: the mixed NLL. Gradient: each head's own NLL, plus the mixed NLL
                # for the gate alone (heads detached).
                gate = -torch.logaddexp(
                    F.logsigmoid(g) + lp_id.detach(), F.logsigmoid(-g) + lp_rad.detach()
                )
                own = -(lp_id + lp_rad)
                if dev is not None:  # dev pairs train the gate only
                    own = torch.where(dev, own.detach(), own)
                surr = gate + own
                mixed = mixed.detach() - surr + surr.detach()
            return -mixed
        return ce(self.head_root(hi), r)

    def radical_nll(self, h: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
        """NLL per word of the root written as radicals, then <end>."""
        rad = cast(torch.Tensor, self.root_rad)[root]  # N×5
        return self._seq_nll(h, rad, self.rad_init, self.rad_emb, self.rad_gru, self.head_rad)

    def pattern_nll(self, h: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
        """NLL per word of the pattern written character by character, then <end>."""
        seq = cast(torch.Tensor, self.pat_chars)[pattern]  # N×MAX_PATTERN
        return self._seq_nll(h, seq, self.pat_init, self.pat_emb, self.pat_gru, self.head_pat)

    def suffix_nll(self, h: torch.Tensor, suffix: torch.Tensor) -> torch.Tensor:
        """NLL per word of the suffix written character by character, then <end>."""
        seq = cast(torch.Tensor, self.suf_chars)[suffix]  # N×MAX_PATTERN
        return self._seq_nll(h, seq, self.suf_init, self.suf_emb, self.suf_gru, self.head_suf)

    def _seq_nll(
        self,
        h: torch.Tensor,
        seq: torch.Tensor,
        init: nn.Linear,
        emb: nn.Embedding,
        gru: nn.GRU,
        head: nn.Linear,
    ) -> torch.Tensor:
        """NLL of a short PAD-ended id sequence (ids from 1) decoded by a GRU from h."""
        if h.shape[0] == 0:
            return h.new_zeros(0, dtype=torch.float)
        h0 = torch.tanh(init(h)).unsqueeze(0)
        bos = torch.ones_like(seq[:, :1])
        x = emb(torch.cat([bos, seq[:, :-1]], dim=1))
        y, _ = gru(x.to(h0.dtype), h0)
        logits = softcap(head(y).float(), self.cfg.softcap)
        nll = F.cross_entropy(logits.transpose(1, 2), seq, ignore_index=0, reduction="none")
        return nll.sum(1)

    def spell_nll(self, h: torch.Tensor, chars: torch.Tensor) -> torch.Tensor:
        """NLL per word of character sequences (each ends with EOW=1, then PAD=0)."""
        if h.shape[0] == 0:
            return h.new_zeros(0)
        if self.speller == "tf":
            return self._spell_tf(h, chars)
        h0 = torch.tanh(self.sp_init(h)).unsqueeze(0)
        bos = torch.ones_like(chars[:, :1])  # EOW doubles as begin-of-word
        x = self.sp_emb(torch.cat([bos, chars[:, :-1]], dim=1))
        y, _ = self.sp_gru(x.to(h0.dtype), h0)
        logits = softcap(self.sp_out(y).float(), self.cfg.softcap)
        nll = F.cross_entropy(logits.transpose(1, 2), chars, ignore_index=0, reduction="none")
        return nll.sum(1)

    def _spell_tf(self, h: torch.Tensor, chars: torch.Tensor) -> torch.Tensor:
        """Transformer speller: [proj(h), c_0 .. c_{L-2}] -> c_0 .. c_{L-1}, causal.

        Words are sorted by length and run in chunks, each cut to its own longest word, so
        one long word does not pad the whole batch.
        """
        lens = (chars > 0).sum(1)
        order = torch.argsort(lens)
        nll = torch.zeros(h.shape[0], device=h.device)
        for idx in torch.split(order, SPELL_CHUNK):
            w = int(lens[idx].max())
            c = chars[idx, :w]
            x0 = self.sp_init(h[idx]).unsqueeze(1)
            x = torch.cat([x0, self.sp_emb(c[:, :-1]).to(x0.dtype)], 1)
            logits = softcap(self.sp_out(self.sp_dec(x)).float(), self.cfg.softcap)
            part = F.cross_entropy(logits.transpose(1, 2), c, ignore_index=0, reduction="none")
            nll = nll.index_put((idx,), part.sum(1))
        return nll


class CharLM(nn.Module):
    """Character baseline with the same backbone (tied input/output embedding)."""

    def __init__(self, n_chars: int, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(n_chars, cfg.d_model)
        self.backbone = Backbone(cfg)
        init_weights(self)

    def forward(self, ids: torch.Tensor, per_slot: bool = False) -> dict[str, torch.Tensor]:
        h = self.backbone(self.emb(ids[:, :-1]))
        logits = softcap((h @ self.emb.weight.T).float(), self.cfg.softcap)
        per = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none").reshape(-1)
        out = {"nll": per.sum(), "n_slots": torch.tensor(per.numel(), device=ids.device)}
        if per_slot:
            out["per_slot"] = per
        return out


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
