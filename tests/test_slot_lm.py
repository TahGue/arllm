from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from arllm.model.backbone import BackboneConfig  # noqa: E402
from arllm.model.slot_lm import (  # noqa: E402
    CharLM,
    SlotLM,
    SlotVocab,
    pattern_char_table,
    root_radical_table,
)
from arllm.tokenizer.slots import Route  # noqa: E402


def toy_batch(b: int = 2, t: int = 6, width: int = 5) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    route = torch.randint(0, len(Route), (b, t + 1), generator=g)
    morph = route == Route.MORPH

    def part(n: int) -> torch.Tensor:
        return torch.where(morph, torch.randint(0, n, (b, t + 1), generator=g), -1)

    sound = torch.randint(2, 20, (b, t + 1, width), generator=g)
    sound[..., -1] = 1  # EOW
    sound[..., 3] = torch.where(route == Route.SOUND, sound[..., 3], 1)
    sound[..., 4] = torch.where(route == Route.SOUND, sound[..., 4], 0)
    return {
        "route": route,
        "root": part(7),
        "pattern": part(5),
        "prefix": part(3),
        "suffix": part(4),
        "memory": torch.where(
            route == Route.MEMORY, torch.randint(0, 9, (b, t + 1), generator=g), -1
        ),
        "sound": sound,
    }


def test_slot_lm_loss_is_finite_and_backprops() -> None:
    model = SlotLM(SlotVocab(7, 5, 3, 4, 9, 20), BackboneConfig(32, 2, 2, max_len=16), d_speller=16)
    out = model(toy_batch())
    assert torch.isfinite(out["nll"]) and out["nll"] > 0
    assert int(out["n_slots"]) == 2 * 6
    out["nll"].backward()


COMPONENTS = ("route", "pattern", "root", "prefix", "suffix", "memory", "sound")


@pytest.mark.parametrize("order", ["pattern_root", "root_pattern", "independent", "mix", "backoff"])
def test_per_slot_sums_to_total(order: str) -> None:
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        order=order,
    )
    out = model(toy_batch(), per_slot=True)
    parts = sum(out[k] for k in COMPONENTS)
    assert out["per_slot"].shape == (12,)
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    assert torch.allclose(parts, out["nll"], atol=1e-4)
    per_parts = sum(out[f"per_{k}"] for k in COMPONENTS)
    assert torch.allclose(per_parts, out["per_slot"], atol=1e-4)


def test_chain_order_conditioning() -> None:
    """The second head sees the first target, never the reverse.

    Only the last slot is changed: it is a target and never an input, so the backbone states
    are identical and any change in a loss comes from the in-slot chain.
    """
    b = toy_batch(b=1)
    b["route"][:, -1] = Route.MORPH
    for k in ("root", "pattern", "prefix", "suffix"):
        b[k][:, -1] = 1 if b[k][0, -1] < 0 else b[k][0, -1]
    b["memory"][:, -1] = -1
    for order, first, second in (("root_pattern", "root", "pattern"),
                                 ("pattern_root", "pattern", "root")):  # fmt: skip
        torch.manual_seed(0)
        model = SlotLM(
            SlotVocab(7, 5, 3, 4, 9, 20),
            BackboneConfig(32, 2, 2, max_len=16),
            d_speller=16,
            order=order,
        ).eval()
        alt = {k: v.clone() for k, v in b.items()}
        n = 7 if first == "root" else 5
        alt[first][:, -1] = (b[first][:, -1] + 1) % n
        with torch.no_grad():
            o1, o2 = model(b), model(alt)
        assert not torch.allclose(o1[second], o2[second])  # second head sees first target
        alt = {k: v.clone() for k, v in b.items()}
        n = 5 if first == "root" else 7
        alt[second][:, -1] = (b[second][:, -1] + 1) % n
        with torch.no_grad():
            o3 = model(alt)
        assert torch.allclose(o1[first], o3[first])  # first head is blind to second target


def test_slot_lm_is_causal() -> None:
    """Changing the last input slot must not change the loss of earlier targets."""
    torch.manual_seed(0)
    model = SlotLM(SlotVocab(7, 5, 3, 4, 9, 20), BackboneConfig(32, 2, 2, max_len=16), d_speller=16)
    model.eval()
    b = toy_batch(b=1)
    short = {k: v[:, :-1] for k, v in b.items()}
    h1 = model.backbone(model.embed({k: v[:, :-1] for k, v in short.items()}))
    h2 = model.backbone(model.embed({k: v[:, :-1] for k, v in b.items()}))
    assert torch.allclose(h1, h2[:, : h1.shape[1]], atol=1e-5)


def test_char_lm() -> None:
    model = CharLM(30, BackboneConfig(32, 2, 2, max_len=16))
    out = model(torch.randint(0, 30, (2, 9)))
    assert torch.isfinite(out["nll"])


def test_stability_options() -> None:
    """QK-norm, zero-init output projections and logit soft cap: finite, causal, capped."""
    torch.manual_seed(0)
    cfg = BackboneConfig(32, 2, 2, max_len=16, qk_norm=True, zero_init=True, softcap=5.0)
    model = SlotLM(SlotVocab(7, 5, 3, 4, 9, 20), cfg, d_speller=16)
    for blk in model.backbone.blocks:
        assert not blk.proj.weight.any() and not blk.down.weight.any()
    out = model(toy_batch())
    assert torch.isfinite(out["nll"])
    out["nll"].backward()
    # A capped head can never be more than 2·cap nats sure, so no slot loss exceeds this bound.
    per = model(toy_batch(), per_slot=True)["per_route"]
    assert float(per.detach().max()) <= 2 * 5.0 + torch.log(torch.tensor(4.0)).item() + 1e-4
    char = CharLM(30, cfg)
    assert torch.isfinite(char(torch.randint(0, 30, (2, 9)))["nll"])


@pytest.mark.parametrize("letters", ["mean", "ngram"])
def test_letters_on_every_word(letters: str) -> None:
    """Letter input reaches MORPH/MEMORY words, stays causal, and the loss backprops."""
    torch.manual_seed(0)
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    cfg = BackboneConfig(32, 2, 2, max_len=16)
    model = SlotLM(vocab, cfg, d_speller=16, letters=letters, n_buckets=64)
    base = SlotLM(vocab, cfg, d_speller=16)
    b = toy_batch()
    inp = {k: v[:, :-1] for k, v in b.items()}
    changed = {k: v.clone() for k, v in inp.items()}
    changed["sound"][..., 0] = 7  # different first letter of every word
    non_sound = inp["route"] != 2
    assert not torch.allclose(model.embed(inp)[non_sound], model.embed(changed)[non_sound])
    assert torch.allclose(base.embed(inp)[non_sound], base.embed(changed)[non_sound])
    out = model(b)
    assert torch.isfinite(out["nll"])
    out["nll"].backward()
    model.eval()
    short = {k: v[:, :-1] for k, v in inp.items()}
    h1 = model.backbone(model.embed(short))
    h2 = model.backbone(model.embed(inp))
    assert torch.allclose(h1, h2[:, : h1.shape[1]], atol=1e-5)


def test_marginal_over_derivations() -> None:
    """Summing over derivations never costs more than the canonical one, and trains."""
    torch.manual_seed(0)
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    cfg = BackboneConfig(32, 2, 2, max_len=16)
    b = toy_batch()
    b["memory"] = torch.where(b["route"] == Route.SOUND, -1, b["memory"].clamp(min=0))
    model = SlotLM(vocab, cfg, d_speller=16)
    out = model(b, per_slot=True, alts=True)
    assert torch.all(out["per_marginal"] <= out["per_slot"] + 1e-5)
    snd_or_eod = (b["route"][:, 1:] >= Route.SOUND).reshape(-1)
    assert torch.allclose(out["per_marginal"][snd_or_eod], out["per_slot"][snd_or_eod])
    assert float(out["marginal"].detach()) < float(out["nll"].detach())
    lat = SlotLM(vocab, cfg, d_speller=16, marginal=True)
    o = lat(b)
    assert torch.isfinite(o["nll"]) and torch.allclose(o["nll"], o["marginal"])
    o["nll"].backward()
    assert lat.head_mem.weight.grad is not None and lat.head_mem.weight.grad.any()


def test_transformer_speller() -> None:
    """The tf speller scores each word on its own (chunking and length-sorting don't leak)."""
    torch.manual_seed(0)
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    model = SlotLM(vocab, BackboneConfig(32, 2, 2, max_len=16), d_speller=16, speller="tf")
    model.eval()
    chars = torch.tensor([[5, 6, 1, 0, 0], [7, 1, 0, 0, 0], [5, 6, 8, 9, 1]])
    h = torch.randn(3, 32)
    full = model.spell_nll(h, chars)
    one = torch.stack([model.spell_nll(h[i : i + 1], chars[i : i + 1])[0] for i in range(3)])
    assert torch.allclose(full, one, atol=1e-5)
    # The letters themselves are scored: changing two of them changes the word's loss.
    a = model.spell_nll(h[2:], torch.tensor([[5, 6, 8, 9, 1]]))
    b = model.spell_nll(h[2:], torch.tensor([[5, 6, 4, 4, 1]]))
    assert not torch.allclose(a, b)
    out = SlotLM(vocab, BackboneConfig(32, 2, 2, max_len=16), d_speller=16, speller="tf")(
        toy_batch()
    )
    assert torch.isfinite(out["nll"])
    out["nll"].backward()


def test_independent_stems() -> None:
    """With order="independent", neither stem head sees the other stem's target."""
    b = toy_batch(b=1)
    b["route"][:, -1] = Route.MORPH
    for k in ("root", "pattern", "prefix", "suffix"):
        b[k][:, -1] = 1
    b["memory"][:, -1] = -1
    torch.manual_seed(0)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        order="independent",
    ).eval()
    for first, second, n in (("root", "pattern", 7), ("pattern", "root", 5)):
        alt = {k: v.clone() for k, v in b.items()}
        alt[first][:, -1] = (b[first][:, -1] + 1) % n
        with torch.no_grad():
            o1, o2 = model(b), model(alt)
        assert torch.allclose(o1[second], o2[second])


def test_mixed_root_head() -> None:
    """order="mix": the root loss is a proper mixture, between its two heads' losses."""
    torch.manual_seed(0)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        order="mix",
    )
    out = model(toy_batch())
    assert torch.isfinite(out["nll"])
    out["nll"].backward()
    assert model.head_root_ctx.weight.grad is not None and model.head_mix.weight.grad is not None
    # The last slot is only a target, so varying its root leaves the context fixed: the
    # mixed root probabilities over all roots must sum to 1.
    b = toy_batch(b=1)
    b["route"][:, -1] = Route.MORPH
    for k in ("pattern", "prefix", "suffix"):
        b[k][:, -1] = 1
    b["memory"][:, -1] = -1
    model.eval()
    tot = torch.tensor(0.0)
    for r in range(7):
        alt = {k: v.clone() for k, v in b.items()}
        alt["root"][:, -1] = r
        with torch.no_grad():
            tot = tot + torch.exp(-model(alt, per_slot=True)["per_root"][-1])
    assert torch.allclose(tot, torch.tensor(1.0), atol=1e-4)


def test_backoff_dev_pairs() -> None:
    """order="backoff": dev-pair words train the mix weight but never the conditional head."""
    torch.manual_seed(0)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        order="backoff",
    )
    b = toy_batch()
    b["route"][:] = Route.MORPH
    for k, n in (("root", 7), ("pattern", 5), ("prefix", 3), ("suffix", 4)):
        b[k] = b[k].clamp(min=0) % n
    b["memory"][:] = -1
    b["devpair"] = torch.ones_like(b["route"])
    out = model(b)
    out["root"].backward()
    assert model.head_root.weight.grad is None or not model.head_root.weight.grad.any()
    assert model.head_mix.weight.grad is not None and model.head_mix.weight.grad.any()
    assert model.head_root_ctx.weight.grad is not None and model.head_root_ctx.weight.grad.any()
    model.zero_grad()
    b["devpair"][:] = 0
    model(b)["root"].backward()
    assert model.head_root.weight.grad is not None and model.head_root.weight.grad.any()


def test_radical_root_head() -> None:
    """root_head="radicals": the root is scored letter by letter; per-slot parts still add up."""
    torch.manual_seed(0)
    roots = ["كتب", "قول", "دحرج", "كتم", "علم", "عمل", "بحث"]
    table = root_radical_table(roots)
    assert table.shape == (7, 5) and (table[0, 3] == 1) and (table[2, 4] == 1)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        root_head="radicals",
        root_radicals=table,
    )
    out = model(toy_batch(), per_slot=True)
    assert torch.isfinite(out["nll"])
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    out["nll"].backward()
    assert model.head_rad.weight.grad is not None and model.head_rad.weight.grad.any()
    # Roots sharing letters share probability: over all radical strings the mass is <= 1.
    h = torch.randn(1, 32)
    total = sum(torch.exp(-model.radical_nll(h, torch.tensor([i]))) for i in range(7))
    assert float(total.detach()) <= 1.0 + 1e-5


def test_both_root_heads() -> None:
    """root_head="both": the root loss is a mix of the id and radical heads, between them."""
    torch.manual_seed(0)
    table = root_radical_table(["كتب", "قول", "دحرج", "كتم", "علم", "عمل", "بحث"])
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        root_head="both",
        root_radicals=table,
    )
    out = model(toy_batch(), per_slot=True)
    assert torch.isfinite(out["nll"])
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    out["nll"].backward()
    for head in (model.head_rad, model.head_root, model.head_mix):
        assert head.weight.grad is not None and head.weight.grad.any()
    # Mixed root mass over all roots is <= 1 (radical mass on non-roots is wasted).
    h = torch.randn(3, 32)
    r = torch.arange(7)
    with torch.no_grad():
        g = model.head_mix(h).squeeze(-1)[:, None]
        p_id = torch.softmax(model.head_root(h).float(), -1)
        p_rad = torch.stack([torch.exp(-model.radical_nll(h, r[i].expand(3))) for i in r], 1)
        tot = (torch.sigmoid(g) * p_id + torch.sigmoid(-g) * p_rad).sum(-1)
    assert (tot <= 1.0 + 1e-5).all()


def test_split_root_heads() -> None:
    """root_head="split": same value as "both", but each head gets its own loss's gradient."""
    table = root_radical_table(["كتب", "قول", "دحرج", "كتم", "علم", "عمل", "بحث"])
    outs, grads = {}, {}
    for head in ("both", "split"):
        torch.manual_seed(0)
        model = SlotLM(
            SlotVocab(7, 5, 3, 4, 9, 20),
            BackboneConfig(32, 2, 2, max_len=16),
            d_speller=16,
            root_head=head,
            root_radicals=table,
        )
        with torch.no_grad():  # gate at 0.5 for every word
            model.head_mix.weight.fill_(0.0)
        out = model(toy_batch(), per_slot=True)
        out["root"].backward()
        outs[head] = out["root"].detach()
        grads[head] = model.head_rad.weight.grad
    assert torch.allclose(outs["both"], outs["split"], atol=1e-5)
    assert grads["split"] is not None and grads["both"] is not None
    # With gate 0.5 the end-to-end mix scales the radical gradient down; split does not.
    assert grads["split"].abs().sum() > grads["both"].abs().sum()


def test_split_dev_pairs() -> None:
    """root_head="split": dev-pair words train the gate but neither root head."""
    torch.manual_seed(0)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        root_head="split",
        root_radicals=root_radical_table(["كتب", "قول", "دحرج", "كتم", "علم", "عمل", "بحث"]),
    )
    b = toy_batch()
    b["route"][:] = Route.MORPH
    for k, n in (("root", 7), ("pattern", 5), ("prefix", 3), ("suffix", 4)):
        b[k] = b[k].clamp(min=0) % n
    b["memory"][:] = -1
    b["devpair"] = torch.ones_like(b["route"])
    model(b)["root"].backward()
    for head in (model.head_root, model.head_rad):
        assert head.weight.grad is None or not head.weight.grad.any()
    assert model.head_mix.weight.grad is not None and model.head_mix.weight.grad.any()
    model.zero_grad()
    b["devpair"][:] = 0
    model(b)["root"].backward()
    for head in (model.head_root, model.head_rad):
        assert head.weight.grad is not None and head.weight.grad.any()


def test_product_root_head() -> None:
    """root_head="product": id logits + letter scores, normalized over roots (exact NLL)."""
    torch.manual_seed(0)
    table = root_radical_table(["كتب", "قول", "دحرج", "كتم", "علم", "عمل", "بحث"])
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        root_head="product",
        root_radicals=table,
    )
    # كتب and كتم share their first two radicals and the pair between them.
    a_pos, a_pair = model.a_pos, model.a_pair
    assert torch.equal(a_pos.sum(0), torch.tensor([4.0, 4, 5, 4, 4, 4, 4]))
    assert (a_pair[:, 0] * a_pair[:, 3]).sum() == 1
    out = model(toy_batch(), per_slot=True)
    assert torch.isfinite(out["nll"])
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    out["nll"].backward()
    for head in (model.head_root, model.head_pos, model.head_pair):
        assert head.weight.grad is not None and head.weight.grad.any()
    b = toy_batch(b=1)
    b["route"][:, -1] = Route.MORPH
    for k in ("pattern", "prefix", "suffix"):
        b[k][:, -1] = 1
    b["memory"][:, -1] = -1
    model.eval()
    tot = torch.tensor(0.0)
    for r in range(7):
        alt = {k: v.clone() for k, v in b.items()}
        alt["root"][:, -1] = r
        with torch.no_grad():
            tot = tot + torch.exp(-model(alt, per_slot=True)["per_root"][-1])
    assert torch.allclose(tot, torch.tensor(1.0), atol=1e-4)


def test_spelled_pattern_head() -> None:
    """pattern_head="spell": the pattern is written char by char after the root."""
    torch.manual_seed(0)
    patterns = ["1َ2َ3", "مَ1ْ2ُو3", "1َا2ِ3", "1ُ2ُو3", "اِسْتِ1ْ2َ3"]
    table = pattern_char_table(patterns)
    assert table.shape == (5, 16) and table[0, 5] == 1 and table[0, 6] == 0
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        order="root_pattern",
        pattern_head="spell",
        pattern_chars=table,
    )
    out = model(toy_batch(), per_slot=True)
    assert torch.isfinite(out["nll"])
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    out["nll"].backward()
    assert model.head_pat.weight.grad is not None and model.head_pat.weight.grad.any()
    assert model.head_pattern.weight.grad is None or not model.head_pattern.weight.grad.any()
    h = torch.randn(1, 32)
    total = sum(torch.exp(-model.pattern_nll(h, torch.tensor([i]))) for i in range(5))
    assert float(total.detach()) <= 1.0 + 1e-5


def test_spelled_suffix_head() -> None:
    """suffix_head="spell": the suffix is written char by char; works with any order."""
    torch.manual_seed(0)
    table = pattern_char_table(["", "َ", "ُ", "َةُ"])
    assert table[0, 0] == 1 and table[0, 1] == 0 and table[3, 3] == 1
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        suffix_head="spell",
        suffix_chars=table,
    )
    out = model(toy_batch(), per_slot=True)
    assert torch.isfinite(out["nll"])
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    out["nll"].backward()
    assert model.head_suf.weight.grad is not None and model.head_suf.weight.grad.any()
    assert model.head_suffix.weight.grad is None or not model.head_suffix.weight.grad.any()
    h = torch.randn(1, 32)
    total = sum(torch.exp(-model.suffix_nll(h, torch.tensor([i]))) for i in range(4))
    assert float(total.detach()) <= 1.0 + 1e-5


def test_root_first_split_and_mlp() -> None:
    """root_head="split" and root_mlp also work when the root is chosen first."""
    torch.manual_seed(0)
    rad = root_radical_table(["كتب", "علم", "درس", "قول", "ترجم", "فعل", "نصر"])
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    cfg = BackboneConfig(32, 2, 2, max_len=16)
    plain = SlotLM(vocab, cfg, d_speller=16, order="root_pattern")
    mlp = SlotLM(vocab, cfg, d_speller=16, order="root_pattern", root_mlp=True)
    mlp.load_state_dict(plain.state_dict(), strict=False)
    b = toy_batch()
    # The MLP starts at zero, so the model starts as the plain one.
    assert torch.allclose(plain(b)["nll"], mlp(b)["nll"], atol=1e-4)
    model = SlotLM(
        vocab, cfg, d_speller=16, order="root_pattern", root_head="split",
        root_radicals=rad, root_mlp=True,
    )  # fmt: skip
    out = model(b, per_slot=True)
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    out["nll"].backward()
    assert model.head_rad.weight.grad.any() and model.head_root.weight.grad.any()
    assert model.root_mlp[0].weight.grad is not None


def test_prefix_first_order() -> None:
    """order="prefix_root_pattern": the prefix is chosen from the context alone."""
    torch.manual_seed(0)
    table = pattern_char_table(["1َ2َ3", "مَ1ْ2ُو3", "1َا2ِ3", "1ُ2ُو3", "اِسْتِ1ْ2َ3"])
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        order="prefix_root_pattern",
        pattern_head="spell",
        pattern_chars=table,
    )
    b = toy_batch()
    b["route"][:, -1] = Route.MORPH  # the last target word is a root-and-pattern word
    for k, n in (("root", 7), ("pattern", 5), ("prefix", 3), ("suffix", 4)):
        b[k][:, -1] = b[k][:, -1].clamp(min=0) % n
    b["memory"][:, -1] = -1
    out = model(b, per_slot=True)
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    # The prefix cost must not depend on the word's own root; the pattern cost must.
    b2 = {k: v.clone() for k, v in b.items()}
    b2["root"][:, -1] = (b["root"][:, -1] + 1) % 7
    out2 = model(b2, per_slot=True)
    assert torch.allclose(out["per_prefix"], out2["per_prefix"], atol=1e-5)
    assert not torch.allclose(out["per_pattern"], out2["per_pattern"], atol=1e-5)


def test_canonical_aux_loss() -> None:
    """canon_aux: same marginal value, larger gradient on the canonical route's heads."""
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    cfg = BackboneConfig(32, 2, 2, max_len=16)
    b = toy_batch()
    b["memory"] = torch.where(b["route"] == Route.SOUND, -1, b["memory"].clamp(min=0))
    vals, grads = [], []
    for aux in (0.0, 1.0):
        torch.manual_seed(0)
        model = SlotLM(vocab, cfg, d_speller=16, marginal=True, canon_aux=aux)
        o = model(b)
        o["nll"].backward()
        vals.append(o["nll"].detach())
        grads.append(model.head_pattern.weight.grad.abs().sum())
    assert torch.allclose(vals[0], vals[1])
    assert grads[1] > grads[0]


def test_pattern_transforms_root() -> None:
    """compose: the pattern acts on the root's input vector; at the start it is the identity."""
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    cfg = BackboneConfig(32, 2, 2, max_len=16)
    b = toy_batch()
    for compose in ("film", "lowrank"):
        torch.manual_seed(0)
        base = SlotLM(vocab, cfg, d_speller=16)
        torch.manual_seed(0)
        model = SlotLM(vocab, cfg, d_speller=16, compose=compose)
        model.load_state_dict(base.state_dict(), strict=False)
        assert torch.allclose(model.embed(b), base.embed(b), atol=1e-6)
        table = model.g_pattern if compose == "film" else model.u_pattern
        torch.nn.init.normal_(table.weight, std=0.5)
        morph = b["route"] == Route.MORPH
        changed = (model.embed(b) - base.embed(b)).abs().sum(-1) > 1e-5
        assert changed[morph].any() and not changed[~morph].any()
        out = model(b)
        out["nll"].backward()
        assert table.weight.grad is not None and table.weight.grad.abs().sum() > 0


def test_root_transforms_context() -> None:
    """compose_out: the chosen root acts on the pattern head's input; identity at the start."""
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    cfg = BackboneConfig(32, 2, 2, max_len=16)
    table = pattern_char_table(["1َ2َ3", "مَ1ْ2ُو3", "1َا2ِ3", "1ُ2ُو3", "اِسْتِ1ْ2َ3"])
    kw = {"d_speller": 16, "order": "prefix_root_pattern", "pattern_head": "spell"}
    b = toy_batch()
    for compose_out in ("film", "mlp"):
        torch.manual_seed(0)
        base = SlotLM(vocab, cfg, pattern_chars=table, **kw)  # type: ignore[arg-type]
        model = SlotLM(vocab, cfg, pattern_chars=table, compose_out=compose_out, **kw)  # type: ignore[arg-type]
        model.load_state_dict(base.state_dict(), strict=False)
        o0, o1 = base(b, per_slot=True), model(b, per_slot=True)
        assert torch.allclose(o0["per_slot"], o1["per_slot"], atol=1e-3)
        w = model.g_root.weight if compose_out == "film" else model.out_mlp[2].weight
        torch.nn.init.normal_(w, std=0.5)
        o2 = model(b, per_slot=True)
        assert not torch.allclose(o0["per_pattern"], o2["per_pattern"], atol=1e-5)
        for k in ("root", "prefix", "suffix"):
            assert torch.allclose(o0[f"per_{k}"], o2[f"per_{k}"], atol=1e-5)
        o2["nll"].backward()
        assert w.grad is not None and w.grad.abs().sum() > 0


def test_root_hidden_from_out_mlp() -> None:
    """out_drop: in training some words hide the root from the MLP; in eval none do."""
    vocab = SlotVocab(7, 5, 3, 4, 9, 20)
    cfg = BackboneConfig(32, 2, 2, max_len=16)
    table = pattern_char_table(["1َ2َ3", "مَ1ْ2ُو3", "1َا2ِ3", "1ُ2ُو3", "اِسْتِ1ْ2َ3"])
    torch.manual_seed(0)
    model = SlotLM(
        vocab,
        cfg,
        d_speller=16,
        order="prefix_root_pattern",
        pattern_head="spell",
        pattern_chars=table,
        compose_out="mlp",
        out_drop=1.0,
    )
    torch.nn.init.normal_(model.out_mlp[2].weight, std=0.5)
    h, r = torch.randn(6, 32), torch.arange(6)
    cr = model.c_root(r)
    model.train()
    hidden = model.root_on_context(h, r, cr)
    assert torch.allclose(hidden, h + cr + model.out_mlp(torch.cat([h, 0 * cr], -1)))
    model.eval()
    assert not torch.allclose(model.root_on_context(h, r, cr), hidden, atol=1e-4)


def test_spell_only_writes_every_word() -> None:
    """Letter decoder alone: route (word or end of document) plus the word's letters."""
    torch.manual_seed(0)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        speller="tf",
        spell_only=True,
    )
    assert not hasattr(model, "head_root") and not hasattr(model, "head_mem")
    b = toy_batch()
    out = model(b, per_slot=True, alts=True)
    assert torch.allclose(out["route"] + out["sound"], out["nll"], atol=1e-4)
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    assert torch.allclose(out["marginal"], out["nll"])
    assert all(float(out[k]) == 0 for k in ("root", "pattern", "prefix", "suffix", "memory"))
    per_parts = sum(out[f"per_{k}"] for k in COMPONENTS)
    assert torch.allclose(per_parts, out["per_slot"], atol=1e-4)
    out["nll"].backward()

    # The targets' root, pattern, affix and memory ids, and which of the three word routes
    # a word has, do not enter the loss: only its letters do.
    c = {k: v.clone() for k, v in b.items()}
    last = c["route"][:, -1] != Route.EOD
    for k in ("root", "pattern", "prefix", "suffix", "memory"):
        c[k][:, -1] = -1
    c["route"][:, -1] = torch.where(last, int(Route.SOUND), int(Route.EOD))
    assert torch.allclose(model(c)["nll"], model(b)["nll"], atol=1e-4)
    c["route"][:, -1] = int(Route.SOUND)  # make the last target a word in both versions
    d = {k: v.clone() for k, v in c.items()}
    d["sound"][:, -1, 0] = 19 - d["sound"][:, -1, 0] + 2
    last_c = model(c, per_slot=True)["per_sound"].reshape(2, 6)[:, -1]
    last_d = model(d, per_slot=True)["per_sound"].reshape(2, 6)[:, -1]
    assert not torch.isclose(last_c, last_d, rtol=0, atol=1e-6).any()

    inp = {k: v[:, :-1] for k, v in b.items()}
    tgt = {k: v[:, 1:].reshape(-1, *v.shape[2:]) for k, v in b.items()}
    h = model.backbone(model.embed(inp)).reshape(-1, 32)
    via_mem, via_sound = model.alt_logps(h, tgt)
    assert torch.isinf(via_mem).all() and torch.isinf(via_sound).all()


def test_inputs_from_letters_alone() -> None:
    """inputs="letters": the backbone sees a word's letters, never its ids or word route."""
    torch.manual_seed(0)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        speller="tf",
        spell_only=True,
        inputs="letters",
    )
    assert not hasattr(model, "e_part") and not hasattr(model, "e_mem")
    b = toy_batch()
    x = model.embed(b)
    assert x.shape == (2, 7, 32)

    c = {k: v.clone() for k, v in b.items()}
    word = c["route"] != Route.EOD
    for k in ("root", "pattern", "prefix", "suffix", "memory"):
        c[k][:] = -1
    c["route"] = torch.where(word, int(Route.MEMORY), int(Route.EOD))
    assert torch.allclose(model.embed(c), x, atol=1e-6)
    assert torch.allclose(model(c)["nll"], model(b)["nll"], atol=1e-4)

    # Letter order matters (a bag of letters would not see this), and so does padding-free
    # packing: widening the letter array with PAD changes nothing.
    i, j = (int(v[0]) for v in word.nonzero(as_tuple=True))
    d = {k: v.clone() for k, v in b.items()}
    d["sound"][i, j, 0], d["sound"][i, j, 1] = 5, 6
    e = {k: v.clone() for k, v in d.items()}
    e["sound"][i, j, 0], e["sound"][i, j, 1] = 6, 5
    assert not torch.allclose(model.embed(d)[i, j], model.embed(e)[i, j], atol=1e-6)
    wide = {**b, "sound": torch.nn.functional.pad(b["sound"], (0, 3))}
    assert torch.allclose(model.embed(wide), x, atol=1e-6)

    # Causal: the last word's letters do not change earlier losses.
    out = model(b, per_slot=True)
    f = {k: v.clone() for k, v in b.items()}
    f["sound"][:, -1, 0] = 19 - f["sound"][:, -1, 0] + 2
    out2 = model(f, per_slot=True)
    per, per2 = out["per_slot"].reshape(2, 6), out2["per_slot"].reshape(2, 6)
    assert torch.allclose(per[:, :-1], per2[:, :-1], atol=1e-5)
    out["nll"].backward()


def test_memory_and_letters_without_the_chain() -> None:
    """no_morph: a split word is given out by its memory id if it has one, else spelled."""
    torch.manual_seed(0)
    model = SlotLM(
        SlotVocab(7, 5, 3, 4, 9, 20),
        BackboneConfig(32, 2, 2, max_len=16),
        d_speller=16,
        speller="tf",
        letters="gru",
        marginal=True,
        no_morph=True,
    )
    assert not hasattr(model, "head_root") and not hasattr(model, "e_part")
    assert hasattr(model, "head_mem") and hasattr(model, "le_gru")
    b = toy_batch()
    g = torch.Generator().manual_seed(1)
    morph = b["route"] == Route.MORPH
    half = torch.rand(b["route"].shape, generator=g) < 0.5
    b["memory"] = torch.where(
        morph & half, torch.randint(0, 9, b["route"].shape, generator=g), b["memory"]
    )
    model.eval()
    out = model(b, per_slot=True)
    assert all(float(out[k]) == 0 for k in ("root", "pattern", "prefix", "suffix"))
    per_parts = sum(out[f"per_{k}"] for k in COMPONENTS)
    assert per_parts.shape == (12,)
    assert bool((out["per_marginal"] <= per_parts + 1e-5).all())
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)

    # The same batch written as whole words from the start gives the same loss, and the
    # root, pattern and affix ids never matter.
    c = model.whole_words(b)
    assert not bool((c["route"] == Route.MORPH).any())
    assert bool((c["route"][morph & (b["memory"] >= 0)] == Route.MEMORY).all())
    assert bool((c["route"][morph & (b["memory"] < 0)] == Route.SOUND).all())
    for k in ("root", "pattern", "prefix", "suffix"):
        c[k] = torch.full_like(c[k], -1)
    out_c = model(c, per_slot=True)
    assert torch.allclose(out_c["per_slot"], out["per_slot"], atol=1e-5)

    # A memory word can also be spelled; a spelled word has one derivation.
    inp = {k: v[:, :-1] for k, v in b.items()}
    tgt = {k: v[:, 1:].reshape(-1, *v.shape[2:]) for k, v in b.items()}
    h = model.backbone(model.embed(inp)).reshape(-1, 32)
    via_mem, via_sound = model.alt_logps(h, tgt)
    route = model.whole_words(tgt)["route"]
    assert torch.isinf(via_mem).all()
    assert torch.isfinite(via_sound[route == Route.MEMORY]).all()
    assert torch.isinf(via_sound[route != Route.MEMORY]).all()
    model.train()
    model(b)["nll"].backward()
