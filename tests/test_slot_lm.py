from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from arllm.model.backbone import BackboneConfig  # noqa: E402
from arllm.model.slot_lm import CharLM, SlotLM, SlotVocab  # noqa: E402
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


def test_per_slot_sums_to_total() -> None:
    model = SlotLM(SlotVocab(7, 5, 3, 4, 9, 20), BackboneConfig(32, 2, 2, max_len=16), d_speller=16)
    out = model(toy_batch(), per_slot=True)
    parts = sum(out[k] for k in ("route", "pattern", "root", "prefix", "suffix", "memory", "sound"))
    assert out["per_slot"].shape == (12,)
    assert torch.allclose(out["per_slot"].sum(), out["nll"], atol=1e-4)
    assert torch.allclose(parts, out["nll"], atol=1e-4)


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
