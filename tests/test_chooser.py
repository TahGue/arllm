from __future__ import annotations

from typing import Any

from arllm.morph import alkhalil
from arllm.morph.chooser import FEATURES, Memory, candidate_features, is_correct, vector


def _rec(
    gold_root: str, top_root: str = "", top_lex: str = "", pos: str = "verb"
) -> dict[str, Any]:
    return {
        "loc": "1:1:1",
        "gold_root": gold_root,
        "alk_token": "يقول",
        "camel": {
            "token": "يقول",
            "analyzable": True,
            "top_lex": top_lex,
            "top_pos": pos,
            "top_root": top_root,
            "any_roots": [top_root] if top_root else [],
            "any_lexes": [top_lex] if top_lex else [],
        },
    }


CANDS = [
    {"priority": "0.049", "root": "قول", "lemma": "قَوَّلَ", "pos": "فعل|مضارع"},
    {"priority": "0.051", "root": "قول", "lemma": "قَالَ", "pos": "فعل|مضارع"},
    {"priority": "0.0001", "root": "-", "lemma": "مِنْ", "pos": "حرف|جر"},
]


def test_coarse_pos_and_root_of() -> None:
    assert alkhalil.coarse_pos(CANDS[0]) == "verb"
    assert alkhalil.coarse_pos(CANDS[2]) == "tool"
    assert alkhalil.root_of(CANDS[2]) == ""
    assert alkhalil.root_of({"root": "-", "pos": "اسم الجلالة"}) == "اله"


def test_features_reflect_camel_agreement() -> None:
    rec = _rec("قول", top_root="ق.و.ل", top_lex="قال")
    mem = Memory.from_records([rec])
    f = candidate_features(rec, CANDS[1], 1, CANDS, mem)
    assert f["lemma_eq_camel_top"] == 1.0
    assert f["root_eq_camel_top"] == 1.0
    assert f["is_max_priority"] == 1.0
    assert f["pos_match"] == 1.0
    assert f["token_mem"] == 1.0
    g = candidate_features(rec, CANDS[2], 2, CANDS, mem)
    assert g["no_root"] == 1.0 and g["agree_rooted"] == 0.0
    assert len(vector(f)) == len(FEATURES)


def test_token_memory_can_be_disabled() -> None:
    rec = _rec("قول")
    f = candidate_features(rec, CANDS[1], 1, CANDS, Memory.from_records([rec]), False)
    assert f["token_mem"] == 0.0 and f["token_mem_seen"] == 0.0


def test_is_correct() -> None:
    assert is_correct(_rec("قول"), CANDS[0])
    assert not is_correct(_rec("قول"), CANDS[2])
    assert is_correct(_rec(""), CANDS[2])  # word without a root: the rootless reading is right


def test_fixed_roots_win_over_the_model() -> None:
    from arllm.morph.chooser import FIXED_ROOTS, Chooser

    class _Never:
        def decision_function(self, rows: list[list[float]]) -> list[float]:
            raise AssertionError("the model must not be asked about a fixed-root word")

    ch = Chooser(use_token_memory=False)
    ch.model = _Never()
    cands = [{"priority": "0.05", "root": "بين", "lemma": "بَانَ", "pos": "فعل|أمر"}]
    for tok in ("بن", "وبن", "بنت", "وبنت"):
        rec = {**_rec(""), "alk_token": tok}
        assert ch.choose_root(rec, cands) == FIXED_ROOTS[tok] == "بني"


def test_choose_root_falls_back_to_the_chosen_candidate() -> None:
    from arllm.morph.chooser import Chooser

    class _First:
        def decision_function(self, rows: list[list[float]]) -> list[float]:
            return [1.0] + [0.0] * (len(rows) - 1)

    ch = Chooser(use_token_memory=False)
    ch.model = _First()
    assert ch.choose_root(_rec(""), CANDS) == "قول"
    assert ch.choose_root(_rec(""), CANDS[2:]) == ""
    assert ch.choose_root(_rec(""), []) == ""
