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


def test_diacritics_agree() -> None:
    agree = alkhalil.diacritics_agree
    assert agree("فَسَّرَهُ", "فَسَّرَهُ") is True
    assert agree("فَسَّرَهُ", "فَسَرَّهُ") is False  # shadda on another letter: another root
    assert agree("بْنُ", "بِنْ") is False  # sukun in the word is evidence: no vowel there
    assert agree("بْنُ", "بْنَ") is True  # case ending on the last letter is ignored
    assert agree("فَرْدٌ", "فَرُدَّ") is False  # shadda on the last letter is not ignored
    assert agree("قال", "قَالَ") is True  # bare letters allow anything
    assert agree("كِتَاباً", "كِتَابًا") is True  # tanwin before or on the alif
    assert agree("أَكَلَ", "اَكَلَ") is True  # alif forms folded
    assert agree("كتب", "كاتب") is None  # letters differ: cannot line up


def test_filter_by_diacritics_falls_back() -> None:
    cands = [{"root": "سرر", "voweled": "فَسَرَّهُ"}, {"root": "فسر", "voweled": "فَسَّرَهُ"}]
    assert alkhalil.filter_by_diacritics("فَسَّرَهُ", cands) == cands[1:]
    assert alkhalil.filter_by_diacritics("فسره", cands) == cands
    odd = [{"root": "x", "voweled": "فَسَرَهُ"}, {"root": "y", "voweled": "فاسره"}]
    assert alkhalil.filter_by_diacritics("فَسَّرَهُ", odd) == odd[1:]  # only the unalignable
    assert alkhalil.filter_by_diacritics("فَسَّرَهُ", odd[:1]) == odd[:1]  # none left: keep all
    assert alkhalil.filter_by_diacritics("فَسَّرَهُ", []) == []


def test_choose_root_uses_the_word_diacritics() -> None:
    from arllm.morph.chooser import Chooser

    class _First:
        def decision_function(self, rows: list[list[float]]) -> list[float]:
            return [1.0] + [0.0] * (len(rows) - 1)

    ch = Chooser(use_token_memory=False)
    ch.model = _First()
    cands = [
        {"priority": "0.05", "root": "سرر", "lemma": "سَرَّ", "pos": "فعل", "voweled": "فَسَرَّهُ"},
        {"priority": "0.05", "root": "فسر", "lemma": "فَسَّرَ", "pos": "فعل", "voweled": "فَسَّرَهُ"},
    ]
    rec = {**_rec(""), "alk_token": "فسره"}
    assert ch.choose_root(rec, cands) == "سرر"
    assert ch.choose_root(rec, cands, word="فَسَّرَهُ") == "فسر"


def test_rules_around_the_pick() -> None:
    from arllm.morph.chooser import Chooser

    class _First:
        def decision_function(self, rows: list[list[float]]) -> list[float]:
            return [1.0] + [0.0] * (len(rows) - 1)

    ch = Chooser(use_token_memory=False)
    ch.model = _First()

    def rec(tok: str, camel_root: str = "") -> dict[str, Any]:
        return {**_rec("", top_root=camel_root), "alk_token": tok}

    verb = "فعل|ماض"
    # one-letter word: no root, whatever AlKhalil says
    assert ch.choose_root(rec("ر"), [{"root": "رءي", "lemma": "رَأَى", "pos": verb}]) == ""
    # fixed rootless and rooted words
    assert ch.choose_root(rec("لديك"), [{"root": "ولد", "lemma": "وَلَدَ", "pos": verb}]) == ""
    assert ch.choose_root(rec("مائة"), [{"root": "-", "lemma": "مَائَة", "pos": "اسم"}]) == "مءي"
    # no AlKhalil analysis: CAMeL's root, unless it has a wildcard or CAMeL has none
    assert ch.choose_root(rec("ابواي", "ء.ب.و"), []) == "ءبو"
    assert ch.choose_root(rec("مايه", "م.و.#"), []) == ""
    assert ch.choose_root(rec("زز"), []) == ""
    # the pick's lemma decides between the two roots AlKhalil lists for it
    sar = [
        {"root": "صور", "lemma": "صَارَ", "pos": verb},
        {"root": "صير", "lemma": "صَارَ", "pos": verb},
    ]
    assert ch.choose_root(rec("صاروا"), sar) == "صير"
    assert ch.choose_root(rec("نحوها"), [{"root": "-", "lemma": "نَحْوَ", "pos": "اسم|ظرف"}]) == "نحو"
    # pick is the "burned" verb, but "prayed" is among the candidates
    sala = [
        {"root": "صلي", "lemma": "صَلَى", "pos": verb},
        {"root": "صلو", "lemma": "صَلَّى", "pos": verb},
    ]
    assert ch.choose_root(rec("صلى"), sala) == "صلو"
    assert ch.choose_root(rec("صلى"), sala[:1]) == "صلي"
    # AlKhalil's own root name for رياء
    assert alkhalil.root_of({"root": "ريء", "pos": "اسم"}) == "رءي"
