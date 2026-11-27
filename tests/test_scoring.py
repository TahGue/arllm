from __future__ import annotations

from arllm.morph.scoring import Scores, normalize_lemma, normalize_root, roots_equal
from arllm.normalize.uthmani import to_imlai_candidates

# --- root normalization ----------------------------------------------------------


def test_hamza_forms_unified() -> None:
    assert normalize_root("أ.م.ن") == normalize_root("امن") == "ءمن"


def test_camel_hash_is_weak_or_hamza_wildcard() -> None:
    assert roots_equal("قول", "ق.#.ل")
    assert roots_equal("يوم", "#.#.م")
    assert roots_equal("امن", "#.م.ن")
    assert not roots_equal("ودد", "#.#.د")  # second radical is د, not weak
    assert not roots_equal("قول", "ق.#")  # length differs


def test_weak_letters_lenient() -> None:
    assert not roots_equal("سمو", "س.م.ي")
    assert roots_equal("سمو", "س.م.ي", lenient_weak=True)


def test_lemma_normalization() -> None:
    assert normalize_lemma("كِتاب") == "كتاب"
    assert normalize_lemma("أَمِن") == "امن"


def test_scores() -> None:
    s = Scores()
    assert s.add("كتب", "ك.ت.ب", ["ك.ت.ب"], True) == "ok"
    assert s.add("سمو", "س.م.ي", ["س.م.ي"], True) == "weak_letter_only"
    assert s.add("رحم", "ر.ح.ب", ["ر.ح.ب", "ر.ح.م"], True) == "wrong_root"
    assert s.add(None, "", [], True) == "no_root_ok"
    summary = s.summary()
    assert summary["root_top_%"] == 33.3
    assert summary["root_top_lenient_%"] == 66.7
    assert summary["root_any_%"] == 66.7
    assert summary["no_root_agree_%"] == 100.0


# --- Uthmani -> Imla'i v0 -------------------------------------------------------


def test_wasla_and_dagger_alif() -> None:
    assert to_imlai_candidates("ٱلْكِتَٰبُ")[0] == "الكتاب"


def test_dagger_alif_dropped_for_known_words() -> None:
    assert to_imlai_candidates("هَٰذَا")[0] == "هذا"
    assert to_imlai_candidates("ذَٰلِكَ")[0] == "ذلك"
    assert to_imlai_candidates("لَّٰكِنِ")[0] == "لكن"


def test_vowelled_waw_keeps_waw() -> None:
    assert to_imlai_candidates("أَمْوَٰلِ")[0] == "أموال"


def test_hamza_seat_then_alef_is_madda() -> None:
    assert to_imlai_candidates("بِـَٔايَٰتِ")[0] == "بآيات"


def test_dagger_after_alef_maqsura() -> None:
    assert to_imlai_candidates("عَلَىٰ")[0] == "على"
    assert to_imlai_candidates("ٱلتَّوْرَىٰةَ")[0] == "التوراة"


def test_waw_with_dagger_becomes_alef() -> None:
    assert to_imlai_candidates("ٱلصَّلَوٰةَ")[0] == "الصلاة"


def test_hamza_alef_becomes_madda() -> None:
    assert to_imlai_candidates("ءَامَنَ")[0] == "آمن"


def test_tatweel_hamza_gets_seat() -> None:
    assert to_imlai_candidates("يَسْـَٔلُونَ")[0] == "يسألون"
    assert to_imlai_candidates("سَيِّـَٔاتِ")[0] == "سيئات"


def test_madd_sign_is_not_hamza() -> None:
    assert to_imlai_candidates("جَزَآءُ")[0] == "جزاء"
    assert to_imlai_candidates("وَمَآ")[0] == "وما"
    assert to_imlai_candidates("يَدْعُوٓا۟")[0] == "يدعوا"


def test_dotless_ya_restored() -> None:
    assert to_imlai_candidates("فِى")[0] == "في"
    assert to_imlai_candidates("شَىْءٍ")[0] == "شيء"
    assert to_imlai_candidates("يَأْتِى")[0] == "يأتي"
    assert to_imlai_candidates("عَلَى")[0] == "على"  # real alif maqsura stays
    assert to_imlai_candidates("مُوسَىٰ")[0] == "موسى"


def test_small_waw_dropped() -> None:
    assert to_imlai_candidates("بِهِۦ")[0] == "به"
