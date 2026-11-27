from __future__ import annotations

import unicodedata

from hypothesis import given
from hypothesis import strategies as st

from arllm.normalize import ScriptMode, normalize, search_key, strip_tashkeel
from arllm.normalize import chars as c

# --- specific behaviour ------------------------------------------------------


def test_removes_tatweel() -> None:
    assert normalize("كـــتاب") == "كتاب"


def test_removes_invisibles() -> None:
    assert normalize("كتا‌ب‏") == "كتاب"


def test_presentation_forms_become_letters() -> None:
    # U+FEFB is the lam-alef ligature presentation form.
    assert normalize("ﻻ") == "لا"


def test_composes_hamza() -> None:
    assert normalize(c.ALEF + c.HAMZA_ABOVE) == c.ALEF_HAMZA_ABOVE


def test_diacritics_in_unicode_canonical_order() -> None:
    # shadda then fatha is reordered to fatha then shadda (ADR-002).
    word = "د" + c.SHADDA + c.FATHA
    assert normalize(word) == "د" + c.FATHA + c.SHADDA


def test_duplicate_marks_removed() -> None:
    assert normalize("ك" + c.FATHA + c.FATHA) == "ك" + c.FATHA


def test_whitespace_collapsed_but_newlines_kept() -> None:
    assert normalize("  قال \t  الولد \n ذهب  ") == "قال الولد\nذهب"


def test_imlai_maps_wasla_and_lookalikes() -> None:
    assert normalize("ٱلحمد", mode=ScriptMode.IMLAI) == "الحمد"
    assert normalize("کتابی") == "كتابي"


def test_imlai_drops_quranic_pause_marks_but_keeps_small_waw_ya() -> None:
    text = "رَيْبَ" + "ۛ" + " فِيهِ" + c.SMALL_WAW
    assert normalize(text, mode=ScriptMode.IMLAI) == "رَيْبَ فِيهِ" + c.SMALL_WAW


def test_uthmani_keeps_quranic_marks_and_wasla() -> None:
    text = "ٱلْحَمْدُ" + "ۛ"
    out = normalize(text, mode=ScriptMode.UTHMANI)
    assert "ٱ" in out
    assert "ۛ" in out


def test_dagger_alif_kept_in_both_modes() -> None:
    word = "هٰذَا"
    assert normalize(word, mode=ScriptMode.IMLAI) == word
    assert normalize(word, mode=ScriptMode.UTHMANI) == word


def test_spelling_not_changed() -> None:
    # ta marbuta, alef maqsura and hamza seats stay as written.
    for word in ["مدرسة", "على", "إلى", "مسؤول", "سماء"]:
        assert normalize(word) == word


def test_strip_tashkeel() -> None:
    assert strip_tashkeel("وَسَيَكْتُبُونَهَا") == "وسيكتبونها"


def test_search_key_unifies_alef() -> None:
    assert search_key("أَحْمَد") == search_key("احمد") == "احمد"
    assert search_key("إِسْلَام") == "اسلام"


# --- properties ----------------------------------------------------------------

arabic_chars = st.sampled_from(
    [chr(x) for x in range(0x0621, 0x064B)]  # letters
    + sorted(c.HARAKAT)
    + [c.HAMZA_ABOVE, c.HAMZA_BELOW, c.TATWEEL, c.ALEF_WASLA, " ", "\n", "ۛ", "ۥ"]
    + sorted(c.INVISIBLES)
    + ["ﻻ", "ی", "ک"]
)
arabic_text = st.lists(arabic_chars, max_size=40).map("".join)
modes = st.sampled_from(list(ScriptMode))


@given(arabic_text, modes)
def test_idempotent(text: str, mode: ScriptMode) -> None:
    once = normalize(text, mode=mode)
    assert normalize(once, mode=mode) == once


@given(arabic_text, modes)
def test_output_is_nfc_without_tatweel_or_invisibles(text: str, mode: ScriptMode) -> None:
    out = normalize(text, mode=mode)
    assert unicodedata.is_normalized("NFC", out)
    assert c.TATWEEL not in out
    assert not (set(out) & c.INVISIBLES)


@given(arabic_text)
def test_strip_tashkeel_leaves_no_harakat(text: str) -> None:
    assert not (set(strip_tashkeel(normalize(text))) & c.HARAKAT)
