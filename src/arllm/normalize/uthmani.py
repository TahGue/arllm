"""Rough Uthmani -> Imla'i conversion, v0 (ADR-002, MEGA_PLAN P0.2.3).

Purpose: give analyzers (which expect modern spelling) a usable input for QAC words. It
returns *candidates*, most likely first, all without tashkeel. The caller keeps the first
one its analyzer can analyze. A proper mapping table with an exception list replaces this
later; until then, scores computed with it are marked "v0 conversion".
"""

from __future__ import annotations

import unicodedata

from arllm.normalize import chars
from arllm.normalize.normalizer import ScriptMode, normalize, strip_tashkeel

_HAMZA_SEAT_KASRA = chr(0x0626)  # ئ
_HAMZA_SEAT_DAMMA = chr(0x0624)  # ؤ
_WAW = chr(0x0648)
_HAMZA = chr(0x0621)  # ء
_ALEF_MADDA = chr(0x0622)  # آ
_MADDA_MARK = chr(0x0653)


def _seat_for(marks: str, prev: str) -> str:
    if chars.KASRA in marks or prev == chars.YA:
        return _HAMZA_SEAT_KASRA
    if chars.DAMMA in marks:
        return _HAMZA_SEAT_DAMMA
    return chars.ALEF_HAMZA_ABOVE


def _tatweel_hamza(text: str) -> str:
    """Uthmani writes some medial hamzas as tatweel + hamza above (يَسْـَٔلُونَ). Give them a seat."""
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == chars.TATWEEL:
            j = i + 1
            marks = ""
            while j < len(text) and unicodedata.combining(text[j]):
                marks += text[j]
                j += 1
            if chars.HAMZA_ABOVE in marks:
                prev = next((c for c in reversed(out) if not unicodedata.combining(c)), "")
                out.append(_seat_for(marks, prev))
                out.extend(m for m in marks if m != chars.HAMZA_ABOVE)
                i = j
                continue
            i += 1  # plain tatweel
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _dagger(text: str, keep_alef: bool) -> str:
    """Resolve dagger alif (U+0670) using the base letter before it."""
    out: list[str] = []
    for i, ch in enumerate(text):
        if ch != chars.DAGGER_ALIF:
            out.append(ch)
            continue
        base_idx = max(
            (k for k in range(len(out)) if not unicodedata.combining(out[k])), default=-1
        )
        base = out[base_idx] if base_idx >= 0 else ""
        at_end = all(unicodedata.combining(c) for c in text[i + 1 :])
        if base == chars.ALEF_MAQSURA:
            if not at_end:  # ٱلتَّوْرَىٰةَ -> التوراة
                out[base_idx] = chars.ALEF
            continue  # عَلَىٰ -> على
        waw_marks = set(out[base_idx + 1 :])
        if base == _WAW and base_idx > 0 and not (waw_marks & chars.HARAKAT):
            out[base_idx] = chars.ALEF  # bare waw: ٱلصَّلَوٰةَ -> الصلاة
            continue
        # A vowelled waw is a consonant: أَمْوَٰل -> أموال (falls through to "add alif").
        if keep_alef:
            out.append(chars.ALEF)
    return "".join(out)


# Words whose Imla'i spelling also omits the alif that Uthmani marks with a dagger alif.
# Matched as substrings, so clitic forms (وذلك، لهذا، ولكنهم) are covered too.
DAGGER_DROP_STEMS = (
    "ذلك", "هذا", "هذه", "هذان", "هذين", "هؤلاء", "أولئك", "لكن",
    "الله", "اللهم", "إله", "الرحمن", "ذلكم",
)  # fmt: skip


def _madd_sign(text: str) -> str:
    """Drop the Uthmani madd sign (U+0653) except on a word-initial alif.

    In Uthmani the sign marks a long vowel (جَزَآءُ، وَمَآ، يَدْعُوٓا), not hamza + alif, so
    آ inside or at the end of a word is plain ا in Imla'i.
    """
    text = unicodedata.normalize("NFD", text)  # آ -> ا + U+0653
    out = []
    for i, ch in enumerate(text):
        if ch == _MADDA_MARK and not (i == 1 and text[0] == chars.ALEF):
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _dotless_ya(text: str) -> str:
    """Uthmani writes ي without dots in places (فِى، شَىْء، يَأْتِى). Restore it.

    ى becomes ي when it carries a mark, is followed by another letter, or follows a kasra.
    A bare final ى after fatha (عَلَى، مُوسَى) is a real alif maqsura and stays.
    """
    out = list(text)
    for i, ch in enumerate(out):
        if ch != chars.ALEF_MAQSURA:
            continue
        j = i + 1
        marks = ""
        while j < len(out) and unicodedata.combining(out[j]):
            marks += out[j]
            j += 1
        k = i - 1
        prev_marks = ""
        while k >= 0 and unicodedata.combining(out[k]):
            prev_marks += out[k]
            k -= 1
        if chars.DAGGER_ALIF in marks:
            continue  # ىٰ is handled by _dagger (عَلَىٰ، ٱلتَّوْرَىٰةَ)
        has_vowel = bool(set(marks) - {chars.SMALL_YA})
        if has_vowel or j < len(out) or chars.KASRA in prev_marks:
            out[i] = chars.YA
    return "".join(out)


def to_imlai_candidates(word: str) -> list[str]:
    """Undiacritized Imla'i spelling candidates for one Uthmani word, most likely first."""
    text = unicodedata.normalize("NFC", word)
    text = _madd_sign(text)
    text = _dotless_ya(text)
    text = _tatweel_hamza(text)
    text = text.replace(chars.SMALL_WAW, "").replace(chars.SMALL_YA, "")
    results: list[str] = []
    for keep in (True, False):
        t = _dagger(text, keep_alef=keep)
        t = normalize(t, mode=ScriptMode.IMLAI)
        t = strip_tashkeel(t).replace(_MADDA_MARK, "")
        t = t.replace(_HAMZA + chars.ALEF, _ALEF_MADDA)  # ءَامَنَ -> آمن
        t = t.replace(chars.ALEF_HAMZA_ABOVE + chars.ALEF, _ALEF_MADDA)  # بِـَٔايَٰتِ -> بآيات
        t = unicodedata.normalize("NFC", t)
        if t and t not in results:
            results.append(t)
    if len(results) == 2 and any(s in results[1] for s in DAGGER_DROP_STEMS):
        results.reverse()
    return results
