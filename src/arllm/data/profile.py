"""Corpus profiling: how diacritized, how clean, and what the normalizer changes.

All counts are plain integers so profiles from many files can be summed.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from arllm.normalize import chars, normalize

# Arabic base letters U+0621–U+064A, excluding tatweel.
_LETTER = r"[ء-غف-يٱ]"
_MARK = r"[ً-ْٰ]"
_LETTER_RE = re.compile(_LETTER)
_VOWELED_LETTER_RE = re.compile(_LETTER + _MARK)
_MARK_RE = re.compile(_MARK)
_WORD_RE = re.compile(r"\S+")
_ARABIC_WORD_RE = re.compile(r"[ء-ْٰٱ]+")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"[0-9٠-٩۰-۹]")

# Letters that often carry no mark even in fully vowelled text (long vowels, alef forms).
_UNMARKED_OK = frozenset("اوىيآ" + chars.ALEF_WASLA)


def _word_vowel_class(word: str) -> str:
    """none | partial | full — 'full' means every letter that should carry a mark has one."""
    marks = len(_MARK_RE.findall(word))
    if marks == 0:
        return "none"
    letters = [ch for ch in word if _LETTER_RE.match(ch)]
    # A letter is "covered" if the next char is a mark; long-vowel letters are exempt.
    covered = len(_VOWELED_LETTER_RE.findall(word))
    needs = sum(1 for ch in letters if ch not in _UNMARKED_OK)
    # The last letter may be bare (waqf), so allow one missing.
    return "full" if covered >= needs - 1 else "partial"


def profile_text(text: str) -> Counter[str]:
    c: Counter[str] = Counter()
    for line in text.splitlines():
        if not line.strip():
            continue
        c["lines"] += 1
        c["chars"] += len(line)
        c["words"] += len(_WORD_RE.findall(line))
        c["latin_chars"] += len(_LATIN_RE.findall(line))
        c["digits"] += len(_DIGIT_RE.findall(line))
        c["replacement_chars"] += line.count("�")
        c["tatweel"] += line.count(chars.TATWEEL)
        c["quranic_marks"] += sum(line.count(m) for m in chars.QURANIC_MARKS)
        c["presentation_forms"] += sum(1 for ch in line if chars.is_presentation_form(ch))
        c["lookalikes"] += sum(line.count(k) for k in chars.LOOKALIKES)
        c["invisibles"] += sum(line.count(k) for k in chars.INVISIBLES)
        if not unicodedata.is_normalized("NFC", line):
            c["lines_not_nfc"] += 1

        norm = normalize(line)
        if norm != line:
            c["lines_changed_by_normalize"] += 1
        c["chars_removed_by_normalize"] += max(0, len(line) - len(norm))

        c["arabic_letters"] += len(_LETTER_RE.findall(norm))
        c["voweled_letters"] += len(_VOWELED_LETTER_RE.findall(norm))
        for w in _ARABIC_WORD_RE.findall(norm):
            c["arabic_words"] += 1
            c[f"arabic_words_{_word_vowel_class(w)}"] += 1
    return c
