"""Text normalizer (MEGA_PLAN P0.2, ADR-002).

Spelling is kept as written. The normalizer only fixes encoding-level variation:
legacy presentation forms, invisible characters, tatweel, look-alike letters, diacritic
order and duplicated marks. ``search_key`` gives a separate, lossy view for lookup only.
"""

from __future__ import annotations

import enum
import re
import unicodedata

from arllm.normalize import chars

_HSPACE_RE = re.compile(r"[^\S\n]+")  # any whitespace except newline


class ScriptMode(enum.StrEnum):
    UTHMANI = "uthmani"
    IMLAI = "imlai"


def _is_mark(ch: str) -> bool:
    return unicodedata.combining(ch) != 0


def _map_chars(text: str, mode: ScriptMode) -> str:
    out: list[str] = []
    for ch in text:
        if ch in chars.INVISIBLES or ch == chars.TATWEEL:
            continue
        if chars.is_presentation_form(ch):
            out.append(unicodedata.normalize("NFKC", ch))
            continue
        if mode is ScriptMode.IMLAI:
            if ch in chars.QURANIC_MARKS and ch not in (chars.SMALL_WAW, chars.SMALL_YA):
                continue
            if ch == chars.ALEF_WASLA:
                out.append(chars.ALEF)
                continue
            if ch in chars.LOOKALIKES:
                out.append(chars.LOOKALIKES[ch])
                continue
        out.append(ch)
    return "".join(out)


def _dedupe_marks(text: str) -> str:
    """Drop a combining mark that repeats the one right before it (e.g. a doubled fatha)."""
    out: list[str] = []
    for ch in text:
        if out and ch == out[-1] and _is_mark(ch):
            continue
        out.append(ch)
    return "".join(out)


def _clean_whitespace(text: str) -> str:
    lines = (_HSPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(lines)


def normalize(text: str, mode: ScriptMode = ScriptMode.IMLAI) -> str:
    """Normalize Arabic text. Idempotent: ``normalize(normalize(x)) == normalize(x)``."""
    text = _map_chars(text, mode)
    text = unicodedata.normalize("NFC", text)
    text = _dedupe_marks(text)
    text = unicodedata.normalize("NFC", text)
    return _clean_whitespace(text)


def strip_tashkeel(text: str) -> str:
    """Remove harakat, shadda, sukun, tanwin and dagger alif. Letters are untouched."""
    return "".join(ch for ch in text if ch not in chars.HARAKAT)


def search_key(text: str) -> str:
    """Lossy lookup key: no tashkeel, alef variants unified to bare alef.

    Never use this as training text; it exists for dictionary and cache lookups.
    """
    text = strip_tashkeel(normalize(text))
    return "".join(chars.ALEF if ch in chars.ALEF_VARIANTS else ch for ch in text)
