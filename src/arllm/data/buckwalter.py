"""Extended Buckwalter transliteration as used by the Quranic Arabic Corpus.

Checked on 2026-11-27 against https://corpus.quran.com/java/buckwalter.jsp (Fig 1): all 60
QAC symbols below match. The one extra entry, "|" (alif madda, U+0622), is from the original
Buckwalter scheme; QAC does not use it (it writes alif + "^" maddah instead).
"""

from __future__ import annotations

BW_TO_AR: dict[str, str] = {
    "'": "ء", "|": "آ", ">": "أ", "&": "ؤ", "<": "إ",
    "}": "ئ", "A": "ا", "b": "ب", "p": "ة", "t": "ت",
    "v": "ث", "j": "ج", "H": "ح", "x": "خ", "d": "د",
    "*": "ذ", "r": "ر", "z": "ز", "s": "س", "$": "ش",
    "S": "ص", "D": "ض", "T": "ط", "Z": "ظ", "E": "ع",
    "g": "غ", "_": "ـ", "f": "ف", "q": "ق", "k": "ك",
    "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و",
    "Y": "ى", "y": "ي",
    "F": "ً", "N": "ٌ", "K": "ٍ", "a": "َ", "u": "ُ",
    "i": "ِ", "~": "ّ", "o": "ْ", "^": "ٓ", "#": "ٔ",
    "`": "ٰ", "{": "ٱ",
    ":": "ۜ", "@": "۟", '"': "۠", "[": "ۢ", ";": "ۣ",
    ",": "ۥ", ".": "ۦ", "!": "ۨ", "-": "۪", "+": "۫",
    "%": "۬", "]": "ۭ",
}  # fmt: skip

AR_TO_BW: dict[str, str] = {v: k for k, v in BW_TO_AR.items()}


def to_arabic(bw: str) -> str:
    """Spaces pass through: one QAC word (37:130:3, <ilo yaAsiyna) contains a space."""
    try:
        return "".join(ch if ch == " " else BW_TO_AR[ch] for ch in bw)
    except KeyError as e:
        raise ValueError(f"unknown Buckwalter character {e.args[0]!r} in {bw!r}") from None


def to_buckwalter(ar: str) -> str:
    try:
        return "".join(AR_TO_BW[ch] for ch in ar)
    except KeyError as e:
        raise ValueError(f"no Buckwalter mapping for {e.args[0]!r} in {ar!r}") from None
