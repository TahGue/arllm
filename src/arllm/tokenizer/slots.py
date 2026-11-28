"""Word slots for the M1 slot LM (MEGA_PLAN §2.2–§3.3, docs/design/slot-network.md).

M1 has no rule-based generator yet, so it splits each diacritized word around the letters of
its root, which makes every split exactly reversible:

    وَالْمَكْتُوبَةُ  with root  كتب
    prefix  "وَالْ"         proclitics (و ف / ب ك ل س / ال) taken from the start
    pattern "مَ1ْ2ُو3"     the rest, with root letters replaced by their position 1..4
    suffix  "َةُ"          the last root letter's marks (case/mood) and everything after it

``join(split(w, r)) == w`` always holds, so a word's probability under the canonical split
is a lower bound on its probability as a string, and BPC from it is an upper bound.

Root letters that are weak (و ي ا ى) or hamza may be absent from the surface (قال، root قول)
or written on another seat, and a doubled radical may merge into a shadda (مَرَّ، root مرر);
such letters are not slots and stay literal in the pattern. All other root letters must
appear, in order.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from arllm.normalize import chars

WEAK = frozenset({chr(0x0648), chars.YA, chars.ALEF, chars.ALEF_MAQSURA})  # و ي ا ى
HAMZAS = frozenset(chr(c) for c in (0x0621, 0x0622, 0x0623, 0x0624, 0x0625, 0x0626))  # ء آ أ ؤ إ ئ
OPTIONAL_ROOT_LETTERS = WEAK | HAMZAS
MARKS = chars.HARAKAT | {chars.HAMZA_ABOVE, chars.HAMZA_BELOW}
SLOT_DIGITS = "1234"

# Proclitic chains on bare letters, longest first: conjunction, preposition/future, article.
_PROCLITICS = sorted(
    {a + b + c for a, b, c in product(["", "و", "ف"], ["", "ب", "ك", "ل", "س"], ["", "ال"])}
    | {a + "لل" for a in ["", "و", "ف"]},
    key=len,
    reverse=True,
)

# Arabic word = letters and marks; everything else non-space is its own token.
_TOKEN_RE = re.compile(r"[ء-يٱ-ۓ" + "".join(sorted(MARKS)) + r"]+|[^\sء-يٱ-ۓ]")


class Route(enum.IntEnum):
    MORPH = 0
    MEMORY = 1
    SOUND = 2
    EOD = 3  # end of document


def tokenize(line: str) -> list[str]:
    """Split a normalized line into Arabic words and single non-Arabic characters."""
    return _TOKEN_RE.findall(line)


def units(word: str) -> list[str]:
    """Grapheme units: a base character followed by its combining marks."""
    out: list[str] = []
    for ch in word:
        if ch in MARKS and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


@dataclass(frozen=True)
class Split:
    prefix: str
    pattern: str
    suffix: str


def _align(root: str, bases: list[str]) -> list[int | None] | None:
    """Position in ``bases`` for each root letter (None = absent), best alignment or None."""
    best: tuple[tuple[int, int, int], list[int | None]] | None = None

    def rec(i: int, start: int, acc: list[int | None]) -> None:
        nonlocal best
        if i == len(root):
            pos = [p for p in acc if p is not None]
            if not pos:
                return
            key = (len(pos), -(pos[-1] - pos[0]), pos[0])  # most slots, tightest, rightmost
            if best is None or key > best[0]:
                best = (key, list(acc))
            return
        letter = root[i]
        for j in range(start, len(bases)):
            if bases[j] == letter:
                rec(i + 1, j + 1, [*acc, j])
        # Weak/hamza letters may be dropped or re-seated; a doubled radical may merge into a
        # shadda (مَرَّ, root مرر).
        if letter in OPTIONAL_ROOT_LETTERS or (i > 0 and root[i - 1] == letter):
            rec(i + 1, start, [*acc, None])

    rec(0, 0, [])
    return best[1] if best else None


@lru_cache(maxsize=1_000_000)
def split(word: str, root: str) -> Split | None:
    """Canonical (prefix, pattern, suffix) for a diacritized word and its root, or None."""
    if not root or len(root) > len(SLOT_DIGITS) or any(d in word for d in SLOT_DIGITS):
        return None
    us = units(word)
    bases = [u[0] for u in us]
    al = _align(root, bases)
    if al is None:
        return None
    slots = {p: k for k, p in enumerate(al) if p is not None}
    first, last = min(slots), max(slots)

    # Proclitics: longest chain whose bare letters start the pre-root region.
    pre_bare = "".join(bases[:first])
    n_pre = next((len(c) for c in _PROCLITICS if pre_bare.startswith(c)), 0)
    prefix = "".join(us[:n_pre])

    body = []
    for idx in range(n_pre, last + 1):
        u = us[idx]
        if idx in slots:
            marks = u[1:] if idx != last else ""
            body.append(SLOT_DIGITS[slots[idx]] + marks)
        else:
            body.append(u)
    suffix = us[last][1:] + "".join(us[last + 1 :])
    s = Split(prefix, "".join(body), suffix)
    assert join(s, root) == word, (word, root, s)
    return s


def fill(pattern: str, root: str) -> str:
    return "".join(root[SLOT_DIGITS.index(c)] if c in SLOT_DIGITS else c for c in pattern)


def join(s: Split, root: str) -> str:
    return s.prefix + fill(s.pattern, root) + s.suffix
