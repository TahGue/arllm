"""Recover the weak or hamza radicals that CAMeL writes as '#' (ADR-001 findings).

CAMeL roots use '#' for any of و / ي / ء. Its stem patterns, however, keep the letter that
fills that slot, and so does the vowelled stem (in يَقُول the و sits between ق and ل). We read
those letters as *votes*, weight them by how reliable they are, and decide per lemma; a
lemma without strong evidence takes the majority of its root's decided lemmas.

Vote weights (Arabic morphology, i'lal rules):

=====  ==========================================================================
3      hamza in any form (أ إ ؤ ئ ء آ), not right after an alif
3      و carrying a haraka, sukun or shadda; ي carrying a haraka or sukun (قَوْل، بَيْع)
3      bare و / ي right before an alif (أَمْوال: the و must carry a fatha)
2      و after damma (long ū: يَقُول) or bare و after fatha (دَعَو-تُ)
1      ي with shadda (سَيِّئة ← سوء، سَيِّد ← سود: often i'lal)
1      ي after kasra (ī: قِيل، نِيران can come from و), bare ي after fatha
1      final ى (رَمَى → ي), final ا (دَعا → و)
0      hamza right after an alif (قائِل، سَماء، جَزاء: i'lal); a plain medial alif (قال)
=====  ==========================================================================

Radicals are aligned against the vowelled stem (CAMeL ``diac``), matching known radicals
right to left. Only the voting letter next to the radical's own slot counts: in a leading
gap the last one, in a middle gap the last one, in a trailing gap the first one. Other
letters in the gap belong to the pattern (the أ of أَفْعال in أَيْدي).

Decision: a lemma whose best letter has weight >= 2 decides itself. Otherwise each lemma of
the same CAMeL root that did decide casts one vote, and the majority wins (CAMeL's ن.#.ر
covers both نور and نير, so counting stems would let one big lemma dominate). If nothing
decides, the lemma's own weak vote is used; with no evidence at all the '#' stays.

The table is built from CAMeL's GPL v2 database, so its JSON lives in data/interim/ and is
never committed (see data/licenses.yaml, camel_db_msa_r13).
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

HAMZA = "ء"
WAW = "و"
YA = "ي"
_HAMZA_FORMS = set("أإؤئءآ")
_FATHA, _DAMMA, _SHADDA = chr(0x064E), chr(0x064F), chr(0x0651)
_VOWEL_MARKS = {chr(c) for c in range(0x064B, 0x0653)}  # harakat, tanwin, shadda, sukun
_ALEFS = set("اٱ")
DECISIVE = 2

Vote = tuple[int, str, int]  # (radical index, letter, weight)


def _split_root(root: str) -> list[str]:
    return [p for p in root.split(".") if p]


def _units(pattern: str) -> list[tuple[str, str]]:
    """Pattern as (base char, following marks) units."""
    units: list[tuple[str, str]] = []
    for ch in pattern:
        if unicodedata.combining(ch) and units:
            base, marks = units[-1]
            units[-1] = (base, marks + ch)
        else:
            units.append((ch, ""))
    return units


def _letter_votes(
    region: list[tuple[str, str]], prev_marks: str, next_base: str, at_end: bool
) -> list[tuple[str, int]]:
    """Voting (letter, weight) pairs found in one gap of the pattern, left to right."""
    out: list[tuple[str, int]] = []
    before = prev_marks
    prev_base = ""
    for i, (base, marks) in enumerate(region):
        last = at_end and i == len(region) - 1
        following = region[i + 1][0] if i + 1 < len(region) else next_base
        vowelled = bool(set(marks) & _VOWEL_MARKS)
        if base in _HAMZA_FORMS:
            if prev_base not in _ALEFS:
                out.append((HAMZA, 3))
        elif base == WAW:
            if vowelled or following in _ALEFS:
                out.append((WAW, 3))
            elif _DAMMA in before or _FATHA in before:
                out.append((WAW, 2))
        elif base == YA:
            if _SHADDA in marks:
                out.append((YA, 1))
            elif vowelled or following in _ALEFS:
                out.append((YA, 3))
            else:
                out.append((YA, 1))
        elif base == "ى" and last:
            out.append((YA, 1))
        elif base in _ALEFS and last:
            out.append((WAW, 1))
        before = marks
        prev_base = base
    return out


def _align(radicals: list[str], units: list[tuple[str, str]]) -> list[int] | None:
    """Unit index of each non-'#' radical, matched right to left (nearest first).

    Matching from the right finds the radical rather than a prefix letter with the same
    shape (the second م of مُؤْمِن, not the first). Returns None if a radical is missing.
    """
    pos = [-1] * len(radicals)
    ptr = len(units) - 1
    for k in range(len(radicals) - 1, -1, -1):
        if radicals[k] == "#":
            continue
        while ptr >= 0 and units[ptr][0] != radicals[k]:
            ptr -= 1
        if ptr < 0:
            return None
        pos[k] = ptr
        ptr -= 1
    return pos


def extract_votes(root: str, form: str) -> list[Vote]:
    """Votes for each '#' radical of ``root`` read from a vowelled stem ``form`` (CAMeL diac).

    CAMeL's pattern digits are sometimes misaligned (مُؤْمِن is stored as ``2ُؤْمِ3``), so we
    align the known radicals against the vowelled stem itself.
    """
    radicals = _split_root(root)
    if "#" not in radicals or not form or form == "NTWS":
        return []
    units = _units(form)
    pos = _align(radicals, units)
    if pos is None:
        return []
    votes: list[Vote] = []
    k = 0
    n = len(radicals)
    while k < n:
        if radicals[k] != "#":
            k += 1
            continue
        j = k  # a run of consecutive '#' radicals shares one gap
        while j < n and radicals[j] == "#":
            j += 1
        lo = pos[k - 1] + 1 if k > 0 else 0
        hi = pos[j] if j < n else len(units)
        region = units[lo:hi]
        prev_marks = units[lo - 1][1] if lo > 0 else ""
        next_base = units[hi][0] if hi < len(units) else ""
        trailing = j == n and k > 0
        cands = _letter_votes(region, prev_marks, next_base, at_end=(j == n))
        run = list(range(k, j))
        if len(run) == 1 and cands:
            letter, w = cands[0] if trailing else cands[-1]
            votes.append((run[0], letter, w))
        elif len(run) > 1 and len(cands) == len(run):
            votes += [(r, letter, w) for r, (letter, w) in zip(run, cands, strict=True)]
        k = j
    return votes


class WeakRadicalTable:
    """Votes per (root, lemma); resolves '#' radicals to real letters."""

    def __init__(self) -> None:
        self.by_lex: dict[str, dict[int, dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(int))
        )
        self._root_majority: dict[str, dict[int, Counter[str]]] | None = None
        self._prior: dict[int, Counter[str]] = defaultdict(Counter)

    @staticmethod
    def _key(root: str, lex: str) -> str:
        return f"{root}|{lex}"

    def add(self, root: str, lex: str, form: str) -> None:
        """Add the votes of one stem: its CAMeL root, lemma and vowelled stem form."""
        for idx, letter, w in extract_votes(root, form):
            if w:
                self.by_lex[self._key(root, lex)][idx][letter] += w
        self._root_majority = None

    def build(self, entries: Iterable[tuple[str, str, str]]) -> WeakRadicalTable:
        for root, lex, form in entries:
            self.add(root, lex, form)
        return self

    @staticmethod
    def _decided(votes: dict[str, int]) -> str | None:
        if not votes:
            return None
        letter = max(votes, key=lambda x: (votes[x], x))
        return letter if votes[letter] >= DECISIVE else None

    def _majority(self) -> dict[str, dict[int, Counter[str]]]:
        if self._root_majority is None:
            maj: dict[str, dict[int, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
            self._prior = defaultdict(Counter)
            for key, per_idx in self.by_lex.items():
                root = key.split("|", 1)[0]
                for idx, votes in per_idx.items():
                    letter = self._decided(votes)
                    if letter:
                        maj[root][idx][letter] += 1
                        self._prior[idx][letter] += 1
            self._root_majority = maj
        return self._root_majority

    def resolve(self, root: str, lex: str = "") -> str:
        """Return the root with each '#' replaced by its best-supported letter.

        A '#' with no evidence at all stays '#'. Output uses '.' separators like CAMeL.
        """
        radicals = _split_root(root)
        lex_votes = self.by_lex.get(self._key(root, lex), {})
        majority = self._majority().get(root, {})
        out = []
        for i, r in enumerate(radicals):
            if r != "#":
                out.append(r)
                continue
            own = lex_votes.get(i, {})
            letter = self._decided(own)
            if letter is None and majority.get(i):
                counts = majority[i]
                prior = self._prior[i]  # ties: the letter most often decided at this position
                letter = max(counts, key=lambda x: (counts[x], prior[x], x))
            if letter is None and own:
                letter = max(own, key=lambda x: (own[x], x))
            out.append(letter or "#")
        return ".".join(out)

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps({"by_lex": self.by_lex}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> WeakRadicalTable:
        t = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        for key, per_idx in data["by_lex"].items():
            for idx, votes in per_idx.items():
                for letter, w in votes.items():
                    t.by_lex[key][int(idx)][letter] = w
        return t
