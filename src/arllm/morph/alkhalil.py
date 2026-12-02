"""Run AlKhalil Morpho Sys 2 locally (GPL v3; see data/licenses.yaml: alkhalil).

Needs the official source extracted to ``data/raw/alkhalil/extracted/`` and a JDK. The batch
driver ``scripts/alkhalil/AlKhalilBatch.java`` is compiled into ``data/interim/alkhalil_build``.
Nothing here talks to the network: only the analyzer classes the driver references are built.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from arllm.normalize import chars, normalize

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "data/raw/alkhalil/extracted/AlkhalilMorphSys2/src"
BUILD = REPO / "data/interim/alkhalil_build"
DRIVER = REPO / "scripts/alkhalil/AlKhalilBatch.java"
FIELDS = ("priority", "root", "lemma", "stem", "pattern_stem", "pattern_lemma", "pos", "voweled")
NO_ROOT = {"", "-", "#"}

# Convention mapping: AlKhalil gives the divine name no root; QAC (and CAMeL) give it اله.
DIVINE_NAME_POS = "اسم الجلالة"
DIVINE_NAME_ROOT = "اله"
# AlKhalil files رياء under ريء; QAC (رئاء) and the lexicons have it under رءي.
ROOT_ALIASES = {"ريء": "رءي"}

Analysis = dict[str, str]


def build() -> None:
    if (BUILD / "AlKhalilBatch.class").exists():
        return
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["javac", "-encoding", "UTF-8", "-nowarn", "-sourcepath", str(SRC), "-d", str(BUILD),
         str(DRIVER)],
        check=True,
    )  # fmt: skip


def analyze(tokens: list[str]) -> list[list[Analysis]]:
    """All analyses for each token, in AlKhalil's order (one JVM run for the whole list)."""
    build()
    sep = ";" if sys.platform == "win32" else ":"
    proc = subprocess.run(
        ["java", "-Xmx4g", "-Dfile.encoding=UTF-8", "-cp", f"{BUILD}{sep}{SRC}", "AlKhalilBatch"],
        input="\n".join(tokens) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out: list[list[Analysis]] = [[] for _ in tokens]
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2 or parts[1] == "-1":
            continue
        out[int(parts[0])].append(dict(zip(FIELDS, parts[2:10], strict=False)))
    return out


def priority(a: Analysis) -> float:
    try:
        return float(a.get("priority", "0"))
    except ValueError:
        return 0.0


def pick_priority(analyses: list[Analysis]) -> Analysis:
    """Highest priority; ties go to the first listed."""
    best = max(range(len(analyses)), key=lambda i: (priority(analyses[i]), -i))
    return analyses[best]


def root_of(a: Analysis) -> str:
    """Root letters, or "" for words without a root. Applies the divine-name mapping."""
    if a.get("pos", "").startswith(DIVINE_NAME_POS):
        return DIVINE_NAME_ROOT
    r = a.get("root", "")
    return "" if r in NO_ROOT else ROOT_ALIASES.get(r, r)


def _units(word: str) -> list[tuple[str, frozenset[str]]]:
    """(letter, its marks) per letter; alif forms folded, fathatan moved from an alif back."""
    out: list[tuple[str, frozenset[str]]] = []
    for ch in normalize(word):
        if ch in chars.HARAKAT and out:
            out[-1] = (out[-1][0], out[-1][1] | {ch})
        else:
            out.append((chars.ALEF if ch in chars.ALEF_VARIANTS else ch, frozenset()))
    for i in range(1, len(out)):
        if out[i][0] == chars.ALEF and chars.FATHATAN in out[i][1]:  # اً is the same as ًا
            out[i - 1] = (out[i - 1][0], out[i - 1][1] | {chars.FATHATAN})
            out[i] = (chars.ALEF, out[i][1] - {chars.FATHATAN})
    return out


def diacritics_agree(word: str, voweled: str) -> bool | None:
    """Does a (partly) diacritized word allow this fully voweled analysis? None = cannot tell.

    None when the letters differ, so the two cannot be lined up. A letter the word leaves
    bare allows anything. A letter the word marks must carry the same marks in the analysis,
    where sukun counts as "no vowel". On the last letter only shadda is compared: the case
    ending does not bear on the root.
    """
    w, v = _units(word), _units(voweled)
    if [b for b, _ in w] != [b for b, _ in v]:
        return None
    sukun = {chars.SUKUN}
    for i, ((_, wm), (_, vm)) in enumerate(zip(w, v, strict=True)):
        if not wm:
            continue
        if i == len(w) - 1:
            if (chars.SHADDA in wm) != (chars.SHADDA in vm):
                return False
        elif wm - sukun != vm - sukun:
            return False
    return True


def filter_by_diacritics(word: str, analyses: Sequence[Analysis]) -> list[Analysis]:
    """Analyses the word's own diacritics allow, in the original order.

    Falls back to the analyses that cannot be lined up with the word, then to all of them, so
    a spelling AlKhalil vowels differently never leaves the word without candidates.
    """
    verdicts = [diacritics_agree(word, a.get("voweled", "")) for a in analyses]
    for want in (True, None):
        kept = [a for a, v in zip(analyses, verdicts, strict=True) if v is want]
        if kept:
            return kept
    return list(analyses)


def coarse_pos(a: Analysis) -> str:
    """verb | noun | proper | tool | other, from AlKhalil's Arabic POS string."""
    pos = a.get("pos", "")
    if pos.startswith("فعل"):
        return "verb"
    if "اسم علم" in pos or pos.startswith(DIVINE_NAME_POS):
        return "proper"
    if pos.startswith("حرف") or any(
        k in pos for k in ("موصول", "إشارة", "ضمير", "استفهام", "ظرف", "شرط")
    ):
        return "tool"
    if pos.startswith("اسم"):
        return "noun"
    return "other"
