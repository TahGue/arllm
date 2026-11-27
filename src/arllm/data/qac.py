"""Reader for the Quranic Arabic Corpus morphology file (v0.4 text format).

Each data line is ``LOCATION<TAB>FORM<TAB>TAG<TAB>FEATURES``, e.g.::

    (1:1:1:2)\tsomi\tN\tSTEM|POS:N|LEM:{som|ROOT:smw|M|GEN

LOCATION is (chapter:verse:word:segment). One word has one or more segments
(prefixes, stem, suffixes). FORM is in extended Buckwalter (see ``buckwalter``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from arllm.data.buckwalter import to_arabic

_LOC_RE = re.compile(r"\((\d+):(\d+):(\d+):(\d+)\)")


@dataclass(frozen=True)
class Segment:
    form_bw: str
    tag: str
    features: tuple[str, ...]

    @property
    def kind(self) -> str:
        """PREFIX, STEM or SUFFIX."""
        return self.features[0] if self.features else ""

    def feature(self, key: str) -> str | None:
        prefix = key + ":"
        for f in self.features:
            if f.startswith(prefix):
                return f[len(prefix) :]
        return None


@dataclass
class Word:
    chapter: int
    verse: int
    index: int
    segments: list[Segment] = field(default_factory=list)

    @property
    def location(self) -> str:
        return f"{self.chapter}:{self.verse}:{self.index}"

    @property
    def form_bw(self) -> str:
        return "".join(s.form_bw for s in self.segments)

    @property
    def form(self) -> str:
        return to_arabic(self.form_bw)

    @property
    def stems(self) -> list[Segment]:
        """Usually one. 486 words in v0.4 have two: fused function words such as
        mim~aA (min + maA) or <in~amaA, and one word (20:94:2) with two rooted stems."""
        return [s for s in self.segments if s.kind == "STEM"]

    @property
    def stem(self) -> Segment | None:
        """The main stem: the first stem with a root, else the first stem."""
        stems = self.stems
        return next((s for s in stems if s.feature("ROOT")), stems[0] if stems else None)

    @property
    def root_bw(self) -> str | None:
        return self.stem.feature("ROOT") if self.stem else None

    @property
    def root(self) -> str | None:
        r = self.root_bw
        return to_arabic(r) if r else None

    @property
    def lemma_bw(self) -> str | None:
        """Lemma id in Buckwalter; homographs carry a number suffix (Sa`liH2)."""
        return self.stem.feature("LEM") if self.stem else None

    @property
    def lemma(self) -> str | None:
        """Lemma in Arabic script, without the homograph number."""
        lem = self.lemma_bw
        return to_arabic(lem.rstrip("0123456789")) if lem else None


def parse_lines(lines: Iterable[str]) -> Iterator[Word]:
    current: Word | None = None
    for line in lines:
        line = line.rstrip("\n")
        if not line.startswith("("):
            continue  # header, comments, column titles
        loc, form, tag, feats = line.split("\t")
        m = _LOC_RE.fullmatch(loc)
        if not m:
            raise ValueError(f"bad location: {loc!r}")
        ch, vs, wd, _seg = (int(x) for x in m.groups())
        if current is None or (current.chapter, current.verse, current.index) != (ch, vs, wd):
            if current is not None:
                yield current
            current = Word(ch, vs, wd)
        current.segments.append(Segment(form, tag, tuple(feats.split("|"))))
    if current is not None:
        yield current


def read(path: Path) -> Iterator[Word]:
    with path.open(encoding="utf-8") as f:
        yield from parse_lines(f)
