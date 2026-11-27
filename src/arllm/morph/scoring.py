"""Comparing analyzer roots and lemmas with QAC gold (ADR-001 scoring rules)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from arllm.normalize import strip_tashkeel

HAMZA = "ء"
WILDCARD = "*"  # CAMeL writes '#' for any weak or hamza radical (و، ي، ء)
_HAMZAS = set("ءأإؤئآا'")
_WEAK = set("ويى")
_SEPARATORS = set(". -+")

# CAMeL part-of-speech values for content words. Anything else (prepositions, pronouns,
# particles, ...) is treated as "has no root", which is how QAC tags such words.
CAMEL_CONTENT_POS = frozenset(
    {"noun", "noun_prop", "noun_num", "noun_quant", "adj", "adj_comp", "adj_num", "verb"}
)


def normalize_root(root: str | None, lenient_weak: bool = False) -> str:
    """Canonical root string: radicals only, hamza forms as ء, CAMeL's '#' as '*'.

    ``lenient_weak`` also merges و/ي/ى and hamza into one symbol (و).
    """
    if not root:
        return ""
    out = []
    for ch in root:
        if ch in _SEPARATORS:
            continue
        if ch == "#":
            out.append(WILDCARD)
        elif ch in _HAMZAS:
            out.append("و" if lenient_weak else HAMZA)
        elif lenient_weak and ch in _WEAK:
            out.append("و")
        else:
            out.append(ch)
    return "".join(out)


def _radical_match(g: str, p: str, strict: bool) -> bool:
    return g == p or (not strict and p == WILDCARD and g in {HAMZA, "و", "ي", "ى"})


def roots_equal(
    gold: str | None, pred: str | None, lenient_weak: bool = False, strict: bool = False
) -> bool:
    """Compare roots. ``strict``: CAMeL's '#' wildcard matches nothing (real letters needed)."""
    g = normalize_root(gold, lenient_weak)
    p = normalize_root(pred, lenient_weak)
    if not g or len(g) != len(p):
        return False
    return all(_radical_match(a, b, strict) for a, b in zip(g, p, strict=True))


def has_wildcard(root: str | None) -> bool:
    return WILDCARD in normalize_root(root)


def normalize_lemma(lemma: str | None) -> str:
    if not lemma:
        return ""
    bare = strip_tashkeel(lemma)
    return "".join("ا" if ch in "أإآٱ" else ch for ch in bare)


@dataclass
class Scores:
    counts: Counter[str] = field(default_factory=Counter)
    strict: bool = False  # True: '#' never matches; the analyzer must name every radical

    def add(
        self,
        gold_root: str | None,
        top_root: str | None,
        any_roots: list[str | None],
        analyzable: bool,
    ) -> str:
        """Record one word; ``top_root`` is "" when the analyzer says the word has no root.

        Returns the outcome label (for error analysis).
        """
        c = self.counts
        c["words"] += 1
        if not analyzable:
            c["no_analysis"] += 1
        if not gold_root:
            c["gold_no_root"] += 1
            if not top_root:
                c["no_root_agree"] += 1
                return "no_root_ok"
            return "no_root_but_predicted"
        c["gold_root"] += 1
        if not top_root:
            c["root_missing"] += 1
        if has_wildcard(top_root):
            c["root_top_has_wildcard"] += 1
        if roots_equal(gold_root, top_root, strict=self.strict):
            c["root_top"] += 1
            c["root_top_lenient"] += 1
            outcome = "ok"
        elif roots_equal(gold_root, top_root, lenient_weak=True, strict=self.strict):
            c["root_top_lenient"] += 1
            outcome = "weak_letter_only"
        elif not analyzable:
            outcome = "no_analysis"
        elif not top_root:
            outcome = "root_missing"
        else:
            outcome = "wrong_root"
        if any(roots_equal(gold_root, r, strict=self.strict) for r in any_roots):
            c["root_any"] += 1
        if any(roots_equal(gold_root, r, lenient_weak=True, strict=self.strict) for r in any_roots):
            c["root_any_lenient"] += 1
        return outcome

    def summary(self) -> dict[str, float]:
        c = self.counts

        def pct(a: str, b: str) -> float:
            return round(100 * c[a] / c[b], 1) if c[b] else 0.0

        return {
            "root_top_%": pct("root_top", "gold_root"),
            "root_top_lenient_%": pct("root_top_lenient", "gold_root"),
            "root_any_%": pct("root_any", "gold_root"),
            "root_any_lenient_%": pct("root_any_lenient", "gold_root"),
            "root_top_wildcard_%": pct("root_top_has_wildcard", "gold_root"),
            "no_root_agree_%": pct("no_root_agree", "gold_no_root"),
            "no_analysis_%": pct("no_analysis", "words"),
        }
