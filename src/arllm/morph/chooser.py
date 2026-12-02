"""Learned chooser over AlKhalil's candidate analyses (ADR-001 next step).

AlKhalil lists the right root among its analyses ~98% of the time but cannot pick it.
This module turns each (word, candidate) pair into features and a logistic regression
scores candidates; the highest-scoring candidate wins.

Features use only: the candidate itself, CAMeL's in-context result for the word, and
statistics from *training* words (root frequency; optional per-token root memory).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from arllm.morph import alkhalil
from arllm.morph.scoring import WILDCARD, normalize_lemma, normalize_root, roots_equal
from arllm.normalize import normalize

Record = dict[str, Any]  # one line of qac_analyses_words.jsonl

# Undiacritized words whose root is fixed, whatever the chooser scores. QAC writes ابن with
# its alif, so the chooser never saw bare بن; with no CAMeL root it falls back on the root
# prior and picks بين (523 QAC words) over AlKhalil's ابن analysis. All four forms are بني
# under the QAC convention, including the verb readings بَنَتْ and وَبَنَتْ.
FIXED_ROOTS: dict[str, str] = {"بن": "بني", "وبن": "بني", "بنت": "بني", "وبنت": "بني"}
# لدى with a pronoun: the chooser prefers an imperative of ولد (لِدِيكِ). No root, as in QAC.
FIXED_ROOTS |= dict.fromkeys(
    ("لدى", "لدي", "لديه", "لديها", "لديهم", "لديهما", "لديهن", "لديك", "لديكم", "لدينا"), ""
)
# مائة: AlKhalil lists it only as a rootless proper noun; QAC gives it مءي.
FIXED_ROOTS |= dict.fromkeys(("مائة", "مئة", "ومائة", "ومئة"), "مءي")

# Root by the chosen analysis's lemma, where AlKhalil lists the lemma under two roots or as a
# rootless adverb and the chooser's pick is the rare reading:
#   صَارَ "became" is صير (AlKhalil also lists صور, which CAMeL prefers);
#   صَلَّى "prayed" is صلو (also listed under صلي, the root of صَلِيَ "burned");
#   نَحْوَ "toward" is نحو (QAC gives such adverbs their root, as with عند and فوق).
LEMMA_ROOTS: dict[str, str] = {"صَارَ": "صير", "صَلَّى": "صلو", "نَحْوَ": "نحو"}
# When the pick has the first root and another candidate has this lemma, take the lemma's
# root: undiacritized صلى is scored as صَلَى "burned", yet صَلَّى is the common reading.
ROOT_SWAPS: dict[str, str] = {"صلي": "صَلَّى"}


def camel_coarse_pos(pos: str) -> str:
    if pos == "verb":
        return "verb"
    if pos == "noun_prop":
        return "proper"
    if pos.startswith(("noun", "adj")):
        return "noun"
    return "tool" if pos else "none"


@dataclass
class Memory:
    """Statistics from training words only."""

    root_counts: Counter[str] = field(default_factory=Counter)
    token_roots: dict[str, Counter[str]] = field(default_factory=dict)

    @classmethod
    def from_records(cls, records: Iterable[Record]) -> Memory:
        m = cls()
        for r in records:
            g = normalize_root(r["gold_root"])
            m.root_counts[g] += 1
            m.token_roots.setdefault(r["alk_token"], Counter())[g] += 1
        return m


FEATURES: tuple[str, ...] = (
    "no_root", "agree_rooted", "lemma_eq_camel_top", "lemma_in_camel_any",
    "root_eq_camel_top", "root_eq_camel_top_lenient", "root_in_camel_any", "camel_unanalyzable",
    "priority", "is_max_priority", "rank_frac", "log_n",
    "pos_verb", "pos_noun", "pos_proper", "pos_tool", "pos_other", "pos_match",
    "root_prior", "token_mem", "token_mem_seen",
)  # fmt: skip


def candidate_features(
    rec: Record,
    cand: alkhalil.Analysis,
    rank: int,
    analyses: Sequence[alkhalil.Analysis],
    memory: Memory,
    use_token_memory: bool = True,
) -> dict[str, float]:
    camel = rec["camel"]
    root = alkhalil.root_of(cand)
    lemma = normalize_lemma(cand.get("lemma", ""))
    pos = alkhalil.coarse_pos(cand)
    cpos = camel_coarse_pos(camel["top_pos"]) if camel["analyzable"] else "none"
    max_p = max(alkhalil.priority(a) for a in analyses)
    n = len(analyses)
    f: dict[str, float] = {
        "no_root": float(not root),
        "agree_rooted": float(camel["analyzable"] and bool(root) == bool(camel["top_root"])),
        "lemma_eq_camel_top": float(bool(lemma) and lemma == normalize_lemma(camel["top_lex"])),
        "lemma_in_camel_any": float(lemma in {normalize_lemma(x) for x in camel["any_lexes"]}),
        "root_eq_camel_top": float(
            bool(root) and roots_equal(root, camel["top_root"], strict=True)
        ),
        "root_eq_camel_top_lenient": float(
            bool(root) and roots_equal(root, camel["top_root"], lenient_weak=True, strict=True)
        ),
        "root_in_camel_any": float(
            bool(root) and any(roots_equal(root, r, strict=True) for r in camel["any_roots"])
        ),
        "camel_unanalyzable": float(not camel["analyzable"]),
        "priority": 10 * alkhalil.priority(cand),
        "is_max_priority": float(alkhalil.priority(cand) == max_p),
        "rank_frac": rank / (n - 1) if n > 1 else 0.0,
        "log_n": math.log(n),
        f"pos_{pos}": 1.0,
        "pos_match": float(pos == cpos or (pos == "proper" and cpos == "noun")),
        "root_prior": math.log1p(memory.root_counts.get(normalize_root(root), 0)),
        "token_mem": 0.0,
        "token_mem_seen": 0.0,
    }
    if use_token_memory:
        seen = memory.token_roots.get(rec["alk_token"])
        total = sum(seen.values()) if seen else 0
        if seen and total > 0:  # 0 when the only occurrence is the word itself (left out)
            f["token_mem"] = seen.get(normalize_root(root), 0) / total
            f["token_mem_seen"] = 1.0
    return f


def is_correct(rec: Record, cand: alkhalil.Analysis) -> bool:
    gold = rec["gold_root"]
    root = alkhalil.root_of(cand)
    if not gold:
        return not root
    return roots_equal(gold, root, strict=True)


def vector(f: dict[str, float]) -> list[float]:
    return [f.get(k, 0.0) for k in FEATURES]


class Chooser:
    """Logistic regression over candidate feature vectors (sklearn, imported lazily)."""

    def __init__(self, use_token_memory: bool = True, c: float = 1.0) -> None:
        self.use_token_memory = use_token_memory
        self.c = c
        self.model: Any = None
        self.memory = Memory()

    def _rows(self, rec: Record, analyses: Sequence[alkhalil.Analysis]) -> list[list[float]]:
        return [
            vector(candidate_features(rec, a, i, analyses, self.memory, self.use_token_memory))
            for i, a in enumerate(analyses)
        ]

    def fit(self, records: Sequence[Record], alk: dict[str, list[alkhalil.Analysis]]) -> Chooser:
        from sklearn.linear_model import LogisticRegression

        self.memory = Memory.from_records(records)
        x: list[list[float]] = []
        y: list[int] = []
        for rec in records:
            analyses = alk.get(rec["alk_token"], [])
            if not analyses or not any(is_correct(rec, a) for a in analyses):
                continue  # nothing to learn from words without a correct candidate
            # Token memory must not see the word's own gold label: remove it, then restore.
            own = None
            if self.use_token_memory:
                own = self.memory.token_roots.get(rec["alk_token"])
                if own is not None:
                    own[normalize_root(rec["gold_root"])] -= 1
            x += self._rows(rec, analyses)
            y += [int(is_correct(rec, a)) for a in analyses]
            if own is not None:
                own[normalize_root(rec["gold_root"])] += 1
        self.model = LogisticRegression(C=self.c, max_iter=2000).fit(x, y)
        return self

    def choose(
        self, rec: Record, analyses: Sequence[alkhalil.Analysis]
    ) -> alkhalil.Analysis | None:
        if not analyses:
            return None
        scores = self.model.decision_function(self._rows(rec, analyses))
        best = max(range(len(analyses)), key=lambda i: (float(scores[i]), -i))
        return analyses[best]

    def choose_root(
        self, rec: Record, analyses: Sequence[alkhalil.Analysis], word: str | None = None
    ) -> str:
        """Root of the word ("" = none): FIXED_ROOTS first, then the chosen candidate's root.

        ``word`` is the word as written, with whatever diacritics it has. When given, only the
        analyses those diacritics allow are scored (alkhalil.filter_by_diacritics).
        """
        token = rec["alk_token"]
        fixed = FIXED_ROOTS.get(token)
        if fixed is not None:
            return fixed
        if len(token) == 1:  # a letter's name or an abbreviation, not the imperative رَ or قِ
            return ""
        if word is not None:
            analyses = alkhalil.filter_by_diacritics(word, analyses)
        pick = self.choose(rec, analyses)
        if pick is None:  # AlKhalil has no analysis: fall back on CAMeL's root if it names one
            camel = rec["camel"]
            top = normalize_root(camel["top_root"]) if camel["analyzable"] else ""
            return "" if WILDCARD in top else top
        by_lemma = LEMMA_ROOTS.get(normalize(pick.get("lemma", "")))
        if by_lemma is not None:
            return by_lemma
        root = alkhalil.root_of(pick)
        swap = ROOT_SWAPS.get(root)
        if swap is not None and any(normalize(a.get("lemma", "")) == swap for a in analyses):
            return LEMMA_ROOTS[swap]
        return root

    def weights(self) -> dict[str, float]:
        return {k: round(float(w), 3) for k, w in zip(FEATURES, self.model.coef_[0], strict=True)}
