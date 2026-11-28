from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from arllm.tokenizer.slots import Split, join, split, tokenize, units


@pytest.mark.parametrize(
    ("word", "root", "expected"),
    [
        ("وَالْمَكْتُوبَةُ", "كتب", Split("وَالْ", "مَ1ْ2ُو3", "َةُ")),
        ("قَالَ", "قول", Split("", "1َا3", "َ")),
        ("لِيَكْتُبَ", "كتب", Split("لِ", "يَ1ْ2ُ3", "َ")),
        ("مُسْتَمْتِعٌ", "متع", Split("", "مُسْتَ1ْ2ِ3", "ٌ")),
        ("تَتَبَّعَ", "تبع", Split("", "تَ1َ2َّ3", "َ")),
        ("لِلْكِتَابِ", "كتب", Split("لِلْ", "1ِ2َا3", "ِ")),
        ("مَرَّ", "مرر", Split("", "1َ2", "َّ")),
    ],
)
def test_split_examples(word: str, root: str, expected: Split) -> None:
    assert split(word, root) == expected


def test_split_requires_strong_letters() -> None:
    assert split("كَتَبَ", "درس") is None
    assert split("كَتَبَ", "") is None


ARABIC = st.text(alphabet="بتثجحخدذرزسشصضطظعغفقكلمنهويءأةاَُِّْ", min_size=1, max_size=10)
ROOTS = st.text(alphabet="بتثجحخدذرزسشصضطظعغفقكلمنهويء", min_size=2, max_size=4)


@given(ARABIC, ROOTS)
def test_split_round_trip(word: str, root: str) -> None:
    s = split(word, root)
    if s is not None:
        assert join(s, root) == word


def test_units_and_tokenize() -> None:
    assert units("كَتَبَ") == ["كَ", "تَ", "بَ"]
    assert tokenize("قَالَ: نَعَمْ، 12") == ["قَالَ", ":", "نَعَمْ", "،", "1", "2"]
