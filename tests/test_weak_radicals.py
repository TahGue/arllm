from __future__ import annotations

from pathlib import Path

from arllm.morph.weak_radicals import WeakRadicalTable, extract_votes


def test_long_u_after_damma() -> None:
    assert extract_votes("ق.#.ل", "يَقُول") == [(1, "و", 2)]


def test_consonantal_waw() -> None:
    assert extract_votes("ق.#.ل", "قَوْل") == [(1, "و", 3)]


def test_waw_before_alef_is_consonantal() -> None:
    assert extract_votes("م.#.ل", "أَمْوال") == [(1, "و", 3)]


def test_hidden_in_hollow_perfect() -> None:
    assert extract_votes("ق.#.ل", "قال") == []


def test_first_radical_waw_and_hamza() -> None:
    assert extract_votes("#.ع.د", "وَعْد") == [(0, "و", 3)]
    assert extract_votes("#.م.ر", "آمِر") == [(0, "ء", 3)]


def test_prefix_letter_same_as_radical() -> None:
    # مُؤْمِن: the first م is a prefix; right-to-left matching finds the radical م.
    assert extract_votes("#.م.ن", "مُؤْمِن") == [(0, "ء", 3)]


def test_pattern_letters_in_gap_are_ignored() -> None:
    # أَيْدي: the أ belongs to the pattern; the radical is the ي next to the د.
    assert extract_votes("#.د.#", "أَيْدِي") == [(0, "ي", 3), (2, "ي", 1)]


def test_final_radical() -> None:
    assert extract_votes("ر.م.#", "رَمَى") == [(2, "ي", 1)]
    assert extract_votes("د.ع.#", "دَعا") == [(2, "و", 1)]


def test_hamza_after_alif_is_no_evidence() -> None:
    assert extract_votes("ق.#.ل", "قائِل") == []
    assert extract_votes("س.م.#", "سَماء") == []


def test_ya_with_shadda_is_weak() -> None:
    # سَيِّئَة (root سوء): ي with shadda is i'lal from و, so it only gets a weak vote.
    assert extract_votes("س.#.#", "سَيِّئَة") == [(1, "ي", 1), (2, "ء", 3)]


def test_missing_radical_no_votes() -> None:
    assert extract_votes("ك.#.ب", "قال") == []
    assert extract_votes("ك.ت.ب", "كَتَب") == []


def test_table_resolution(tmp_path: Path) -> None:
    table = WeakRadicalTable().build(
        [
            ("ق.#.ل", "قال", "قال"),  # no evidence
            ("ق.#.ل", "قال", "قُول"),  # يقول stem: decisive و (2)
            ("ق.#.ل", "قال", "قِيل"),  # قيل: weak ي (1)
            ("ق.#.ل", "قَوْل", "قَوْل"),
            ("ق.#.ل", "قائِل", "قائِل"),  # no evidence: falls back to the root majority
            ("ن.#.ر", "نار", "نِيران"),  # weak ي only
            ("ن.#.ر", "نُور", "نُور"),
            ("ن.#.ر", "نَوْر", "نَوْر"),
            ("ن.#.ر", "نَيِّر", "نَيِّر"),  # weak, does not decide
        ]
    )
    assert table.resolve("ق.#.ل", "قال") == "ق.و.ل"
    assert table.resolve("ق.#.ل", "قائِل") == "ق.و.ل"
    assert table.resolve("ن.#.ر", "نار") == "ن.و.ر"  # root majority beats the weak ي
    assert table.resolve("ب.#.ع", "باع") == "ب.#.ع"  # unknown root: unchanged

    path = tmp_path / "t.json"
    table.to_json(path)
    assert WeakRadicalTable.from_json(path).resolve("ن.#.ر", "نار") == "ن.و.ر"
