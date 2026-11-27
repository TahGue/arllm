from __future__ import annotations

from pathlib import Path

from arllm.data import tashkeela
from arllm.data.profile import profile_text


def _make_corpus(root: Path) -> None:
    texts = root / "texts.txt"
    (texts / "msa" / "aljazeera").mkdir(parents=True)
    (texts / "كتاب.txt").write_text("﻿قَالَ الوَلَدُ\n\nذَهَبَ\n", encoding="utf-8")
    (texts / "msa" / "aljazeera" / "a.txt").write_text("خبر\n", encoding="utf-8")
    (texts / "msa" / "aljazeera" / "b.xml").write_text("<x/>", encoding="utf-8")


def test_documents_and_parts(tmp_path: Path) -> None:
    _make_corpus(tmp_path)
    docs = {d.doc_id: d for d in tashkeela.documents(tmp_path)}
    assert set(docs) == {"كتاب.txt", "msa/aljazeera/a.txt"}
    assert docs["كتاب.txt"].part is tashkeela.Part.CLASSICAL
    assert docs["msa/aljazeera/a.txt"].subset == "aljazeera"
    assert list(docs["كتاب.txt"].lines()) == ["قَالَ الوَلَدُ", "ذَهَبَ"]  # BOM and blanks gone
    assert tashkeela.skipped_files(tmp_path) == ["msa/aljazeera/b.xml"]


def test_splits_are_deterministic_and_balanced() -> None:
    docs = {f"d{i}": ("classical" if i % 2 else "msa", 1000) for i in range(400)}
    a = tashkeela.assign_splits(docs)
    assert a == tashkeela.assign_splits(docs)
    for part in ("classical", "msa"):
        ids = [d for d, (p, _) in docs.items() if p == part]
        n_test = sum(1 for d in ids if a[d] == "test")
        n_val = sum(1 for d in ids if a[d] == "val")
        assert n_test == n_val == 10  # 5% of 200 docs of equal size


def test_huge_document_never_held_out() -> None:
    docs = {"huge": ("classical", 10_000_000)} | {f"d{i}": ("classical", 1000) for i in range(100)}
    assert tashkeela.assign_splits(docs)["huge"] == "train"


def test_profile_counts_vowelling() -> None:
    c = profile_text("كَتَبَ كتب كَتب\n")
    assert c["arabic_words"] == 3
    assert c["arabic_words_full"] == 1
    assert c["arabic_words_none"] == 1
    assert c["arabic_words_partial"] == 1
    assert c["lines"] == 1


def test_profile_counts_normalizer_changes() -> None:
    c = profile_text("كـتاب\n")
    assert c["tatweel"] == 1
    assert c["lines_changed_by_normalize"] == 1
    assert c["chars_removed_by_normalize"] == 1
