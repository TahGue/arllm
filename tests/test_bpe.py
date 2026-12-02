from __future__ import annotations

import pytest

from arllm.tokenizer.bpe import (
    BPE,
    MARK,
    NEWLINE,
    byte_symbol,
    n_chars,
    symbols,
    train,
    train_merges,
)


def test_train_merges_takes_the_most_frequent_pair_first() -> None:
    freqs = {("a", "b", "c"): 5, ("a", "b"): 3, ("b", "c"): 1}
    merges = train_merges(freqs, 10)
    assert merges[0] == ("a", "b")  # 8 against 6 for (b, c)
    assert merges[1] == ("ab", "c")
    assert ("b", "c") not in merges  # left with count 1: a pair seen once is not merged


def test_ties_are_broken_by_the_pair_itself() -> None:
    assert train_merges({("x", "y"): 2, ("a", "b"): 2}, 1) == [("a", "b")]


def test_repeated_pairs_inside_one_unit() -> None:
    merges = train_merges({("a", "a", "a", "a"): 3}, 5)
    assert merges == [("a", "a"), ("aa", "aa")]


def test_bpe_round_trip_and_unknown_characters() -> None:
    words = {"كتاب": 10, "كتب": 8, "الكتاب": 6, "باب": 4}
    bpe = train(words, vocab_size=300)
    assert bpe.tokens[0] == NEWLINE and bpe.tokens[1] == MARK
    text = ["الكتاب", "كتب", "x", "é"]  # x and é are outside the alphabet
    ids = [i for w in text for i in bpe.encode_word(w)]
    assert bpe.decode(ids) == " " + " ".join(text)
    assert sum(n_chars(bpe.tokens[i]) for i in ids) == len(" " + " ".join(text))
    assert symbols("é", frozenset()) == [byte_symbol(0xC3), byte_symbol(0xA9)]
    assert len(bpe.encode_word("كتاب")) < len("كتاب") + 1  # merges were applied


def test_vocab_size_is_respected() -> None:
    words = {w: 5 for w in ("abcde", "bcdea", "cdeab", "deabc", "eabcd")}
    bpe = train(words, vocab_size=5 + 2 + 256 + 3)
    assert len(bpe) == 5 + 2 + 256 + 3
    assert len(set(bpe.tokens)) == len(bpe.tokens)


def test_morph_merges_never_cross_a_morpheme_boundary() -> None:
    words = {"الكتاب": 50, "الباب": 40, "كتابه": 30, "بابه": 20}
    segments = {"الكتاب": ["ال", "كتاب"], "الباب": ["ال", "باب"], "كتابه": ["كتاب", "ه"],
                "بابه": ["باب", "ه"]}  # fmt: skip
    plain = train(words, vocab_size=400)
    morph = train(words, vocab_size=400, segments=segments)
    assert ("ل", "ك") in plain.merges or any("لك" in a + b for a, b in plain.merges)
    for a, b in morph.merges:
        merged = (a + b).replace(MARK, "")
        assert "لك" not in merged and "لب" not in merged and "به" not in merged
    # The article with the space mark and the stems are tokens of their own.
    assert MARK + "ال" in morph.tokens and "كتاب" in morph.tokens
    # Encoding needs no segmenter and still recovers the text.
    assert morph.decode(morph.encode_word("الكتاب")) == " الكتاب"
    assert [morph.tokens[i] for i in morph.encode_word("الكتاب")] == [MARK + "ال", "كتاب"]


def test_segments_must_concatenate_to_the_word() -> None:
    with pytest.raises(ValueError, match="concatenate"):
        train({"كتاب": 2}, 300, segments={"كتاب": ["كت", "ب"]})


def test_tokens_given_explicitly_are_kept() -> None:
    bpe = train({"abab": 4}, vocab_size=262)
    again = BPE(bpe.alphabet, bpe.merges, list(bpe.tokens))
    assert again.encode_word("abab") == bpe.encode_word("abab")
