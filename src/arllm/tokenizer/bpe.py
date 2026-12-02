"""Byte-pair encoding, plain and morpheme-constrained, for the subword baselines.

Two tokenizers come out of the same trainer:

- **BPE** (MEGA_PLAN P1.2.1, baseline B0): merges are learned over whole words.
- **MorphBPE** (Asgari et al., "MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic
  Complexity for Efficient LLM Training across Morphologies", arXiv 2502.00894): the same
  algorithm, but a merge never crosses a morpheme boundary during training. Here that is
  done by learning the merges over morphemes instead of words. Encoding is unchanged: the
  learned merges are applied to the whole word, with no segmenter at inference.

A word is written as ``MARK`` followed by its characters, so the space before a word is part
of the word's first token and the text is recovered exactly. Characters outside the alphabet
are written as their UTF-8 bytes, as the char baseline does.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

MARK = "▁"  # ▁: the space before a word
NEWLINE = "\n"  # end of document
_BYTE0 = 0xE000  # byte b is the private-use character chr(_BYTE0 + b)

Pair = tuple[str, str]


def byte_symbol(b: int) -> str:
    return chr(_BYTE0 + b)


def is_byte_symbol(s: str) -> bool:
    return len(s) == 1 and _BYTE0 <= ord(s) < _BYTE0 + 256


def symbols(text: str, alphabet: frozenset[str] | set[str]) -> list[str]:
    """Characters of ``text``; a character outside the alphabet becomes its UTF-8 bytes."""
    out: list[str] = []
    for ch in text:
        if ch in alphabet:
            out.append(ch)
        else:
            out.extend(byte_symbol(b) for b in ch.encode("utf-8"))
    return out


def n_chars(token: str) -> int:
    """Characters of text a token stands for. ``MARK`` is the space; of the bytes of one
    character only the first counts (the others are UTF-8 continuation bytes)."""
    n = 0
    for ch in token:
        if is_byte_symbol(ch):
            n += ((ord(ch) - _BYTE0) & 0xC0) != 0x80
        else:
            n += 1
    return n


def _pairs(word: Sequence[str]) -> list[Pair]:
    return list(itertools.pairwise(word))


def train_merges(freqs: Mapping[tuple[str, ...], int], n_merges: int) -> list[Pair]:
    """Learn up to ``n_merges`` merges from units (tuples of symbols) and their counts.

    Each step merges the most frequent adjacent pair (ties: the smallest pair), inside units
    only: a merge can never join symbols of two different units. A pair seen once is not
    merged. Merges whose result already exists as a symbol are skipped by the caller.
    """
    words = [list(u) for u in freqs]
    counts = [freqs[u] for u in freqs]
    pair_count: dict[Pair, int] = {}
    where: dict[Pair, set[int]] = {}
    for i, w in enumerate(words):
        for p in _pairs(w):
            pair_count[p] = pair_count.get(p, 0) + counts[i]
            where.setdefault(p, set()).add(i)
    heap = [(-c, p) for p, c in pair_count.items()]
    heapq.heapify(heap)

    merges: list[Pair] = []
    while heap and len(merges) < n_merges:
        neg, pair = heapq.heappop(heap)
        if pair_count.get(pair, 0) != -neg:
            continue  # stale entry
        if -neg < 2:
            break
        merges.append(pair)
        a, b = pair
        changed: set[Pair] = set()
        for i in sorted(where.pop(pair, ())):
            w = words[i]
            f = counts[i]
            new: list[str] = []
            k = 0
            while k < len(w):
                if k + 1 < len(w) and w[k] == a and w[k + 1] == b:
                    new.append(a + b)
                    k += 2
                else:
                    new.append(w[k])
                    k += 1
            for p in _pairs(w):
                pair_count[p] -= f
                changed.add(p)
                if p != pair:
                    where[p].discard(i)
            for p in _pairs(new):
                pair_count[p] = pair_count.get(p, 0) + f
                where.setdefault(p, set()).add(i)
                changed.add(p)
            words[i] = new
        pair_count.pop(pair, None)
        for p in changed:
            c = pair_count.get(p, 0)
            if c > 0 and p != pair:
                heapq.heappush(heap, (-c, p))
            elif c <= 0:
                pair_count.pop(p, None)
    return merges


@dataclass
class BPE:
    """A trained tokenizer: the alphabet, the merges in order, and the token table."""

    alphabet: list[str]
    merges: list[Pair]
    tokens: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.tokens:
            base = [NEWLINE, MARK, *self.alphabet, *(byte_symbol(b) for b in range(256))]
            self.tokens = list(dict.fromkeys([*base, *(a + b for a, b in self.merges)]))
        self._id = {t: i for i, t in enumerate(self.tokens)}
        self._rank = {p: i for i, p in enumerate(self.merges)}
        self._alpha = frozenset(self.alphabet)
        self._cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.tokens)

    def pieces(self, word: str) -> list[str]:
        """The tokens of one word, the leading ``MARK`` included."""
        w = [MARK, *symbols(word, self._alpha)]
        while len(w) > 1:
            rank = min(self._rank.get(p, len(self._rank)) for p in _pairs(w))
            if rank == len(self._rank):
                break
            a, b = self.merges[rank]
            new: list[str] = []
            i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(w[i])
                    i += 1
            w = new
        return w

    def encode_word(self, word: str) -> list[int]:
        ids = self._cache.get(word)
        if ids is None:
            ids = [self._id[p] for p in self.pieces(word)]
            self._cache[word] = ids
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """The text of a token sequence: words joined by spaces, as they were written."""
        out = bytearray()
        for i in ids:
            for ch in self.tokens[i]:
                if is_byte_symbol(ch):
                    out.append(ord(ch) - _BYTE0)
                else:
                    out.extend((" " if ch == MARK else ch).encode("utf-8"))
        return out.decode("utf-8", errors="replace")


def train(
    word_freqs: Mapping[str, int],
    vocab_size: int,
    segments: Mapping[str, Sequence[str]] | None = None,
) -> BPE:
    """Train a tokenizer of ``vocab_size`` tokens on words and their counts.

    With ``segments`` (word → its morphemes, which must concatenate to the word) merges are
    learned inside morphemes only: MorphBPE. Words without an entry count as one morpheme.
    The space mark belongs to the word's first morpheme.
    """
    alphabet = sorted({ch for w in word_freqs for ch in w})
    alpha = frozenset(alphabet)
    units: dict[tuple[str, ...], int] = {}
    for word, f in word_freqs.items():
        parts = list(segments.get(word, (word,))) if segments is not None else [word]
        parts = [p for p in parts if p]
        if "".join(parts) != word:
            raise ValueError(f"segments of {word!r} do not concatenate to it")
        for k, part in enumerate(parts):
            unit = tuple(([MARK] if k == 0 else []) + symbols(part, alpha))
            units[unit] = units.get(unit, 0) + f
    n_base = len(alphabet) + 2 + 256
    merges: list[Pair] = []
    seen = {NEWLINE, MARK, *alphabet}
    # A merge whose result is already a token adds no token, so ask for a few more.
    want = max(0, vocab_size - n_base)
    for a, b in train_merges(units, want + want // 8 + 16):
        if len(seen) + 256 >= vocab_size:
            break
        merges.append((a, b))
        seen.add(a + b)
    return BPE(alphabet, merges)
