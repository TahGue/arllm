"""Reader for the extracted Tashkeela v0.3 corpus.

Layout (``<root>/texts.txt/``)::

    <book title>.txt              classical books (Shamela)
    msa/<subfolder>/<file>[.txt]  modern texts (web crawls, modern books, manual)

Each file is one *document* for splitting purposes. XML files in msa/ are skipped
(markup, not plain text) and listed by ``skipped_files``.
"""

from __future__ import annotations

import enum
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = (
    Path(__file__).resolve().parents[3]
    / "data/raw/tashkeela/extracted/Tashkeela-arabic-diacritized-text-utf8-0.3"
)
SKIP_SUFFIXES = {".xml"}


class Part(enum.StrEnum):
    CLASSICAL = "classical"
    MSA = "msa"


@dataclass(frozen=True)
class Document:
    path: Path
    doc_id: str  # path relative to texts.txt/, with forward slashes; stable across machines
    part: Part
    subset: str  # "classical" or the msa subfolder name

    def read_text(self) -> str:
        # Strip a BOM if present; replace undecodable bytes so one bad byte never stops a run.
        return self.path.read_bytes().decode("utf-8", errors="replace").lstrip("﻿")

    def lines(self) -> Iterator[str]:
        for line in self.read_text().splitlines():
            if line.strip():
                yield line


def _texts_dir(root: Path) -> Path:
    texts = root / "texts.txt"
    if not texts.is_dir():
        raise FileNotFoundError(f"{texts} not found; extract the Tashkeela zip first")
    return texts


def documents(root: Path = DEFAULT_ROOT) -> Iterator[Document]:
    texts = _texts_dir(root)
    for path in sorted(texts.rglob("*")):
        if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        rel = path.relative_to(texts).as_posix()
        if rel.startswith("msa/"):
            parts = rel.split("/")
            subset = parts[1] if len(parts) > 2 else "msa"
            yield Document(path, rel, Part.MSA, subset)
        else:
            yield Document(path, rel, Part.CLASSICAL, "classical")


def skipped_files(root: Path = DEFAULT_ROOT) -> list[str]:
    texts = _texts_dir(root)
    return sorted(
        p.relative_to(texts).as_posix()
        for p in texts.rglob("*")
        if p.is_file() and p.suffix.lower() in SKIP_SUFFIXES
    )


def _hash(doc_id: str, salt: str) -> bytes:
    return hashlib.sha256(f"{salt}:{doc_id}".encode()).digest()


def assign_splits(
    docs: dict[str, tuple[str, int]],
    val: float = 0.05,
    test: float = 0.05,
    salt: str = "tashkeela-v0.3",
) -> dict[str, str]:
    """Document-level split, balanced by word count within each part.

    ``docs`` maps doc_id -> (part, word_count). Within each part, documents are taken in a
    fixed pseudo-random order (hash of the id) and assigned to test until it holds ``test``
    of that part's words, then to val, then the rest to train. A whole document always
    lands in one split, so no book leaks across splits. Deterministic for a given salt.
    """
    out: dict[str, str] = {}
    for part in sorted({p for p, _ in docs.values()}):
        ids = sorted((d for d, (p, _) in docs.items() if p == part), key=lambda d: _hash(d, salt))
        total = sum(docs[d][1] for d in ids)
        filled = {"test": 0, "val": 0}
        targets = {"test": test * total, "val": val * total}
        for d in ids:
            words = docs[d][1]
            for split in ("test", "val"):
                # Take a document only if it fits within 1.5x the target, so one huge book
                # can't swallow a held-out split.
                room = targets[split] * 1.5 - filled[split]
                if filled[split] < targets[split] and words <= room:
                    out[d] = split
                    filled[split] += words
                    break
            else:
                out[d] = "train"
    return out
