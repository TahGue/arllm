"""CAMeL Tools runner: in-context analysis with weak radicals resolved (ADR-001).

Imports camel_tools lazily so the rest of the package works without the ``morph`` extra.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

from arllm.morph.scoring import CAMEL_CONTENT_POS
from arllm.morph.weak_radicals import WeakRadicalTable

NO_ROOT_VALUES = {"", "NTWS", "PUNC", "DIGIT", "FOREIGN", "None"}


@dataclass
class CamelWord:
    token: str
    analyzable: bool
    top_lex: str = ""
    top_pos: str = ""
    top_root: str = ""  # resolved letters; "" for function words / no root
    any_roots: list[str] = field(default_factory=list)  # resolved, content analyses only
    any_lexes: list[str] = field(default_factory=list)


class CamelRunner:
    def __init__(self) -> None:
        warnings.filterwarnings("ignore")
        from camel_tools.disambig.mle import MLEDisambiguator  # type: ignore[import-untyped]
        from camel_tools.morphology.analyzer import Analyzer  # type: ignore[import-untyped]
        from camel_tools.morphology.database import MorphologyDB  # type: ignore[import-untyped]

        db = MorphologyDB.builtin_db()
        self.analyzer = Analyzer(db)
        self.mle = MLEDisambiguator.pretrained()
        self.weak = WeakRadicalTable().build(
            (str(e.get("root", "")), str(e.get("lex", "")), str(e.get("diac", "")))
            for entries in db.stem_hash.values()
            for _, e in entries
        )

    def analyzable(self, token: str) -> bool:
        return bool(self.analyzer.analyze(token))

    def _root(self, a: dict[str, Any]) -> str:
        root = str(a.get("root", ""))
        if root in NO_ROOT_VALUES or a.get("pos") not in CAMEL_CONTENT_POS:
            return ""
        return self.weak.resolve(root, str(a.get("lex", "")))

    def verse(self, tokens: list[str]) -> list[CamelWord]:
        """Analyze one verse (or sentence) in context."""
        out = []
        for tok, dw in zip(tokens, self.mle.disambiguate(tokens), strict=True):
            all_an = self.analyzer.analyze(tok)
            ok = bool(all_an)
            top = dw.analyses[0].analysis if (dw.analyses and ok) else {}
            out.append(
                CamelWord(
                    token=tok,
                    analyzable=ok,
                    top_lex=str(top.get("lex", "")),
                    top_pos=str(top.get("pos", "")),
                    top_root=self._root(top) if top else "",
                    any_roots=sorted({r for a in all_an if (r := self._root(a))}),
                    any_lexes=sorted({str(a.get("lex", "")) for a in all_an}),
                )
            )
        return out
