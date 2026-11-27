from __future__ import annotations

import pytest

from arllm.data import buckwalter, licenses, qac

# --- license registry ----------------------------------------------------------


def test_repo_registry_is_valid() -> None:
    sources = licenses.load()
    assert "qac" in sources
    assert "tashkeela" in sources


def _entry(**over: object) -> dict[str, object]:
    e: dict[str, object] = {
        "id": "x",
        "kind": "corpus",
        "name": "X",
        "url": "",
        "license": "TODO",
        "can_train": "unknown",
        "can_redistribute": "unknown",
        "commercial": "unknown",
        "verified": False,
    }
    e.update(over)
    return e


def test_verified_entry_needs_real_license() -> None:
    errors = licenses.validate({"sources": [_entry(verified=True)]})
    assert any("license is still TODO" in err for err in errors)


def test_duplicate_ids_rejected() -> None:
    errors = licenses.validate({"sources": [_entry(), _entry()]})
    assert any("duplicate id" in err for err in errors)


def test_yaml_booleans_accepted_as_yes_no() -> None:
    raw = {"sources": [_entry(can_train=True, commercial=False)]}
    assert licenses.validate(raw) == []
    assert raw["sources"][0]["can_train"] == "yes"
    assert raw["sources"][0]["commercial"] == "no"


def test_repo_registry_fields() -> None:
    qac_src = licenses.load()["qac"]
    assert qac_src.can_train == "yes"
    assert qac_src.can_redistribute == "no"  # file terms forbid modified copies


def test_bad_tristate_rejected() -> None:
    errors = licenses.validate({"sources": [_entry(can_train="maybe")]})
    assert any("can_train" in err for err in errors)


# --- Buckwalter ----------------------------------------------------------------


def test_buckwalter_round_trip() -> None:
    bw = "bisomi {ll~ahi {lr~aHoma`ni"
    for token in bw.split():
        assert buckwalter.to_buckwalter(buckwalter.to_arabic(token)) == token
    assert buckwalter.to_arabic("<ilo yaAsiyna").count(" ") == 1  # QAC 37:130:3
    with pytest.raises(ValueError):
        buckwalter.to_arabic("P")  # Persian letters of the original scheme are not used


def test_buckwalter_letters() -> None:
    assert buckwalter.to_arabic("kataba") == "كَتَبَ"
    assert buckwalter.to_arabic("ktb") == "كتب"


# --- QAC reader -----------------------------------------------------------------

SAMPLE = """\
# comment line
LOCATION\tFORM\tTAG\tFEATURES
(1:1:1:1)\tbi\tP\tPREFIX|bi+
(1:1:1:2)\tsomi\tN\tSTEM|POS:N|LEM:{som|ROOT:smw|M|GEN
(1:1:2:1)\t{ll~ahi\tPN\tSTEM|POS:PN|LEM:{ll~ah|ROOT:Alh|GEN
"""


def test_qac_groups_segments_into_words() -> None:
    words = list(qac.parse_lines(SAMPLE.splitlines()))
    assert [w.location for w in words] == ["1:1:1", "1:1:2"]
    first = words[0]
    assert first.form_bw == "bisomi"
    assert first.form == "بِسْمِ"
    assert first.root == "سمو"
    assert first.lemma_bw == "{som"
    assert [s.kind for s in first.segments] == ["PREFIX", "STEM"]


def test_qac_root_comes_from_rooted_stem() -> None:
    lines = [
        "(1:1:1:1)\tmi\tP\tSTEM|POS:P|LEM:min",
        "(1:1:1:2)\tm~aA\tREL\tSTEM|POS:REL|LEM:maA",
        "(1:1:2:1)\tya\tVOC\tSTEM|POS:VOC|LEM:yaA",
        "(1:1:2:2)\tbona\tN\tSTEM|POS:N|LEM:{bon|ROOT:bny|M|ACC",
    ]
    fused, rooted = qac.parse_lines(lines)
    assert len(fused.stems) == 2
    assert fused.root is None
    assert rooted.root_bw == "bny"
    assert rooted.stem is not None and rooted.stem.tag == "N"


def test_qac_lemma_strips_homograph_number() -> None:
    (w,) = qac.parse_lines(["(7:73:5:1)\tSa`liHFA\tPN\tSTEM|POS:PN|LEM:Sa`liH2|ROOT:SlH|ACC"])
    assert w.lemma_bw == "Sa`liH2"
    assert w.lemma == "صَٰلِح"
