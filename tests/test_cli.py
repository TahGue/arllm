from __future__ import annotations

import io
import sys

import pytest

from arllm.cli import main


def test_normalize_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("كـتـاب\n"))
    assert main(["normalize"]) == 0
    assert capsys.readouterr().out == "كتاب\n"
