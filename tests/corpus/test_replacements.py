"""置き換えの情報を、本文に当てられるかを確かめる (ADR-0047)。"""

from __future__ import annotations

from pathlib import Path

import pytest

from hidden_subspace.corpus.replacements import (
    Replacement,
    apply_replacements,
    read_replacements,
)


def test_positions_are_those_in_the_original_text() -> None:
    replacements = [Replacement(3, "は", "こそ"), Replacement(0, "雨", "大雪")]

    assert apply_replacements("雨と風は", replacements) == "大雪と風こそ"


def test_text_that_differs_from_the_original_is_rejected() -> None:
    with pytest.raises(ValueError, match="同じ文書集合"):
        apply_replacements("風と雨は", [Replacement(0, "雨", "大雪")])


def test_replacements_are_read_by_document(tmp_path: Path) -> None:
    path = tmp_path / "case_particle-one.jsonl"
    path.write_text(
        '{"document_id": "d1", "replacements": '
        '[{"start": 1, "original": "が", "replacement": "を"}]}\n',
        encoding="utf-8",
    )

    assert read_replacements(path) == {"d1": [Replacement(1, "が", "を")]}
