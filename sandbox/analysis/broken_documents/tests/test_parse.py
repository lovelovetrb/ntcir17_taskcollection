"""解析の入出力を、元の文と対応づけられるかを確かめる (ADR-0047)。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from analysis.broken_documents import parse
from analysis.broken_documents.parse import Tools, parse_sentences, to_parser_input

TOOLS = Tools(Path("jumanpp"), Path("resources"), Path("knp"), 60)


def test_parser_input_keeps_the_length() -> None:
    text = "XML を3.5倍\tにする*"

    converted = to_parser_input(text)

    assert converted == "ＸＭＬ　を３．５倍　にする＊"  # noqa: RUF001
    assert len(converted) == len(text)


def _knp_that_stops_at(broken: str) -> Callable[[list[object], str], str]:
    """文ごとに 1 形態素を返し、broken の文に当たると、そこで出力が終わる解析器。"""

    def run(command: list[object], text: str) -> str:
        if command[0] == TOOLS.jumanpp:
            return text
        output = ""
        for sentence in text.splitlines():
            if sentence == broken:
                break
            output += f"# S-ID:1\n* -1D\n+ -1D\n{sentence} よみ 原形\nEOS\n"
        return output

    return run


def test_only_the_sentence_that_stops_the_parser_is_lost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parse, "_run", _knp_that_stops_at("三"))

    parsed = parse_sentences(["一", "二", "三", "四", "五"], TOOLS)

    assert [block is None for block in parsed] == [False, False, True, False, False]
    assert parsed[3] is not None and "四 よみ" in parsed[3]


def test_output_that_does_not_match_the_sentence_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(parse, "_run", lambda command, text: "別 よみ 原形\nEOS\n")

    assert parse_sentences(["一"], TOOLS) == [None]
