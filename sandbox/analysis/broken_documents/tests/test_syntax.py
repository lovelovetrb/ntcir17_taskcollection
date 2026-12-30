"""KNP の出力から、入れ替える単位で語を取り出せるかを確かめる (ADR-0047)。

`sentences.knp` は KNP 4.20 の実際の出力から、使わない素性を除いたもの。
"""

from __future__ import annotations

from pathlib import Path

from analysis.broken_documents.parse import END_OF_SENTENCE, surface
from analysis.broken_documents.syntax import (
    COMPLEMENT,
    PREDICATE,
    SUBJECT,
    candidates,
    read_phrases,
)

BLOCKS = (
    (Path(__file__).parent / "sentences.knp")
    .read_text(encoding="utf-8")
    .split(END_OF_SENTENCE)[:-1]
)


def _words(operation: str, sentence: int) -> list[tuple[str, str]]:
    text = surface(BLOCKS[sentence])
    return [
        (found.kind, text[found.start : found.end])
        for found in candidates(read_phrases(BLOCKS[sentence], 0))
        if found.operation == operation
    ]


def test_subject_is_the_whole_compound_noun_without_the_particle() -> None:
    assert _words(SUBJECT, 0) == [("ガ", "辞書"), ("ガ", "提案手法")]


def test_topic_that_works_as_the_subject_is_included() -> None:
    assert _words(SUBJECT, 1) == [("ガ", "手法")]


def test_complement_keeps_the_two_cases_apart() -> None:
    assert _words(COMPLEMENT, 3) == [("ニ", "検索システム"), ("ヲ", "質問")]


def test_noun_with_a_bracket_inside_is_not_used() -> None:
    assert _words(SUBJECT, 4) == []


def test_outer_brackets_are_left_in_place() -> None:
    assert _words(SUBJECT, 5) == [("ガ", "ＡＢＣ")]  # noqa: RUF001


def test_noun_with_suru_gives_only_the_noun() -> None:
    assert _words(PREDICATE, 1) == [
        ("サ変 未然形", "向上"),
        ("サ変 基本形", "削減"),
    ]
    assert ("サ変 タ形", "音声認識") in _words(PREDICATE, 5)


def test_joined_verbs_are_one_word_with_the_last_form() -> None:
    assert _words(PREDICATE, 6) == [
        ("動詞 タ系連用テ形", "読み込んで"),
        ("動詞 基本形", "組み合わせる"),
    ]


def test_position_counts_from_the_start_of_the_sentence_in_the_document() -> None:
    phrases = read_phrases(BLOCKS[0], 100)

    assert next(candidates(phrases)).start == 100 + surface(BLOCKS[0]).index("辞書")
