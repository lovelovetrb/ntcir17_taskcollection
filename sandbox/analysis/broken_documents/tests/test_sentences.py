"""文書を、元の位置が分かる形で文に分けられるかを確かめる (ADR-0046・ADR-0047)。"""

from __future__ import annotations

import pytest

from analysis.broken_documents.sentences import split_sentences, split_text
from hidden_subspace.corpus.documents import Document
from hidden_subspace.corpus.text import document_text


def _texts(abstract: str) -> list[str]:
    return [s.text for s in split_sentences(Document("d", "題名", abstract))][1:]


@pytest.mark.parametrize("end", ["。", "．", "."])  # noqa: RUF001
def test_every_kind_of_period_ends_a_sentence(end: str) -> None:
    assert _texts(f"手法を述べた{end}また,評価した{end}") == [
        f"手法を述べた{end}",
        f"また,評価した{end}",
    ]


@pytest.mark.parametrize("text", ["3.5倍に増えた。", "K. Tanakaの方法を使う。"])
def test_period_after_a_digit_or_a_latin_letter_does_not_end_a_sentence(text: str) -> None:
    assert _texts(text) == [text]


def test_closing_bracket_stays_with_the_sentence_it_closes() -> None:
    assert _texts("(評価した.)次に述べる。") == ["(評価した.)", "次に述べる。"]


def test_title_is_a_sentence_of_its_own() -> None:
    sentences = split_sentences(Document("d", "検索の研究", "本研究は続く。"))

    assert [s.text for s in sentences] == ["検索の研究", "本研究は続く。"]


def test_start_points_into_the_document_text() -> None:
    document = Document("d", "検索の研究", "一文目。 二文目.三文目")
    text = document_text(document)

    sentences = split_sentences(document)

    assert len(sentences) == 4
    assert all(text[s.start : s.start + len(s.text)] == s.text for s in sentences)


def test_text_without_a_title_starts_with_its_first_sentence() -> None:
    assert [(s.start, s.text) for s in split_text("一文目。二文目。")] == [
        (0, "一文目。"),
        (4, "二文目。"),
    ]
