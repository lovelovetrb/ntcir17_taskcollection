"""文書を文に分ける (ADR-0046・ADR-0047)。"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from hidden_subspace.corpus.documents import Document
from hidden_subspace.corpus.text import document_text

_JAPANESE = "ぁ-ゖァ-ヺー一-鿿々〆"
_CLOSING = r")\]）］」』】〕》〉"  # noqa: RUF001
_SENTENCE_END = re.compile(rf"(?:[。．]|(?<=[{_JAPANESE}{_CLOSING}])\.)[{_CLOSING}]*")  # noqa: RUF001


@dataclass(frozen=True)
class Sentence:
    """start は `document_text` の中での位置。"""

    start: int
    text: str


def split_sentences(document: Document) -> list[Sentence]:
    """題名は句点で終わらないので、抄録とは別の文にする。"""
    return split_text(document_text(document), title_end=len(document.title))


def split_text(text: str, *, title_end: int = 0) -> list[Sentence]:
    return [
        Sentence(start + len(part) - len(part.lstrip()), part.strip())
        for start, part in _parts(text, title_end=title_end)
        if part.strip()
    ]


def _parts(text: str, *, title_end: int) -> Iterator[tuple[int, str]]:
    ends = {match.end() for match in _SENTENCE_END.finditer(text)}
    start = 0
    for end in sorted(ends | {title_end, len(text)}):
        yield start, text[start:end]
        start = end
