"""レコードから検索に用いるテキストを組み立てる (ADR-0011、ADR-0047)。"""

from __future__ import annotations

from typing import Literal, get_args

from hidden_subspace.corpus.documents import Document
from hidden_subspace.corpus.topics import Topic

QueryField = Literal["title", "description"]
QUERY_FIELDS: tuple[QueryField, ...] = get_args(QueryField)
TITLE: QueryField = "title"


def document_text(document: Document) -> str:
    """文書の検索対象テキスト。題名と抄録を繋ぐ。"""
    return f"{document.title} {document.abstract}"


def query_text(topic: Topic, field: QueryField = TITLE) -> str:
    """クエリのテキスト。"""
    return topic.title if field == TITLE else topic.description
