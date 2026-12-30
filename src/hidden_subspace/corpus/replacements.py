"""文書の一部を置き換える情報を読み、本文に当てる (ADR-0047)。

ファイルは 1 行が 1 文書の JSON Lines で、`document_id` と `replacements` を持つ。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Replacement:
    """start は、置き換える前の本文での位置。"""

    start: int
    original: str
    replacement: str


def read_replacements(path: Path) -> dict[str, list[Replacement]]:
    with path.open(encoding="utf-8") as lines:
        records = map(json.loads, lines)
        return {
            record["document_id"]: [Replacement(**r) for r in record["replacements"]]
            for record in records
        }


def apply_replacements(text: str, replacements: Iterable[Replacement]) -> str:
    parts = []
    position = 0
    for r in sorted(replacements, key=lambda r: r.start):
        end = r.start + len(r.original)
        if text[r.start : end] != r.original:
            raise ValueError(
                f"置き換える語「{r.original}」が、本文の {r.start} 文字目にありません。"
                "置き換えを作ったときと同じ文書集合を使ってください。"
            )
        parts += [text[position : r.start], r.replacement]
        position = end
    return "".join([*parts, text[position:]])
