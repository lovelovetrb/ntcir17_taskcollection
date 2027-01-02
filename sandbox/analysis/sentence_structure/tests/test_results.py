"""記録から、割合・図のマス・MRR が正しく集まることを確かめる。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from analysis.sentence_structure.patterns import FILE_NAMES, ONE_ORDER
from analysis.sentence_structure.results import (
    REFERENCE,
    STRUCTURE,
    grids,
    outcome_shares,
    reciprocal_ranks,
    score_table,
    solved,
)

# 組ごとの (元の語順の 2 問, 逆の語順の 2 問) の正誤
PAIRS = {
    "all": ((True, True), (True, True)),
    "flipped": ((True, True), (False, False)),
    "same": ((True, False), (False, True)),
    "none": ((False, False), (False, False)),
}


def _records(pattern: str = "能動") -> list[dict[str, Any]]:
    return [
        {
            "id": name,
            "pattern": pattern,
            "order": order,
            "query": query,
            "cosine": {"answer": 0.9 if right else 0.1, "other": 0.5, "rank": 1 if right else 2},
        }
        for name, orders in PAIRS.items()
        for order, rights in zip(("original", "reordered"), orders, strict=True)
        for query, right in zip(("query", "reverse_query"), rights, strict=True)
    ]


def test_grid_places_each_pair_by_the_two_orders() -> None:
    counts = grids(_records(), "cosine")["能動"]
    assert counts.tolist() == [[1, 0, 1], [0, 1, 0], [0, 0, 1]]


def test_only_pairs_right_in_all_four_questions_are_solved() -> None:
    assert solved(_records(), "cosine")["能動"].tolist() == [True, False, False, False]


def test_pairs_are_aligned_by_id_whatever_the_order_of_records() -> None:
    records = _records()
    assert solved(records[::-1], "cosine")["能動"].tolist() == (
        solved(records, "cosine")["能動"].tolist()
    )


def test_every_pattern_is_reported_once() -> None:
    assert sorted((*STRUCTURE, *REFERENCE)) == sorted(FILE_NAMES)
    assert set(REFERENCE) == ONE_ORDER


def test_outcome_shares_of_one_order() -> None:
    shares = outcome_shares(_records(), "cosine")["能動"]["original"]
    assert shares.tolist() == pytest.approx([50.0, 25.0, 25.0])


def test_reciprocal_ranks_average_both_queries() -> None:
    values = reciprocal_ranks(_records(), "cosine")["能動"]
    assert values["original"] == pytest.approx((5 * 1 + 3 * 0.5) / 8)
    assert values["reordered"] == pytest.approx((3 * 1 + 5 * 0.5) / 8)


def test_score_table_shows_intervals_and_differences() -> None:
    full = {"能動": np.ones(200, dtype=bool)}
    nothing = {"能動": np.zeros(200, dtype=bool)}
    right = {"raw": nothing, "dpr": full, "e5": full, "modernbert": full, "ruri": nothing}
    header, _, row = score_table(right, ["能動"])
    names, values = (
        [cell.strip() for cell in line.strip("|").split("|")] for line in (header, row)
    )
    cells = dict(zip(names, values, strict=True))
    assert cells["パターン"] == "能動"
    assert cells["XLM-R"] == cells["Ruri"] == "0.0 [0.0, 1.9]"
    assert cells["DPR"] == cells["e5"] == cells["ModernBERT"] == "100.0 [98.1, 100.0]"
    assert cells["DPR − XLM-R"].startswith("+100.0 [")  # noqa: RUF001
    assert cells["e5 − DPR"] == "+0.0 [-1.9, +1.9]"  # noqa: RUF001
    assert cells["Ruri − ModernBERT"].startswith("-100.0 [")  # noqa: RUF001
