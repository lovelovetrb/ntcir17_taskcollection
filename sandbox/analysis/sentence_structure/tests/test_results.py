"""記録から、割合・図のマス・MRR が正しく集まることを確かめる。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from analysis.sentence_structure.build import OPPOSITE_KEYS
from analysis.sentence_structure.measure import QUERY_KEYS
from analysis.sentence_structure.patterns import FILE_NAMES, ONE_ORDER
from analysis.sentence_structure.results import (
    REFERENCE,
    REVERSIBLE,
    STRUCTURE,
    choice_shares,
    grids,
    hit_rates,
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


def _with_opposites() -> list[dict[str, Any]]:
    """今の質問はすべて正解し、足した質問は none の組だけ不正解になる。"""
    return [
        {
            "id": name,
            "pattern": "比較",
            "order": order,
            "query": query,
            "cosine": {"answer": 0.9 if right else 0.1, "other": 0.5, "rank": 1},
        }
        for name in ("all", "none")
        for order in ("original", "reordered")
        for query, right in (
            *((key, True) for key in QUERY_KEYS),
            *((key, name == "all") for key in OPPOSITE_KEYS),
        )
    ]


def test_opposites_are_counted_only_when_asked() -> None:
    records = _with_opposites()
    assert solved(records, "cosine")["比較"].tolist() == [True, True]
    assert solved(records, "cosine", OPPOSITE_KEYS)["比較"].tolist() == [True, False]
    assert solved(records, "cosine", (*QUERY_KEYS, *OPPOSITE_KEYS))["比較"].tolist() == [
        True,
        False,
    ]


def test_patterns_without_opposites_are_left_out_of_all_questions() -> None:
    right = solved([*_with_opposites(), *_records()], "cosine", (*QUERY_KEYS, *OPPOSITE_KEYS))
    assert right.keys() == {"比較"}


def test_choice_shares_join_both_orders() -> None:
    records = _with_opposites()
    for record in records:
        if record["id"] == "none" and record["order"] == "reordered":
            record["cosine"]["other"] = record["cosine"]["answer"]
    shares = choice_shares([*records, *_records()], "cosine")
    assert shares.keys() == {"比較"}
    assert shares["比較"].tolist() == [50.0, 25.0, 0.0, 25.0]


def test_reversible_patterns_are_the_twelve() -> None:
    assert len(REVERSIBLE) == 12
    assert set(STRUCTURE) - set(REVERSIBLE) == {"起点と着点", "属性の対応", "照応", "主題と言及"}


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


def test_hit_rates_use_only_the_two_queries() -> None:
    added = [record | {"query": "opposite_query"} for record in _records()]
    values = hit_rates([*_records(), *added], "cosine")["能動"]
    # 8 問のうち、正解は元の語順で 5 問、逆の語順で 3 問。不正解はすべて同じ組の文に負けて 2 位
    assert values["original"].tolist() == [62.5, 100.0, 37.5]
    assert values["reordered"].tolist() == [37.5, 100.0, 62.5]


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
