"""類似度と順位の記録が、クエリごとに正しい文を正解として取ることを確かめる。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from analysis.sentence_structure.measure import TEXT_KEYS, measure_pattern

ROWS = [
    {"id": "a", "pattern": "能動", **{key: f"a-{key}" for key in TEXT_KEYS}},
    {"id": "b", "pattern": "能動", **{key: f"b-{key}" for key in TEXT_KEYS}},
]
AXES = {"a": 0, "b": 2}


def _vector(text: str) -> list[float]:
    """クエリは自分の正解と同じ向き。b の逆の語順の文だけ、長さを 2 倍にする。"""
    pair, _, key = text.partition("-")
    vector = [0.0] * 4
    is_second = key in ("reverse_query", "negative", "reordered_negative")
    vector[AXES[pair] + is_second] = 2.0 if pair == "b" and "reordered" in key else 1.0
    return vector


VECTORS = {
    row[key]: torch.tensor(_vector(row[key]), dtype=torch.float64)
    for row in ROWS
    for key in TEXT_KEYS
}


def test_the_reverse_query_is_answered_by_the_negative() -> None:
    records = measure_pattern(ROWS, VECTORS)
    assert len(records) == 2 * 2 * 2
    for record in records:
        assert record["cosine"] == {"answer": 1.0, "other": 0.0, "rank": 1}


def test_inner_product_keeps_the_length() -> None:
    records = measure_pattern(ROWS, VECTORS)
    answers = {(r["id"], r["order"]): r["inner_product"]["answer"] for r in records}
    assert answers == {
        ("a", "original"): 1.0,
        ("a", "reordered"): 1.0,
        ("b", "original"): 1.0,
        ("b", "reordered"): 2.0,
    }


def test_ranks_are_within_the_same_order() -> None:
    # a のクエリに b の元の語順の文をすべて近づける。逆の語順の順位は変わらない
    vectors = dict(VECTORS)
    for key in ("positive", "negative"):
        vectors[f"b-{key}"] = VECTORS["a-query"] * 3
    records = measure_pattern(ROWS, vectors)
    ranks = {
        r["order"]: r["inner_product"]["rank"]
        for r in records
        if r["id"] == "a" and r["query"] == "query"
    }
    assert ranks == {"original": 3, "reordered": 1}


def test_a_pattern_with_one_order_has_only_the_original() -> None:
    rows = [{k: v for k, v in row.items() if not k.startswith("reordered")} for row in ROWS]
    records = measure_pattern(rows, VECTORS)
    assert {record["order"] for record in records} == {"original"}


def test_similarities_are_not_rounded_to_16_bits() -> None:
    close = dict(VECTORS)
    close["a-negative"] = torch.tensor([1.0, 1e-5, 0.0, 0.0], dtype=torch.float64)
    record = measure_pattern(ROWS, close)[0]
    assert record["cosine"]["answer"] > record["cosine"]["other"]
    assert np.float16(record["cosine"]["answer"]) == np.float16(record["cosine"]["other"])
    assert record["cosine"]["other"] == pytest.approx(1.0)
