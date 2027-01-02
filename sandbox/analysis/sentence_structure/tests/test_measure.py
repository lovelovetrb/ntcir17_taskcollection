"""類似度と順位の記録が、クエリごとに正しい文を正解として取ることを確かめる。"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from transformers import BatchEncoding

from analysis.sentence_structure import measure
from analysis.sentence_structure.measure import (
    QUERY_KEYS,
    TEXT_KEYS,
    Model,
    encode,
    encode_rows,
    measure_pattern,
)

ROWS = [
    {"id": "a", "pattern": "能動", **{key: f"a-{key}" for key in TEXT_KEYS}},
    {"id": "b", "pattern": "能動", **{key: f"b-{key}" for key in TEXT_KEYS}},
]
AXES = {"a": 0, "b": 2}


def _vector(text: str) -> list[float]:
    """クエリは自分の正解と同じ向き。b の逆の語順の文だけ、長さを 2 倍にする。"""
    pair, _, key = text.partition("-")
    vector = [0.0] * 4
    is_second = key in ("reverse_query", "opposite_query", "negative", "reordered_negative")
    vector[AXES[pair] + is_second] = 2.0 if pair == "b" and "reordered" in key else 1.0
    return vector


VECTORS = {
    row[key]: torch.tensor(_vector(row[key]), dtype=torch.float64)
    for row in ROWS
    for key in TEXT_KEYS
}


def test_the_reverse_and_opposite_queries_are_answered_by_the_negative() -> None:
    records = measure_pattern(ROWS, VECTORS)
    assert len(records) == 2 * 2 * 4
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


def test_a_pattern_without_opposites_has_only_the_two_queries() -> None:
    rows = [{k: v for k, v in row.items() if not k.startswith("opposite")} for row in ROWS]
    records = measure_pattern(rows, VECTORS)
    assert {record["query"] for record in records} == {"query", "reverse_query"}
    assert records == [r for r in measure_pattern(ROWS, VECTORS) if r["query"] in QUERY_KEYS]


def test_similarities_are_not_rounded_to_16_bits() -> None:
    close = dict(VECTORS)
    close["a-negative"] = torch.tensor([1.0, 1e-5, 0.0, 0.0], dtype=torch.float64)
    record = measure_pattern(ROWS, close)[0]
    assert record["cosine"]["answer"] > record["cosine"]["other"]
    assert np.float16(record["cosine"]["answer"]) == np.float16(record["cosine"]["other"])
    assert record["cosine"]["other"] == pytest.approx(1.0)


def test_a_repeated_question_keeps_the_vector_of_the_existing_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [dict(ROWS[0]), {**ROWS[1], "opposite_query": ROWS[0]["query"]}]
    batches: list[Sequence[str]] = []

    def encode(_: object, texts: Sequence[str]) -> torch.Tensor:
        batches.append(texts)
        return torch.full((len(texts), 1), float(len(batches)))

    monkeypatch.setattr(measure, "encode", encode)
    vectors = encode_rows(Mock(), Model("", "", "Q: ", "D: "), rows)
    existing = next(
        i for i, texts in enumerate(batches, start=1) if f"Q: {rows[1]['query']}" in texts
    )
    assert vectors[rows[0]["query"]].item() == existing
    documents = next(texts for texts in batches if f"D: {rows[0]['positive']}" in texts)
    assert all(text.startswith("D: ") for text in documents)


def test_encode_does_not_round_to_16_bits() -> None:
    # 16 ビットでは 1.0 と区別できない値
    close = 1.0 + 1e-4
    hidden = torch.tensor([[[close], [close]], [[1.0], [1.0]]], dtype=torch.float32)
    inputs = {"input_ids": torch.ones(2, 2), "attention_mask": torch.ones(2, 2)}
    encoder = Mock(device="cpu")
    encoder.tokenizer.return_value = BatchEncoding(inputs)
    encoder.model.return_value = SimpleNamespace(last_hidden_state=hidden)
    vectors = encode(encoder, ["a", "b"])
    assert np.float16(close) == np.float16(1.0)
    assert vectors.dtype == torch.float64
    assert vectors[:, 0].tolist() == pytest.approx([close, 1.0], abs=1e-6)
