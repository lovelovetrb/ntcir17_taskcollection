"""移植で取り戻せた割合を、手で計算した値と比べて確かめる。"""

from __future__ import annotations

import pytest

from analysis.module_swap.ratios import (
    best_ratio,
    layer_ratios,
    swap_layer_ratios,
    swap_layer_record,
)

RAW = {0: 0.01, 1: 0.05, 2: 0.02}
SWAPPED = {0: 0.02, 1: 0.06, 2: 0.10}
DPR = {0: 0.03, 1: 0.05, 2: 0.30}


def test_layer_ratios_match_hand_calculation() -> None:
    ratios = {row.layer: row for row in layer_ratios(RAW, SWAPPED, DPR)}

    assert sorted(ratios) == [0, 1, 2]
    assert ratios[0].denominator == pytest.approx(0.02)
    assert ratios[0].ratio == pytest.approx(0.5)
    assert ratios[2].denominator == pytest.approx(0.28)
    assert ratios[2].ratio == pytest.approx(0.08 / 0.28)


def test_best_ratio_uses_each_models_best_layer() -> None:
    best = best_ratio(RAW, SWAPPED, DPR)

    assert (best.raw_layer, best.swapped_layer, best.dpr_layer) == (1, 2, 2)
    assert best.denominator == pytest.approx(0.30 - 0.05)
    assert best.ratio == pytest.approx((0.10 - 0.05) / (0.30 - 0.05))


def test_ratio_is_none_when_the_denominator_is_zero() -> None:
    ratios = {row.layer: row for row in layer_ratios(RAW, SWAPPED, DPR)}

    assert ratios[1].denominator == 0
    assert ratios[1].ratio is None


def test_swap_layer_ratios_give_one_best_ratio_per_swapped_layer() -> None:
    """移植した層ごとに、最良の層どうしの割合を 1 つ出す (ADR-0041)。"""
    swapped_by_layer = {1: SWAPPED, 2: {0: 0.01, 1: 0.20, 2: 0.03}}

    ratios = swap_layer_ratios(RAW, DPR, swapped_by_layer)

    assert list(ratios) == [1, 2]
    assert ratios[1] == best_ratio(RAW, SWAPPED, DPR)
    assert ratios[2].swapped_layer == 1
    assert ratios[2].ratio == pytest.approx((0.20 - 0.05) / (0.30 - 0.05))


def test_swap_layer_record_keeps_the_swapped_layer_apart_from_the_scores() -> None:
    """移植した層の番号は、スコアの `swapped` や評価した層の `layer` と別の項目に書く。"""
    best = best_ratio(RAW, SWAPPED, DPR)
    row = layer_ratios(RAW, SWAPPED, DPR)[2]

    best_record = swap_layer_record("ffn", 7, best)
    row_record = swap_layer_record("ffn", 7, row)

    assert best_record["swap_layer"] == 7
    assert best_record["swapped"] == best.swapped
    assert row_record["swap_layer"] == 7
    assert row_record["layer"] == 2
    assert row_record["part"] == "ffn"
