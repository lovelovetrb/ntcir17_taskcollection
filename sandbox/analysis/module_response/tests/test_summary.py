"""グループ・セルごとの反応と、FT による変化の集計を、手で計算した値と比べて確かめる (ADR-0042)。"""

from __future__ import annotations

import numpy as np

from analysis.module_response.summary import ft_change, response

# [ペア 3, 層 1, セル 2]
RAW = np.array([[[1.0, 4.0]], [[2.0, 0.0]], [[9.0, 2.0]]])
DPR = np.array([[[2.0, 1.0]], [[5.0, 3.0]], [[9.5, 2.5]]])


def test_response_is_the_median_over_pairs() -> None:
    np.testing.assert_allclose(response(RAW), [[2.0, 2.0]])
    np.testing.assert_allclose(response(DPR), [[5.0, 2.5]])


def test_ft_change_is_the_median_of_per_pair_differences() -> None:
    """文書ごとに Δ_DPR - Δ_生 を取ってから中央値を取る。中央値どうしの差とは一致しない。"""
    change = ft_change(RAW, DPR)

    # セル 1: 差は 1.0, 3.0, 0.5 → 中央値 1.0 (中央値どうしの差 5.0 - 2.0 = 3.0 とは違う)
    # セル 2: 差は -3.0, 3.0, 0.5 → 中央値 0.5 (中央値どうしの差 2.5 - 2.0 = 0.5 と一致)
    np.testing.assert_allclose(change, [[1.0, 0.5]])
    assert not np.allclose(change, response(DPR) - response(RAW))
