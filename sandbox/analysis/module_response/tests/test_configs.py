"""移植するセルの設定ファイルを、FT による変化から作る処理を確かめる (ADR-0045)。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from analysis.module_response.configs import (
    combine,
    pooled_change,
    random_like,
    random_name,
    select_by_share,
    write_config,
)

# [層 2, セル 3 (ヘッド 2 + FFN)]
CHANGE = np.array([[0.5, -0.1, 0.0], [0.2, 0.05, -0.15]])
# |d| の大きい順: (1,H1) 0.5、(2,H1) 0.2、(2,FFN) 0.15、(1,H2) 0.1、(2,H2) 0.05、(1,FFN) 0.0
# 合計 1.0


@pytest.mark.parametrize(
    ("share", "expected"),
    [
        (0.25, [(1, "head", 1)]),
        (0.5, [(1, "head", 1)]),
        (0.6, [(1, "head", 1), (2, "head", 1)]),
        (0.85, [(1, "head", 1), (2, "head", 1), (2, "ffn", None)]),
    ],
)
def test_cells_are_chosen_until_the_share_of_the_total_is_reached(
    share: float, expected: list[tuple[int, str, int | None]]
) -> None:
    """ちょうど届いたセルまで含める。反応が減ったセルも絶対値で選ぶ。"""
    cells = select_by_share(CHANGE, share)

    assert [(c["layer"], c["module"], c.get("head")) for c in cells] == expected


def test_pooled_change_takes_the_median_over_all_pairs_of_the_groups() -> None:
    """固有名詞は 3 グループのペアを合わせてから中央値を取る。"""
    raw = [np.zeros((1, 1, 1)), np.zeros((2, 1, 1))]
    dpr = [np.full((1, 1, 1), 10.0), np.array([[[1.0]], [[2.0]]])]

    # 合わせた差は 10, 1, 2 → 中央値 2。グループごとの中央値 (10 と 1.5) の中央値とは違う
    np.testing.assert_allclose(pooled_change(raw, dpr), [[2.0]])


def test_random_control_has_the_same_numbers_of_heads_and_ffns() -> None:
    chosen = [
        {"layer": 1, "module": "head", "head": 1},
        {"layer": 2, "module": "head", "head": 2},
        {"layer": 2, "module": "ffn"},
    ]

    first = random_like(chosen, layers=24, heads=16, seed=0)
    again = random_like(chosen, layers=24, heads=16, seed=0)

    assert first == again
    assert sum(c["module"] == "head" for c in first) == 2
    assert sum(c["module"] == "ffn" for c in first) == 1
    assert len({(c["layer"], c["module"], c.get("head")) for c in first}) == 3


def test_combine_keeps_each_cell_once() -> None:
    a = [{"layer": 24, "module": "head", "head": 2}, {"layer": 17, "module": "ffn"}]
    b = [{"layer": 17, "module": "ffn"}, {"layer": 19, "module": "ffn"}]

    assert combine(a, b) == [
        {"layer": 24, "module": "head", "head": 2},
        {"layer": 17, "module": "ffn"},
        {"layer": 19, "module": "ffn"},
    ]


def test_written_config_can_be_read_back(tmp_path: Path) -> None:
    """選んだセルの番号は numpy の整数ではなく、そのまま YAML に書ける。"""
    path = tmp_path / "config.yaml"

    write_config(path, "example", select_by_share(CHANGE, 0.85))

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "name": "example",
        "cells": [
            {"layer": 1, "module": "head", "head": 1},
            {"layer": 2, "module": "head", "head": 1},
            {"layer": 2, "module": "ffn"},
        ],
    }


def test_full_share_chooses_every_cell_even_with_float32_input() -> None:
    """float32 の累積和と合計の丸め差で、100% に届かず 1 セルだけ選ぶことがないようにする。"""
    # この値では、float32 の累積和の最後が合計にわずかに届かない
    rng = np.random.default_rng(1)
    change = (rng.random((24, 17)) * 0.01).astype(np.float32)

    cells = select_by_share(change, 1.0)

    assert len(cells) == change.size


def test_selection_does_not_depend_on_the_scale_of_the_change() -> None:
    """値をそろって何倍しても、同じセルが選ばれる。"""
    for scale in (1e-12, 1.0, 1e6):
        assert select_by_share(CHANGE * scale, 0.85) == select_by_share(CHANGE, 0.85)


@pytest.mark.parametrize("name", ["", ".", "..", "group/run", "group\\run", "/tmp/run"])
def test_config_name_must_be_a_single_name(tmp_path: Path, name: str) -> None:
    """移植側 (module_swap) で読めない名前の設定ファイルは作らない。"""
    with pytest.raises(ValueError):
        write_config(tmp_path / "config.yaml", name, [])


@pytest.mark.parametrize("seed", [0, 3])
def test_random_name_carries_the_seed(seed: int) -> None:
    assert random_name("conjunction", 25, seed) == f"conjunction_p25_random-s{seed}"


def test_random_names_differ_by_seed() -> None:
    assert random_name("conjunction", 25, 1) != random_name("conjunction", 25, 2)
