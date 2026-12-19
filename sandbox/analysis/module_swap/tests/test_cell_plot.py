"""品詞ごとの移植モデルの結果を、設定と対照の組ごとに読み分けられるかを確かめる (ADR-0045)。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.module_response.configs import write_config
from analysis.module_swap.cell_plot import (
    CHOSEN,
    PERCENTILES,
    RANDOM,
    GroupScores,
    layer_table,
    read_grids,
    read_group,
)
from hidden_subspace.experiment.writer import SUMMARY_FILE, results_dir

MODEL = "FacebookAI/xlm-roberta-large"


def _write_summary(root: Path, run_name: str, score: float) -> None:
    model_id = f"module-swap/{MODEL}/{run_name}"
    directory = results_dir(root, model_id, "mean", "layer-sweep")
    directory.mkdir(parents=True)
    lines = [
        json.dumps(
            {
                "experiment": "layer-sweep",
                "model_id": model_id,
                "layers": [layer],
                "dimensions": {"kind": "all"},
                "normalize_layers": False,
                "similarity": "cosine",
                "standardize": False,
                "metrics": {"nDCG@1000": score + layer / 1000},
            }
        )
        for layer in (0, 24)
    ]
    (directory / SUMMARY_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_group_reads_the_chosen_cells_and_each_seed_from_its_own_run(
    tmp_path: Path,
) -> None:
    """設定とシードごとに違う値を置き、取り違えずに読めることを見る。"""
    seeds = (0, 3)
    for index, percentile in enumerate(PERCENTILES):
        _write_summary(tmp_path, f"conjunction_{percentile}", 0.1 * (index + 1))
        for seed in seeds:
            _write_summary(
                tmp_path,
                f"conjunction_{percentile}_random-s{seed}",
                0.1 * (index + 1) + 0.01 * seed,
            )

    group = read_group(tmp_path, MODEL, "conjunction", seeds)

    assert set(group.chosen) == set(group.random) == set(PERCENTILES)
    assert group.chosen["p50"] == {0: 0.2, 24: 0.2 + 0.024}
    assert set(group.random["p50"]) == set(seeds)
    assert group.random["p50"][3] == {0: 0.2 + 0.03, 24: 0.2 + 0.03 + 0.024}


def _group(chosen: float, random: tuple[float, ...]) -> GroupScores:
    """層 0 と層 24 で値を変え、どちらの層を表に出したか見分けられるようにする。"""
    return GroupScores(
        chosen={percentile: {0: 0.9, 24: chosen} for percentile in PERCENTILES},
        random={
            percentile: {seed: {0: 0.9, 24: score} for seed, score in enumerate(random)}
            for percentile in PERCENTILES
        },
    )


def _rows(table: str) -> list[list[str]]:
    return [
        [cell.strip() for cell in line.split("|")[1:-1]]
        for line in table.splitlines()
        if line.startswith("| ") and line.split("|")[2].strip() in PERCENTILES
    ]


def test_layer_table_keeps_the_given_group_order_and_shows_layer_24() -> None:
    groups = {
        "proper-noun": _group(0.1, (0.2, 0.3, 0.4)),
        "conjunction": _group(0.5, (0.4, 0.6, 0.7)),
    }

    table = layer_table(groups, raw={0: 0.9, 24: 0.0012}, dpr={0: 0.9, 24: 0.3403})

    assert [row[:2] for row in _rows(table)] == [
        ["proper-noun", "p25"],
        ["proper-noun", "p50"],
        ["proper-noun", "p75"],
        ["conjunction", "p25"],
        ["conjunction", "p50"],
        ["conjunction", "p75"],
    ]
    assert "生: 0.0012 / DPR: 0.3403" in table.splitlines()


def test_layer_table_shows_the_median_range_and_count_of_random_seeds_above_the_chosen() -> None:
    table = layer_table(
        {"conjunction": _group(0.5, (0.7, 0.4, 0.6, 0.3))}, raw={24: 0.0}, dpr={24: 0.0}
    )

    assert _rows(table)[0] == ["conjunction", "p25", "0.5000", "0.5000", "0.3000〜0.7000", "2/4"]


def test_read_grids_places_each_config_at_one_based_positions_with_ffn_last(
    tmp_path: Path,
) -> None:
    """設定と対照ごとに違うセルを 1 つずつ置き、取り違えずに 1 始まりの位置へ塗れるかを見る。"""
    layers, heads = 3, 2
    cells = {
        ("p25", CHOSEN): ({"layer": 1, "module": "head", "head": 1}, (0, 0)),
        ("p25", RANDOM): ({"layer": 1, "module": "ffn"}, (0, 2)),
        ("p50", CHOSEN): ({"layer": 2, "module": "head", "head": 2}, (1, 1)),
        ("p50", RANDOM): ({"layer": 3, "module": "head", "head": 1}, (2, 0)),
        ("p75", CHOSEN): ({"layer": 3, "module": "ffn"}, (2, 2)),
        ("p75", RANDOM): ({"layer": 2, "module": "head", "head": 1}, (1, 0)),
    }
    for (percentile, kind), (cell, _) in cells.items():
        name = f"conjunction_{percentile}{'_random-s2' if kind == RANDOM else ''}"
        write_config(tmp_path / f"{name}.yaml", name, [cell])

    grids = read_grids(tmp_path, "conjunction", seed=2, layers=layers, heads=heads)

    assert set(grids) == set(cells)
    for key, (_, position) in cells.items():
        expected = np.zeros((layers, heads + 1))
        expected[position] = 1
        np.testing.assert_array_equal(grids[key], expected)
