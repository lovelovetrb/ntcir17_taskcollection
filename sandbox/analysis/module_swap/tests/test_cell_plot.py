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


def test_read_group_reads_each_setting_from_its_own_run(tmp_path: Path) -> None:
    """設定と対照ごとに違う値を置き、取り違えずに読めることを見る。"""
    scores = {}
    for index, percentile in enumerate(PERCENTILES):
        for offset, (kind, suffix) in enumerate(((CHOSEN, ""), (RANDOM, "_random-s0"))):
            score = 0.1 * (index + 1) + 0.01 * offset
            _write_summary(tmp_path, f"conjunction_{percentile}{suffix}", score)
            scores[(percentile, kind)] = score

    group = read_group(tmp_path, MODEL, "conjunction")

    assert set(group) == set(scores)
    assert group[("p50", RANDOM)] == {
        0: scores[("p50", RANDOM)],
        24: scores[("p50", RANDOM)] + 0.024,
    }


def _group(base: float) -> dict[tuple[str, str], dict[int, float]]:
    """層 0 と層 24 で値を変え、どちらの層を表に出したか見分けられるようにする。"""
    return {
        (percentile, kind): {0: 0.9, 24: base + 0.1 * index + (0.01 if kind == RANDOM else 0)}
        for index, percentile in enumerate(PERCENTILES)
        for kind in (CHOSEN, RANDOM)
    }


def test_layer_table_keeps_the_given_group_order_and_shows_layer_24() -> None:
    groups = {"proper-noun": _group(0.0), "conjunction": _group(0.5)}

    lines = layer_table(groups, raw={0: 0.9, 24: 0.0012}, dpr={0: 0.9, 24: 0.3403}).splitlines()

    rows = [
        line
        for line in lines
        if line.startswith("| ") and line.split("|")[2].strip() in PERCENTILES
    ]
    assert [tuple(cell.strip() for cell in row.split("|")[1:3]) for row in rows] == [
        ("proper-noun", "p25"),
        ("proper-noun", "p50"),
        ("proper-noun", "p75"),
        ("conjunction", "p25"),
        ("conjunction", "p50"),
        ("conjunction", "p75"),
    ]
    assert rows[4] == "| conjunction | p50 | 0.6000 | 0.6100 |"
    assert "生: 0.0012 / DPR: 0.3403" in lines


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
        name = f"conjunction_{percentile}{'_random-s0' if kind == RANDOM else ''}"
        write_config(tmp_path / f"{name}.yaml", name, [cell])

    grids = read_grids(tmp_path, "conjunction", layers=layers, heads=heads)

    assert set(grids) == set(cells)
    for key, (_, position) in cells.items():
        expected = np.zeros((layers, heads + 1))
        expected[position] = 1
        np.testing.assert_array_equal(grids[key], expected)
