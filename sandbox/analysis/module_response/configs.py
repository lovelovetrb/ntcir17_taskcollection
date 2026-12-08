"""FT による変化から、移植するセルを選び、設定ファイルにする (ADR-0045)。

セルは `{"layer": 層, "module": "head", "head": ヘッド}` か `{"layer": 層, "module": "ffn"}` の
形で、層は隠れ状態の番号 (1 から)、ヘッドは 1 から数える。`module_swap/cells.py` が読む形と同じ。
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

Cell = dict[str, int | str]

_RELATIVE_TOLERANCE = 1e-9


def cell_at(layer_index: int, cell_index: int, heads: int) -> Cell:
    """[層, セル] の番号 (0 から) を、設定ファイルのセルにする。最後のセルが FFN。"""
    if cell_index == heads:
        return {"layer": layer_index + 1, "module": "ffn"}
    return {"layer": layer_index + 1, "module": "head", "head": cell_index + 1}


def pooled_change(raw: Sequence[np.ndarray], dpr: Sequence[np.ndarray]) -> np.ndarray:
    """複数グループのペアを合わせて、文書ごとの d = Δ_DPR - Δ_生 の中央値 [層, セル] を求める。"""
    differences = np.concatenate([d - r for r, d in zip(raw, dpr, strict=True)])
    return np.asarray(np.median(differences, axis=0))


def select_by_share(change: np.ndarray, share: float) -> list[Cell]:
    """|d の中央値| の大きい順に、合計の `share` に届くまでのセルを選ぶ (届いたセルまで含む)。"""
    magnitude = np.abs(change)
    order = np.argsort(-magnitude, axis=None, kind="stable")
    # float32 のまま累積和と合計を別々に取ると、丸め差で累積和の最後が合計に届かないことがある。
    # float64 で累積し、その最後を合計として使う
    cumulative = np.cumsum(magnitude.ravel()[order], dtype=np.float64)
    # 割合の境目でちょうど届くときの丸め差を許す。値の大きさによらないよう、合計に比例させる
    reached = cumulative >= share * cumulative[-1] * (1 - _RELATIVE_TOLERANCE)
    count = int(np.argmax(reached)) + 1
    heads = change.shape[1] - 1
    positions = [np.unravel_index(index, change.shape) for index in order[:count]]
    return [cell_at(int(layer), int(cell), heads=heads) for layer, cell in positions]


def random_like(chosen: Sequence[Cell], *, layers: int, heads: int, seed: int) -> list[Cell]:
    """`chosen` と同じ数のヘッドと FFN を、全セルから無作為に選ぶ。"""
    head_count = sum(cell["module"] == "head" for cell in chosen)
    ffn_count = len(chosen) - head_count
    rng = random.Random(seed)
    all_heads = [(layer, head) for layer in range(1, layers + 1) for head in range(1, heads + 1)]
    picked_heads = rng.sample(all_heads, head_count)
    picked_ffns = rng.sample(range(1, layers + 1), ffn_count)
    return [{"layer": layer, "module": "head", "head": head} for layer, head in picked_heads] + [
        {"layer": layer, "module": "ffn"} for layer in picked_ffns
    ]


def combine(*groups: Sequence[Cell]) -> list[Cell]:
    """複数のセルの並びを合わせる。重なったセルは最初に出た 1 つだけ残す。"""
    combined: list[Cell] = []
    for cells in groups:
        for cell in cells:
            if cell not in combined:
                combined.append(cell)
    return combined


def check_name(name: str) -> str:
    """name は移植したモデルの保存先の 1 つのディレクトリ名になるので、区切りのない名前に限る。

    `module_swap/cells.py` の `check_name` と同じ条件にする。
    """
    if name in ("", ".", "..") or "/" in name or "\\" in name:
        raise ValueError(
            f"name {name!r} は使えません。区切り (/) を含まない 1 つの名前を指定してください。"
        )
    return name


def write_config(path: Path, name: str, cells: Sequence[Cell]) -> None:
    check_name(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"name": name, "cells": list(cells)}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
