"""グループ・セルごとの反応と FT による変化を集計し、ヒートマップを描く (ADR-0042)。

反応は Δ の中央値、FT による変化は文書ごとの d = Δ_DPR - Δ_生 の中央値。`measure.py` の記録
(`output/responses/<グループ>.npz`) を読み、グループごとに 1 枚、生の反応・DPR の反応・FT による
変化を並べた図を `output/figures/<グループ>.png` に書く。FT による変化の大きいセルを標準出力に書く。

    PYTHONPATH=sandbox uv run python -m analysis.module_response.summary
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.image import AxesImage

from analysis.module_response.build_pairs import positive_int
from analysis.module_response.measure import GROUP_FILES, RESPONSES

plt.rcParams["font.family"] = "Noto Sans CJK JP"

FIGURES = RESPONSES.parent / "figures"


def response(deltas: np.ndarray) -> np.ndarray:
    """[ペア, 層, セル] から、セルごとの中央値 [層, セル]。"""
    return np.asarray(np.median(deltas, axis=0))


def ft_change(raw: np.ndarray, dpr: np.ndarray) -> np.ndarray:
    """文書ごとに d = Δ_DPR - Δ_生 を取ってから、セルごとの中央値 [層, セル]。"""
    return np.asarray(np.median(dpr - raw, axis=0))


def cell_labels(cells: int) -> list[str]:
    return [f"H{head}" for head in range(1, cells)] + ["FFN"]


def draw_cell_map(axis: Axes, values: np.ndarray, **imshow: Any) -> AxesImage:
    """[層, セル] の値を、縦に層 (下が 1)、横に H1〜H16 と FFN を並べて塗る。"""
    layers, cells = values.shape
    image = axis.imshow(values, aspect="auto", origin="lower", **imshow)
    axis.set_xticks(range(cells), cell_labels(cells), fontsize=7, rotation=90)
    axis.set_yticks(range(layers), [str(layer) for layer in range(1, layers + 1)], fontsize=7)
    axis.set_ylabel("層", fontsize=9)
    return image


def plot_group(
    raw: np.ndarray, dpr: np.ndarray, change: np.ndarray, title: str, path: Path
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 7.2))
    low = np.log10(min(raw.min(), dpr.min()))
    high = np.log10(max(raw.max(), dpr.max()))
    for axis, values, name in ((axes[0], raw, "生"), (axes[1], dpr, "DPR")):
        image = draw_cell_map(axis, np.log10(values), cmap="Blues", vmin=low, vmax=high)
        axis.set_title(f"{name}: Δ の中央値 (log10)", loc="left", fontsize=11)
        figure.colorbar(image, ax=axis, fraction=0.04)
    limit = float(np.abs(change).max())
    image = draw_cell_map(axes[2], change, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -limit, limit))
    axes[2].set_title("FT による変化: Δ_DPR - Δ_生 の中央値", loc="left", fontsize=11)
    figure.colorbar(image, ax=axes[2], fraction=0.04)
    figure.suptitle(title, fontsize=12)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=100)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUP_FILES, default=list(GROUP_FILES))
    parser.add_argument(
        "--top", type=positive_int, default=5, help="書き出す、変化の大きいセルの数"
    )
    args = parser.parse_args()

    for group in args.groups:
        name = GROUP_FILES[group]
        path = RESPONSES / f"{name}.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} がありません。先に analysis.module_response.measure を実行してください。"
            )
        records = np.load(path)
        raw, dpr = records["raw"], records["dpr"]
        change = ft_change(raw, dpr)
        figure = FIGURES / f"{name}.png"
        plot_group(
            response(raw),
            response(dpr),
            change,
            f"{group} ({len(raw):,} ペア): 各モジュールの出力の置き換え前後の差分",
            figure,
        )
        labels = cell_labels(raw.shape[2])
        order = np.argsort(-np.abs(change), axis=None)[: args.top]
        cells = [np.unravel_index(index, change.shape) for index in order]
        top = "、".join(
            f"層 {layer + 1} {labels[cell]} {change[layer, cell]:+.3f}" for layer, cell in cells
        )
        print(f"{group}: FT による変化の大きいセル {top}")
        print(f"  図 {figure}")


if __name__ == "__main__":
    main()
