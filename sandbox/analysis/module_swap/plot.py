"""移植した層ごとの、取り戻せた割合の図を描く (ADR-0041)。"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"

COLORS = {"attention": "#257de0", "ffn": "#f47230"}
LABELS = {"attention": "Attention", "ffn": "FFN"}
GRID = "#d9d9d9"
TEXT = "#5c5c5c"


def _or_nan(value: float | None) -> float:
    return math.nan if value is None else value


def plot_swap_layers(ratios: dict[str, dict[int, float | None]], title: str, path: Path) -> None:
    """横軸が移植した層、縦軸が割合。0 (生のモデル) と 1 (DPR) に補助線を引く。"""
    figure, axis = plt.subplots(figsize=(8, 4.2))
    for reference in (0.0, 1.0):
        axis.axhline(reference, color=GRID, linewidth=1, zorder=0)
    for part, by_layer in ratios.items():
        # 割合のない層 (分母が 0) は NaN にして線を切る。つなぐと、ない値があるように見える
        layers = sorted(by_layer)
        values = [_or_nan(by_layer[layer]) for layer in layers]
        axis.plot(
            layers,
            values,
            color=COLORS[part],
            linewidth=2,
            marker="o",
            markersize=5,
            label=LABELS[part],
        )
        if layers:
            axis.annotate(
                LABELS[part],
                (layers[-1], values[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=TEXT,
            )
    all_layers = sorted({layer for by_layer in ratios.values() for layer in by_layer})
    axis.set_xticks(all_layers, [str(layer) for layer in all_layers], fontsize=8)
    axis.set_xlabel("移植した層", fontsize=9, color=TEXT)
    axis.set_ylabel("取り戻せた割合 (0: 生のモデル、1: DPR)", fontsize=9, color=TEXT)
    axis.tick_params(colors=TEXT, labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.legend(fontsize=8, frameon=False, loc="upper left")
    axis.set_title(title, loc="left", fontsize=10)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
