"""近傍の記録を、層を横軸にした折れ線と、層と層の近傍の重なりのヒートマップで描く (ADR-0038)。

折れ線は、1 番目に近い点までの距離の比の中央値、互いに近い割合、実効的な次元 (TwoNN) を、
測り方ごとに段を分けて描く。文書を線で、乱数データを回の平均の線と最小から最大の帯で描く。
ヒートマップは測り方ごとに 1 枚。図の文字は英語にする。

    PYTHONPATH=sandbox uv run python -m analysis.cluster_check.plot_neighbours \\
        --collection ntcir2 --model cl-tohoku/bert-base-japanese-v3 --pooling mean
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis.cluster_check.neighbours import METRICS, Metric, overlap
from analysis.cluster_check.records import (
    DOCUMENTS,
    GAUSSIAN,
    INTRINSIC,
    NeighbourRecord,
    read_neighbour_records,
)
from analysis.cluster_check.run_neighbours import indices_file, neighbours_dir_of
from hidden_subspace.collection import COLLECTION_NAMES
from hidden_subspace.encoding.pooling import MEAN, POOLINGS

DOCUMENT_COLOR = "#2a78d6"
GAUSSIAN_COLOR = "#8a8984"
INTRINSIC_COLOR = "#d97a2b"
GRID_COLOR = "#d8d7d2"
SOURCES = (
    (GAUSSIAN, "Gaussian (same covariance)", GAUSSIAN_COLOR),
    (INTRINSIC, "Gaussian (intrinsic dimension)", INTRINSIC_COLOR),
)
PANELS: tuple[tuple[str, Callable[[NeighbourRecord], float]], ...] = (
    ("median 1-NN distance / median distance", lambda r: r.first[r.quantiles.index(0.5)]),
    ("mutual neighbour rate", lambda r: r.mutual),
    ("intrinsic dimension (TwoNN)", lambda r: r.two_nn),
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument("--model", required=True, help="モデルの識別子")
    parser.add_argument("--pooling", default=MEAN, choices=POOLINGS)
    parser.add_argument("--components", type=int, help="主成分の数。省略すると全次元")
    return parser.parse_args()


def save_layer_lines(records: list[NeighbourRecord], *, title: str, path: Path) -> None:
    layers = sorted({r.layer for r in records})
    figure, axes = plt.subplots(
        len(METRICS), len(PANELS), figsize=(4.2 * len(PANELS), 3.0 * len(METRICS)), squeeze=False
    )
    for row, metric in enumerate(METRICS):
        for column, (label, value) in enumerate(PANELS):
            axis = axes[row, column]
            for source, name, color in SOURCES:
                values = np.array(
                    [_values(records, metric, source, layer, value) for layer in layers]
                )
                axis.fill_between(
                    layers, values.min(axis=1), values.max(axis=1), color=color, alpha=0.25
                )
                axis.plot(layers, values.mean(axis=1), color=color, linewidth=1.5, label=name)
            documents = [_values(records, metric, DOCUMENTS, layer, value)[0] for layer in layers]
            axis.plot(
                layers,
                documents,
                color=DOCUMENT_COLOR,
                linewidth=2,
                marker="o",
                markersize=3,
                label="documents",
            )
            axis.set_title(f"{metric}: {label}", loc="left", fontsize=9)
            axis.set_xlabel("layer", fontsize=9)
            axis.grid(True, axis="y", color=GRID_COLOR, linewidth=0.5)
            axis.tick_params(labelsize=8)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
    axes[0, 0].legend(fontsize=7, frameon=False)
    figure.suptitle(title, fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=110)
    plt.close(figure)


def overlap_matrix(directory: Path, layers: list[int], metric: Metric) -> np.ndarray:
    neighbours = [torch.load(indices_file(directory, layer))[metric]["indices"] for layer in layers]
    return np.array([[overlap(a, b) for b in neighbours] for a in neighbours])


def save_overlap_heatmap(matrix: np.ndarray, layers: list[int], *, title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(1.0 + 0.32 * len(layers), 0.6 + 0.3 * len(layers)))
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues", origin="upper")
    axis.set_xticks(range(len(layers)), [str(layer) for layer in layers], fontsize=7)
    axis.set_yticks(range(len(layers)), [str(layer) for layer in layers], fontsize=7)
    axis.set_xlabel("layer", fontsize=9)
    axis.set_ylabel("layer", fontsize=9)
    figure.colorbar(image, ax=axis, label="mean overlap of 10 nearest neighbours")
    axis.set_title(title, fontsize=9, loc="left")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def _values(
    records: list[NeighbourRecord],
    metric: Metric,
    source: str,
    layer: int,
    value: Callable[[NeighbourRecord], float],
) -> list[float]:
    found = [
        value(r) for r in records if r.metric == metric and r.source == source and r.layer == layer
    ]
    if not found:
        raise ValueError(
            f"層 {layer} の {metric} / {source} の記録がありません。"
            "run_neighbours を回し直してください。"
        )
    return found


def main() -> int:
    arguments = parse_arguments()
    directory = neighbours_dir_of(
        arguments.collection, arguments.model, arguments.pooling, arguments.components
    )
    records = read_neighbour_records(directory)
    layers = sorted({r.layer for r in records})
    space = (
        "all dimensions"
        if arguments.components is None
        else f"top {arguments.components} principal components"
    )
    heading = f"{arguments.model} ({arguments.collection}, {arguments.pooling}, {space})"
    repeats = len({r.repeat for r in records if r.source == GAUSSIAN})
    lines = directory / "neighbours.png"
    save_layer_lines(
        records,
        title=f"{heading}: {records[0].sample_size:,} documents, {repeats} draws, band = min-max",
        path=lines,
    )
    print(f"書き出し {lines}")
    for metric in METRICS:
        path = directory / f"overlap_{metric}.png"
        save_overlap_heatmap(
            overlap_matrix(directory, layers, metric),
            layers,
            title=f"{heading}\n{metric}: overlap of nearest neighbours between layers",
            path=path,
        )
        print(f"書き出し {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
