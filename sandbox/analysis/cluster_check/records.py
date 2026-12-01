"""シルエット係数 (ADR-0037) と近傍 (ADR-0038) の記録を読み書きする。

層ごとに 1 ファイルにする。層を分けて複数の GPU で回したときに、書き込みがぶつからない。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from analysis.cluster_check.neighbours import Metric

Source = Literal["documents", "gaussian"]
DOCUMENTS: Source = "documents"
GAUSSIAN: Source = "gaussian"


@dataclass(frozen=True)
class SilhouetteRecord:
    """1 つのデータ・層・k についての結果。

    `repeat` は乱数データを作り直した回の番号で、文書では None。`components` は射影した
    主成分の数で、射影せず全次元を使ったときは None。
    """

    collection: str
    model_id: str
    pooling: str
    layer: int
    k: int
    source: Source
    repeat: int | None
    silhouette: float
    inertia: float
    sample_size: int
    seed: int
    iterations: int
    restarts: int
    components: int | None = None


NeighbourSource = Literal["documents", "gaussian", "intrinsic"]
INTRINSIC: NeighbourSource = "intrinsic"
QUANTILES = (0.01, 0.1, 0.5, 0.9)


@dataclass(frozen=True)
class NeighbourRecord:
    """1 つのデータ・層・測り方についての近傍の結果。

    `source` の "gaussian" は文書と同じ共分散の正規分布、"intrinsic" は実効的な次元に合わせた
    正規分布。
    `dimensions` は近傍を探した空間の次元数。`first` と `tenth` は、1 番目と 10 番目に近い点までの
    距離を全点までの距離の中央値で割った値の、`quantiles` の分位点。`below_gaussian` は、1 番目に
    近い点までの距離が、同じ共分散の正規分布 (全回を合わせたもの) の距離の小さい側 1% より小さい
    点の割合。
    """

    collection: str
    model_id: str
    pooling: str
    layer: int
    metric: Metric
    source: NeighbourSource
    repeat: int | None
    components: int | None
    dimensions: int
    sample_size: int
    neighbours: int
    seed: int
    quantiles: list[float]
    first: list[float]
    tenth: list[float]
    below_gaussian: float
    mutual: float
    two_nn: float


def layer_file(directory: Path, layer: int) -> Path:
    return directory / f"layer_{layer:02d}.jsonl"


def write_layer(
    directory: Path, layer: int, records: list[SilhouetteRecord] | list[NeighbourRecord]
) -> Path:
    """その層の記録を置き換える。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = layer_file(directory, layer)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return path


def read_records(directory: Path) -> list[SilhouetteRecord]:
    """層の番号順に、すべての層の記録を読む。

    主成分に射影する前の記録には `components` がない。どれも全次元で求めている。
    """
    paths = sorted(directory.glob("layer_*.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"シルエット係数の記録がありません: {directory}\n"
            "先に python -m analysis.cluster_check.run を実行してください。"
        )
    return [
        SilhouetteRecord(**json.loads(line))
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def read_neighbour_records(directory: Path) -> list[NeighbourRecord]:
    """層の番号順に、すべての層の近傍の記録を読む。"""
    paths = sorted(directory.glob("layer_*.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"近傍の記録がありません: {directory}\n"
            "先に python -m analysis.cluster_check.run_neighbours を実行してください。"
        )
    return [
        NeighbourRecord(**json.loads(line))
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
