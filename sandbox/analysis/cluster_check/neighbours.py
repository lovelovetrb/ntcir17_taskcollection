"""文書の近傍を探し、近傍から局所的なまとまりを表す量を求める (ADR-0038)。

近傍は faiss の総当たりの探索 (float32) で探す。コサイン類似度で測るときは、`unit_length` で長さを
1 にそろえてから同じ探索をかける。長さをそろえたユークリッド距離は sqrt(2 - 2 cos) で、
コサイン類似度と同じ順になる。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import faiss
import numpy as np
import torch
from torch import Tensor

MEDIAN_CHUNK = 256

Metric = Literal["cosine", "euclidean"]
COSINE: Metric = "cosine"
EUCLIDEAN: Metric = "euclidean"
METRICS: tuple[Metric, ...] = (COSINE, EUCLIDEAN)


@dataclass(frozen=True)
class Neighbours:
    """`[問いの数, 近傍の数]` の番号と距離。近い順に並ぶ。"""

    indices: Tensor
    distances: Tensor


def unit_length(values: Tensor) -> Tensor:
    return values / values.norm(dim=1, keepdim=True)


def nearest_neighbours(data: Tensor, queries: Tensor, *, count: int, gpu: bool) -> Neighbours:
    """`data` の中から、`queries` (`data` の行番号) の各点に近い `count` 件を探す。自分は除く。

    同じ値の点があると自分より先に返ることがあるため、自分の番号だけを除く。
    """
    if not 1 <= count < len(data):
        raise ValueError(
            f"近傍の数 {count} は探せません。"
            f"1 から {len(data) - 1} (自分以外の点の数) の範囲で指定してください。"
        )
    points = np.ascontiguousarray(data.detach().cpu().numpy(), dtype=np.float32)
    index: Any = faiss.IndexFlatL2(points.shape[1])
    if gpu:
        index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
    index.add(points)
    rows = queries.cpu().numpy()
    squared, found = index.search(points[rows], count + 1)

    found_tensor = torch.from_numpy(found.astype(np.int64))
    squared_tensor = torch.from_numpy(squared)
    own = found_tensor == queries.cpu()[:, None]
    squared_tensor[own] = float("inf")
    order = torch.sort(squared_tensor, dim=1, stable=True).indices[:, :count]
    return Neighbours(
        indices=found_tensor.gather(1, order),
        distances=squared_tensor.gather(1, order).clamp_min(0).sqrt(),
    )


def median_distances(data: Tensor, queries: Tensor) -> Tensor:
    """`queries` の各点から、自分以外の全点までの距離の中央値。精度を保つため float64 で求める。

    距離の個数が偶数のときは、真ん中の 2 つの平均をとる。自分までの距離は無限大にして末尾に回す。
    """
    others = len(data) - 1
    lower, upper = (others + 1) // 2, others // 2 + 1
    values = data.double()
    squared_norms = (values**2).sum(dim=1)
    medians = torch.empty(len(queries), dtype=torch.float64, device=data.device)
    for start in range(0, len(queries), MEDIAN_CHUNK):
        rows = queries[start : start + MEDIAN_CHUNK].to(data.device)
        positions = torch.arange(len(rows), device=data.device)
        squared = squared_norms[rows, None] + squared_norms[None, :] - 2 * (values[rows] @ values.T)
        distances = squared.clamp_min(0).sqrt()
        distances[positions, rows] = float("inf")
        middle = distances.kthvalue(lower, dim=1).values
        if lower != upper:
            middle = (middle + distances.kthvalue(upper, dim=1).values) / 2
        medians[start : start + len(rows)] = middle
    return medians


def mutual_rate(
    query_ids: Tensor,
    query_neighbours: Tensor,
    neighbour_ids: Tensor,
    neighbour_neighbours: Tensor,
) -> float:
    """問いの近傍のうち、その近傍の近傍にも問いが入っている割合を、問いごとに求めて平均する。

    `neighbour_ids` は昇順に並んだ番号で、`neighbour_neighbours` はその各点の近傍。問いの近傍は
    すべて `neighbour_ids` に入っている必要がある。
    """
    positions = torch.searchsorted(neighbour_ids, query_neighbours)
    if not (neighbour_ids[positions.clamp_max(len(neighbour_ids) - 1)] == query_neighbours).all():
        raise ValueError(
            "問いの近傍に、近傍を求めていない点があります。"
            "問いの近傍すべてについて近傍を求めてください。"
        )
    listed_back = (neighbour_neighbours[positions] == query_ids[:, None, None]).any(dim=2)
    return float(listed_back.double().mean(dim=1).mean().item())


def two_nn(first: Tensor, second: Tensor, *, discard_fraction: float = 0.1) -> float:
    """1 番目と 2 番目に近い点までの距離から、実効的な次元を TwoNN の最尤推定で求める。

    scikit-dimension の `TwoNN(method="mle")` と同じ式で、比の大きい側 `discard_fraction` を除く。
    1 番目の距離が 0 の点 (重複) は比が求まらないので除く。
    """
    ratios = (second.double() / first.double()).cpu().numpy()
    ratios = ratios[np.isfinite(ratios)]
    total = len(ratios)
    kept = int(total * (1 - discard_fraction))
    if kept < 2:
        raise ValueError(
            "比が求まる点が 2 件未満のため、次元を見積もれません。点を増やしてください。"
        )
    logs = np.log(np.sort(ratios)[:kept])
    return float((kept - 1) / (logs.sum() + (total - kept) * logs[-1]))


def overlap(a: Tensor, b: Tensor) -> float:
    """同じ問いの 2 つの近傍 (`[問いの数, 近傍の数]`) が重なる割合を、問いごとに求めて平均する。"""
    shared = (a[:, :, None] == b[:, None, :]).any(dim=2)
    return float(shared.double().mean(dim=1).mean().item())
