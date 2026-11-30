"""文書の主成分を求め、上位の主成分に射影する。

トピックなどの情報が少数の次元にしかなく、残りの次元の揺れに埋もれてシルエット係数が 0 に
近づいているのかを、次元を落として確かめる。乱数データも文書の主成分に射影して比べる。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from analysis.cluster_check.null import CHUNK, moments


@dataclass(frozen=True)
class PrincipalAxes:
    """`axes` は `[次元数, 次元数]` で、列が主成分。分散の大きい順に並ぶ。"""

    mean: Tensor
    axes: Tensor

    def project(self, values: Tensor, count: int) -> Tensor:
        """上位 `count` 個の主成分の座標を float32 で返す。平均を引いてから射影する。"""
        available = self.axes.shape[1]
        if not 1 <= count <= available:
            raise ValueError(
                f"主成分の数 {count} は指定できません。"
                f"1 から {available} (元の次元数) の範囲で指定してください。"
            )
        axes = self.axes[:, :count].to(values.device)
        mean = self.mean.to(values.device)
        projected = torch.empty(values.shape[0], count, dtype=torch.float32, device=values.device)
        for start in range(0, values.shape[0], CHUNK):
            chunk = values[start : start + CHUNK].double() - mean
            projected[start : start + chunk.shape[0]] = (chunk @ axes).float()
        return projected


def fit_principal_axes(values: Tensor) -> PrincipalAxes:
    """`values` (`[件数, 次元数]`) の共分散 (n で割る) を float64 で固有値分解する。"""
    mean, covariance = moments(values)
    _, vectors = torch.linalg.eigh(covariance)
    return PrincipalAxes(mean=mean, axes=vectors.flip(dims=(1,)))
