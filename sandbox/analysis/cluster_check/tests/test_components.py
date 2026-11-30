"""主成分への射影を、scikit-learn の PCA と照らし合わせる。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.decomposition import PCA

from analysis.cluster_check.components import fit_principal_axes


def correlated_points(seed: int) -> torch.Tensor:
    """分散が次元ごとにはっきり違い、主成分の順が一意に決まる点。"""
    generator = torch.Generator().manual_seed(seed)
    scales = torch.tensor([5.0, 3.0, 2.0, 1.0, 0.5])
    rotation, _ = torch.linalg.qr(torch.randn(5, 5, generator=generator))
    return (torch.randn(400, 5, generator=generator) * scales) @ rotation.T + 1.5


def test_projection_matches_scikit_learn_up_to_the_sign_of_each_axis() -> None:
    """主成分の向きは符号を反転しても同じため、軸ごとの符号はそろえてから比べる。"""
    values = correlated_points(0)

    ours = fit_principal_axes(values).project(values, 3).double().numpy()

    expected = PCA(n_components=3, svd_solver="full").fit_transform(values.double().numpy())
    signs = np.sign((ours * expected).sum(axis=0))
    np.testing.assert_allclose(ours * signs, expected, rtol=1e-5, atol=1e-5)


def test_projecting_onto_every_axis_keeps_the_distances() -> None:
    """全次元への射影は回転と平行移動なので、点どうしの距離は変わらない。"""
    values = correlated_points(1)

    projected = fit_principal_axes(values).project(values, 5)

    torch.testing.assert_close(
        torch.cdist(projected.double(), projected.double()),
        torch.cdist(values.double(), values.double()),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("count", [0, 6])
def test_refuses_a_count_outside_one_to_the_number_of_dimensions(count: int) -> None:
    values = correlated_points(2)

    with pytest.raises(ValueError, match="主成分の数"):
        fit_principal_axes(values).project(values, count)
