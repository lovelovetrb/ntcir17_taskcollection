"""近傍の探索と、近傍から求める量を、scikit-learn・scikit-dimension や手で数えた値と比べる。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from skdim.id import TwoNN
from sklearn.neighbors import NearestNeighbors

from analysis.cluster_check.neighbours import (
    median_distances,
    mutual_rate,
    nearest_neighbours,
    overlap,
    two_nn,
    unit_length,
)


def points(seed: int) -> torch.Tensor:
    return torch.randn(300, 6, generator=torch.Generator().manual_seed(seed))


def test_euclidean_neighbours_match_scikit_learn() -> None:
    values = points(0)
    queries = torch.arange(0, 300, 7)

    ours = nearest_neighbours(values, queries, count=10, gpu=False)

    search = NearestNeighbors(n_neighbors=11).fit(values.numpy())
    distances, indices = search.kneighbors(values[queries].numpy())
    np.testing.assert_array_equal(ours.indices.numpy(), indices[:, 1:])
    np.testing.assert_allclose(ours.distances.numpy(), distances[:, 1:], rtol=1e-5)


def test_cosine_neighbours_match_scikit_learn() -> None:
    """長さを 1 にそろえたユークリッド距離は sqrt(2 - 2 cos) で、コサイン類似度と同じ順になる。"""
    values = points(1) * torch.rand(300, 1, generator=torch.Generator().manual_seed(2)) * 5
    queries = torch.arange(0, 300, 7)

    ours = nearest_neighbours(unit_length(values), queries, count=10, gpu=False)

    search = NearestNeighbors(n_neighbors=11, metric="cosine").fit(values.numpy())
    distances, indices = search.kneighbors(values[queries].numpy())
    np.testing.assert_array_equal(ours.indices.numpy(), indices[:, 1:])
    np.testing.assert_allclose(
        ours.distances.numpy(), np.sqrt(2 * distances[:, 1:]), rtol=1e-4, atol=1e-6
    )


def test_a_point_is_not_its_own_neighbour_even_beside_a_duplicate() -> None:
    """同じ値の点が先に返っても、自分だけを除き、重複した相手は距離 0 の近傍として残す。"""
    values = points(3)
    values[10] = values[20]
    queries = torch.tensor([10, 20, 30])

    ours = nearest_neighbours(values, queries, count=5, gpu=False)

    assert not (ours.indices == queries[:, None]).any()
    assert ours.indices[0, 0] == 20 and ours.indices[1, 0] == 10
    assert ours.distances[0, 0] == 0 and ours.distances[1, 0] == 0


def test_the_median_of_an_even_number_of_distances_is_the_mean_of_the_middle_two() -> None:
    """点 0 から自分以外への距離は 1 と 9 なので 5。点 1 からは 1 と 8 なので 4.5。"""
    values = torch.tensor([[0.0], [1.0], [9.0]])

    medians = median_distances(values, torch.tensor([0, 1]))

    torch.testing.assert_close(medians, torch.tensor([5.0, 4.5], dtype=torch.float64))


def test_mutual_rate_counts_neighbours_that_list_the_query_back() -> None:
    """0 の近傍 {1, 2} のうち、0 を挙げ返すのは 1 だけ。3 の近傍 {1, 4} は両方とも 3 を挙げる。"""
    rate = mutual_rate(
        query_ids=torch.tensor([0, 3]),
        query_neighbours=torch.tensor([[1, 2], [1, 4]]),
        neighbour_ids=torch.tensor([1, 2, 4]),
        neighbour_neighbours=torch.tensor([[0, 3], [5, 6], [3, 7]]),
    )

    assert rate == (1 / 2 + 2 / 2) / 2


@pytest.mark.filterwarnings("ignore:Dropping 1 points:UserWarning")
def test_two_nn_matches_scikit_dimension_given_the_same_distances() -> None:
    """距離 0 の点 (重複) を 1 つ入れ、どちらも同じように除くことも確かめる。"""
    generator = np.random.default_rng(4)
    first = generator.uniform(0.5, 1.0, 1000)
    second = first * generator.uniform(1.0, 2.0, 1000)
    first[3] = 0.0

    ours = two_nn(torch.from_numpy(first), torch.from_numpy(second))

    expected = TwoNN(method="mle", dist=True).fit(np.column_stack([first, second])).dimension_
    assert np.isclose(ours, expected, rtol=1e-12)


def test_overlap_is_the_shared_fraction_of_neighbours_averaged_over_queries() -> None:
    """1 行目は 3 件中 2 件、2 行目は 3 件中 0 件が重なる。並び順は問わない。"""
    a = torch.tensor([[1, 2, 3], [4, 5, 6]])
    b = torch.tensor([[3, 9, 1], [7, 8, 9]])

    assert overlap(a, b) == (2 / 3 + 0 / 3) / 2
