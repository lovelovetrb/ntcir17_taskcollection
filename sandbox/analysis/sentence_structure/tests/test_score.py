"""採点と信頼区間が、ADR-0048・ADR-0049 の決めたとおりになることを確かめる。"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.sentence_structure.score import (
    CHOICES,
    choices,
    difference_interval,
    grid,
    hit_shares,
    mean_reciprocal_rank,
    outcomes,
    ranks,
    wilson_interval,
)

BOTH, ONE, NEITHER = 0, 1, 2


def test_outcomes_count_correct_answers_of_the_two_queries() -> None:
    margins = np.array([[0.1, 0.1], [0.1, -0.1], [-0.1, 0.1], [-0.1, -0.1]])
    assert outcomes(margins).tolist() == [BOTH, ONE, ONE, NEITHER]


def test_a_tie_is_incorrect() -> None:
    assert outcomes(np.array([[0.0, 0.1], [0.0, 0.0]])).tolist() == [ONE, NEITHER]


def test_grid_has_the_original_order_in_rows_and_the_reordered_in_columns() -> None:
    original = np.array([BOTH, BOTH, ONE, NEITHER])
    reordered = np.array([BOTH, NEITHER, ONE, ONE])
    assert grid(original, reordered).tolist() == [[1, 0, 1], [0, 1, 0], [0, 1, 0]]


@pytest.mark.parametrize(
    ("margins", "choice"),
    [
        ([0.1, 0.1, 0.1, 0.1], "関係どおり"),
        # 逆に聞いても同じ文を選ぶと、足した質問か今の質問のどちらかがすべて不正解になる
        ([0.1, 0.1, -0.1, -0.1], "聞き方によらない"),
        ([-0.1, -0.1, 0.1, 0.1], "聞き方によらない"),
        ([0.1, -0.1, -0.1, 0.1], "いつも同じ文"),
        ([-0.1, 0.1, 0.1, -0.1], "いつも同じ文"),
        ([-0.1, -0.1, -0.1, -0.1], "その他"),
        ([0.1, 0.1, 0.1, -0.1], "その他"),
        ([0.1, 0.1, 0.0, -0.1], "その他"),
    ],
)
def test_choices_are_read_from_the_four_questions(margins: list[float], choice: str) -> None:
    assert [CHOICES[i] for i in choices(np.array([margins]))] == [choice]


def test_a_tied_answer_takes_the_lowest_rank() -> None:
    similarities = np.array([[0.9, 0.5, 0.5, 0.1], [0.2, 0.5, 0.3, 0.1]])
    assert ranks(similarities, np.array([1, 1])).tolist() == [3, 1]


def test_hit_shares_count_second_places_lost_to_the_pair() -> None:
    # 1 位 / 同じ組に負けて 2 位 / 別の組に負けて 2 位 / 同じ組に負けて 3 位
    answer_ranks = np.array([1, 2, 2, 3])
    margins = np.array([0.1, -0.1, 0.1, -0.1])
    assert hit_shares(answer_ranks, margins).tolist() == [25.0, 75.0, 25.0]


def test_mean_reciprocal_rank() -> None:
    assert mean_reciprocal_rank(np.array([1, 2, 4])) == pytest.approx((1 + 0.5 + 0.25) / 3)


def test_wilson_interval_has_width_at_zero() -> None:
    # Newcombe (1998) の、1 つの割合の信頼区間の例:
    # 81/263 は 0.2553〜0.3662、0/20 は 0〜0.1611
    assert wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert wilson_interval(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)


def test_difference_interval_is_not_degenerate_when_nothing_is_solved() -> None:
    nothing = np.zeros(200, dtype=bool)
    upper = wilson_interval(0, 200)[1]
    assert difference_interval(nothing, nothing) == pytest.approx((-upper, upper))


def test_difference_interval_corrects_the_correlation_for_continuity() -> None:
    # 100/200 ずつで、解けた組も同じ。相関は (100 * 100 - 200 / 2) / 100**2 = 0.99
    same = np.arange(200) < 100
    margin = 0.5 - wilson_interval(100, 200)[0]
    half_width = margin * np.sqrt(2 - 2 * 0.99)
    assert difference_interval(same, same) == pytest.approx((-half_width, half_width))


def _pairs(both: int, first: int, second: int, neither: int) -> tuple[np.ndarray, np.ndarray]:
    counts = [both, first, second, neither]
    return np.repeat([True, True, False, False], counts), np.repeat([1, 0, 1, 0], counts) == 1


def test_a_negative_correlation_is_not_corrected() -> None:
    # 別に書いた実装で求めた値
    assert difference_interval(*_pairs(14, 18, 8, 10)) == pytest.approx((0.0045, 0.3754), abs=1e-4)


def test_a_small_positive_correlation_is_corrected_to_zero() -> None:
    lower, upper = wilson_interval(50, 101)
    share = 50 / 101
    half_width = np.hypot(share - lower, upper - share)
    assert difference_interval(*_pairs(25, 25, 25, 26)) == pytest.approx((-half_width, half_width))


def test_difference_interval_is_first_minus_second() -> None:
    more = np.arange(200) < 80
    fewer = np.arange(200) < 20
    lower, upper = difference_interval(more, fewer)
    assert 0 < lower < 0.3 < upper
    assert difference_interval(fewer, more) == pytest.approx((-upper, -lower))
