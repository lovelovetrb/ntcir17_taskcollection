"""組の正誤と順位を数え、割合とその差の信頼区間を求める (ADR-0048〜ADR-0051)。"""

from __future__ import annotations

import math

import numpy as np

Z = 1.959963984540054
"""標準正規分布の 97.5% 点。両側 95% の信頼区間に使う。"""
OUTCOMES = ("2問とも正解", "1問だけ正解", "2問とも不正解")
CHOICES = ("関係どおり", "聞き方によらない", "いつも同じ文", "その他")
HITS = ("Hit@1", "Hit@2", "同じ組の文に負けて 2 位")

Interval = tuple[float, float]


def outcomes(margins: np.ndarray) -> np.ndarray:
    """組ごとに、`OUTCOMES` の何番目かを返す。

    `margins` は [組, 2 つのクエリ] で、正解と不正解の類似度の差。
    同点は不正解とする。
    """
    return 2 - (margins > 0).sum(axis=1)


def choices(margins: np.ndarray) -> np.ndarray:
    """4 つの質問で選んだ文から、`CHOICES` の何番目かを返す。

    `margins` は [件, 4 つの質問] で、質問はクエリ・逆クエリ・クエリの逆・逆クエリの逆の順。
    """
    right = margins > 0
    # クエリと逆クエリの逆は positive が正解、残りの 2 つは negative が正解
    positive = right == np.array([True, False, False, True])
    query, reverse, opposite, opposite_reverse = positive.T
    same_as_opposite = (query == opposite) & (reverse == opposite_reverse)
    return np.select(
        [
            (margins == 0).any(axis=1),
            right.all(axis=1),
            same_as_opposite & (query != reverse),
            same_as_opposite,
        ],
        [3, 0, 1, 2],
        default=3,
    )


def grid(original: np.ndarray, reordered: np.ndarray) -> np.ndarray:
    """元の語順の結果を行、逆の語順の結果を列にして、組の数を数える。"""
    counts = np.zeros((len(OUTCOMES), len(OUTCOMES)), dtype=int)
    np.add.at(counts, (original, reordered), 1)
    return counts


def ranks(similarities: np.ndarray, answers: np.ndarray) -> np.ndarray:
    """クエリごとの正解の順位。同点は、その中で一番下の順位とする。"""
    own = similarities[np.arange(len(answers)), answers]
    tied_or_above: np.ndarray = (similarities >= own[:, None]).sum(axis=1)
    return tied_or_above


def mean_reciprocal_rank(answer_ranks: np.ndarray) -> float:
    return float((1 / answer_ranks).mean())


def hit_shares(answer_ranks: np.ndarray, margins: np.ndarray) -> np.ndarray:
    """`HITS` の 3 つの割合 (%)。`margins` は、正解と同じ組のもう 1 文の類似度の差。"""
    lost_to_the_pair = (answer_ranks == 2) & (margins < 0)
    return 100 * np.array(
        [(answer_ranks == 1).mean(), (answer_ranks <= 2).mean(), lost_to_the_pair.mean()]
    )


def wilson_interval(successes: int, total: int) -> Interval:
    share = successes / total
    center = 2 * successes + Z**2
    spread = Z * math.sqrt(Z**2 + 4 * total * share * (1 - share))
    scale = 2 * (total + Z**2)
    return max(0.0, (center - spread) / scale), min(1.0, (center + spread) / scale)


def _corrected_correlation(first: np.ndarray, second: np.ndarray) -> float:
    """連続性補正をした、2 つの正誤の相関。どちらかが全部同じ値なら 0 とする。"""
    total = len(first)
    a, b = int(first.sum()), int(second.sum())
    variance = a * (total - a) * b * (total - b)
    if variance == 0:
        return 0.0
    both = int((first & second).sum())
    neither = int((~first & ~second).sum())
    product = both * neither - (a - both) * (b - both)
    if product > 0:
        product = max(product - total / 2, 0)
    return product / math.sqrt(variance)


def difference_interval(first: np.ndarray, second: np.ndarray) -> Interval:
    """同じ組どうしの、割合の差の信頼区間。Newcombe (1998) の方法 10。

    差は first から second を引いたもの。
    """
    total = len(first)
    p, q = first.mean(), second.mean()
    p_lower, p_upper = wilson_interval(int(first.sum()), total)
    q_lower, q_upper = wilson_interval(int(second.sum()), total)
    correlation = _corrected_correlation(first, second)

    def width(x: float, y: float) -> float:
        return math.sqrt(x**2 - 2 * correlation * x * y + y**2)

    return (
        float(p - q - width(p - p_lower, q_upper - q)),
        float(p - q + width(p_upper - p, q - q_lower)),
    )
