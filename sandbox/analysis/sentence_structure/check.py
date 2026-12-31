"""クエリとの文字や語の一致だけでは、正解と不正解を選べないことを確かめる。"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

N_GRAMS = (1, 2, 3)

Tokenize = Callable[[str], list[str]]


def _n_grams(text: str, n: int) -> Counter[str]:
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def n_gram_similarity(a: str, b: str, n: int) -> float:
    x, y = _n_grams(a, n), _n_grams(b, n)
    norm = math.sqrt(sum(v * v for v in x.values()) * sum(v * v for v in y.values()))
    return sum(v * y[k] for k, v in x.items()) / norm if norm else 0.0


def longest_match(a: str, b: str) -> int:
    best = 0
    for i in range(len(a)):
        while i + best < len(a) and a[i : i + best + 1] in b:
            best += 1
    return best


def same_words(a: str, b: str, tokenize: Tokenize) -> bool:
    return Counter(tokenize(a)) == Counter(tokenize(b))


def is_tied(query: str, a: str, b: str) -> bool:
    """文字 1〜3-gram の類似度と、最も長く一致する文字数が、2 つの文書で同じか。"""
    return longest_match(query, a) == longest_match(query, b) and all(
        math.isclose(n_gram_similarity(query, a, n), n_gram_similarity(query, b, n))
        for n in N_GRAMS
    )
