"""文書の語を、同じ品詞の別の語に置き換える (ADR-0047)。

品詞は MeCab (UniDic) で決める。品詞ごとに語を型に分け、同じ型の中で置き換える。

- 固有名詞: 人名・地名・固有名詞一般の細分類
- 動詞: 自身の活用形 (音便の種類まで)
- 助動詞: 直前の語の活用形と、自身の活用形の組。`AUXILIARIES` の語の、ひらがなの形に限る
- 残りの品詞: 型は 1 つで、置き換え先も `FIXED_WORDS` の語に限る
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from analysis.module_response.pairs import (
    CASE_PARTICLES,
    CONJUNCTIONS,
    GROUPS,
    MAX_TRIES,
    is_garbled,
    is_sentence_start,
)

PROPER_NOUN = "固有名詞"
VERB = "動詞"
AUXILIARY = "助動詞"
FIXED_WORDS = {
    "格助詞": CASE_PARTICLES,
    "接続詞": CONJUNCTIONS,
    "係助詞": ("は", "も", "こそ"),
    "接続助詞": ("が", "と", "ば", "ながら", "つつ", "から", "けれど", "し"),
    "連体詞": ("この", "その", "あの", "どの", "こんな", "そんな", "どんな"),
}
AUXILIARIES = {
    "だ",
    "です",
    "ます",
    "た",
    "ない",
    "たい",
    "らしい",
    "べし",
    "れる",
    "られる",
    "せる",
    "させる",
    "ず",
    "まい",
}
"""語彙素で書く。「べき」は「べし」、「ぬ」「ん」は「ず」に含まれる。"""
OPERATIONS = (*FIXED_WORDS, PROPER_NOUN, VERB, AUXILIARY)
_HIRAGANA = re.compile("[ぁ-ゖ]+")
_PROPER_NOUN_GROUPS = ("名詞: 人名", "名詞: 地名", "名詞: 固有名詞一般")


@dataclass(frozen=True)
class Word:
    """lemma は語彙素。表記や活用の違いを除いて同じ語かを見るのに使う。"""

    surface: str
    lemma: str


@dataclass(frozen=True)
class Site:
    """置き換えられる語。"""

    operation: str
    kind: str
    word: Word
    start: int

    @property
    def end(self) -> int:
        return self.start + len(self.word.surface)


@dataclass(frozen=True)
class Replacement:
    """start は、置き換える前の文書での位置。"""

    start: int
    original: str
    replacement: str


Vocabulary = Mapping[tuple[str, str], Sequence[Word]]
"""品詞と型ごとの、置き換え先の語。"""


def fixed_vocabulary() -> dict[tuple[str, str], list[Word]]:
    return {
        (operation, ""): [Word(surface, surface) for surface in surfaces]
        for operation, surfaces in FIXED_WORDS.items()
    }


def find_sites(text: str, tagger: Any) -> list[Site]:
    sites = []
    position = 0
    previous_form = "*"
    for token in tagger(text):
        start = position + len(token.white_space)
        position = start + len(token.surface)
        feature = token.feature
        form = feature.cForm or "*"
        kind = _kind(feature, token.surface, previous_form, form, text, start)
        previous_form = form
        if kind and not is_garbled(token.surface):
            operation, name = kind
            # 固有名詞は、読みの違いで語彙素が分かれるので、表層形で見分ける
            by_lemma = operation in (VERB, AUXILIARY)
            lemma = (feature.lemma if by_lemma else None) or token.surface
            sites.append(Site(operation, name, Word(token.surface, lemma), start))
    return sites


def _kind(
    feature: Any, surface: str, previous_form: str, form: str, text: str, start: int
) -> tuple[str, str] | None:
    """品詞と型。どの品詞にも当たらなければ None。"""
    fixed = feature.pos2 if feature.pos1 == "助詞" else feature.pos1
    if fixed in FIXED_WORDS:
        if surface not in FIXED_WORDS[fixed]:
            return None
        if fixed == "接続詞" and not is_sentence_start(text, start):
            return None
        return fixed, ""
    if feature.pos1 == "動詞" and feature.pos2 == "一般":
        return VERB, form
    if feature.pos1 == "助動詞":
        if feature.lemma not in AUXILIARIES or not _HIRAGANA.fullmatch(surface):
            return None
        return AUXILIARY, f"{previous_form} {form}"
    for group in _PROPER_NOUN_GROUPS:
        if GROUPS[group](feature):
            return PROPER_NOUN, group
    return None


def count_words(texts: Iterable[str], tagger: Any) -> dict[tuple[str, str], Counter[Word]]:
    """置き換え先を文書集合から集める品詞について、型ごとに語の出現回数を数える。

    文字化けのある文書は飛ばす。
    """
    counts: dict[tuple[str, str], Counter[Word]] = {}
    for text in texts:
        if is_garbled(text):
            continue
        for site in find_sites(text, tagger):
            if site.operation not in FIXED_WORDS:
                counts.setdefault((site.operation, site.kind), Counter())[site.word] += 1
    return counts


def replace_words(
    text: str,
    sites: Sequence[Site],
    vocabulary: Vocabulary,
    count_tokens: Callable[[str], int],
    rng: random.Random,
    *,
    limit: int | None,
) -> list[Replacement]:
    """無作為な順に語を見て、文書全体のトークン数が変わらない語に置き換える。

    `limit` 個を置き換えたら止める。None なら全部の語を見る。置き換え先は 1 語につき最大
    `MAX_TRIES` 個試し、見つからない語は元のまま残す。
    """
    if not sites:
        return []
    length = count_tokens(text)
    done: list[Replacement] = []
    for site in rng.sample(sites, len(sites)):
        words = [
            word
            for word in vocabulary.get((site.operation, site.kind), ())
            if word.lemma != site.word.lemma and word.surface != site.word.surface
        ]
        for word in rng.sample(words, min(MAX_TRIES, len(words))):
            tried = [*done, Replacement(site.start, site.word.surface, word.surface)]
            if count_tokens(apply(text, tried)) == length:
                done = tried
                break
        if limit is not None and len(done) == limit:
            break
    return sorted(done, key=lambda r: r.start)


def apply(text: str, replacements: Iterable[Replacement]) -> str:
    parts = []
    position = 0
    for r in sorted(replacements, key=lambda r: r.start):
        parts += [text[position : r.start], r.replacement]
        position = r.start + len(r.original)
    return "".join([*parts, text[position:]])
