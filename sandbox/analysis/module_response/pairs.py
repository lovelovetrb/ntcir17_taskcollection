"""文書の品詞を 1 か所、同じ品詞の別の語に置き換えたペアを作る (ADR-0042・ADR-0043)。

品詞は MeCab (UniDic) で決める。置き換え先は、グループの語彙からランダムに選び、置き換え前後の
トークン数が等しくなるまで最大 `MAX_TRIES` 回試す。

- 格助詞は `CASE_PARTICLES` の 8 語だけを扱う。名詞と名詞をつなぐ「の」は含めない
- 接続詞は `CONJUNCTIONS` の 8 語だけを扱い、文と文をつなぐ役割を見るため、文の頭にある
  ものだけを選ぶ (ADR-0046)
"""

from __future__ import annotations

import importlib
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import unidic_lite

MAX_TRIES = 10
CASE_PARTICLES = ("が", "を", "に", "で", "と", "へ", "から", "より")
CONJUNCTIONS = ("しかし", "また", "ただし", "そして", "さらに", "一方", "あるいは", "ただ")
_SENTENCE_END = re.compile(r"(?:[。．]|[ぁ-ゖァ-ヺー一-鿿々〆)\]）］」』】〕》〉]\.)$")  # noqa: RUF001
_GARBLED = re.compile("[\u00c0-\u00ff\ufffd]")

Feature = Any
"""fugashi の UniDic の素性。`pos1`〜`pos3` を持つ。"""

GROUPS: dict[str, Callable[[Feature], bool]] = {
    "格助詞": lambda f: f.pos1 == "助詞" and f.pos2 == "格助詞",
    "接続詞": lambda f: f.pos1 == "接続詞",
    "名詞: 普通名詞": lambda f: (f.pos1, f.pos2, f.pos3) == ("名詞", "普通名詞", "一般"),
    "名詞: 人名": lambda f: (f.pos1, f.pos2, f.pos3) == ("名詞", "固有名詞", "人名"),
    "名詞: 地名": lambda f: (f.pos1, f.pos2, f.pos3) == ("名詞", "固有名詞", "地名"),
    "名詞: 固有名詞一般": lambda f: (f.pos1, f.pos2, f.pos3) == ("名詞", "固有名詞", "一般"),
    "名詞: 数詞": lambda f: (f.pos1, f.pos2) == ("名詞", "数詞"),
}
CASE_PARTICLE = "格助詞"
CONJUNCTION = "接続詞"


def is_garbled(text: str) -> bool:
    """UTF-8 を Latin-1 として読んだ文字化け (Ã・Â・â€ など) や置換文字を含むか。"""
    return _GARBLED.search(text) is not None


def is_sentence_start(text: str, start: int) -> bool:
    """`start` の直前 (空白を除く) が文の終わりか。文書の頭は含めない。"""
    return _SENTENCE_END.search(text[:start].rstrip()[-2:]) is not None


def is_candidate(group: str, surface: str, feature: Feature, text: str, start: int) -> bool:
    """置き換え元になれる語か。"""
    if not GROUPS[group](feature) or is_garbled(surface):
        return False
    if group == CASE_PARTICLE:
        return surface in CASE_PARTICLES
    if group == CONJUNCTION:
        return surface in CONJUNCTIONS and is_sentence_start(text, start)
    return True


def new_tagger() -> Any:
    # fugashi は型情報を持たない拡張モジュールで、属性を型検査で引けないため、モジュールとして読む
    fugashi = importlib.import_module("fugashi")
    return fugashi.Tagger(f"-d {unidic_lite.DICDIR}")


@dataclass(frozen=True)
class Pair:
    original: str
    replacement: str
    start: int
    end: int
    substituted: str


def words_with_spans(text: str, tagger: Any) -> list[tuple[str, int, int, Feature]]:
    """語ごとの表層形・文字の位置・素性。"""
    words, position = [], 0
    for word in tagger(text):
        position += len(word.white_space)
        words.append((word.surface, position, position + len(word.surface), word.feature))
        position += len(word.surface)
    return words


def make_pair(
    text: str,
    group: str,
    vocabulary: dict[str, list[str]],
    count_tokens: Callable[[str], int],
    tagger: Any,
    rng: random.Random,
) -> Pair | None:
    """ペアを作れないとき (該当する語がない、トークン数のそろう置き換え先がない) は None。"""
    candidates = [
        (surface, start, end)
        for surface, start, end, feature in words_with_spans(text, tagger)
        if is_candidate(group, surface, feature, text, start)
    ]
    if not candidates:
        return None
    original, start, end = rng.choice(candidates)
    options = [word for word in vocabulary[group] if word != original]
    rng.shuffle(options)
    length = count_tokens(text)
    for replacement in options[:MAX_TRIES]:
        substituted = text[:start] + replacement + text[end:]
        if count_tokens(substituted) == length:
            return Pair(original, replacement, start, end, substituted)
    return None


def training_document_ids(triples: Path) -> set[str]:
    """学習の三つ組 (問い・適合・非適合) に出てくる文書の ID。"""
    ids: set[str] = set()
    with triples.open(encoding="utf-8") as lines:
        for line in lines:
            _, positive, negative = line.rstrip("\n").split("\t")
            ids.update((positive, negative))
    return ids


def candidate_documents(collection: Path, excluded: set[str]) -> Iterator[tuple[str, str]]:
    """文書集合のうち、`excluded` にない文書を (ID, 本文) で返す。"""
    with collection.open(encoding="utf-8") as lines:
        for line in lines:
            doc_id, text = line.rstrip("\n").split("\t", 1)
            if doc_id not in excluded:
                yield doc_id, text


def shuffled_documents(collection: Path, excluded: set[str], seed: int) -> list[tuple[str, str]]:
    """`excluded` になく、文字化けのない文書を、シードで並べ替えて返す。

    文書集合は同じ話題の文書が続けて並ぶので、先頭から使うと話題が偏る。
    """
    documents = [
        (doc_id, text)
        for doc_id, text in candidate_documents(collection, excluded)
        if not is_garbled(text)
    ]
    random.Random(seed).shuffle(documents)
    return documents


def count_vocabulary(texts: Iterable[str], tagger: Any) -> dict[str, Counter[str]]:
    """グループごとに、置き換え元になれる語の出現回数を数える。文字化けのある文書は飛ばす。"""
    counts: dict[str, Counter[str]] = {group: Counter() for group in GROUPS}
    for text in texts:
        if is_garbled(text):
            continue
        for surface, start, _, feature in words_with_spans(text, tagger):
            for group in GROUPS:
                if is_candidate(group, surface, feature, text, start):
                    counts[group][surface] += 1
    return counts


def check_counts(pairs: Mapping[str, Sequence[object]], per_group: int) -> None:
    """どれかのグループが `per_group` 件に届いていなければ止める。"""
    short = {group: len(found) for group, found in pairs.items() if len(found) < per_group}
    if short:
        detail = "、".join(f"{group} {count:,} 件" for group, count in short.items())
        raise ValueError(
            f"ペアが {per_group:,} 件に届いていないグループがあります ({detail})。"
            "既存のペアは書き換えていません。使う文書を増やすか、件数を減らしてください。"
        )
