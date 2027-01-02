"""文構造だけが違う文書の組を、22 パターン分作る。

どのパターンも、4 ドメインを `--per-domain` 組ずつにする。固有名詞と普通名詞の両方を使える
パターンは、ドメインの中で半分ずつにする。語の一致だけで選べてしまう組と、クエリが重なる組は使わない。
同じ型の文は、1 つのパターンに 2 回までにする。
文構造のパターンは、同じ組を 2 つの語順で書き、逆の語順を reordered_* に入れる。
関係を逆に聞ける 12 パターンは、その質問を opposite_* に入れる (ADR-0050)。
opposite_* の正解は、元の質問の不正解の文になる。別の組のクエリと同じ質問になることがある。

    PYTHONPATH=sandbox uv run python -m analysis.sentence_structure.build
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from analysis.module_response.pairs import new_tagger
from analysis.sentence_structure.check import Tokenize, is_tied, same_words
from analysis.sentence_structure.patterns import (
    DIFFERENT_WORDS,
    ENDINGS,
    FAMILIES,
    FILE_NAMES,
    Candidate,
)

LEXICON = Path(__file__).parent / "lexicon.yaml"
OUTPUT = Path("data/sentence_structure")
SURPLUS = 4
"""固有名詞の候補を、使う数の何倍作るか。"""
MAX_PER_KIND = 2
"""1 つのパターンで、同じ型を使える回数。"""

KANA = (
    "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミ"
    "ムメモラリルレロガギグゲゴザゼゾダデドバビブベボ"
)
Row = dict[str, Any]
DOCUMENT_KEYS = ("positive", "negative", "reordered_positive", "reordered_negative")
OPPOSITE_KEYS = ("opposite_query", "opposite_reverse_query")


def fictional_names(rng: random.Random, tagger: Any) -> Iterator[str]:
    """辞書に載っていない、カタカナ 4 文字の名前を重複なく返す。"""
    used: set[str] = set()
    while True:
        name = "".join(rng.sample(KANA, 3)) + rng.choice("ンルラスト")
        words = tagger(name)
        if name not in used and len(words) == 1 and words[0].is_unk:
            used.add(name)
            yield name


def _queries(candidate: Candidate) -> list[str]:
    return [candidate.query, candidate.reverse_query]


def _flipped(candidate: Candidate) -> Candidate:
    """正解と不正解を入れ替える。逆クエリがクエリになる。"""
    return Candidate(
        candidate.kind,
        candidate.reverse_query,
        candidate.query,
        {
            name: tuple((negative, positive) for positive, negative in orders)
            for name, orders in candidate.documents.items()
        },
        candidate.opposites[::-1],
    )


def is_valid(candidate: Candidate, tokenize: Tokenize) -> bool:
    return all(
        same_words(*documents, tokenize)
        and all(
            is_tied(query, *documents) for query in (*_queries(candidate), *candidate.opposites)
        )
        for pattern, orders in candidate.documents.items()
        if pattern not in DIFFERENT_WORDS
        for documents in orders
    )


def select(
    candidates: list[Candidate],
    count: int,
    used: set[str],
    kinds: Counter[str],
    tokenize: Tokenize,
) -> list[Candidate]:
    """まだ使っていない型から先に選び、足りない分だけ同じ型をもう一度使う。

    `kinds` は、名詞の種類とドメインを通して数えた、型ごとの使用回数。
    """
    selected: list[Candidate] = []
    own: Counter[str] = Counter()
    for limit in range(1, MAX_PER_KIND + 1):
        for candidate in candidates:
            if len(selected) == count:
                return selected
            kind, queries = candidate.kind, _queries(candidate)
            if own[kind] >= limit or kinds[kind] >= MAX_PER_KIND:
                continue
            if used.isdisjoint(queries) and is_valid(candidate, tokenize):
                used.update(queries)
                own[kind] += 1
                kinds[kind] += 1
                selected.append(candidate)
    if len(selected) < count:
        raise ValueError(
            f"{next(iter(candidates[0].documents))} の組が {len(selected)} 件しか作れません。"
            f"{count} 件になるように、lexicon.yaml の型を増やしてください。"
        )
    return selected


def build(lexicon: dict[str, Any], per_domain: int, seed: int) -> dict[str, list[Row]]:
    rng = random.Random(seed)
    tagger = new_tagger()
    names = fictional_names(rng, tagger)

    def tokenize(text: str) -> list[str]:
        return [word.surface for word in tagger(text)]

    rows: dict[str, list[Row]] = {pattern: [] for pattern in FILE_NAMES}
    for patterns, makers in FAMILIES:
        used: set[str] = set()
        kinds: Counter[str] = Counter()
        count = per_domain // len(makers)
        for (domain, entry), (noun_type, make) in (
            (d, m) for d in lexicon.items() for m in makers.items()
        ):
            candidates = make(entry, names, rng, count * SURPLUS)
            if DIFFERENT_WORDS.isdisjoint(patterns):
                # 「店長が店員を」のような、ありそうな向きが正解に偏らないようにする
                candidates = [c if rng.random() < 0.5 else _flipped(c) for c in candidates]
            rng.shuffle(candidates)
            for candidate in select(candidates, count, used, kinds, tokenize):
                for pattern in patterns:
                    texts = [text for order in candidate.documents[pattern] for text in order]
                    if endings := ENDINGS.get(pattern):
                        ending = endings[len(rows[pattern]) % len(endings)]
                        texts = [text.format(ending=ending) for text in texts]
                    rows[pattern].append(
                        {
                            "id": f"{FILE_NAMES[pattern]}-{len(rows[pattern]):03d}",
                            "pattern": pattern,
                            "domain": domain,
                            "noun_type": noun_type,
                            "query": candidate.query,
                            "reverse_query": candidate.reverse_query,
                            # 逆に聞けないパターンには、opposite_* を入れない
                            **dict(zip(OPPOSITE_KEYS, candidate.opposites, strict=False)),
                            # 語順が 1 つのパターンには、reordered_* を入れない
                            **dict(zip(DOCUMENT_KEYS, texts, strict=False)),
                        }
                    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-domain", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.per_domain < 2 or args.per_domain % 2:
        parser.error("--per-domain が使えない値です。2 以上の偶数を指定してください。")

    rows = build(yaml.safe_load(LEXICON.read_text(encoding="utf-8")), args.per_domain, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for pattern, items in rows.items():
        path = args.output / f"{FILE_NAMES[pattern]}.jsonl"
        lines = (json.dumps(item, ensure_ascii=False) + "\n" for item in items)
        path.write_text("".join(lines), encoding="utf-8")
        print(f"{pattern}: {len(items)} 組 -> {path}")


if __name__ == "__main__":
    main()
