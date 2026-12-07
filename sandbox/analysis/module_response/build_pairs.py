"""mMARCO 日本語版の、DPR の学習に出てこない文書から、グループごとにペアを作る
(ADR-0042〜ADR-0044)。

未学習の文書を全部読み込み、シードで並べ替えてから先頭から使う。文字化けを含む文書と、
`--max-tokens` を超える文書は使わない。格助詞と接続詞の語彙は固定の 8 語とする。名詞の語彙は、
文書集合全体 (学習に使った文書も含む) で置き換え元になれる語を数え、出現回数の上位
`--vocabulary-size` 語とする。どれかのグループが `--per-group` 件に届かなければ、何も書かずに
止める。ペアは `output/pairs/<グループ>.jsonl` に書く。GPU は使わない。

    PYTHONPATH=sandbox uv run python -m analysis.module_response.build_pairs
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from analysis.module_response.pairs import (
    CASE_PARTICLE,
    CASE_PARTICLES,
    CONJUNCTION,
    CONJUNCTIONS,
    GROUPS,
    check_counts,
    count_vocabulary,
    make_pair,
    new_tagger,
    shuffled_documents,
    training_document_ids,
)

MMARCO = Path("cache/dpr/data/mmarco/data")
OUTPUT = Path(__file__).parent / "output" / "pairs"
FILE_NAMES = {
    "格助詞": "case_particle",
    "接続詞": "conjunction",
    "名詞: 普通名詞": "noun_common",
    "名詞: 人名": "noun_person",
    "名詞: 地名": "noun_place",
    "名詞: 固有名詞一般": "noun_proper",
    "名詞: 数詞": "noun_numeral",
}


CHUNK = 20_000

_tagger = None


def _count_chunk(texts: list[str]) -> dict[str, Counter[str]]:
    global _tagger
    if _tagger is None:
        _tagger = new_tagger()
    return count_vocabulary(texts, _tagger)


def _chunks(collection: Path) -> Iterator[list[str]]:
    chunk: list[str] = []
    with collection.open(encoding="utf-8") as lines:
        for line in lines:
            chunk.append(line.rstrip("\n").split("\t", 1)[1])
            if len(chunk) == CHUNK:
                yield chunk
                chunk = []
    if chunk:
        yield chunk


def collection_vocabulary(collection: Path, workers: int) -> dict[str, Counter[str]]:
    """文書集合全体で、グループごとの出現回数を数える。

    結果は文書集合の順に足し合わせる。終わった順に足すと、同じ回数の語の並びが実行ごとに変わり、
    同じシードでも語彙と置き換え先が変わる。
    """
    totals: dict[str, Counter[str]] = {}
    with Pool(workers) as pool:
        for counts in pool.imap(_count_chunk, _chunks(collection)):
            for group, counter in counts.items():
                totals.setdefault(group, Counter()).update(counter)
    return totals


def positive_int(value: str) -> int:
    """1 以上の整数だけを受け付ける。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value} は使えません。1 以上の整数を指定してください。")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument(
        "--collection", type=Path, default=MMARCO / "google/collections/japanese_collection.tsv"
    )
    parser.add_argument("--triples", type=Path, default=MMARCO / "triples.train.ids.small.tsv")
    parser.add_argument("--per-group", type=positive_int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--vocabulary-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"{args.model} のトークナイザを読み込めません。モデルの識別子を確かめてください。"
        )
    tagger = new_tagger()

    def count_tokens(text: str) -> int:
        return len(tokenizer(text)["input_ids"])

    excluded = training_document_ids(args.triples)
    documents = shuffled_documents(args.collection, excluded, args.seed)
    print(
        f"学習の文書 {len(excluded):,} 件を除き、未学習で文字化けのない文書 {len(documents):,} 件"
    )

    counts = collection_vocabulary(args.collection, args.workers)
    vocabulary = {
        group: [word for word, _ in counter.most_common(args.vocabulary_size)]
        for group, counter in counts.items()
    }
    vocabulary[CASE_PARTICLE] = list(CASE_PARTICLES)
    vocabulary[CONJUNCTION] = list(CONJUNCTIONS)
    for group, words in vocabulary.items():
        print(f"語彙 {group}: {len(words)} 語 (上位: {' '.join(words[:8])})")

    rng = random.Random(args.seed)
    pairs: dict[str, list[dict[str, object]]] = {group: [] for group in GROUPS}
    seen = 0
    for doc_id, text in documents:
        if all(len(found) >= args.per_group for found in pairs.values()):
            break
        seen += 1
        if count_tokens(text) > args.max_tokens:
            continue
        for group in GROUPS:
            if len(pairs[group]) >= args.per_group:
                continue
            pair = make_pair(text, group, vocabulary, count_tokens, tagger, rng)
            if pair is not None:
                pairs[group].append({"doc_id": doc_id, "original_text": text, **pair.__dict__})

    print(f"見た文書 {seen:,} 件")
    check_counts(pairs, args.per_group)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for group, found in pairs.items():
        path = OUTPUT / f"{FILE_NAMES[group]}.jsonl"
        path.write_text(
            "".join(json.dumps({"group": group, **p}, ensure_ascii=False) + "\n" for p in found),
            encoding="utf-8",
        )
        print(f"{group}: {len(found):,} 件 → {path}")


if __name__ == "__main__":
    main()
