"""mMARCO 日本語版の、DPR の学習に出てこない文書から、グループごとにペアを作る
(ADR-0042・ADR-0043)。

文書は ID とシードから決まるハッシュで間引いて選ぶ (文書集合の並びの偏りを避ける)。文字化けを
含む文書は使わない。格助詞と接続詞の語彙は固定の 8 語とする。名詞の語彙は、選んだ文書の先頭
`--vocabulary-documents` 件で置き換え元になれる語を数え、出現回数の上位
`--vocabulary-size` 語とする。
ペアは `output/pairs/<グループ>.jsonl` に書く。GPU は使わない。

    PYTHONPATH=sandbox uv run python -m analysis.module_response.build_pairs
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import zlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from analysis.module_response.pairs import (
    CASE_PARTICLE,
    CASE_PARTICLES,
    CONJUNCTION,
    CONJUNCTIONS,
    GROUPS,
    candidate_documents,
    is_candidate,
    is_garbled,
    make_pair,
    new_tagger,
    training_document_ids,
    words_with_spans,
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


def sampled(
    documents: Iterator[tuple[str, str]], seed: int, stride: int
) -> Iterator[tuple[str, str]]:
    for doc_id, text in documents:
        if zlib.crc32(f"{seed}:{doc_id}".encode()) % stride == 0:
            yield doc_id, text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument(
        "--collection", type=Path, default=MMARCO / "google/collections/japanese_collection.tsv"
    )
    parser.add_argument("--triples", type=Path, default=MMARCO / "triples.train.ids.small.tsv")
    parser.add_argument("--per-group", type=int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--vocabulary-documents", type=int, default=200_000)
    parser.add_argument("--vocabulary-size", type=int, default=1000)
    parser.add_argument("--stride", type=int, default=20)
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
    print(f"学習の文書 {len(excluded):,} 件を除く")

    def documents() -> Iterator[tuple[str, str]]:
        chosen = sampled(candidate_documents(args.collection, excluded), args.seed, args.stride)
        return ((doc_id, text) for doc_id, text in chosen if not is_garbled(text))

    counts: dict[str, Counter[str]] = {group: Counter() for group in GROUPS}
    for _, text in itertools.islice(documents(), args.vocabulary_documents):
        for surface, start, _, feature in words_with_spans(text, tagger):
            for group in GROUPS:
                if is_candidate(group, surface, feature, text, start):
                    counts[group][surface] += 1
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
    for doc_id, text in documents():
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

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for group, found in pairs.items():
        path = OUTPUT / f"{FILE_NAMES[group]}.jsonl"
        path.write_text(
            "".join(json.dumps({"group": group, **p}, ensure_ascii=False) + "\n" for p in found),
            encoding="utf-8",
        )
        print(f"{group}: {len(found):,} 件 → {path}")
    print(f"見た文書 {seen:,} 件")


if __name__ == "__main__":
    main()
