"""差分分析に使う、品詞の 1 か所の置き換えと統語の入れ替えのペアを作る (ADR-0047)。

文書は ADR-0042 と同じく、mMARCO 日本語版の、DPR の学習に出てこない、`--max-tokens` 以内のものを
使う。シードで並べ替えた文書を先頭から見て、どの条件も `--per-group` 件に届いたら止める。ペアは
`module_response` の測定が読む場所に書く。先に `vocabulary.py` を回しておく。GPU は使わない。

    PYTHONPATH=sandbox uv run python -m analysis.broken_documents.build_pairs --workers 32
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import asdict
from itertools import batched
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from analysis.broken_documents import replace, swap
from analysis.broken_documents.parse import (
    Tools,
    installed_tools,
    parse_sentences,
    to_parser_input,
)
from analysis.broken_documents.sentences import split_text
from analysis.broken_documents.vocabulary import VOCABULARY, read_vocabulary
from analysis.broken_documents.words import Vocabulary, find_sites, replace_words
from analysis.module_response.build_pairs import MMARCO, OUTPUT, positive_int
from analysis.module_response.pairs import (
    check_counts,
    new_tagger,
    shuffled_documents,
    training_document_ids,
)
from hidden_subspace.corpus.replacements import Replacement, apply_replacements

WORD_OPERATIONS = ("係助詞", "接続助詞", "連体詞", "動詞", "助動詞")
"""残りの品詞は、`module_response` の `build_pairs.py` で作ったペアを使う。"""
FILE_NAMES = {op: replace.FILE_NAMES[op] for op in WORD_OPERATIONS} | swap.FILE_NAMES

BATCH = 20

Row = dict[str, object]


def pair_row(group: str, document_id: str, text: str, replacements: Sequence[Replacement]) -> Row:
    """入れ替えでは、`original` に前の語、`replacement` に後ろの語が入る。"""
    first = replacements[0]
    return {
        "group": group,
        "doc_id": document_id,
        "original_text": text,
        "original": first.original,
        "replacement": first.replacement,
        "replacements": [asdict(r) for r in replacements],
        "substituted": apply_replacements(text, replacements),
    }


_vocabulary: Vocabulary = {}
_tagger: Any = None
_tokenizer: Any = None
_tools: Tools
_seed = 0
_max_tokens = 0


def _start_worker(
    vocabulary: Vocabulary, model: str, tools: Tools, seed: int, max_tokens: int
) -> None:
    global _vocabulary, _tagger, _tokenizer, _tools, _seed, _max_tokens
    _vocabulary, _tools, _seed, _max_tokens = vocabulary, tools, seed, max_tokens
    _tagger = new_tagger()
    _tokenizer = AutoTokenizer.from_pretrained(model)


def _count_tokens(text: str) -> int:
    return len(_tokenizer(text)["input_ids"])


def _replace_word(document_id: str, text: str) -> dict[str, list[Replacement]]:
    sites = find_sites(text, _tagger)
    return {
        operation: replace_words(
            text,
            [site for site in sites if site.operation == operation],
            _vocabulary,
            _count_tokens,
            random.Random(f"{_seed} {operation} one {document_id}"),
            limit=1,
        )
        for operation in WORD_OPERATIONS
    }


def _break_batch(documents: Sequence[tuple[str, str]]) -> list[Row]:
    short = [(i, text) for i, text in documents if _count_tokens(text) <= _max_tokens]
    split = [split_text(text) for _, text in short]
    parsed = iter(
        parse_sentences([to_parser_input(s.text) for sentences in split for s in sentences], _tools)
    )
    rows = []
    for (document_id, text), sentences in zip(short, split, strict=True):
        records = [{"start": s.start, "knp": next(parsed)} for s in sentences]
        pairs = swap.swap_document(document_id, text, records, _tokenizer, _seed)
        found = _replace_word(document_id, text)
        found |= {operation: swap.swap(text, pair) for operation, pair in pairs.items()}
        rows += [pair_row(group, document_id, text, r) for group, r in found.items() if r]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument(
        "--collection", type=Path, default=MMARCO / "google/collections/japanese_collection.tsv"
    )
    parser.add_argument("--triples", type=Path, default=MMARCO / "triples.train.ids.small.tsv")
    parser.add_argument("--vocabulary", type=Path, default=VOCABULARY)
    parser.add_argument("--per-group", type=positive_int, default=2000)
    parser.add_argument("--max-tokens", type=positive_int, default=150)
    parser.add_argument("--workers", type=positive_int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    vocabulary = read_vocabulary(args.vocabulary)
    documents = shuffled_documents(args.collection, training_document_ids(args.triples), args.seed)
    print(f"未学習で文字化けのない文書 {len(documents):,} 件", flush=True)

    pairs: dict[str, list[Row]] = {group: [] for group in FILE_NAMES}
    seen = 0
    with Pool(
        args.workers,
        _start_worker,
        (vocabulary, args.model, installed_tools(), args.seed, args.max_tokens),
    ) as pool:
        for part in batched(documents, args.workers * BATCH * 4, strict=False):
            for rows in pool.imap(_break_batch, batched(part, BATCH, strict=False)):
                for row in rows:
                    pairs[str(row["group"])].append(row)
            seen += len(part)
            counts = "、".join(f"{group} {len(rows):,}" for group, rows in pairs.items())
            print(f"見た文書 {seen:,} 件: {counts}", flush=True)
            if all(len(rows) >= args.per_group for rows in pairs.values()):
                break
    check_counts(pairs, args.per_group)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for group, rows in pairs.items():
        path = OUTPUT / f"{FILE_NAMES[group]}.jsonl"
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[: args.per_group]),
            encoding="utf-8",
        )
        print(f"{group}: {args.per_group:,} 件 → {path}")


if __name__ == "__main__":
    main()
