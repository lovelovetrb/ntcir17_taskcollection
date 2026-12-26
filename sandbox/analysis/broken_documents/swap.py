"""解析結果を使い、文書の中の 1 ペアを入れ替える (ADR-0047)。

`parse.py` の出力を読み、入れ替える 2 語の位置を、操作ごとに
`cache/syntax-swap/<collection>/<操作>.jsonl` へ書く。入れ替えた本文は `swap_text` で作る。
条件を満たすペアがない文書は書かない。

    PYTHONPATH=sandbox uv run python -m analysis.broken_documents.swap \\
        --collection ntcir2 --workers 32
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from analysis.broken_documents.parse import CACHE as PARSED
from analysis.broken_documents.syntax import (
    COMPLEMENT,
    OPERATIONS,
    PREDICATE,
    SUBJECT,
    Candidate,
    candidates,
    read_phrases,
)
from hidden_subspace.collection import COLLECTION_NAMES, collection_paths, read_collection
from hidden_subspace.corpus.text import document_text
from hidden_subspace.encoding.encoder import MAX_TOKENS

OUTPUT = Path("cache/syntax-swap")
FILE_NAMES = {SUBJECT: "subject", PREDICATE: "predicate", COMPLEMENT: "complement"}

Pair = tuple[Candidate, Candidate]


def swap_text(text: str, first: tuple[int, int], second: tuple[int, int]) -> str:
    """`first` は `second` より前にある。"""
    return (
        text[: first[0]]
        + text[slice(*second)]
        + text[first[1] : second[0]]
        + text[slice(*first)]
        + text[second[1] :]
    )


def choose_pair(
    text: str,
    found: Sequence[Candidate],
    count_tokens: Callable[[str], int],
    rng: random.Random,
) -> Pair | None:
    """異なる語の組を無作為な順に見て、入れ替えてもトークン数が変わらない最初の組を返す。"""
    pairs = [
        (a, b)
        for a, b in combinations(sorted(found, key=lambda c: c.start), 2)
        if a.kind == b.kind
        and a.lemma != b.lemma
        and text[a.start : a.end] != text[b.start : b.end]
    ]
    rng.shuffle(pairs)
    length = count_tokens(text) if pairs else 0
    for a, b in pairs:
        if count_tokens(swap_text(text, (a.start, a.end), (b.start, b.end))) == length:
            return a, b
    return None


def visible_end(text: str, tokenizer: Any) -> int:
    """モデルに入る最後の文字の位置。"""
    encoded = tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_offsets_mapping=True)
    return max(end for _, end in encoded["offset_mapping"])


def swap_document(
    document_id: str, text: str, sentences: Sequence[dict[str, Any]], tokenizer: Any, seed: int
) -> dict[str, Pair]:
    limit = visible_end(text, tokenizer)
    found = [
        candidate
        for sentence in sentences
        if sentence["knp"] is not None
        for candidate in candidates(read_phrases(sentence["knp"], sentence["start"]))
        if candidate.end <= limit
    ]
    chosen: dict[str, Pair] = {}
    for operation in OPERATIONS:
        pair = choose_pair(
            text,
            [candidate for candidate in found if candidate.operation == operation],
            lambda t: len(tokenizer(t)["input_ids"]),
            # 並列の数や文書の順番によらず同じペアを選ぶよう、文書ごとに作る
            random.Random(f"{seed} {operation} {document_id}"),
        )
        if pair:
            chosen[operation] = pair
    return chosen


_texts: dict[str, str] = {}
_tokenizer: Any = None
_seed = 0


def _start_worker(texts: dict[str, str], model: str, seed: int) -> None:
    global _texts, _tokenizer, _seed
    _texts, _seed = texts, seed
    _tokenizer = AutoTokenizer.from_pretrained(model)


def _swap_shard(path: Path) -> tuple[int, dict[str, list[str]]]:
    """文書の数と、操作ごとの出力の行を返す。"""
    lines: dict[str, list[str]] = {operation: [] for operation in OPERATIONS}
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as shard:
        for line in shard:
            count += 1
            parsed = json.loads(line)
            document_id = parsed["document_id"]
            text = _texts[document_id]
            chosen = swap_document(document_id, text, parsed["sentences"], _tokenizer, _seed)
            for operation, pair in chosen.items():
                record = {
                    "document_id": document_id,
                    "kind": pair[0].kind,
                    "words": [text[c.start : c.end] for c in pair],
                    "spans": [[c.start, c.end] for c in pair],
                }
                lines[operation].append(json.dumps(record, ensure_ascii=False) + "\n")
    return count, lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("NTCIR_DATA_DIR", "~/dev/dataset/ntcir17")).expanduser(),
    )
    parser.add_argument("--parsed", type=Path, default=PARSED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    documents = read_collection(collection_paths(args.collection, args.data)).documents
    texts = {document.document_id: document_text(document) for document in documents}
    output = args.output / args.collection
    output.mkdir(parents=True, exist_ok=True)
    temporary = {op: output / f"{FILE_NAMES[op]}.tmp" for op in OPERATIONS}
    files = {op: path.open("w", encoding="utf-8") for op, path in temporary.items()}
    seen, swapped = 0, Counter[str]()
    shards = sorted((args.parsed / args.collection).glob("*.jsonl.gz"))
    with Pool(args.workers, _start_worker, (texts, args.model, args.seed)) as pool:
        for count, lines in pool.imap(_swap_shard, shards):
            seen += count
            for operation, found in lines.items():
                files[operation].writelines(found)
                swapped[operation] += len(found)
    for file in files.values():
        file.close()
    if seen != len(texts):
        raise ValueError(
            f"解析の済んだ文書が {seen:,} 件で、文書集合の {len(texts):,} 件と合いません。"
            "analysis.broken_documents.parse を最後まで回してください。"
        )
    for operation, path in temporary.items():
        path.rename(path.with_suffix(".jsonl"))
        print(f"{operation}: {swapped[operation]:,} 件 ({swapped[operation] / seen:.1%})")


if __name__ == "__main__":
    main()
