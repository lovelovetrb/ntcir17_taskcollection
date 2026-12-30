"""文書集合の全文で、品詞ごとに語を置き換える (ADR-0047)。

品詞と条件 (1 か所・すべて) ごとに、置き換える語の位置と置き換え先を
`cache/word-swap/<collection>/<品詞>-<条件>.jsonl` へ書く。
置き換えられる語がない文書は書かない。先に `vocabulary.py` を回しておく。

    PYTHONPATH=sandbox uv run python -m analysis.broken_documents.replace \\
        --collection ntcir2 --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from analysis.broken_documents.swap import visible_end
from analysis.broken_documents.vocabulary import VOCABULARY, read_vocabulary
from analysis.broken_documents.words import (
    AUXILIARY,
    COMMON_NOUN,
    OPERATIONS,
    PROPER_NOUN,
    VERB,
    Vocabulary,
    find_sites,
    replace_words,
)
from analysis.module_response.pairs import new_tagger
from hidden_subspace.collection import COLLECTION_NAMES, collection_paths, read_collection
from hidden_subspace.corpus.replacements import Replacement
from hidden_subspace.corpus.text import document_text

OUTPUT = Path("cache/word-swap")
FILE_NAMES = {
    "格助詞": "case_particle",
    "接続詞": "conjunction",
    "係助詞": "binding_particle",
    "接続助詞": "conjunctive_particle",
    "連体詞": "adnominal",
    PROPER_NOUN: "proper_noun",
    COMMON_NOUN: "common_noun",
    VERB: "verb",
    AUXILIARY: "auxiliary",
}
LIMITS = {"one": 1, "all": None}
"""条件ごとの、1 つの文書で置き換える語の数の上限。"""

Condition = tuple[str, str]


def replace_document(
    document_id: str,
    text: str,
    vocabulary: Vocabulary,
    tagger: Any,
    tokenizer: Any,
    seed: int,
    operations: Sequence[str] = OPERATIONS,
) -> dict[Condition, list[Replacement]]:
    limit = visible_end(text, tokenizer)
    sites = [site for site in find_sites(text, tagger) if site.end <= limit]
    replaced = {}
    for operation in operations:
        for condition, count in LIMITS.items():
            found = replace_words(
                text,
                [site for site in sites if site.operation == operation],
                vocabulary,
                lambda t: len(tokenizer(t)["input_ids"]),
                # 並列の数や文書の順番によらず同じ語を選ぶよう、文書ごとに作る
                random.Random(f"{seed} {operation} {condition} {document_id}"),
                limit=count,
            )
            if found:
                replaced[operation, condition] = found
    return replaced


_vocabulary: Vocabulary = {}
_tagger: Any = None
_tokenizer: Any = None
_seed = 0
_operations: Sequence[str] = OPERATIONS


def _start_worker(vocabulary: Vocabulary, model: str, seed: int, operations: Sequence[str]) -> None:
    global _vocabulary, _tagger, _tokenizer, _seed, _operations
    _vocabulary, _seed, _operations = vocabulary, seed, operations
    _tagger = new_tagger()
    _tokenizer = AutoTokenizer.from_pretrained(model)


def _replace(document: tuple[str, str]) -> dict[Condition, tuple[int, str]]:
    """条件ごとの、置き換えた語の数と出力の行を返す。"""
    document_id, text = document
    replaced = replace_document(
        document_id, text, _vocabulary, _tagger, _tokenizer, _seed, _operations
    )
    lines = {}
    for condition, found in replaced.items():
        record = {"document_id": document_id, "replacements": [asdict(r) for r in found]}
        lines[condition] = len(found), json.dumps(record, ensure_ascii=False) + "\n"
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("NTCIR_DATA_DIR", "~/dev/dataset/ntcir17")).expanduser(),
    )
    parser.add_argument("--vocabulary", type=Path, default=VOCABULARY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS, default=OPERATIONS)
    args = parser.parse_args()

    if not args.vocabulary.exists():
        raise FileNotFoundError(
            f"置き換え先の語彙 {args.vocabulary} がありません。"
            "先に analysis.broken_documents.vocabulary を回してください。"
        )
    vocabulary = read_vocabulary(args.vocabulary)
    collection = read_collection(collection_paths(args.collection, args.data))
    documents = [(d.document_id, document_text(d)) for d in collection.documents]
    output = args.output / args.collection
    output.mkdir(parents=True, exist_ok=True)
    conditions = [(operation, condition) for operation in args.operations for condition in LIMITS]
    temporary = {(op, c): output / f"{FILE_NAMES[op]}-{c}.tmp" for op, c in conditions}
    files = {condition: path.open("w", encoding="utf-8") for condition, path in temporary.items()}
    changed, words = Counter[Condition](), Counter[Condition]()
    with Pool(
        args.workers, _start_worker, (vocabulary, args.model, args.seed, args.operations)
    ) as pool:
        for lines in pool.imap(_replace, documents, chunksize=100):
            for condition, (count, line) in lines.items():
                files[condition].write(line)
                changed[condition] += 1
                words[condition] += count
    for condition, path in temporary.items():
        files[condition].close()
        path.rename(path.with_suffix(".jsonl"))
        found = changed[condition]
        print(
            f"{condition[0]} {condition[1]}: {found:,} 件 ({found / len(documents):.1%})、"
            f"1 文書あたり {words[condition] / max(found, 1):.1f} 語"
        )


if __name__ == "__main__":
    main()
