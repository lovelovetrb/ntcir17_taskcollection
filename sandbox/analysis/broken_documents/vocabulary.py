"""固有名詞・普通名詞・動詞・助動詞の置き換え先を、mMARCO の文書集合全体から集める (ADR-0047)。

型ごとに、出現回数の上位 `--size` 語を `cache/word-swap/vocabulary.json` に書く。

    PYTHONPATH=sandbox uv run python -m analysis.broken_documents.vocabulary --workers 32
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from analysis.broken_documents.words import Word, count_words, fixed_vocabulary
from analysis.module_response.build_pairs import MMARCO, chunks
from analysis.module_response.pairs import new_tagger

VOCABULARY = Path("cache/word-swap/vocabulary.json")

_tagger: Any = None


def _start_worker() -> None:
    global _tagger
    _tagger = new_tagger()


def _count_chunk(texts: list[str]) -> dict[tuple[str, str], Counter[Word]]:
    return count_words(texts, _tagger)


def read_vocabulary(path: Path) -> dict[tuple[str, str], list[Word]]:
    """集めた語に、固定の語を加えて返す。"""
    vocabulary = fixed_vocabulary()
    for entry in json.loads(path.read_text(encoding="utf-8")):
        vocabulary[entry["operation"], entry["kind"]] = [Word(*word) for word in entry["words"]]
    return vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collection", type=Path, default=MMARCO / "google/collections/japanese_collection.tsv"
    )
    parser.add_argument("--output", type=Path, default=VOCABULARY)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    totals: dict[tuple[str, str], Counter[Word]] = {}
    with Pool(args.workers, _start_worker) as pool:
        # 同じ回数の語の並びが実行ごとに変わらないよう、文書集合の順に足し合わせる
        for counts in pool.imap(_count_chunk, chunks(args.collection)):
            for key, counter in counts.items():
                totals.setdefault(key, Counter()).update(counter)

    entries = []
    for (operation, kind), counter in sorted(totals.items()):
        words = [word for word, _ in counter.most_common(args.size)]
        entries.append(
            {
                "operation": operation,
                "kind": kind,
                "words": [[word.surface, word.lemma] for word in words],
            }
        )
        examples = " ".join(word.surface for word in words[:8])
        print(f"{operation} {kind}: {len(counter):,} 語から {len(words):,} 語 (上位: {examples})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
