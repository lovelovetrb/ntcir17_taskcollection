"""文書集合の全文を Juman++ と KNP で解析し、出力をそのまま保存する (ADR-0047)。

文書を `--shard-size` 件ずつに分け、`cache/knp/<collection>/<番号>.jsonl.gz` に 1 文書 1 行で書く。
書き終えたファイルは飛ばすので、途中で止めても同じコマンドで続きから回せる。解析できなかった文の
`knp` は null になる。

    PYTHONPATH=sandbox uv run python -m analysis.broken_documents.parse \\
        --collection ntcir2 --workers 96
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from analysis.broken_documents.sentences import split_sentences
from hidden_subspace.collection import COLLECTION_NAMES, collection_paths, read_collection
from hidden_subspace.corpus.documents import Document

OPT = Path.home() / ".local/opt"
CACHE = Path("cache/knp")
END_OF_SENTENCE = "EOS\n"
_FULL_WIDTH = {code: code + 0xFEE0 for code in range(0x21, 0x7F)}


@dataclass(frozen=True)
class Tools:
    jumanpp: Path
    jumanpp_resources: Path
    knp: Path
    timeout: int
    """KNP が 1 文にかける秒数の上限。"""


def installed_tools(
    jumanpp: Path = OPT / "jumanpp-1.02", knp: Path = OPT / "knp-4.20", timeout: int = 60
) -> Tools:
    return Tools(jumanpp / "bin/jumanpp", jumanpp / "share/jumanpp", knp / "bin/knp", timeout)


def to_parser_input(text: str) -> str:
    """半角の文字と空白を全角にする。元の文書の位置と対応するよう、文字数は変えない。"""
    return "".join("　" if char.isspace() else char for char in text).translate(_FULL_WIDTH)


def surface(block: str) -> str:
    """KNP の 1 文分の出力から、形態素の表層形をつなぐ。"""
    return "".join(
        line.split(" ", 1)[0]
        for line in block.splitlines()
        if not line.startswith(("# ", "* ", "+ ", "@ ", ";;"))
    )


def _run(command: Sequence[str | Path], text: str) -> str:
    return subprocess.run(
        command, input=text, capture_output=True, encoding="utf-8", errors="replace", check=False
    ).stdout


def parse_sentences(sentences: Sequence[str], tools: Tools) -> list[str | None]:
    """まとめて解析する。途中で止まって出力の数が合わないときは、半分に分けて解析し直す。"""
    if not sentences:
        return []
    morphemes = _run(
        [tools.jumanpp, "-D", tools.jumanpp_resources], "".join(f"{s}\n" for s in sentences)
    )
    parsed = _run([tools.knp, "-tab", "-timeout", str(tools.timeout)], morphemes)
    blocks = parsed.split(END_OF_SENTENCE)[:-1]
    if len(blocks) == len(sentences):
        return [
            block if surface(block) == sentence else None
            for block, sentence in zip(blocks, sentences, strict=True)
        ]
    if len(sentences) == 1:
        return [None]
    middle = len(sentences) // 2
    return parse_sentences(sentences[:middle], tools) + parse_sentences(sentences[middle:], tools)


def parse_shard(shard: tuple[Path, Sequence[Document]], tools: Tools) -> tuple[int, int]:
    """文の数と、解析できなかった文の数を返す。"""
    path, documents = shard
    split = [split_sentences(document) for document in documents]
    parsed = iter(
        parse_sentences([to_parser_input(s.text) for sentences in split for s in sentences], tools)
    )
    failed = 0
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as output:
        for document, sentences in zip(documents, split, strict=True):
            records = [{"start": s.start, "knp": next(parsed)} for s in sentences]
            failed += sum(record["knp"] is None for record in records)
            line = {"document_id": document.document_id, "sentences": records}
            output.write(json.dumps(line, ensure_ascii=False) + "\n")
    temporary.rename(path)
    return sum(map(len, split)), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("NTCIR_DATA_DIR", "~/dev/dataset/ntcir17")).expanduser(),
    )
    parser.add_argument("--output", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=200)
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--jumanpp", type=Path, default=OPT / "jumanpp-1.02")
    parser.add_argument("--knp", type=Path, default=OPT / "knp-4.20")
    args = parser.parse_args()

    tools = installed_tools(args.jumanpp, args.knp, args.timeout)
    output = args.output / args.collection
    output.mkdir(parents=True, exist_ok=True)
    documents = read_collection(collection_paths(args.collection, args.data)).documents
    shards = [
        (output / f"{index:05d}.jsonl.gz", documents[start : start + args.shard_size])
        for index, start in enumerate(range(0, len(documents), args.shard_size))
    ]
    remaining = [shard for shard in shards if not shard[0].exists()][: args.max_shards]
    print(
        f"文書 {len(documents):,} 件、{len(shards):,} 個のうち残り {len(remaining):,} 個",
        flush=True,
    )

    started = time.monotonic()
    sentences = failed = 0
    with Pool(args.workers) as pool:
        results = pool.imap_unordered(partial(parse_shard, tools=tools), remaining)
        for done, (count, missing) in enumerate(results, start=1):
            sentences += count
            failed += missing
            hours = (time.monotonic() - started) / 3600
            print(
                f"{done:,}/{len(remaining):,} 個、{sentences:,} 文 (解析できず {failed:,})、"
                f"{hours:.2f} 時間経過、残り約 {hours / done * (len(remaining) - done):.1f} 時間",
                flush=True,
            )


if __name__ == "__main__":
    main()
