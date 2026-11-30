"""定性分析で読む、近い文書の組を書き出す (ADR-0038)。

測り方ごとに、1 番目に近い文書までの距離の比を `RANGES` の範囲に分け、各範囲から無作為に
`--pairs` 件ずつ選び、範囲の小さい順に並べる。比の小さい順の上位は ID が違うだけのほぼ同じ文書に
偏るため、範囲ごとに取って、近さによって組の中身がどう変わるかを読めるようにする。選んだ文書と
その一番近い文書の題名と要旨を、`neighbours/pairs/layer_<層>_<測り方>.md` に書く。

    PYTHONPATH=sandbox uv run python -m analysis.cluster_check.pairs \\
        --collection ntcir2 --model cl-tohoku/bert-base-japanese-v3 --pooling mean --layers 0 1 6 12
"""

from __future__ import annotations

import argparse
import os
from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor

from analysis.cluster_check.neighbours import METRICS, Metric
from analysis.cluster_check.run_neighbours import indices_file, neighbours_dir_of
from hidden_subspace.collection import COLLECTION_NAMES, collection_paths, read_collection
from hidden_subspace.corpus.documents import Document
from hidden_subspace.encoding.pooling import MEAN, POOLINGS

RANGES = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, float("inf"))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument("--model", required=True, help="モデルの識別子")
    parser.add_argument("--pooling", default=MEAN, choices=POOLINGS)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--components", type=int, help="主成分の数。省略すると全次元")
    parser.add_argument("--pairs", type=int, default=3, help="比の範囲ごとの組の数")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("NTCIR_DATA_DIR", "~/dev/dataset/ntcir17")).expanduser(),
        help="NTCIR の配布物を置いたディレクトリ",
    )
    return parser.parse_args()


def choose(candidates: Tensor, count: int, generator: torch.Generator) -> list[int]:
    order = torch.randperm(len(candidates), generator=generator)[:count]
    return sorted(candidates[order].tolist())


def describe(document: Document) -> str:
    return f"**{document.document_id}** {document.title}\n\n> {document.abstract}\n"


def write_pairs(
    path: Path,
    *,
    heading: str,
    groups: list[tuple[str, list[int]]],
    saved: dict,
    metric: Metric,
    documents: dict[str, Document],
) -> None:
    lines = [f"# {heading}", ""]
    for name, positions in groups:
        lines += [f"## {name}", ""]
        for number, position in enumerate(positions, start=1):
            ratio = float(saved[metric]["first"][position])
            query = documents[saved["chosen_ids"][position]]
            neighbour = documents[saved[metric]["first_ids"][position]]
            lines += [
                f"### {number}. 比 {ratio:.3f}",
                "",
                describe(query),
                describe(neighbour),
            ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    arguments = parse_arguments()
    directory = neighbours_dir_of(
        arguments.collection, arguments.model, arguments.pooling, arguments.components
    )
    collection = read_collection(collection_paths(arguments.collection, arguments.data))
    documents = {document.document_id: document for document in collection.documents}
    for layer in arguments.layers:
        saved = torch.load(indices_file(directory, layer))
        for metric in METRICS:
            first = saved[metric]["first"]
            generator = torch.Generator().manual_seed(arguments.seed)
            groups = []
            for low, high in pairwise(RANGES):
                candidates = ((first >= low) & (first < high)).nonzero().ravel()
                chosen = choose(candidates, arguments.pairs, generator)
                chosen.sort(key=lambda position: float(first[position]))
                upper = "" if high == float("inf") else f"{high}"
                groups.append((f"比 {low}〜{upper} ({len(candidates):,} 件から)", chosen))
            path = directory / "pairs" / f"layer_{layer:02d}_{metric}.md"
            write_pairs(
                path,
                heading=f"{arguments.model} 層 {layer} / {metric}",
                groups=groups,
                saved=saved,
                metric=metric,
                documents=documents,
            )
            print(f"書き出し {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
