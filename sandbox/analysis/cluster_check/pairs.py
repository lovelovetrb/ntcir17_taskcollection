"""定性分析で読む、近い文書の組を書き出す (ADR-0038)。

測り方ごとに、1 番目に近い文書までの距離の比が、同じ共分散の正規分布の距離の小さい側 1% より
小さい文書と、文書全体の 45〜55% の範囲にある文書から、無作為に `--pairs` 件ずつ選ぶ。選んだ文書と
その一番近い文書の題名と要旨を、`neighbours/pairs/layer_<層>_<測り方>.md` に書く。

    PYTHONPATH=sandbox uv run python -m analysis.cluster_check.pairs \\
        --collection ntcir2 --model cl-tohoku/bert-base-japanese-v3 --pooling mean --layers 0 1 6 12
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch import Tensor

from analysis.cluster_check.neighbours import METRICS, Metric
from analysis.cluster_check.run_neighbours import indices_file, neighbours_dir_of
from hidden_subspace.collection import COLLECTION_NAMES, collection_paths, read_collection
from hidden_subspace.corpus.documents import Document
from hidden_subspace.encoding.pooling import MEAN, POOLINGS

ORDINARY = (0.45, 0.55)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument("--model", required=True, help="モデルの識別子")
    parser.add_argument("--pooling", default=MEAN, choices=POOLINGS)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--components", type=int, help="主成分の数。省略すると全次元")
    parser.add_argument("--pairs", type=int, default=10, help="近い組とふつうの組の、それぞれの数")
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
            threshold = saved[metric]["gaussian_threshold"]
            low, high = first.quantile(torch.tensor(ORDINARY, dtype=first.dtype)).tolist()
            close = (first < threshold).nonzero().ravel()
            ordinary = ((first >= low) & (first <= high)).nonzero().ravel()
            path = directory / "pairs" / f"layer_{layer:02d}_{metric}.md"
            write_pairs(
                path,
                heading=f"{arguments.model} 層 {layer} / {metric}",
                groups=[
                    (
                        f"近い組 (比 < {threshold:.3f}、{len(close):,} 件から)",
                        choose(close, arguments.pairs, generator),
                    ),
                    (
                        f"ふつうの組 (比 {low:.3f}〜{high:.3f}、{len(ordinary):,} 件から)",
                        choose(ordinary, arguments.pairs, generator),
                    ),
                ],
                saved=saved,
                metric=metric,
                documents=documents,
            )
            print(f"書き出し {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
