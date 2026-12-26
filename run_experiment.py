#!/usr/bin/env python3
"""指定した実験を回し、結果を書き出す。

エンコード済みのキャッシュがなければ作る。全 332,918 件のエンコードには 20 分
以上かかるが、2 回目以降は保存したものを読む。`--no-cache` を付けると保存しない。
`--experiment` に複数の実験を並べると、1 回のエンコードの結果を共有して順に回す
(ADR-0041)。

`--query` に複数のクエリを並べると、文書のエンコード 1 回の結果を共有して順に評価し、別々に
書き出す。`--replacements` を付けると、文書の一部をその内容で置き換えてから検索する。題名以外の
クエリや置き換えを使った記録は、実験の名前の後ろにそれぞれの名前が付く
(`layer-sweep-description-case_particle-all` など、ADR-0047)。

キャッシュは `cache/<collection>/<model_id>/<pooling>/`、記録は
`results/<collection>/<model_id>/<pooling>/<experiment>/` に置く (ADR-0026、ADR-0035)。

使い方:
    python run_experiment.py --collection ntcir1 --experiment layer-sweep
    python run_experiment.py --collection ntcir2 --experiment layer-sweep \
        --model cl-nagoya/unsup-simcse-ja-base --pooling cls
    python run_experiment.py --collection ntcir2 \
        --experiment layer-sweep layer-sweep-standardized --no-cache
    python run_experiment.py --collection ntcir2 --experiment layer-sweep --no-cache \
        --query title description \
        --replacements cache/word-swap/ntcir2/case_particle-all.jsonl
"""

from __future__ import annotations

import argparse
import os
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import torch

from hidden_subspace.collection import (
    COLLECTION_NAMES,
    Collection,
    collection_paths,
    read_collection,
)
from hidden_subspace.corpus.replacements import apply_replacements, read_replacements
from hidden_subspace.corpus.text import QUERY_FIELDS, TITLE, QueryField, document_text, query_text
from hidden_subspace.encoding.cache import cache_dir, encode_or_load
from hidden_subspace.encoding.encoder import Encoder
from hidden_subspace.encoding.pooling import MEAN, POOLINGS, Pooling
from hidden_subspace.evaluation import CUTOFFS, Relevance, align_relevance
from hidden_subspace.experiment.plans import build_plans, plan_names, recorded_name
from hidden_subspace.experiment.results import Configuration, ConfigurationResult
from hidden_subspace.experiment.runner import run_experiment
from hidden_subspace.experiment.writer import write_results
from hidden_subspace.states import HiddenStates

DEFAULT_MODEL = "cl-tohoku/bert-base-japanese-v3"
REPORTED = ("nDCG@10", "nDCG@1000", "Recall@1000")
PRIMARY = "nDCG@1000"
LABEL_WIDTH = 60
FULL_REPORT_LIMIT = 50
"""これを超える構成数のときは、主指標の上位だけを表にする。"""
TOP_REPORTED = 20


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument("--experiment", required=True, nargs="+", choices=plan_names())
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace のモデル識別子")
    parser.add_argument("--pooling", default=MEAN, choices=POOLINGS)
    parser.add_argument(
        "--query", nargs="+", default=[TITLE], choices=QUERY_FIELDS, help="クエリに使う項目"
    )
    parser.add_argument(
        "--replacements", type=Path, help="文書の置き換えを書いた JSON Lines のファイル"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("NTCIR_DATA_DIR", "~/dev/dataset/ntcir17")).expanduser(),
        help="NTCIR の配布物を置いたディレクトリ",
    )
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="エンコードした隠れ状態を保存しない。保存済みのキャッシュがあれば読む",
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def encoded(
    model_id: str,
    pooling: Pooling,
    cache_root: Path,
    kind: str,
    texts: Sequence[str],
    ids: Sequence[str],
    *,
    save: bool,
) -> HiddenStates:
    path = cache_dir(cache_root, model_id, pooling) / f"{kind}.pt"

    def build() -> HiddenStates:
        print(f"  {kind}: {len(texts):,} 件をエンコード")
        started = time.perf_counter()
        states = Encoder(model_id, pooling).encode(texts, ids)
        print(f"  {kind}: {time.perf_counter() - started:.0f} 秒")
        return states

    return encode_or_load(path, build, save=save)


def document_texts(collection: Collection, replacements: Path | None) -> list[str]:
    texts = [document_text(d) for d in collection.documents]
    if replacements is None:
        return texts
    replaced = read_replacements(replacements)
    unknown = replaced.keys() - {d.document_id for d in collection.documents}
    if unknown:
        raise ValueError(
            f"{replacements} に、文書集合にない文書が {len(unknown):,} 件あります。"
            "置き換えを作ったときと同じ文書集合を指定してください。"
        )
    words = sum(map(len, replaced.values()))
    print(
        f"{replacements.stem}: 文書 {len(replaced):,} 件 ({len(replaced) / len(texts):.1%}) の "
        f"{words:,} か所を置き換え"
    )
    return [
        apply_replacements(text, replaced.get(d.document_id, ()))
        for d, text in zip(collection.documents, texts, strict=True)
    ]


def prepare_documents(
    collection: Collection,
    model_id: str,
    pooling: Pooling,
    cache_root: Path,
    device: str,
    *,
    replacements: Path | None,
    save: bool,
) -> HiddenStates:
    return encoded(
        model_id,
        pooling,
        cache_root,
        "documents" if replacements is None else f"documents-{replacements.stem}",
        document_texts(collection, replacements),
        [d.document_id for d in collection.documents],
        save=save,
    ).to(device)


def prepare_queries(
    collection: Collection,
    model_id: str,
    pooling: Pooling,
    cache_root: Path,
    device: str,
    documents: HiddenStates,
    *,
    field: QueryField,
    save: bool,
) -> tuple[HiddenStates, Relevance]:
    queries = encoded(
        model_id,
        pooling,
        cache_root,
        "queries" if field == TITLE else f"queries-{field}",
        [query_text(t, field) for t in collection.topics],
        [t.topic_id for t in collection.topics],
        save=save,
    ).to(device)
    relevance = align_relevance(collection.qrels, queries.item_ids, documents.item_ids).to(device)
    return queries, relevance


def configuration_label(configuration: Configuration) -> str:
    """構成を 1 行のラベルにする。

    層と次元の両方を書く。層だけを書くと、層を固定して次元を変える実験で
    すべての行が同じラベルになる。
    """
    layers = "-".join(str(layer) for layer in configuration.layers)
    choice = configuration.dimensions
    parameters = "".join(f" {name}={value}" for name, value in choice.parameters.items())
    return f"層 {layers} / 次元 {choice.kind}{parameters} / {configuration.similarity}"


def padded(text: str, width: int) -> str:
    """右に空白を詰める。全角は 2 桁と数える。

    書式指定の桁数は文字数で数えるため、全角を含むラベルはそのままでは桁が
    ずれる。
    """
    columns = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(width - columns, 0)


def report(results: Sequence[ConfigurationResult]) -> None:
    """構成ごとの指標を表にする。

    構成が多いときは主指標の上位だけを出す。8,000 を超える行を端末に流しても
    読めない。記録はファイルが正であり、この表は目視の便宜である (ADR-0019)。
    """
    shown = results
    print()
    if len(results) > FULL_REPORT_LIMIT:
        shown = sorted(results, key=lambda r: r.metrics[PRIMARY], reverse=True)[:TOP_REPORTED]
        print(f"{len(results):,} 構成のうち {PRIMARY} の上位 {len(shown)} 件")

    header = padded("構成", LABEL_WIDTH) + " " + " ".join(f"{name:>12}" for name in REPORTED)
    print(header)
    for result in shown:
        scores = " ".join(f"{result.metrics[name]:>12.4f}" for name in REPORTED)
        print(f"{padded(configuration_label(result.configuration), LABEL_WIDTH)} {scores}")

    for result in results:
        if result.zero_norm_queries or result.zero_norm_documents:
            print(
                f"向きを持たないベクトル: クエリ {result.zero_norm_queries} 件 / "
                f"文書 {result.zero_norm_documents} 件 "
                f"({configuration_label(result.configuration)})"
            )


def main() -> int:
    arguments = parse_arguments()
    print(
        f"コレクション {arguments.collection} / 実験 {' '.join(arguments.experiment)} / "
        f"モデル {arguments.model} / プーリング {arguments.pooling}"
    )

    collection = read_collection(collection_paths(arguments.collection, arguments.data))
    print(
        f"文書 {len(collection.documents):,} / トピック {len(collection.topics)} / "
        f"判定 {sum(len(v) for v in collection.qrels.values()):,}"
    )

    cache_root = arguments.cache / arguments.collection
    documents = prepare_documents(
        collection,
        arguments.model,
        arguments.pooling,
        cache_root,
        arguments.device,
        replacements=arguments.replacements,
        save=not arguments.no_cache,
    )
    changes = arguments.replacements.stem if arguments.replacements else None

    for field in dict.fromkeys(arguments.query):
        queries, relevance = prepare_queries(
            collection,
            arguments.model,
            arguments.pooling,
            cache_root,
            arguments.device,
            documents,
            field=field,
            save=not arguments.no_cache,
        )
        for experiment in dict.fromkeys(arguments.experiment):
            plans = build_plans(experiment, documents.layer_indices, documents.dimension_indices)
            name = recorded_name(experiment, field, changes)
            print(f"\n{name}: {len(plans)} 構成を評価 ({arguments.device})")
            started = time.perf_counter()
            results = run_experiment(
                experiment=name,
                model_id=arguments.model,
                documents=documents,
                queries=queries,
                relevance=relevance,
                plans=plans,
                ks=CUTOFFS,
            )
            print(f"  {time.perf_counter() - started:.1f} 秒")

            written = write_results(
                arguments.results / arguments.collection, results, pooling=arguments.pooling
            )
            print(f"\n書き出し {written}")
            report(results.configurations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
