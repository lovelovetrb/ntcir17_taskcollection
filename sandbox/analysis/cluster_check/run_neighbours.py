"""層ごとに、文書の近傍の近さを乱数データと比べる (ADR-0038)。

層ごとに文書を z スコアに直し、無作為に選んだ文書について、全件から近い順に `--neighbours` 件を
探す。コサイン類似度 (長さを 1 にそろえたユークリッド距離) とユークリッド距離の両方で測る。
比べる相手は、文書と同じ共分散の正規分布と、測り方ごとに文書の実効的な次元 (TwoNN) に合わせた
標準正規分布で、どちらも `--repeats` 回作り直す。コサイン類似度では、長さをそろえると次元が 1 つ
減るため、実効的な次元より 1 次元多く作る。

記録は `output/<collection>/<model_id>/<pooling>/neighbours/layer_<層>.jsonl` に、選んだ文書の
近傍の番号と文書の識別子は `layer_<層>_indices.pt` に書く。主成分に射影したときは
`components_<数>/neighbours/` に書く。

    CUDA_VISIBLE_DEVICES=<番号> PYTHONPATH=sandbox \\
        uv run python -m analysis.cluster_check.run_neighbours \\
        --collection ntcir2 --model cl-tohoku/bert-base-japanese-v3 --pooling mean
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from analysis.cluster_check.components import fit_principal_axes
from analysis.cluster_check.neighbours import (
    COSINE,
    METRICS,
    Metric,
    median_distances,
    mutual_rate,
    nearest_neighbours,
    two_nn,
    unit_length,
)
from analysis.cluster_check.null import CHUNK, gaussian_like
from analysis.cluster_check.records import (
    DOCUMENTS,
    GAUSSIAN,
    INTRINSIC,
    QUANTILES,
    NeighbourRecord,
    NeighbourSource,
    write_layer,
)
from analysis.cluster_check.run import CACHE_ROOT, output_dir_of, reduced
from hidden_subspace.collection import COLLECTION_NAMES
from hidden_subspace.encoding.cache import cache_dir, load_cache
from hidden_subspace.encoding.pooling import MEAN, POOLINGS
from hidden_subspace.standardization import fit_standardization


@dataclass(frozen=True)
class Measurement:
    """1 つのデータ・測り方で、選んだ点について求めた値。

    比はどれも、全点までの距離の中央値で割ったもの。
    """

    source: NeighbourSource
    repeat: int | None
    metric: Metric
    dimensions: int
    first: Tensor
    tenth: Tensor
    indices: Tensor
    mutual: float
    two_nn: float


def neighbours_dir_of(
    collection: str, model_id: str, pooling: str, components: int | None = None
) -> Path:
    return output_dir_of(collection, model_id, pooling, components) / "neighbours"


def indices_file(directory: Path, layer: int) -> Path:
    return directory / f"layer_{layer:02d}_indices.pt"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument("--model", required=True, help="モデルの識別子")
    parser.add_argument("--pooling", default=MEAN, choices=POOLINGS)
    parser.add_argument("--layers", type=int, nargs="*", help="省略すると全層")
    parser.add_argument(
        "--components", type=int, nargs="*", help="射影する主成分の数。省略すると全次元"
    )
    parser.add_argument("--sample", type=int, default=20_000, help="近傍を探す文書の数")
    parser.add_argument("--neighbours", type=int, default=10, help="探す近傍の数")
    parser.add_argument("--repeats", type=int, default=5, help="乱数データを作り直す回数")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def measure(
    data: Tensor,
    *,
    chosen: Tensor,
    metric: Metric,
    count: int,
    source: NeighbourSource,
    repeat: int | None,
) -> Measurement:
    space = unit_length(data) if metric == COSINE else data
    gpu = data.device.type == "cuda"
    found = nearest_neighbours(space, chosen, count=count, gpu=gpu)
    medians = median_distances(space, chosen).cpu()
    neighbour_ids = torch.unique(found.indices)
    around = nearest_neighbours(space, neighbour_ids, count=count, gpu=gpu)
    measurement = Measurement(
        source=source,
        repeat=repeat,
        metric=metric,
        dimensions=data.shape[1],
        first=found.distances[:, 0].double() / medians,
        tenth=found.distances[:, -1].double() / medians,
        indices=found.indices,
        mutual=mutual_rate(chosen.cpu(), found.indices, neighbour_ids, around.indices),
        two_nn=two_nn(found.distances[:, 0], found.distances[:, 1]),
    )
    print(
        f"  {metric} / {source} {repeat} / {measurement.dimensions} 次元: "
        f"1 番目の比の中央値 {measurement.first.median().item():.3f}  "
        f"互いに近い割合 {measurement.mutual:.3f}  TwoNN {measurement.two_nn:.1f}",
        flush=True,
    )
    return measurement


def standard_normal(count: int, dimensions: int, *, generator: torch.Generator) -> Tensor:
    sampled = torch.empty(count, dimensions, dtype=torch.float32, device=generator.device)
    for start in range(0, count, CHUNK):
        rows = min(CHUNK, count - start)
        sampled[start : start + rows] = torch.randn(
            rows, dimensions, generator=generator, device=generator.device
        )
    return sampled


def intrinsic_dimensions(metric: Metric, estimate: float) -> int:
    """長さを 1 にそろえると次元が 1 つ減るので、コサイン類似度では 1 次元多く作る。"""
    rounded = max(round(estimate), 1)
    return rounded + 1 if metric == COSINE else rounded


def gaussian_thresholds(measurements: list[Measurement]) -> dict[Metric, float]:
    """1 番目の比の距離の小さい側 1% を、測り方ごとに、同じ共分散の正規分布の全回を合わせて
    求める。"""
    return {
        metric: torch.cat(
            [m.first for m in measurements if m.metric == metric and m.source == GAUSSIAN]
        )
        .quantile(QUANTILES[0])
        .item()
        for metric in METRICS
    }


def records_of(
    arguments: argparse.Namespace,
    layer: int,
    components: int | None,
    measurements: list[Measurement],
    thresholds: dict[Metric, float],
) -> list[NeighbourRecord]:
    quantiles = torch.tensor(QUANTILES, dtype=torch.float64)
    return [
        NeighbourRecord(
            collection=arguments.collection,
            model_id=arguments.model,
            pooling=arguments.pooling,
            layer=layer,
            metric=m.metric,
            source=m.source,
            repeat=m.repeat,
            components=components,
            dimensions=m.dimensions,
            sample_size=len(m.first),
            neighbours=arguments.neighbours,
            seed=arguments.seed,
            quantiles=list(QUANTILES),
            first=m.first.quantile(quantiles).tolist(),
            tenth=m.tenth.quantile(quantiles).tolist(),
            below_gaussian=float((m.first < thresholds[m.metric]).double().mean().item()),
            mutual=m.mutual,
            two_nn=m.two_nn,
        )
        for m in measurements
    ]


def save_indices(
    path: Path,
    chosen: Tensor,
    item_ids: tuple[str, ...],
    measurements: list[Measurement],
    thresholds: dict[Metric, float],
) -> None:
    """層の間の重なりと定性分析のために、文書の近傍の番号と、1 番目の近傍の比と識別子を残す。"""
    saved: dict[str, object] = {
        "chosen": chosen.cpu(),
        "chosen_ids": [item_ids[i] for i in chosen.tolist()],
    }
    for m in measurements:
        if m.source == DOCUMENTS:
            saved[m.metric] = {
                "indices": m.indices,
                "first": m.first,
                "first_ids": [item_ids[i] for i in m.indices[:, 0].tolist()],
                "gaussian_threshold": thresholds[m.metric],
            }
    torch.save(saved, path)


def main() -> int:
    arguments = parse_arguments()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(arguments.device)
    path = cache_dir(CACHE_ROOT / arguments.collection, arguments.model, arguments.pooling)
    print(f"読み込み {path / 'documents.pt'}")
    documents = load_cache(path / "documents.pt").to(device)
    standardization = fit_standardization(documents)
    layers = arguments.layers or list(documents.layer_indices)
    count = documents.item_count
    chosen = torch.randperm(count, generator=torch.Generator().manual_seed(arguments.seed))
    chosen = chosen[: arguments.sample].sort().values
    spaces: list[int | None] = list(arguments.components or [None])
    print(
        f"文書 {count:,} 件 / 層 {layers} / 主成分 {spaces} / 選ぶ文書 {len(chosen):,} 件 / "
        f"近傍 {arguments.neighbours} 件"
    )

    for layer in layers:
        started = time.perf_counter()
        values = standardization.apply(documents.select_layers([layer])).values[:, 0, :]
        axes = fit_principal_axes(values) if arguments.components else None
        settings = {"chosen": chosen, "count": arguments.neighbours}

        measurements: dict[int | None, list[Measurement]] = {
            kept: [
                measure(
                    reduced(axes, values, kept),
                    metric=metric,
                    source=DOCUMENTS,
                    repeat=None,
                    **settings,
                )
                for metric in METRICS
            ]
            for kept in spaces
        }
        for repeat in range(arguments.repeats):
            generator = torch.Generator(device=device).manual_seed(arguments.seed + 1 + repeat)
            sampled = gaussian_like(values, count, generator=generator)
            for kept in spaces:
                measurements[kept] += [
                    measure(
                        reduced(axes, sampled, kept),
                        metric=metric,
                        source=GAUSSIAN,
                        repeat=repeat,
                        **settings,
                    )
                    for metric in METRICS
                ]
            del sampled
        for kept in spaces:
            for documents_measurement in measurements[kept][: len(METRICS)]:
                metric = documents_measurement.metric
                dimensions = intrinsic_dimensions(metric, documents_measurement.two_nn)
                for repeat in range(arguments.repeats):
                    generator = torch.Generator(device=device).manual_seed(
                        arguments.seed + 101 + repeat
                    )
                    sampled = standard_normal(count, dimensions, generator=generator)
                    measurements[kept].append(
                        measure(sampled, metric=metric, source=INTRINSIC, repeat=repeat, **settings)
                    )

            output = neighbours_dir_of(
                arguments.collection, arguments.model, arguments.pooling, kept
            )
            thresholds = gaussian_thresholds(measurements[kept])
            records = records_of(arguments, layer, kept, measurements[kept], thresholds)
            written = write_layer(output, layer, records)
            save_indices(
                indices_file(output, layer),
                chosen,
                documents.item_ids,
                measurements[kept],
                thresholds,
            )
            print(f"層 {layer} / 主成分 {kept}: → {written}")
        print(f"層 {layer}: {time.perf_counter() - started:.0f} 秒", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
