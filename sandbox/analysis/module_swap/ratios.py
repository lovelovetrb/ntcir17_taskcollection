"""移植したモデルが、FT の利得をどれだけ取り戻したかを求める (ADR-0039)。

生のモデル・移植したモデル・DPR の、`--experiment` で選んだ記録 (標準化ありの
layer-sweep-standardized か、標準化なしの layer-sweep) から、コサイン類似度の nDCG@1000 を読み、
部品ごとに層ごとの割合と最良の層どうしの割合を出す (ADR-0040)。分母が 0 のときの割合は null にする。
記録は `output/<collection>/<experiment>/` の `layer_ratios.jsonl`・`best_ratios.jsonl` に書き、
表を Markdown で標準出力に書く。

`--each-layer` を付けると、Attention と FFN を 1 層ずつ移植したモデル (ADR-0041) について、
移植した層ごとに最良の層どうしの割合を出す。記録は `swap_layer_best.jsonl` (移植した層ごとの
最良の層どうしの割合) と `swap_layer_ratios.jsonl` (評価した層ごとの割合) に、図は
`swap_layer.png` に書く。

    PYTHONPATH=sandbox uv run python -m analysis.module_swap.ratios --collection ntcir2 \\
        --experiment layer-sweep-standardized \\
        --model FacebookAI/xlm-roberta-large \\
        --dpr-run-name xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from analysis.module_swap.plot import plot_swap_layers
from analysis.module_swap.swap import LAYER_PARTS, METHOD, PARTS, Part, run_name
from hidden_subspace.collection import COLLECTION_NAMES
from hidden_subspace.experiment.results import Configuration
from hidden_subspace.experiment.writer import SUMMARY_FILE, results_dir
from hidden_subspace.vectors import COSINE

EXPERIMENTS = ("layer-sweep-standardized", "layer-sweep")
POOLING = "mean"
METRIC = "nDCG@1000"
OUTPUT_ROOT = Path(__file__).parent / "output"


@dataclass(frozen=True)
class LayerRatio:
    layer: int
    raw: float
    swapped: float
    dpr: float
    denominator: float
    ratio: float | None


@dataclass(frozen=True)
class BestRatio:
    raw_layer: int
    raw: float
    swapped_layer: int
    swapped: float
    dpr_layer: int
    dpr: float
    denominator: float
    ratio: float | None


def _ratio(raw: float, swapped: float, dpr: float) -> tuple[float, float | None]:
    denominator = dpr - raw
    return denominator, (swapped - raw) / denominator if denominator != 0 else None


def layer_ratios(
    raw: dict[int, float], swapped: dict[int, float], dpr: dict[int, float]
) -> list[LayerRatio]:
    rows = []
    for layer in sorted(raw):
        denominator, ratio = _ratio(raw[layer], swapped[layer], dpr[layer])
        rows.append(LayerRatio(layer, raw[layer], swapped[layer], dpr[layer], denominator, ratio))
    return rows


def best_ratio(
    raw: dict[int, float], swapped: dict[int, float], dpr: dict[int, float]
) -> BestRatio:
    raw_layer = max(raw, key=raw.__getitem__)
    swapped_layer = max(swapped, key=swapped.__getitem__)
    dpr_layer = max(dpr, key=dpr.__getitem__)
    denominator, ratio = _ratio(raw[raw_layer], swapped[swapped_layer], dpr[dpr_layer])
    return BestRatio(
        raw_layer,
        raw[raw_layer],
        swapped_layer,
        swapped[swapped_layer],
        dpr_layer,
        dpr[dpr_layer],
        denominator,
        ratio,
    )


def swap_layer_ratios(
    raw: dict[int, float], dpr: dict[int, float], swapped_by_layer: dict[int, dict[int, float]]
) -> dict[int, BestRatio]:
    """移植した層ごとの、最良の層どうしの割合。"""
    return {
        layer: best_ratio(raw, swapped, dpr) for layer, swapped in sorted(swapped_by_layer.items())
    }


def swap_layer_record(
    part: Part, swap_layer: int, ratio: LayerRatio | BestRatio
) -> dict[str, object]:
    """移植した層は `swap_layer` に書く。

    `swapped` は移植したモデルのスコア、`layer` は評価した層で、名前が重なると上書きされる。
    """
    return {"part": part, "swap_layer": swap_layer, **asdict(ratio)}


def read_scores(root: Path, model_id: str, experiment: str) -> dict[int, float]:
    """層ごとの、コサイン類似度の nDCG@1000。"""
    path = results_dir(root, model_id, POOLING, experiment) / SUMMARY_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} がありません。"
            f"先に {model_id} で run_experiment.py --experiment {experiment} を実行してください。"
        )
    scores = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        configuration = Configuration.from_record(record)
        if configuration.similarity != COSINE:
            continue
        (layer,) = configuration.layers
        scores[layer] = record["metrics"][METRIC]
    return scores


def _format(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dpr-run-name", required=True)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--each-layer", action="store_true")
    args = parser.parse_args()

    root = args.results / args.collection
    raw = read_scores(root, args.model, args.experiment)
    dpr = read_scores(root, f"dpr/{args.model}/{args.dpr_run_name}", args.experiment)
    output = OUTPUT_ROOT / args.collection / args.experiment
    output.mkdir(parents=True, exist_ok=True)
    if args.each_layer:
        report_swap_layers(root, args.model, args.dpr_run_name, args.experiment, raw, dpr, output)
        return

    layer_lines, best_lines = [], []
    best_table = [
        "| 部品 | 生 (層) | 移植 (層) | DPR (層) | 分母 | 割合 |",
        "|---|---|---|---|---|---|",
    ]
    for part in PARTS:
        swapped_id = f"{METHOD}/{args.model}/{run_name(part, args.dpr_run_name)}"
        swapped = read_scores(root, swapped_id, args.experiment)
        rows = layer_ratios(raw, swapped, dpr)
        layer_lines += [json.dumps({"part": part, **asdict(row)}) for row in rows]
        best = best_ratio(raw, swapped, dpr)
        best_lines.append(json.dumps({"part": part, **asdict(best)}))
        best_table.append(
            f"| {part} | {best.raw:.4f} ({best.raw_layer}) | {best.swapped:.4f} "
            f"({best.swapped_layer}) | {best.dpr:.4f} ({best.dpr_layer}) | "
            f"{best.denominator:.4f} | {_format(best.ratio)} |"
        )
        print(f"## {part}: 層ごと\n")
        print("| 層 | 生 | 移植 | DPR | 分母 | 割合 |\n|---|---|---|---|---|---|")
        for row in rows:
            print(
                f"| {row.layer} | {row.raw:.4f} | {row.swapped:.4f} | {row.dpr:.4f} | "
                f"{row.denominator:.4f} | {_format(row.ratio)} |"
            )
        print()
    print("## 最良の層どうし\n")
    print("\n".join(best_table))

    (output / "layer_ratios.jsonl").write_text("\n".join(layer_lines) + "\n", encoding="utf-8")
    (output / "best_ratios.jsonl").write_text("\n".join(best_lines) + "\n", encoding="utf-8")


def report_swap_layers(
    root: Path,
    model: str,
    dpr_run_name: str,
    experiment: str,
    raw: dict[int, float],
    dpr: dict[int, float],
    output: Path,
) -> None:
    """層の数は、生のモデルの記録にある最後の層から決める (層 0 は埋め込み)。"""
    swapped_layers = range(1, max(raw) + 1)
    best_by_part: dict[Part, dict[int, BestRatio]] = {}
    best_lines, layer_lines = [], []
    for part in LAYER_PARTS:
        swapped_by_layer = {
            layer: read_scores(
                root, f"{METHOD}/{model}/{run_name(part, dpr_run_name, layer)}", experiment
            )
            for layer in swapped_layers
        }
        best_by_part[part] = swap_layer_ratios(raw, dpr, swapped_by_layer)
        for layer, best in best_by_part[part].items():
            best_lines.append(json.dumps(swap_layer_record(part, layer, best)))
            layer_lines += [
                json.dumps(swap_layer_record(part, layer, row))
                for row in layer_ratios(raw, swapped_by_layer[layer], dpr)
            ]

    print("| 移植した層 | " + " | ".join(f"{part} 割合 (最良の層)" for part in LAYER_PARTS) + " |")
    print("|---|" + "---|" * len(LAYER_PARTS))
    for layer in swapped_layers:
        bests = [best_by_part[part][layer] for part in LAYER_PARTS]
        cells = [f"{_format(best.ratio)} ({best.swapped_layer})" for best in bests]
        print(f"| {layer} | " + " | ".join(cells) + " |")

    (output / "swap_layer_best.jsonl").write_text("\n".join(best_lines) + "\n", encoding="utf-8")
    (output / "swap_layer_ratios.jsonl").write_text("\n".join(layer_lines) + "\n", encoding="utf-8")
    figure = output / "swap_layer.png"
    plot_swap_layers(
        {
            part: {layer: best.ratio for layer, best in bests.items()}
            for part, bests in best_by_part.items()
        },
        f"{experiment}: 1 層ずつ移植したときに取り戻せた割合 (最良の層どうし)",
        figure,
    )
    print(f"\n図 {figure}")


if __name__ == "__main__":
    main()
