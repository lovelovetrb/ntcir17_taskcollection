"""品詞ごとに、反応の変わったセルを移植したモデルの層ごとの nDCG@1000 と、移植したセルを図にし、
24 層目の表を書く (ADR-0045)。

    PYTHONPATH=sandbox uv run python -m analysis.module_swap.cell_plot --collection ntcir2 \
        --model FacebookAI/xlm-roberta-large \
        --dpr-run-name xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42 \
        --group case-particle conjunction proper-noun
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from transformers import AutoConfig

from analysis.module_response.make_configs import CONFIGS
from analysis.module_response.summary import draw_cell_map
from analysis.module_swap.cells import check_cells, load_config
from analysis.module_swap.plot import GRID, TEXT
from analysis.module_swap.ratios import OUTPUT_ROOT, read_scores
from analysis.module_swap.swap import METHOD
from hidden_subspace.collection import COLLECTION_NAMES

EXPERIMENT = "layer-sweep"
PERCENTILES = ("p25", "p50", "p75")
CHOSEN = "選んだセル"
RANDOM = "ランダム"
_SUFFIXES = {CHOSEN: "", RANDOM: "_random-s0"}
TABLE_LAYER = 24
COLORS = {CHOSEN: "#257de0", RANDOM: "#f47230"}
REFERENCE = "#9a9a9a"
GROUP_LABELS = {"case-particle": "格助詞", "conjunction": "接続詞", "proper-noun": "固有名詞"}
UNSELECTED = "#f2f2f2"

GroupScores = dict[tuple[str, str], dict[int, float]]


def read_group(root: Path, model: str, group: str) -> GroupScores:
    """(設定, 選んだセルかランダムか) ごとの、層ごとのスコア。"""
    return {
        (percentile, kind): read_scores(
            root, f"{METHOD}/{model}/{group}_{percentile}{suffix}", EXPERIMENT
        )
        for percentile in PERCENTILES
        for kind, suffix in _SUFFIXES.items()
    }


def layer_table(
    groups: Mapping[str, GroupScores],
    raw: Mapping[int, float],
    dpr: Mapping[int, float],
    layer: int = TABLE_LAYER,
) -> str:
    """品詞は渡した順に並べる。"""
    lines = [f"| 品詞 | 設定 | {CHOSEN} | {RANDOM} |", "|---|---|---|---|"]
    for group, scores in groups.items():
        for percentile in PERCENTILES:
            chosen = scores[(percentile, CHOSEN)][layer]
            random = scores[(percentile, RANDOM)][layer]
            lines.append(f"| {group} | {percentile} | {chosen:.4f} | {random:.4f} |")
    lines += ["", f"生: {raw[layer]:.4f} / DPR: {dpr[layer]:.4f}"]
    return "\n".join(lines)


def cell_grid(path: Path, *, layers: int, heads: int) -> np.ndarray:
    """設定ファイルのセルを 1 にした [層, セル]。列は H1〜H<heads> と FFN。"""
    cells = load_config(path)[1]
    check_cells(cells, layers=layers, heads=heads)
    grid = np.zeros((layers, heads + 1))
    for cell in cells:
        if cell.module == "ffn":
            grid[cell.layer - 1, heads] = 1
        else:
            assert cell.head is not None
            grid[cell.layer - 1, cell.head - 1] = 1
    return grid


def read_grids(
    configs: Path, group: str, *, layers: int, heads: int
) -> dict[tuple[str, str], np.ndarray]:
    return {
        (percentile, kind): cell_grid(
            configs / f"{group}_{percentile}{suffix}.yaml", layers=layers, heads=heads
        )
        for percentile in PERCENTILES
        for kind, suffix in _SUFFIXES.items()
    }


def plot_group(
    scores: GroupScores,
    grids: Mapping[tuple[str, str], np.ndarray],
    raw: Mapping[int, float],
    dpr: Mapping[int, float],
    title: str,
    path: Path,
) -> None:
    """1 段目は設定ごとの層ごとのスコアで、DPR (破線) と生のモデル (点線) を重ねる。
    2 段目は選んだセル、3 段目はランダムに選んだセルを、差分のヒートマップと同じ並びで塗る。
    """
    figure, axes = plt.subplots(
        3, len(PERCENTILES), figsize=(13, 15), gridspec_kw={"height_ratios": [1, 1.6, 1.6]}
    )
    layers = sorted(raw)
    for column, percentile in enumerate(PERCENTILES):
        axis = axes[0, column]
        for label, reference, style in (("DPR", dpr, "--"), ("生", raw, ":")):
            axis.plot(
                layers,
                [reference[layer] for layer in layers],
                color=REFERENCE,
                linewidth=1.5,
                linestyle=style,
            )
            axis.annotate(
                label,
                (layers[-1], reference[layers[-1]]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        for kind, color in COLORS.items():
            by_layer = scores[(percentile, kind)]
            axis.plot(
                layers,
                [by_layer[layer] for layer in layers],
                color=color,
                linewidth=2,
                marker="o",
                markersize=3,
                label=kind,
            )
        axis.set_title(percentile, fontsize=10, color=TEXT)
        axis.set_xlabel("評価した層", fontsize=9, color=TEXT)
        axis.set_xticks(range(0, layers[-1] + 1, 4))
        axis.tick_params(colors=TEXT, labelsize=8)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        if column:
            axis.sharey(axes[0, 0])
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

        for row, kind in ((1, CHOSEN), (2, RANDOM)):
            grid = grids[(percentile, kind)]
            axis = axes[row, column]
            draw_cell_map(
                axis, grid, cmap=ListedColormap([UNSELECTED, COLORS[kind]]), vmin=0, vmax=1
            )
            heads, ffns = int(grid[:, :-1].sum()), int(grid[:, -1].sum())
            axis.set_title(f"{percentile} {kind}: ヘッド {heads}・FFN {ffns}", fontsize=10)
    # sharey は共有先の p25 の範囲を写すだけなので、共有した全系列から範囲を取り直す
    axes[0, 0].autoscale_view(scalex=False)
    axes[0, 0].set_ylabel("nDCG@1000 (コサイン、標準化なし)", fontsize=9, color=TEXT)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(title, fontsize=11, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dpr-run-name", required=True)
    parser.add_argument("--group", required=True, nargs="+")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--configs", type=Path, default=CONFIGS)
    args = parser.parse_args()

    root = args.results / args.collection
    raw = read_scores(root, args.model, EXPERIMENT)
    dpr = read_scores(root, f"dpr/{args.model}/{args.dpr_run_name}", EXPERIMENT)
    groups = {group: read_group(root, args.model, group) for group in args.group}

    table = layer_table(groups, raw, dpr)
    print(f"## {TABLE_LAYER} 層目の nDCG@1000 (コサイン、標準化なし)\n\n{table}")
    output = OUTPUT_ROOT / args.collection / "cell-swap"
    output.mkdir(parents=True, exist_ok=True)
    (output / "layer24.md").write_text(table + "\n", encoding="utf-8")
    model_config = AutoConfig.from_pretrained(args.model)
    for group, scores in groups.items():
        grids = read_grids(
            args.configs,
            group,
            layers=model_config.num_hidden_layers,
            heads=model_config.num_attention_heads,
        )
        collection = f"NTCIR-{args.collection.removeprefix('ntcir')}"
        label = GROUP_LABELS.get(group, group)
        title = f"{collection}: {label}で反応の変わったセルを DPR から移植したモデル (ADR-0045)"
        path = output / f"{group}.png"
        plot_group(scores, grids, raw, dpr, title, path)
        print(path)


if __name__ == "__main__":
    main()
