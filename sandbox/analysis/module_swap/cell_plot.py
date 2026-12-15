"""品詞ごとに、反応の変わったセルを移植したモデルの層ごとの nDCG@1000 を図と表にする (ADR-0045)。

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

from analysis.module_swap.plot import GRID, TEXT
from analysis.module_swap.ratios import OUTPUT_ROOT, read_scores
from analysis.module_swap.swap import METHOD
from hidden_subspace.collection import COLLECTION_NAMES

EXPERIMENT = "layer-sweep"
PERCENTILES = ("p25", "p50", "p75")
CHOSEN = "選んだセル"
RANDOM = "ランダム"
_SUFFIXES = {CHOSEN: "", RANDOM: "_random"}
TABLE_LAYER = 24
COLORS = {CHOSEN: "#257de0", RANDOM: "#f47230"}
REFERENCE = "#9a9a9a"
GROUP_LABELS = {"case-particle": "格助詞", "conjunction": "接続詞", "proper-noun": "固有名詞"}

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


def plot_group(
    scores: GroupScores,
    raw: Mapping[int, float],
    dpr: Mapping[int, float],
    title: str,
    path: Path,
) -> None:
    """設定ごとに 1 枚ずつ横に並べ、DPR (破線) と生のモデル (点線) を同じ枠に重ねる。"""
    figure, axes = plt.subplots(1, len(PERCENTILES), figsize=(13, 4), sharey=True)
    layers = sorted(raw)
    for axis, percentile in zip(axes, PERCENTILES, strict=True):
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
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("nDCG@1000 (コサイン、標準化なし)", fontsize=9, color=TEXT)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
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
    for group, scores in groups.items():
        collection = f"NTCIR-{args.collection.removeprefix('ntcir')}"
        label = GROUP_LABELS.get(group, group)
        title = f"{collection}: {label}で反応の変わったセルを DPR から移植したモデル (ADR-0045)"
        path = output / f"{group}.png"
        plot_group(scores, raw, dpr, title, path)
        print(path)


if __name__ == "__main__":
    main()
