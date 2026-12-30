"""壊した文書での検索性能と、壊していない DPR からの変化を、表と図にする (ADR-0047)。

`output/<collection>/` に `scores.md` と `drops.png` を書く。まだ回していない条件は、表で「—」とし、
図では空ける。

    PYTHONPATH=sandbox uv run python -m analysis.broken_documents.results --collection ntcir2
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from analysis.broken_documents import replace, swap
from analysis.module_response.measure import DPR_RUN_NAME
from analysis.module_swap.plot import GRID, TEXT
from analysis.module_swap.ratios import POOLING, read_scores
from hidden_subspace.collection import COLLECTION_NAMES, collection_paths, read_collection
from hidden_subspace.corpus.text import QUERY_FIELDS, QueryField
from hidden_subspace.experiment.plans import recorded_name
from hidden_subspace.experiment.writer import SUMMARY_FILE, results_dir

EXPERIMENT = "layer-sweep"
LAYER = 24
OUTPUT = Path(__file__).parent / "output"
CONDITION_LABELS = {"one": "1 か所", "all": "すべて", "pair": "1 ペア"}
COLORS = {"one": "#257de0", "all": "#f47230", "pair": "#257de0"}
MISSING = "—"

Scores = Mapping[QueryField, float | None]


@dataclass(frozen=True)
class Condition:
    operation: str
    kind: str
    replacements: Path


@dataclass(frozen=True)
class Broken:
    """share は壊した文書の割合、words は壊した文書 1 件あたりの語数。"""

    condition: Condition
    share: float
    words: float
    scores: Scores


def conditions(collection: str) -> list[Condition]:
    words = [
        Condition(operation, kind, replace.OUTPUT / collection / f"{name}-{kind}.jsonl")
        for operation, name in replace.FILE_NAMES.items()
        for kind in replace.LIMITS
    ]
    pairs = [
        Condition(operation, "pair", swap.OUTPUT / collection / f"{name}.jsonl")
        for operation, name in swap.FILE_NAMES.items()
    ]
    return words + pairs


def count_words(replacements: Path) -> list[int]:
    """壊した文書ごとの、壊した語の数。"""
    with replacements.open(encoding="utf-8") as lines:
        return [len(json.loads(line)["replacements"]) for line in lines]


def read_layer(root: Path, model: str, replacements: str | None) -> Scores:
    """クエリの項目ごとの `LAYER` 層目のスコア。記録がなければ None。"""
    scores: dict[QueryField, float | None] = {}
    for field in QUERY_FIELDS:
        name = recorded_name(EXPERIMENT, field, replacements)
        recorded = (results_dir(root, model, POOLING, name) / SUMMARY_FILE).is_file()
        scores[field] = read_scores(root, model, name)[LAYER] if recorded else None
    return scores


def table(rows: Sequence[Broken], intact: Scores) -> str:
    header = [f"{f.upper()} | 変化" for f in QUERY_FIELDS]
    lines = [
        f"| 壊したもの | 条件 | 壊した文書 | 1 文書あたりの語数 | {' | '.join(header)} |",
        "|---" * (4 + 2 * len(QUERY_FIELDS)) + "|",
    ]
    base = " | ".join(f"{_number(intact[f])} | {MISSING}" for f in QUERY_FIELDS)
    lines.append(f"| なし | {MISSING} | {MISSING} | {MISSING} | {base} |")
    for row in rows:
        cells = " | ".join(
            f"{_number(row.scores[f])} | {_number(change(row.scores[f], intact[f]), '+.4f')}"
            for f in QUERY_FIELDS
        )
        lines.append(
            f"| {row.condition.operation} | {CONDITION_LABELS[row.condition.kind]} | "
            f"{row.share:.1%} | {row.words:.1f} | {cells} |"
        )
    return "\n".join(lines)


def change(broken: float | None, intact: float | None) -> float | None:
    return None if broken is None or intact is None else broken - intact


def _number(value: float | None, form: str = ".4f") -> str:
    return MISSING if value is None else format(value, form)


def plot(rows: Sequence[Broken], intact: Scores, title: str, path: Path) -> None:
    operations = list(dict.fromkeys(row.condition.operation for row in rows))
    figure, axes = plt.subplots(
        1, len(QUERY_FIELDS), figsize=(13, 7), sharex=True, sharey=True, squeeze=False
    )
    for axis, field in zip(axes[0], QUERY_FIELDS, strict=True):
        for row in rows:
            value = change(row.scores[field], intact[field])
            if value is None:
                continue
            kind = row.condition.kind
            offset = {"one": -0.2, "all": 0.2, "pair": 0.0}[kind]
            y = operations.index(row.condition.operation) + offset
            axis.barh(y, value, height=0.36, color=COLORS[kind])
            axis.annotate(
                f"{value:+.4f}",
                (value, y),
                xytext=(-4 if value < 0 else 4, 0),
                textcoords="offset points",
                ha="right" if value < 0 else "left",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        axis.axvline(0, color=TEXT, linewidth=1)
        axis.set_title(
            f"{field.upper()} (壊していない DPR: {_number(intact[field])})", fontsize=10, color=TEXT
        )
        axis.set_xlabel("nDCG@1000 の変化 (24 層目、コサイン)", fontsize=9, color=TEXT)
        axis.set_yticks(range(len(operations)), operations)
        axis.tick_params(colors=TEXT, labelsize=9)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.margins(x=0.18)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    axes[0, 0].invert_yaxis()
    figure.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=COLORS["one"], label="1 か所 (統語は 1 ペア)"),
            plt.Rectangle((0, 0), 1, 1, color=COLORS["all"], label="すべて"),
        ],
        loc="lower center",
        ncols=2,
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(title, fontsize=11, color=TEXT)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, choices=COLLECTION_NAMES)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("NTCIR_DATA_DIR", "~/dev/dataset/ntcir17")).expanduser(),
    )
    parser.add_argument("--model", default=f"dpr/FacebookAI/xlm-roberta-large/{DPR_RUN_NAME}")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    root = args.results / args.collection
    documents = len(read_collection(collection_paths(args.collection, args.data)).documents)
    rows = []
    for condition in conditions(args.collection):
        if not condition.replacements.is_file():
            print(f"{condition.replacements} がまだないので、{condition.operation} を除きます。")
            continue
        counts = count_words(condition.replacements)
        rows.append(
            Broken(
                condition,
                share=len(counts) / documents,
                words=sum(counts) / len(counts),
                scores=read_layer(root, args.model, condition.replacements.stem),
            )
        )
    intact = read_layer(root, args.model, None)

    text = table(rows, intact)
    print(f"## {LAYER} 層目の nDCG@1000 (コサイン、標準化なし)\n\n{text}")
    output = args.output / args.collection
    output.mkdir(parents=True, exist_ok=True)
    (output / "scores.md").write_text(text + "\n", encoding="utf-8")
    name = f"NTCIR-{args.collection.removeprefix('ntcir')}"
    path = output / "drops.png"
    plot(rows, intact, f"{name}: 文書を壊したときの DPR の検索性能の変化 (ADR-0047)", path)
    print(path)


if __name__ == "__main__":
    main()
