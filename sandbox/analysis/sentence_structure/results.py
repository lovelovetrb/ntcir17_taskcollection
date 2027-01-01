"""記録を集計し、表と間違え方の図を書く (ADR-0049〜ADR-0051)。

`output/scores.md` に表、`output/figures/<類似度>-<番号>.png` に間違え方の図を書く。
関係を逆に聞く質問を足した結果は `output/opposite_questions.md` に書く。

    PYTHONPATH=sandbox uv run python -m analysis.sentence_structure.results
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from analysis.sentence_structure.build import OPPOSITE_KEYS
from analysis.sentence_structure.measure import MODELS, ORDERS, QUERY_KEYS, RECORDS
from analysis.sentence_structure.score import (
    CHOICES,
    HITS,
    OUTCOMES,
    Interval,
    choices,
    difference_interval,
    grid,
    hit_shares,
    mean_reciprocal_rank,
    outcomes,
    wilson_interval,
)
from hidden_subspace.vectors import COSINE, INNER_PRODUCT, Similarity

plt.rcParams["font.family"] = "Noto Sans CJK JP"

OUTPUT = RECORDS.parent
SIMILARITY_LABELS: dict[Similarity, str] = {COSINE: "コサイン類似度", INNER_PRODUCT: "内積"}
ORDER_LABELS = {"original": "元の語順", "reordered": "逆の語順"}
COMPARISONS = (("dpr", "raw"), ("e5", "dpr"), ("ruri", "modernbert"))
PATTERNS_PER_FIGURE = 4
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab"]
)
INK = "#1f1f1e"
MUTED = "#5f5e5a"

STRUCTURE = (
    "能動",
    "受動",
    "関係節",
    "名詞化",
    "授受",
    "起点と着点",
    "比較",
    "属性の対応",
    "条件",
    "否定の範囲",
    "除外",
    "理由 (ので)",
    "接続詞の因果",
    "時間の前後",
    "照応",
    "主題と言及",
)
REFERENCE = ("「AのB」", "定義", "理由", "方法", "同義語", "上位語と下位語")
REVERSIBLE = tuple(
    p for p in STRUCTURE if p not in ("起点と着点", "属性の対応", "照応", "主題と言及")
)
"""関係を逆に聞く質問があるパターン。"""
ALL_KEYS = (*QUERY_KEYS, *OPPOSITE_KEYS)

Record = dict[str, Any]
Values = dict[str, dict[str, np.ndarray]]


def _collect(
    records: Sequence[Record],
    similarity: Similarity,
    field: str,
    keys: Sequence[str] = QUERY_KEYS,
) -> Values:
    """パターン・語順ごとの [組, `keys` の質問]。組は id の順に並べる。

    `keys` の質問がそろわないパターンは除く。
    """
    asked: dict[str, set[str]] = defaultdict(set)
    for record in records:
        asked[record["pattern"]].add(record["query"])
    cells: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for record in records:
        if record["query"] not in keys or not asked[record["pattern"]].issuperset(keys):
            continue
        measured = record[similarity]
        value = measured["rank"] if field == "rank" else measured["answer"] - measured["other"]
        cells[record["pattern"], record["order"]][record["id"]][record["query"]] = value
    collected: Values = defaultdict(dict)
    for (pattern, order), pairs in cells.items():
        collected[pattern][order] = np.array(
            [[pairs[name][query] for query in keys] for name in sorted(pairs)]
        )
    return dict(collected)


def grids(records: Sequence[Record], similarity: Similarity) -> dict[str, np.ndarray]:
    """語順が 2 つあるパターンの、3 行 3 列のマスに入る組の数。"""
    return {
        pattern: grid(*(outcomes(orders[order]) for order in ORDERS))
        for pattern, orders in _collect(records, similarity, "margin").items()
        if len(orders) == len(ORDERS)
    }


def solved(
    records: Sequence[Record], similarity: Similarity, keys: Sequence[str] = QUERY_KEYS
) -> dict[str, np.ndarray]:
    """語順が 2 つあるパターンの、両方の語順で `keys` の質問すべてに正解したかどうか。"""
    return {
        pattern: np.all([orders[order] > 0 for order in ORDERS], axis=(0, 2))
        for pattern, orders in _collect(records, similarity, "margin", keys).items()
        if len(orders) == len(ORDERS)
    }


def choice_shares(records: Sequence[Record], similarity: Similarity) -> dict[str, np.ndarray]:
    """逆に聞く質問があるパターンの、`CHOICES` の 4 つの割合 (%)。2 つの語順を合わせる。"""
    return {
        pattern: 100
        * np.bincount(
            choices(np.concatenate([orders[order] for order in ORDERS])), minlength=len(CHOICES)
        )
        / sum(len(margins) for margins in orders.values())
        for pattern, orders in _collect(records, similarity, "margin", ALL_KEYS).items()
    }


def outcome_shares(
    records: Sequence[Record], similarity: Similarity
) -> dict[str, dict[str, np.ndarray]]:
    """パターン・語順ごとの、`OUTCOMES` の 3 つの割合 (%)。"""
    return {
        pattern: {
            order: 100 * np.bincount(outcomes(margins), minlength=len(OUTCOMES)) / len(margins)
            for order, margins in orders.items()
        }
        for pattern, orders in _collect(records, similarity, "margin").items()
    }


def reciprocal_ranks(
    records: Sequence[Record], similarity: Similarity
) -> dict[str, dict[str, float]]:
    return {
        pattern: {order: mean_reciprocal_rank(ranks) for order, ranks in orders.items()}
        for pattern, orders in _collect(records, similarity, "rank").items()
    }


def hit_rates(
    records: Sequence[Record], similarity: Similarity
) -> dict[str, dict[str, np.ndarray]]:
    """パターン・語順ごとの、`HITS` の 3 つの割合 (%)。"""
    margins = _collect(records, similarity, "margin")
    return {
        pattern: {
            order: hit_shares(ranks, margins[pattern][order]) for order, ranks in orders.items()
        }
        for pattern, orders in _collect(records, similarity, "rank").items()
    }


def _cell(value: float, interval: Interval, sign: str = "") -> str:
    lower, upper = (100 * bound for bound in interval)
    # -0.0 を +0.0 にそろえる
    return f"{100 * value + 0.0:{sign}.1f} [{lower:{sign}.1f}, {upper:{sign}.1f}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines]


def score_table(
    right: Mapping[str, Mapping[str, np.ndarray]], patterns: Sequence[str]
) -> list[str]:
    """`right` は、モデル・パターンごとの、すべて正解したかどうか。"""
    header = [
        "パターン",
        *(model.label for model in MODELS.values()),
        *(f"{MODELS[a].label} − {MODELS[b].label}" for a, b in COMPARISONS),  # noqa: RUF001
    ]
    rows = []
    for pattern in patterns:
        row = [pattern]
        for name in MODELS:
            hits = right[name][pattern]
            row.append(_cell(hits.mean(), wilson_interval(int(hits.sum()), len(hits))))
        for a, b in COMPARISONS:
            first, second = right[a][pattern], right[b][pattern]
            row.append(_cell(first.mean() - second.mean(), difference_interval(first, second), "+"))
        rows.append(row)
    return _table(header, rows)


def rank_table(
    values: Mapping[str, Mapping[str, Mapping[str, float]]],
    patterns: Sequence[str],
    digits: int = 3,
) -> list[str]:
    orders = [order for order in ORDERS if order in values["raw"][patterns[0]]]
    header = [
        "パターン",
        *(f"{ORDER_LABELS[o]} {model.label}" for o in orders for model in MODELS.values()),
    ]
    return _table(
        header,
        [[p, *(f"{values[m][p][o]:.{digits}f}" for o in orders for m in MODELS)] for p in patterns],
    )


def reference_table(
    shares: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]], patterns: Sequence[str]
) -> list[str]:
    return _table(
        ["パターン", "モデル", *OUTCOMES],
        [
            [pattern, model.label, *(f"{v:.1f}" for v in shares[name][pattern]["original"])]
            for pattern in patterns
            for name, model in MODELS.items()
        ],
    )


def split_table(
    asked: Mapping[str, Mapping[str, np.ndarray]],
    added: Mapping[str, Mapping[str, np.ndarray]],
    patterns: Sequence[str],
) -> list[str]:
    parts = {"今の質問": asked, "足した質問": added}
    return _table(
        ["パターン", *(f"{part} {model.label}" for part in parts for model in MODELS.values())],
        [
            [
                pattern,
                *(
                    f"{100 * right[name][pattern].mean():.1f}"
                    for right in parts.values()
                    for name in MODELS
                ),
            ]
            for pattern in patterns
        ],
    )


def choice_table(
    shares: Mapping[str, Mapping[str, np.ndarray]], patterns: Sequence[str]
) -> list[str]:
    return _table(
        ["パターン", "モデル", *CHOICES],
        [
            [pattern, model.label, *(f"{v:.1f}" for v in shares[name][pattern])]
            for pattern in patterns
            for name, model in MODELS.items()
        ],
    )


def plot_grids(
    counts: Mapping[str, Mapping[str, np.ndarray]], patterns: Sequence[str], path: Path
) -> None:
    """行にパターン、列にモデルを並べる。太枠は 4 回すべて正解した組。"""
    figure, axes = plt.subplots(
        len(patterns),
        len(MODELS),
        figsize=(3.3 * len(MODELS), 3.3 * len(patterns)),
        squeeze=False,
    )
    labels = [outcome.replace("とも", "とも\n").replace("だけ", "だけ\n") for outcome in OUTCOMES]
    ticks = range(len(OUTCOMES))
    for row, pattern in zip(axes, patterns, strict=True):
        for axis, (name, model) in zip(row, MODELS.items(), strict=True):
            table = counts[name][pattern]
            shares = 100 * table / table.sum()
            axis.imshow(shares, cmap=BLUES, vmin=0, vmax=100)
            for (i, j), share in np.ndenumerate(shares):
                color = "white" if share >= 60 else INK
                axis.text(j, i, f"{share:.1f}", ha="center", va="center", fontsize=10, color=color)
            axis.add_patch(plt.Rectangle((-0.47, -0.47), 0.94, 0.94, fill=False, ec=INK, lw=1.8))
            axis.set_xticks(ticks, labels, fontsize=6.5, color=MUTED)
            axis.set_yticks(ticks, labels, fontsize=6.5, color=MUTED)
            axis.set_xticks(np.arange(0.5, len(OUTCOMES) - 1), minor=True)
            axis.set_yticks(np.arange(0.5, len(OUTCOMES) - 1), minor=True)
            axis.grid(which="minor", color="white", linewidth=2)
            axis.tick_params(which="both", length=0)
            axis.spines[:].set_visible(False)
            axis.set_title(f"{pattern}  {model.label}", fontsize=10, color=INK, loc="left")
            axis.set_xlabel(ORDER_LABELS["reordered"], fontsize=8, color=INK)
            axis.set_ylabel(ORDER_LABELS["original"], fontsize=8, color=INK)
    figure.tight_layout(h_pad=3.5, w_pad=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def read_records() -> dict[str, list[Record]]:
    records = {}
    for name in MODELS:
        path = RECORDS / f"{name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} がありません。"
                "先に analysis.sentence_structure.measure を実行してください。"
            )
        records[name] = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    return records


def write_opposite_questions(records: Mapping[str, Sequence[Record]]) -> Path:
    lines = [
        "# 関係を逆に聞く質問を足した採点 (ADR-0050)",
        "",
        "[ ] の中は 95% 信頼区間。差の単位はポイント。",
    ]
    for similarity, label in SIMILARITY_LABELS.items():
        every, asked, added = (
            {name: solved(items, similarity, keys) for name, items in records.items()}
            for keys in (ALL_KEYS, QUERY_KEYS, OPPOSITE_KEYS)
        )
        shares = {name: choice_shares(items, similarity) for name, items in records.items()}
        lines += ["", f"## {label}", "", "### 8 回すべて正解した組の割合", ""]
        lines += ["200 組に占める %。2 つの語順 × 4 つの質問の 8 回。", ""]  # noqa: RUF001
        lines += score_table(every, REVERSIBLE)
        lines += ["", "### 今の質問だけ・足した質問だけの、4 回すべて正解した組の割合", ""]
        lines += ["200 組に占める %。", ""]
        lines += split_table(asked, added, REVERSIBLE)
        lines += ["", "### 選び方の内訳", ""]
        lines += ["200 組 × 2 つの語順の 400 件に占める %。", ""]  # noqa: RUF001
        lines += choice_table(shares, REVERSIBLE)
    path = OUTPUT / "opposite_questions.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    records = read_records()
    lines = [
        "# 文構造のデータセットの採点 (ADR-0049)",
        "",
        "割合は 200 組に占める %。[ ] の中は 95% 信頼区間。差の単位はポイント。",
    ]
    for similarity, label in SIMILARITY_LABELS.items():
        right = {name: solved(items, similarity) for name, items in records.items()}
        mrr = {name: reciprocal_ranks(items, similarity) for name, items in records.items()}
        shares = {name: outcome_shares(items, similarity) for name, items in records.items()}
        counts = {name: grids(items, similarity) for name, items in records.items()}
        lines += ["", f"## {label}", "", "### 4 回すべて正解した組の割合", ""]
        lines += score_table(right, STRUCTURE)
        lines += ["", "### 間違え方", "", "縦が元の語順、横が逆の語順。太枠は 4 回すべて正解。", ""]
        for start in range(0, len(STRUCTURE), PATTERNS_PER_FIGURE):
            name = f"{similarity}-{start // PATTERNS_PER_FIGURE + 1}.png"
            plot_grids(
                counts, STRUCTURE[start : start + PATTERNS_PER_FIGURE], OUTPUT / "figures" / name
            )
            lines.append(f"![{label}の間違え方](figures/{name})")
        lines += ["", "### MRR", ""]
        lines += rank_table(mrr, STRUCTURE)
        rates = {name: hit_rates(items, similarity) for name, items in records.items()}
        lines += ["", "### Hit@1 と Hit@2 (ADR-0051)", "", "クエリと逆クエリの 400 問に占める %。"]
        for i, title in enumerate(HITS):
            values = {
                name: {p: {o: float(v[i]) for o, v in orders.items()} for p, orders in h.items()}
                for name, h in rates.items()
            }
            lines += ["", f"{title}:", ""]
            lines += rank_table(values, STRUCTURE, digits=1)
        lines += ["", "### 参考の 6 パターン", ""]
        lines += reference_table(shares, REFERENCE)
        lines += ["", "MRR:", ""]
        lines += rank_table(mrr, REFERENCE)
    path = OUTPUT / "scores.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)
    print(write_opposite_questions(records))


if __name__ == "__main__":
    main()
