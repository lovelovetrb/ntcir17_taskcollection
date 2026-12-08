"""設定ファイルに書いたセル (ヘッドと FFN) を、生のモデルに DPR から移植する (ADR-0045)。

ヘッド h の移植は、その層の Q・K・V の重みとバイアスのうちヘッド h に当たる行と、出力の全結合のうち
ヘッド h に当たる列を置き換える。出力の全結合のバイアスと、Attention の直後の LayerNorm は全ヘッドで
共有なので置き換えない。FFN の移植は ADR-0039 と同じ。層は隠れ状態の番号 (層 l は
`encoder.layer[l - 1]`)、ヘッドは 1 から数える。

    name: proper-noun_p25
    cells:
      - {layer: 24, module: head, head: 2}
      - {layer: 17, module: ffn}
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from transformers import PreTrainedModel

from analysis.module_swap.swap import swap

MODULES = ("head", "ffn")


@dataclass(frozen=True)
class Cell:
    layer: int
    module: str
    head: int | None = None


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_name(name: object) -> str:
    """name は保存先の 1 つのディレクトリ名になるので、区切りのない 1 つの名前に限る。"""
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name:
        raise ValueError(
            f"name {name!r} は使えません。区切り (/) を含まない 1 つの名前を指定してください。"
        )
    return name


def load_config(path: Path) -> tuple[str, list[Cell]]:
    """設定ファイルから、名前とセルの並びを読む。"""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    cells = [
        Cell(layer=cell["layer"], module=cell["module"], head=cell.get("head"))
        for cell in config["cells"]
    ]
    return check_name(config["name"]), cells


def check_cells(cells: Sequence[Cell], *, layers: int, heads: int) -> None:
    """モデルにない層・ヘッドや、知らないモジュールがあれば止める。"""
    for cell in cells:
        if cell.module not in MODULES:
            raise ValueError(
                f"{cell} の module は使えません。{' か '.join(MODULES)} を指定してください。"
            )
        if not _is_integer(cell.layer) or not 1 <= cell.layer <= layers:
            raise ValueError(f"{cell} の層はありません。1〜{layers} の層を指定してください。")
        if cell.module == "head" and (
            cell.head is None or not _is_integer(cell.head) or not 1 <= cell.head <= heads
        ):
            raise ValueError(
                f"{cell} のヘッドはありません。1〜{heads} のヘッドを指定してください。"
            )
        if cell.module == "ffn" and cell.head is not None:
            raise ValueError(f"{cell} は FFN なので、head を書かないでください。")


@torch.no_grad()
def swap_head(raw: PreTrainedModel, dpr: PreTrainedModel, layer: int, head: int) -> None:
    """`raw` の層 `layer` のヘッド `head` を、その場で `dpr` の値に置き換える。"""
    config = raw.config
    check_cells(
        [Cell(layer=layer, module="head", head=head)],
        layers=config.num_hidden_layers,
        heads=config.num_attention_heads,
    )
    head_dim = config.hidden_size // config.num_attention_heads
    rows = slice((head - 1) * head_dim, head * head_dim)
    prefix = f"encoder.layer.{layer - 1}.attention"
    raw_parameters = dict(raw.named_parameters())
    dpr_parameters = dict(dpr.named_parameters())
    for kind in ("query", "key", "value"):
        for suffix in ("weight", "bias"):
            name = f"{prefix}.self.{kind}.{suffix}"
            raw_parameters[name][rows] = dpr_parameters[name][rows]
    name = f"{prefix}.output.dense.weight"
    raw_parameters[name][:, rows] = dpr_parameters[name][:, rows]


def swap_cells(raw: PreTrainedModel, dpr: PreTrainedModel, cells: Sequence[Cell]) -> None:
    """`cells` をすべて、その場で `dpr` から移植する。"""
    config = raw.config
    check_cells(cells, layers=config.num_hidden_layers, heads=config.num_attention_heads)
    for cell in cells:
        if cell.module == "head":
            assert cell.head is not None
            swap_head(raw, dpr, cell.layer, cell.head)
        else:
            swap(raw, dpr, "ffn", layer=cell.layer)
