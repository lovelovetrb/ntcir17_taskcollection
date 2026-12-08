"""ヘッド単位の移植と、設定ファイルに書いたセルの移植を、小さな XLM-R で確かめる (ADR-0045)。"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

from analysis.module_swap.cells import Cell, check_cells, load_config, swap_cells, swap_head
from analysis.module_swap.swap import swap

LAYERS = 2
HEADS = 2
HIDDEN = 16
HEAD_DIM = HIDDEN // HEADS


def tiny_model(seed: int) -> XLMRobertaModel:
    torch.manual_seed(seed)
    config = XLMRobertaConfig(
        vocab_size=50,
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        intermediate_size=32,
        max_position_embeddings=40,
    )
    model = XLMRobertaModel(config)
    # 初期化ではバイアスが 0、LayerNorm が重み 1・バイアス 0 にそろうので、シードを変えても
    # 生と DPR で同じ値になる。移植の漏れや誤りを見分けられるよう、すべてのパラメータを
    # 乱数で埋め直す
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()
    return model


def expected_after_head_swap(
    raw: XLMRobertaModel, dpr: XLMRobertaModel, layer: int, head: int
) -> dict[str, torch.Tensor]:
    """ヘッド h の Q・K・V の行 (重みとバイアス) と、W_O の列だけを DPR の値にした state。"""
    expected = {name: value.clone() for name, value in raw.state_dict().items()}
    dpr_values = dpr.state_dict()
    rows = slice((head - 1) * HEAD_DIM, head * HEAD_DIM)
    prefix = f"encoder.layer.{layer - 1}.attention"
    for kind in ("query", "key", "value"):
        for suffix in ("weight", "bias"):
            name = f"{prefix}.self.{kind}.{suffix}"
            expected[name][rows] = dpr_values[name][rows]
    name = f"{prefix}.output.dense.weight"
    expected[name][:, rows] = dpr_values[name][:, rows]
    return expected


@pytest.mark.parametrize("layer", range(1, LAYERS + 1))
@pytest.mark.parametrize("head", range(1, HEADS + 1))
def test_head_swap_takes_only_that_heads_weights_from_dpr(layer: int, head: int) -> None:
    """出力の全結合のバイアス、共有の LayerNorm、ほかのヘッドは生のまま。"""
    raw, dpr = tiny_model(0), tiny_model(1)
    expected = expected_after_head_swap(raw, dpr, layer, head)

    swap_head(raw, dpr, layer, head)

    for name, value in raw.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0, msg=name)


def test_cells_are_swapped_as_if_one_by_one() -> None:
    raw, dpr = tiny_model(0), tiny_model(1)
    cells = [Cell(layer=2, module="head", head=1), Cell(layer=1, module="ffn")]
    one_by_one = copy.deepcopy(raw)
    swap_head(one_by_one, dpr, 2, 1)
    swap(one_by_one, dpr, "ffn", layer=1)

    swap_cells(raw, dpr, cells)

    for name, value in raw.state_dict().items():
        torch.testing.assert_close(value, one_by_one.state_dict()[name], rtol=0, atol=0, msg=name)


def test_config_is_read_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "name: proper-noun_p25\n"
        "cells:\n"
        "  - {layer: 24, module: head, head: 2}\n"
        "  - {layer: 17, module: ffn}\n",
        encoding="utf-8",
    )

    name, cells = load_config(path)

    assert name == "proper-noun_p25"
    assert cells == [Cell(layer=24, module="head", head=2), Cell(layer=17, module="ffn")]


@pytest.mark.parametrize(
    "cell",
    [
        Cell(layer=0, module="ffn"),
        Cell(layer=LAYERS + 1, module="head", head=1),
        Cell(layer=1, module="head", head=0),
        Cell(layer=1, module="head", head=HEADS + 1),
        Cell(layer=1, module="head"),
        Cell(layer=1, module="ffn", head=1),
        Cell(layer=1, module="mlp"),
    ],
)
def test_cells_outside_the_model_are_refused(cell: Cell) -> None:
    """モデルを読み込む前に、層の数とヘッドの数だけで確かめる。"""
    with pytest.raises(ValueError):
        check_cells([cell], layers=LAYERS, heads=HEADS)


@pytest.mark.parametrize(
    "cell",
    [
        Cell(layer=1.5, module="ffn"),  # type: ignore[arg-type]
        Cell(layer=True, module="ffn"),
        Cell(layer=1, module="head", head=1.5),  # type: ignore[arg-type]
        Cell(layer=1, module="head", head=True),
    ],
)
def test_cells_with_non_integer_numbers_are_refused(cell: Cell) -> None:
    """整数でない層を通すと、何も移植せずに移植済みとして保存してしまう。"""
    with pytest.raises(ValueError):
        check_cells([cell], layers=LAYERS, heads=HEADS)


@pytest.mark.parametrize("name", ["", ".", "..", "group/run", "/tmp/run"])
def test_config_name_must_be_a_single_name(tmp_path: Path, name: str) -> None:
    """name は保存先の 1 つのディレクトリ名になる。区切りがあると識別子で読めない。"""
    path = tmp_path / "config.yaml"
    path.write_text(f'name: "{name}"\ncells:\n  - {{layer: 1, module: ffn}}\n', encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(path)
