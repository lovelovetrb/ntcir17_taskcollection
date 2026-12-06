"""生のモデルの部品を DPR の重みに置き換え、`module-swap` の識別子で読める場所に保存する
(ADR-0039)。

LayerNorm は直前の部品に含める。pooler は最終層の後に付くだけで隠れ状態に影響しないため、
どの部品にも含めない。Attention と FFN は、1 層だけを移植することもできる (ADR-0041)。層の番号は
隠れ状態の番号に合わせ、層 l の移植は `encoder.layer[l - 1]` を置き換える。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from hidden_subspace.models import model_dir

Part = Literal["attention", "ffn", "embeddings"]
PARTS: tuple[Part, ...] = get_args(Part)
LAYER_PARTS: tuple[Part, ...] = ("attention", "ffn")
METHOD = "module-swap"

_LAYER_PARTS: dict[str, Part] = {
    "attention": "attention",
    "intermediate": "ffn",
    "output": "ffn",
}


def part_of(name: str) -> Part | None:
    """`AutoModel` で読んだときのパラメータ名から、それを含む部品を返す。"""
    if name.startswith("embeddings."):
        return "embeddings"
    if name.startswith("encoder.layer."):
        submodule = name.split(".")[3]
        return _LAYER_PARTS.get(submodule)
    return None


def layer_of(name: str) -> int | None:
    """層ごとの部品のパラメータ名から、隠れ状態の層の番号を返す。"""
    if name.startswith("encoder.layer."):
        return int(name.split(".")[2]) + 1
    return None


@torch.no_grad()
def swap(raw: PreTrainedModel, dpr: PreTrainedModel, part: Part, layer: int | None = None) -> None:
    """`raw` の `part` に含まれるパラメータを、その場で `dpr` の値に置き換える。

    `layer` を渡すと、その層の `part` だけを置き換える。
    """
    if layer is not None:
        if part not in LAYER_PARTS:
            raise ValueError(f"{part} は層を持ちません。layer を渡さずに移植してください。")
        layer_count = raw.config.num_hidden_layers
        if not 1 <= layer <= layer_count:
            raise ValueError(f"層 {layer} はありません。1〜{layer_count} の層を指定してください。")
    dpr_parameters = dict(dpr.named_parameters())
    for name, parameter in raw.named_parameters():
        if part_of(name) == part and (layer is None or layer_of(name) == layer):
            parameter.copy_(dpr_parameters[name])


def run_name(part: Part, dpr_run_name: str, layer: int | None = None) -> str:
    if layer is None:
        return f"{part}-{dpr_run_name}"
    return f"{part}-L{layer:02d}-{dpr_run_name}"


def save(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    base_id: str,
    part: Part,
    dpr_run_name: str,
    layer: int | None = None,
) -> Path:
    directory = model_dir(METHOD, base_id, run_name(part, dpr_run_name, layer))
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory
