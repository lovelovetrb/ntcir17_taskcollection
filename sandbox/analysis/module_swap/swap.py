"""生のモデルの部品を DPR の重みに置き換え、`module-swap` の識別子で読める場所に保存する
(ADR-0039)。

LayerNorm は直前の部品に含める。pooler は最終層の後に付くだけで隠れ状態に影響しないため、
どの部品にも含めない。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from hidden_subspace.models import model_dir

Part = Literal["attention", "ffn", "embeddings"]
PARTS: tuple[Part, ...] = get_args(Part)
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


@torch.no_grad()
def swap(raw: PreTrainedModel, dpr: PreTrainedModel, part: Part) -> None:
    """`raw` の `part` に含まれるパラメータを、その場で `dpr` の値に置き換える。"""
    dpr_parameters = dict(dpr.named_parameters())
    for name, parameter in raw.named_parameters():
        if part_of(name) == part:
            parameter.copy_(dpr_parameters[name])


def run_name(part: Part, dpr_run_name: str) -> str:
    return f"{part}-{dpr_run_name}"


def save(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    base_id: str,
    part: Part,
    dpr_run_name: str,
) -> Path:
    directory = model_dir(METHOD, base_id, run_name(part, dpr_run_name))
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory
