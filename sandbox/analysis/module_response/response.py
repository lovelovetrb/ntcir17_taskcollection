"""各モジュールの生の出力を mean プーリングし、置き換え前後の差分の大きさを測る (ADR-0042)。

セルは、層ごとの {ヘッド 1〜H, FFN}。ヘッド h の出力は、Attention の文脈ベクトルのうちヘッド h の
部分に、出力の全結合のうちヘッド h に当たる列を掛けたもの (バイアスを含めない)。全ヘッドの分の和に
バイアスを足すと Attention の出力になる。mean プーリングは線形なので、トークンで平均してから列を
掛けても同じ。FFN の出力は `output.dense` の出力 (残差と LayerNorm の前)。平均ではパディングを除く。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase


@torch.no_grad()
def module_outputs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    *,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """[文, 層, ヘッド数 + 1, 次元]。最後の 1 つが FFN。"""
    model.eval().to(device)
    config = model.config
    heads, size = config.num_attention_heads, config.hidden_size
    head_dim = size // heads
    layers = cast(nn.ModuleList, model.get_submodule("encoder.layer"))
    captured: dict[tuple[int, str], Tensor] = {}
    hooks = []
    for index, layer in enumerate(layers):
        hooks.append(
            layer.get_submodule("attention.self").register_forward_hook(
                lambda m, a, o, index=index: captured.__setitem__((index, "context"), o[0])
            )
        )
        hooks.append(
            layer.get_submodule("output.dense").register_forward_hook(
                lambda m, a, o, index=index: captured.__setitem__((index, "ffn"), o)
            )
        )
    result = np.zeros((len(texts), len(layers), heads + 1, size), dtype=np.float32)
    try:
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                list(texts[start : start + batch_size]), return_tensors="pt", padding=True
            ).to(device)
            model(**batch)
            mask = batch["attention_mask"].unsqueeze(-1).float()
            end = start + mask.shape[0]
            for index, layer in enumerate(layers):
                context = (captured[(index, "context")] * mask).sum(1) / mask.sum(1)
                ffn = (captured[(index, "ffn")] * mask).sum(1) / mask.sum(1)
                dense = cast(nn.Linear, layer.get_submodule("attention.output.dense"))
                weight = dense.weight  # [出力, 入力]
                for head in range(heads):
                    columns = slice(head * head_dim, (head + 1) * head_dim)
                    result[start:end, index, head] = (
                        (context[:, columns] @ weight[:, columns].T).float().cpu().numpy()
                    )
                result[start:end, index, heads] = ffn.float().cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()
    return result


def deltas(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    originals: Sequence[str],
    substituted: Sequence[str],
    *,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """ペアごと・セルごとの ‖置き換え後 - 置き換え前‖。[ペア, 層, ヘッド数 + 1]。

    出力は 1 ペアあたり [層, セル, 次元] と大きいので、`batch_size` ずつ置き換え前後を通し、
    その場で差の大きさだけを残す。
    """
    if len(originals) != len(substituted):
        raise ValueError(
            f"置き換え前 ({len(originals)} 件) と置き換え後 ({len(substituted)} 件) の数が"
            "違います。同じ数のペアを渡してください。"
        )
    parts = []
    for start in range(0, len(originals), batch_size):
        end = start + batch_size
        before = module_outputs(
            model, tokenizer, originals[start:end], batch_size=batch_size, device=device
        )
        after = module_outputs(
            model, tokenizer, substituted[start:end], batch_size=batch_size, device=device
        )
        parts.append(np.linalg.norm(after - before, axis=-1))
    return np.concatenate(parts).astype(np.float32)
