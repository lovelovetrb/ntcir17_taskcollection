"""各モジュールの生の出力と、置換前後の差分の測り方を、小さな XLM-R で確かめる (ADR-0042)。"""

from __future__ import annotations

from typing import cast

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch import nn
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from analysis.module_response.response import deltas, module_outputs

LAYERS = 2
HEADS = 2
WORDS = ["<pad>", "<unk>", "a", "b", "c", "d", "e"]
TEXTS = ["a b c", "d e a b c d", "e"]


def tiny_model() -> XLMRobertaModel:
    torch.manual_seed(0)
    config = XLMRobertaConfig(
        vocab_size=len(WORDS),
        hidden_size=8,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        intermediate_size=16,
        max_position_embeddings=40,
        pad_token_id=0,
    )
    return XLMRobertaModel(config)


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>")


def pooled_hook_outputs(model: XLMRobertaModel, module_name: str) -> torch.Tensor:
    """各層の `module_name` の出力を、パディングを除いてトークンで平均したもの。[文, 層, 次元]。"""
    tokenizer = tiny_tokenizer()
    captured: list[torch.Tensor] = []
    hooks = [
        model.get_submodule(f"encoder.layer.{i}.{module_name}").register_forward_hook(
            lambda m, a, o: captured.append(o)
        )
        for i in range(LAYERS)
    ]
    batch = tokenizer(TEXTS, return_tensors="pt", padding=True)
    model.eval()
    with torch.no_grad():
        model(**batch)
    for hook in hooks:
        hook.remove()
    mask = batch["attention_mask"].unsqueeze(-1).float()
    return torch.stack([(o * mask).sum(1) / mask.sum(1) for o in captured], dim=1)


def test_heads_add_up_to_the_attention_output_without_bias() -> None:
    """Attention の出力は、ヘッドごとの分の和とバイアスに分けられる。"""
    model = tiny_model()

    outputs = module_outputs(model, tiny_tokenizer(), TEXTS, batch_size=2, device="cpu")
    expected = pooled_hook_outputs(model, "attention.output.dense")

    biases = torch.stack(
        [
            cast(nn.Linear, model.get_submodule(f"encoder.layer.{i}.attention.output.dense")).bias
            for i in range(LAYERS)
        ]
    )
    heads_sum = torch.as_tensor(outputs[:, :, :HEADS]).sum(dim=2)
    torch.testing.assert_close(heads_sum + biases.detach(), expected, rtol=1e-5, atol=1e-5)


def test_ffn_output_is_the_output_dense_before_the_residual() -> None:
    model = tiny_model()

    outputs = module_outputs(model, tiny_tokenizer(), TEXTS, batch_size=2, device="cpu")
    expected = pooled_hook_outputs(model, "output.dense")

    torch.testing.assert_close(
        torch.as_tensor(outputs[:, :, HEADS]), expected, rtol=1e-5, atol=1e-5
    )


def test_same_input_gives_zero_delta_in_every_cell() -> None:
    """入力の違い以外 (ドロップアウト、パディング、並びの取り違え) で差分が出ない。"""
    model = tiny_model()
    model.train()

    result = deltas(model, tiny_tokenizer(), TEXTS, list(TEXTS), batch_size=2, device="cpu")

    assert result.shape == (len(TEXTS), LAYERS, HEADS + 1)
    assert (result == 0).all()
