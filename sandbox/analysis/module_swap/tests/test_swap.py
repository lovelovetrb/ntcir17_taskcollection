"""生のモデルに DPR の部品を移植する処理を、小さな XLM-R を 2 つ乱数で作って確かめる。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from analysis.module_swap.swap import LAYER_PARTS, PARTS, Part, part_of, save, swap
from hidden_subspace.models import resolve_model

LAYERS = 2
BASE_ID = "FacebookAI/xlm-roberta-large"
DPR_RUN_NAME = "xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42"


def tiny_model(seed: int) -> XLMRobertaModel:
    torch.manual_seed(seed)
    config = XLMRobertaConfig(
        vocab_size=50,
        hidden_size=16,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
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


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>")


def layer_names(prefixes: tuple[str, ...]) -> set[str]:
    return {
        f"encoder.layer.{layer}.{prefix}.{kind}"
        for layer in range(LAYERS)
        for prefix in prefixes
        for kind in ("weight", "bias")
    }


EXPECTED: dict[Part, set[str]] = {
    "attention": layer_names(
        (
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
            "attention.output.LayerNorm",
        )
    ),
    "ffn": layer_names(("intermediate.dense", "output.dense", "output.LayerNorm")),
    "embeddings": {
        "embeddings.word_embeddings.weight",
        "embeddings.position_embeddings.weight",
        "embeddings.token_type_embeddings.weight",
        "embeddings.LayerNorm.weight",
        "embeddings.LayerNorm.bias",
    },
}


@pytest.mark.parametrize("part", PARTS)
def test_swap_takes_only_the_part_from_dpr(part: Part) -> None:
    raw, dpr = tiny_model(0), tiny_model(1)
    original = {name: value.clone() for name, value in raw.state_dict().items()}

    swap(raw, dpr, part)

    dpr_values = dpr.state_dict()
    for name, value in raw.named_parameters():
        expected = dpr_values[name] if name in EXPECTED[part] else original[name]
        torch.testing.assert_close(value, expected, rtol=0, atol=0, msg=name)


def test_parts_cover_every_parameter_but_the_pooler_once() -> None:
    """pooler は最終層の後に付くだけで、隠れ状態に影響しない。"""
    names = [name for name, _ in tiny_model(0).named_parameters()]

    covered = {name: part_of(name) for name in names}

    assert {name for name, part in covered.items() if part is None} == {
        "pooler.dense.weight",
        "pooler.dense.bias",
    }
    for part in PARTS:
        assert {name for name, found in covered.items() if found == part} == EXPECTED[part]


@pytest.mark.parametrize("part", PARTS)
def test_saved_model_is_found_by_its_identifier(
    part: Part, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    directory = save(tiny_model(0), tiny_tokenizer(), BASE_ID, part, DPR_RUN_NAME)

    assert directory == Path("cache/module-swap") / BASE_ID / "models" / f"{part}-{DPR_RUN_NAME}"
    assert Path(resolve_model(f"module-swap/{BASE_ID}/{part}-{DPR_RUN_NAME}")) == directory


@pytest.mark.parametrize("part", LAYER_PARTS)
@pytest.mark.parametrize("layer", range(1, LAYERS + 1))
def test_swap_of_one_layer_takes_only_that_layer_from_dpr(part: Part, layer: int) -> None:
    """層の番号は隠れ状態の番号で、`encoder.layer[layer - 1]` を置き換える (ADR-0041)。"""
    raw, dpr = tiny_model(0), tiny_model(1)
    original = {name: value.clone() for name, value in raw.state_dict().items()}
    swapped_names = {
        name for name in EXPECTED[part] if name.startswith(f"encoder.layer.{layer - 1}.")
    }

    swap(raw, dpr, part, layer=layer)

    assert swapped_names
    dpr_values = dpr.state_dict()
    for name, value in raw.named_parameters():
        expected = dpr_values[name] if name in swapped_names else original[name]
        torch.testing.assert_close(value, expected, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("layer", [0, LAYERS + 1])
def test_swap_refuses_a_layer_the_model_does_not_have(layer: int) -> None:
    with pytest.raises(ValueError):
        swap(tiny_model(0), tiny_model(1), "attention", layer=layer)


def test_swap_refuses_a_layer_for_the_embeddings() -> None:
    """埋め込みは層を持たない。"""
    with pytest.raises(ValueError):
        swap(tiny_model(0), tiny_model(1), "embeddings", layer=1)


def test_saved_model_of_one_layer_is_found_by_its_identifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    directory = save(tiny_model(0), tiny_tokenizer(), BASE_ID, "ffn", DPR_RUN_NAME, layer=5)

    run_name = f"ffn-L05-{DPR_RUN_NAME}"
    assert directory == Path("cache/module-swap") / BASE_ID / "models" / run_name
    assert Path(resolve_model(f"module-swap/{BASE_ID}/{run_name}")) == directory
