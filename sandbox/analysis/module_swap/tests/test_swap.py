"""生のモデルに DPR の部品を移植する処理を、小さな XLM-R を 2 つ乱数で作って確かめる。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from analysis.module_swap.swap import PARTS, Part, part_of, save, swap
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
    return XLMRobertaModel(config)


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
