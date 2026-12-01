"""生のモデルに DPR の部品を 1 つずつ移植したモデルを作り、`cache/module-swap/` に保存する
(ADR-0039・ADR-0041)。

GPU は使わない。全層をまとめて移植したモデルは `module-swap/<model_id>/<部品>-<DPR の run_name>`、
1 層だけ移植したモデルは `module-swap/<model_id>/<部品>-L<層 2 桁>-<DPR の run_name>` で指す。

`--each-layer` を付けると、`--parts` の部品を 1 層ずつ移植したモデルを、モデルの全層について作る。
`--layers` で層を選べる。層を持つのは Attention と FFN だけである。

    PYTHONPATH=sandbox uv run python -m analysis.module_swap.build \\
        --model FacebookAI/xlm-roberta-large \\
        --dpr-run-name xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42
    PYTHONPATH=sandbox uv run python -m analysis.module_swap.build \\
        --model FacebookAI/xlm-roberta-large \\
        --dpr-run-name xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42 \\
        --parts attention ffn --each-layer
"""

from __future__ import annotations

import argparse
import copy

from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from analysis.module_swap.swap import LAYER_PARTS, PARTS, save, swap
from hidden_subspace.models import resolve_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dpr-run-name", required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--each-layer", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int, help="--each-layer で移植する層")
    args = parser.parse_args()
    if args.layers and not args.each_layer:
        parser.error("--layers は --each-layer と一緒に指定してください。")
    without_layers = [part for part in args.parts if part not in LAYER_PARTS]
    if args.each_layer and without_layers:
        parser.error(
            f"{', '.join(without_layers)} は層を持ちません。"
            f"--each-layer では --parts に {' '.join(LAYER_PARTS)} だけを指定してください。"
        )

    # 層の指定は、モデルを読み込む前に設定だけで確かめる
    layers: list[int | None] = [None]
    if args.each_layer:
        layer_count = AutoConfig.from_pretrained(args.model).num_hidden_layers
        chosen: list[int] = args.layers or list(range(1, layer_count + 1))
        missing = [layer for layer in chosen if not 1 <= layer <= layer_count]
        if missing:
            parser.error(f"層 {missing} はありません。1〜{layer_count} の層を指定してください。")
        layers = list(chosen)

    raw = AutoModel.from_pretrained(args.model)
    dpr = AutoModel.from_pretrained(resolve_model(f"dpr/{args.model}/{args.dpr_run_name}"))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"{args.model} のトークナイザを読み込めません。モデルの識別子を確かめてください。"
        )
    for part in args.parts:
        for layer in layers:
            swapped = copy.deepcopy(raw)
            swap(swapped, dpr, part, layer=layer)
            directory = save(swapped, tokenizer, args.model, part, args.dpr_run_name, layer)
            print(f"{part} (層 {'全部' if layer is None else layer}): {directory}")


if __name__ == "__main__":
    main()
