"""生のモデルに DPR の部品を 1 つずつ移植したモデルを作り、`cache/module-swap/` に保存する
(ADR-0039)。

GPU は使わない。保存したモデルは `module-swap/<model_id>/<部品>-<DPR の run_name>` で指し、
既存の layer-sweep-standardized で評価する。

    PYTHONPATH=sandbox uv run python -m analysis.module_swap.build \\
        --model FacebookAI/xlm-roberta-large \\
        --dpr-run-name xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42
"""

from __future__ import annotations

import argparse
import copy

from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from analysis.module_swap.swap import PARTS, save, swap
from hidden_subspace.models import resolve_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dpr-run-name", required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    args = parser.parse_args()

    raw = AutoModel.from_pretrained(args.model)
    dpr = AutoModel.from_pretrained(resolve_model(f"dpr/{args.model}/{args.dpr_run_name}"))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"{args.model} のトークナイザを読み込めません。モデルの識別子を確かめてください。"
        )
    for part in args.parts:
        swapped = copy.deepcopy(raw)
        swap(swapped, dpr, part)
        directory = save(swapped, tokenizer, args.model, part, args.dpr_run_name)
        print(f"{part}: {directory}")


if __name__ == "__main__":
    main()
