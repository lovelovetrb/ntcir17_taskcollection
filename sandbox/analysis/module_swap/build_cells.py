"""設定ファイルに書いたセルを生のモデルに移植し、`cache/module-swap/` に保存する (ADR-0045)。

設定ファイルの `name` を run_name にし、`module-swap/<model_id>/<name>` で指す。どの設定ファイルも、
モデルを読み込む前に層の数とヘッドの数で確かめる。GPU は使わない。

    PYTHONPATH=sandbox uv run python -m analysis.module_swap.build_cells \\
        --config sandbox/analysis/module_response/configs/*.yaml
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from analysis.module_swap.cells import check_cells, load_config, swap_cells
from analysis.module_swap.swap import METHOD
from hidden_subspace.models import model_dir, resolve_model

DPR_RUN_NAME = "xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument("--dpr-run-name", default=DPR_RUN_NAME)
    args = parser.parse_args()

    model_config = AutoConfig.from_pretrained(args.model)
    configs = [load_config(path) for path in args.config]
    for _, cells in configs:
        check_cells(
            cells,
            layers=model_config.num_hidden_layers,
            heads=model_config.num_attention_heads,
        )
    names = [name for name, _ in configs]
    if len(set(names)) != len(names):
        parser.error("設定ファイルの name が重なっています。name を別々にしてください。")

    raw = AutoModel.from_pretrained(args.model)
    dpr = AutoModel.from_pretrained(resolve_model(f"dpr/{args.model}/{args.dpr_run_name}"))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"{args.model} のトークナイザを読み込めません。モデルの識別子を確かめてください。"
        )
    for name, cells in configs:
        swapped = copy.deepcopy(raw)
        swap_cells(swapped, dpr, cells)
        directory = model_dir(METHOD, args.model, name)
        swapped.save_pretrained(directory)
        tokenizer.save_pretrained(directory)
        print(f"{name} ({len(cells)} セル): {directory}")


if __name__ == "__main__":
    main()
