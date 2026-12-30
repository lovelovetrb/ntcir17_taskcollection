"""ペアのファイルを読み、生のモデルと DPR で、ペアごと・セルごとの差分の大きさを測る (ADR-0042)。

記録は `output/responses/<グループ>.npz` に書く。`raw`・`dpr` は [ペア, 層, ヘッド数 + 1] の Δ で、
最後の 1 つが FFN。層 l は `encoder.layer[l - 1]`、ヘッドは 1 から数える (ADR-0041 と同じ)。ペアの
文書 ID と、置き換え前後の語も一緒に書く。

    CUDA_VISIBLE_DEVICES=<番号> PYTHONPATH=sandbox \\
        uv run python -m analysis.module_response.measure
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from analysis.broken_documents.build_pairs import FILE_NAMES as BROKEN_FILE_NAMES
from analysis.module_response.build_pairs import FILE_NAMES, OUTPUT, positive_int
from analysis.module_response.response import deltas
from hidden_subspace.models import resolve_model

RESPONSES = OUTPUT.parent / "responses"
GROUP_FILES = {**FILE_NAMES, **BROKEN_FILE_NAMES}
DPR_RUN_NAME = "xlm-roberta-large-mean-p512-q32-g8-ep3-bs8-lr1e-05-wu0.1-s42"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument("--dpr-run-name", default=DPR_RUN_NAME)
    parser.add_argument("--groups", nargs="+", choices=GROUP_FILES, default=list(GROUP_FILES))
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--limit", type=positive_int, help="グループごとに先頭から使うペアの数")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"{args.model} のトークナイザを読み込めません。モデルの識別子を確かめてください。"
        )
    models = {
        "raw": args.model,
        "dpr": resolve_model(f"dpr/{args.model}/{args.dpr_run_name}"),
    }

    pairs = {}
    for group in args.groups:
        path = OUTPUT / f"{GROUP_FILES[group]}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} がありません。"
                "先に analysis.module_response.build_pairs か "
                "analysis.broken_documents.build_pairs を実行してください。"
            )
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        pairs[group] = rows[: args.limit] if args.limit else rows

    results: dict[str, dict[str, np.ndarray]] = {group: {} for group in pairs}
    for key, model_id in models.items():
        model = AutoModel.from_pretrained(model_id)
        for group, rows in pairs.items():
            results[group][key] = deltas(
                model,
                tokenizer,
                [row["original_text"] for row in rows],
                [row["substituted"] for row in rows],
                batch_size=args.batch_size,
                device=args.device,
            )
            print(f"{key} {group}: {len(rows):,} ペア")
        del model

    RESPONSES.mkdir(parents=True, exist_ok=True)
    for group, rows in pairs.items():
        path = RESPONSES / f"{GROUP_FILES[group]}.npz"
        np.savez(
            path,
            raw=results[group]["raw"],
            dpr=results[group]["dpr"],
            doc_ids=np.array([row["doc_id"] for row in rows]),
            originals=np.array([row["original"] for row in rows]),
            replacements=np.array([row["replacement"] for row in rows]),
        )
        print(f"書き出し {path}")


if __name__ == "__main__":
    main()
