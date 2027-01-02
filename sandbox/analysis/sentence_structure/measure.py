"""5 モデルで文をベクトルにし、1 問ごとに 2 文の類似度と正解の順位を記録する (ADR-0049・ADR-0050)。

記録は `output/records/<モデル>.jsonl` に書く。`answer` は正解の類似度、
`other` は同じ組のもう 1 文の類似度、`rank` は同じパターン・同じ語順の 400 文の中での正解の順位。

    CUDA_VISIBLE_DEVICES=<番号> PYTHONPATH=sandbox \\
        uv run python -m analysis.sentence_structure.measure
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional

from analysis.module_response.measure import DPR_RUN_NAME
from analysis.sentence_structure.build import DOCUMENT_KEYS, OPPOSITE_KEYS, Row
from analysis.sentence_structure.build import OUTPUT as DATA
from analysis.sentence_structure.patterns import FILE_NAMES
from analysis.sentence_structure.score import ranks
from hidden_subspace.encoding.encoder import MAX_TOKENS, Encoder
from hidden_subspace.encoding.pooling import MEAN, mean_pool
from hidden_subspace.vectors import COSINE, INNER_PRODUCT

RECORDS = Path(__file__).parent / "output" / "records"
QUERY_KEYS = ("query", "reverse_query")
TEXT_KEYS = (*QUERY_KEYS, *OPPOSITE_KEYS, *DOCUMENT_KEYS)
ORDERS = {"original": DOCUMENT_KEYS[:2], "reordered": DOCUMENT_KEYS[2:]}
BATCH_SIZE = 64


@dataclass(frozen=True)
class Model:
    label: str
    model_id: str
    query_prefix: str = ""
    document_prefix: str = ""


RAW_ID = "FacebookAI/xlm-roberta-large"
MODELS = {
    "raw": Model("XLM-R", RAW_ID),
    "dpr": Model("DPR", f"dpr/{RAW_ID}/{DPR_RUN_NAME}"),
    "e5": Model("e5", "intfloat/multilingual-e5-large", "query: ", "passage: "),
    "modernbert": Model("ModernBERT", "sbintuitions/modernbert-ja-310m"),
    "ruri": Model("Ruri", "cl-nagoya/ruri-v3-310m", "検索クエリ: ", "検索文書: "),
}


def measure_pattern(rows: Sequence[Row], vectors: Mapping[str, Tensor]) -> list[dict[str, Any]]:
    """1 つのパターンの全問の記録。逆クエリの正解は、クエリの不正解の文になる。

    関係を逆に聞く質問の正解は、元の質問の不正解の文になる。
    """
    records = []
    for query_keys, (order, keys) in product((QUERY_KEYS, OPPOSITE_KEYS), ORDERS.items()):
        if query_keys[0] not in rows[0] or keys[0] not in rows[0]:
            continue
        queries = torch.stack([vectors[row[key]] for row in rows for key in query_keys])
        documents = torch.stack([vectors[row[key]] for row in rows for key in keys])
        # クエリと文書を同じ並びにしたので、i 番目のクエリの正解は i 番目の文書になる。
        # 逆に聞く質問の正解は、同じ組のもう 1 文になる
        answers = torch.arange(len(queries)).numpy() ^ (query_keys == OPPOSITE_KEYS)
        others = answers ^ 1
        scores = {
            COSINE: functional.normalize(queries, dim=1) @ functional.normalize(documents, dim=1).T,
            INNER_PRODUCT: queries @ documents.T,
        }
        measured = {
            name: (value.numpy(), ranks(value.numpy(), answers)) for name, value in scores.items()
        }
        for i in range(len(queries)):
            row = rows[i // 2]
            records.append(
                {
                    "id": row["id"],
                    "pattern": row["pattern"],
                    "order": order,
                    "query": query_keys[i % 2],
                    **{
                        name: {
                            "answer": float(similarities[i, answers[i]]),
                            "other": float(similarities[i, others[i]]),
                            "rank": int(answer_ranks[i]),
                        }
                        for name, (similarities, answer_ranks) in measured.items()
                    },
                }
            )
    return records


@torch.no_grad()
def encode(encoder: Encoder, texts: Sequence[str]) -> Tensor:
    """最終層の mean pooling。`Encoder.encode` は 16 ビットに丸めるので使わない。"""
    pooled = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = encoder.tokenizer(
            list(texts[start : start + BATCH_SIZE]),
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        ).to(encoder.device)
        hidden = encoder.model(**batch, output_hidden_states=False).last_hidden_state.unsqueeze(0)
        pooled.append(mean_pool(hidden, batch["attention_mask"])[:, 0].double().cpu())
    return torch.cat(pooled)


def encode_rows(encoder: Encoder, model: Model, rows: Sequence[Row]) -> dict[str, Tensor]:
    """文からベクトルへの対応。クエリと文書には、モデルごとの前置きを付ける。"""
    vectors: dict[str, Tensor] = {}
    # 足した質問には今の質問と同じ文がある。後から計算した今の質問のベクトルを残す
    for keys, prefix in (
        (OPPOSITE_KEYS, model.query_prefix),
        (QUERY_KEYS, model.query_prefix),
        (DOCUMENT_KEYS, model.document_prefix),
    ):
        texts = [row[key] for row in rows for key in keys if key in row]
        if not texts:
            continue
        encoded = encode(encoder, [prefix + text for text in texts])
        vectors.update(zip(texts, encoded, strict=True))
    return vectors


def read_rows(directory: Path) -> dict[str, list[Row]]:
    missing = [n for n in FILE_NAMES.values() if not (directory / f"{n}.jsonl").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{directory} に {', '.join(missing)} がありません。"
            "先に analysis.sentence_structure.build を実行してください。"
        )
    return {
        pattern: [
            json.loads(line)
            for line in (directory / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        for pattern, name in FILE_NAMES.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    patterns = read_rows(args.data)
    RECORDS.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        model = MODELS[name]
        encoder = Encoder(model.model_id, MEAN, args.device)
        encoder.model.float()
        path = RECORDS / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as lines:
            for rows in patterns.values():
                for record in measure_pattern(rows, encode_rows(encoder, model, rows)):
                    lines.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{model.label}: {path}")
        # 次のモデルを読み込む間、2 つ分の重みを GPU に置かない
        del encoder


if __name__ == "__main__":
    main()
