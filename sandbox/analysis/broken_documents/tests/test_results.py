"""検索結果の表が、変化の向きと、まだない結果を正しく示すかを確かめる (ADR-0047)。"""

from __future__ import annotations

from pathlib import Path

from analysis.broken_documents.results import Broken, Condition, table


def test_table_shows_a_drop_as_negative_and_a_missing_result_as_a_dash() -> None:
    row = Broken(
        Condition("格助詞", "all", Path("case_particle-all.jsonl")),
        share=1.0,
        words=25.4,
        scores={"title": 0.30, "description": None},
    )

    last = table([row], {"title": 0.34, "description": 0.20}).splitlines()[-1]

    assert last == "| 格助詞 | すべて | 100.0% | 25.4 | 0.3000 | -0.0400 | — | — |"
