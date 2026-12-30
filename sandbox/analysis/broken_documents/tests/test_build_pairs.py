"""測定が読む形のペアを作れるかを確かめる (ADR-0047)。"""

from __future__ import annotations

from analysis.broken_documents.build_pairs import pair_row
from hidden_subspace.corpus.replacements import Replacement


def test_both_words_of_a_swap_are_in_the_substituted_text() -> None:
    swapped = [Replacement(0, "犬", "猫"), Replacement(2, "猫", "犬")]

    row = pair_row("主格", "d", "犬が猫を追う。", swapped)

    assert row["substituted"] == "猫が犬を追う。"
    assert (row["original"], row["replacement"]) == ("犬", "猫")
