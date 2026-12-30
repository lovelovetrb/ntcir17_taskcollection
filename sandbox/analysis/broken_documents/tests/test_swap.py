"""条件を満たすペアだけを入れ替えるかを確かめる (ADR-0047)。"""

from __future__ import annotations

import random

from analysis.broken_documents.swap import choose_pair, swap
from analysis.broken_documents.syntax import SUBJECT, Candidate
from hidden_subspace.corpus.replacements import apply_replacements

TEXT = "辞書が語彙を補い、提案手法が誤りを減らす。"


def _candidate(word: str, *, kind: str = "ガ", lemma: str | None = None) -> Candidate:
    start = TEXT.index(word)
    return Candidate(SUBJECT, kind, lemma or word, start, start + len(word))


def _choose(*found: Candidate, tokens_change: bool = False) -> bool:
    return (
        choose_pair(
            TEXT,
            found,
            lambda text: int(tokens_change and text != TEXT),
            random.Random(0),
        )
        is not None
    )


def test_words_of_different_lengths_change_places() -> None:
    first, second = _candidate("辞書"), _candidate("提案手法")

    swapped = apply_replacements(TEXT, swap(TEXT, (first, second)))

    assert swapped == "提案手法が語彙を補い、辞書が誤りを減らす。"


def test_pair_needs_two_different_words_of_the_same_kind() -> None:
    word = _candidate("辞書")

    assert _choose(word, _candidate("提案手法"))
    assert not _choose(word, _candidate("語彙", kind="ヲ"))
    assert not _choose(word, _candidate("提案手法", lemma="辞書"))


def test_pair_that_changes_the_number_of_tokens_is_not_used() -> None:
    assert not _choose(_candidate("辞書"), _candidate("提案手法"), tokens_change=True)
