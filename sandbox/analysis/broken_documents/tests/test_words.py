"""語を、同じ品詞・同じ型の別の語に置き換えられるかを確かめる (ADR-0047)。"""

from __future__ import annotations

import random

import pytest

from analysis.broken_documents.words import (
    FIXED_WORDS,
    Replacement,
    Word,
    apply,
    count_words,
    find_sites,
    fixed_vocabulary,
    replace_words,
)
from analysis.module_response.pairs import new_tagger

TAGGER = new_tagger()


def _sites(text: str, operation: str) -> list[tuple[str, str]]:
    return [
        (site.kind, site.word.surface)
        for site in find_sites(text, TAGGER)
        if site.operation == operation
    ]


@pytest.mark.parametrize(
    ("text", "operation", "expected"),
    [
        ("雨は降ったが、風も強いので休んで寝て待つ。", "係助詞", ["は", "も"]),
        ("雨は降ったが、風も強いので休んで寝て待つ。", "接続助詞", ["が"]),
        ("この本とある本とそんな本を読む。", "連体詞", ["この", "そんな"]),
        ("雨が降った。また、風が吹いた.また、雪が降り、また晴れた。", "接続詞", ["また", "また"]),
    ],
)
def test_only_the_listed_words_are_replaced(text: str, operation: str, expected: list[str]) -> None:
    assert [surface for _, surface in _sites(text, operation)] == expected


def test_verb_kind_separates_the_euphonic_forms() -> None:
    assert _sites("本を読んだ。手紙を書いた。手法を提案した。", "動詞") == [
        ("連用形-撥音便", "読ん"),
        ("連用形-イ音便", "書い"),
    ]


def test_auxiliary_kind_includes_the_form_of_the_previous_word() -> None:
    kinds = dict(_sites("本を読まない。本を読みます。", "助動詞"))

    assert kinds == {
        "未然形-一般 終止形-一般": "ない",
        "連用形-一般 終止形-一般": "ます",
    }


def test_every_listed_word_is_replaced_and_the_rest_is_kept() -> None:
    text = "この手法はその精度を上げる。"
    sites = [s for s in find_sites(text, TAGGER) if s.operation == "連体詞"]

    replaced = replace_words(
        text, sites, fixed_vocabulary(), lambda _: 0, random.Random(0), limit=None
    )

    assert [r.original for r in replaced] == ["この", "その"]
    assert all(r.replacement in FIXED_WORDS["連体詞"] for r in replaced)
    assert all(r.replacement != r.original for r in replaced)
    assert apply(text, replaced) == (
        f"{replaced[0].replacement}手法は{replaced[1].replacement}精度を上げる。"
    )


def test_limit_stops_after_one_word() -> None:
    text = "この手法はその精度を上げる。"
    sites = [s for s in find_sites(text, TAGGER) if s.operation == "連体詞"]

    replaced = replace_words(
        text, sites, fixed_vocabulary(), lambda _: 0, random.Random(0), limit=1
    )

    assert len(replaced) == 1


def test_replacement_that_changes_the_number_of_tokens_is_not_used() -> None:
    text = "この手法はその精度を上げる。"
    sites = [s for s in find_sites(text, TAGGER) if s.operation == "連体詞"]

    replaced = replace_words(text, sites, fixed_vocabulary(), len, random.Random(0), limit=None)

    assert all(len(r.replacement) == len(r.original) for r in replaced)


def test_same_verb_in_another_spelling_is_not_a_replacement() -> None:
    text = "実験を行う。"
    sites = [s for s in find_sites(text, TAGGER) if s.operation == "動詞"]
    vocabulary = {("動詞", sites[0].kind): [Word("行なう", sites[0].word.lemma)]}

    assert replace_words(text, sites, vocabulary, lambda _: 0, random.Random(0), limit=None) == []


def test_vocabulary_is_counted_by_kind() -> None:
    counts = count_words(["本を読んだ。雑誌を読んだ。"], TAGGER)

    assert [(w.surface, n) for w, n in counts["動詞", "連用形-撥音便"].items()] == [("読ん", 2)]


def test_apply_uses_the_positions_in_the_original_text() -> None:
    replacements = [Replacement(3, "は", "こそ"), Replacement(0, "雨", "大雪")]

    assert apply("雨と風は", replacements) == "大雪と風こそ"


@pytest.mark.parametrize("text", ["僕ァ行くッス。", "我は行くなり。", "本を読んでる。"])
def test_auxiliary_outside_the_list_is_not_used(text: str) -> None:
    assert _sites(text, "助動詞") == []
