"""品詞を 1 か所置き換えたペアの作り方を確かめる (ADR-0042)。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pytest

from analysis.module_response.build_pairs import positive_int
from analysis.module_response.pairs import (
    GROUPS,
    candidate_documents,
    check_counts,
    count_vocabulary,
    is_garbled,
    is_sentence_start,
    make_pair,
    new_tagger,
    shuffled_documents,
    training_document_ids,
)

TAGGER = new_tagger()


def char_count(text: str) -> int:
    """トークン数の代わりに文字数を使う。置き換えで文字数が変わるとトークン数も変わったとみなす。"""
    return len(text)


@pytest.mark.parametrize("seed", range(5))
def test_pair_differs_only_in_one_word_of_the_same_group(seed: int) -> None:
    text = "雨が降った。試合は東京で行われた。"
    vocabulary = {"格助詞": ["を", "に", "と"]}

    pair = make_pair(text, "格助詞", vocabulary, char_count, TAGGER, random.Random(seed))

    assert pair is not None
    assert pair.original in {"が", "で"}
    assert pair.replacement in vocabulary["格助詞"]
    assert pair.replacement != pair.original
    assert text[pair.start : pair.end] == pair.original
    assert pair.substituted == text[: pair.start] + pair.replacement + text[pair.end :]


def test_pair_is_not_made_when_the_token_count_changes() -> None:
    text = "雨が降った。"
    vocabulary = {"格助詞": ["から", "より"]}

    pair = make_pair(text, "格助詞", vocabulary, char_count, TAGGER, random.Random(0))

    assert pair is None


def test_conjunction_in_the_first_sentence_is_not_chosen() -> None:
    """前に文がないと、文と文をつなぐ役割が働かない。"""
    vocabulary = {"接続詞": ["それで", "だから"]}

    first_only = make_pair(
        "しかし雨が降った。試合は行われた。",
        "接続詞",
        vocabulary,
        char_count,
        TAGGER,
        random.Random(0),
    )
    second = make_pair(
        "雨が降った。しかし試合は行われた。",
        "接続詞",
        vocabulary,
        char_count,
        TAGGER,
        random.Random(0),
    )

    assert first_only is None
    assert second is not None
    assert second.original == "しかし"


def test_documents_in_the_training_triples_are_not_chosen(tmp_path: Path) -> None:
    """学習の三つ組に適合・非適合のどちらとして出てくる文書も除く。"""
    triples = tmp_path / "triples.tsv"
    triples.write_text("100\t1\t2\n101\t3\t1\n", encoding="utf-8")
    collection = tmp_path / "collection.tsv"
    collection.write_text(
        "1\t学習の適合\n2\t学習の非適合\n3\t学習の非適合\n4\t未学習\n5\t未学習\n", encoding="utf-8"
    )

    excluded = training_document_ids(triples)
    chosen = [doc_id for doc_id, _ in candidate_documents(collection, excluded)]

    assert excluded == {"1", "2", "3"}
    assert chosen == ["4", "5"]


def test_groups_follow_the_unidic_categories() -> None:
    words = {
        w.surface: w for w in TAGGER("雨が降った。しかし東京で三人のトランプ社員がジョンに会った。")
    }

    assert GROUPS["格助詞"](words["が"].feature)
    assert GROUPS["接続詞"](words["しかし"].feature)
    assert GROUPS["名詞: 地名"](words["東京"].feature)
    assert GROUPS["名詞: 数詞"](words["三"].feature)
    assert GROUPS["名詞: 普通名詞"](words["雨"].feature)
    assert not GROUPS["名詞: 普通名詞"](words["東京"].feature)


def test_case_particle_no_is_not_chosen() -> None:
    """名詞と名詞をつなぐ「の」は、格助詞のグループから除く。"""
    vocabulary = {"格助詞": ["を", "に", "と"]}

    pair = make_pair("東京の会議。", "格助詞", vocabulary, char_count, TAGGER, random.Random(0))

    assert pair is None


def test_conjunction_in_the_middle_of_a_sentence_is_not_chosen() -> None:
    """文の途中で語と語をつなぐ接続詞 (「および」など) は、文と文をつながない。"""
    vocabulary = {"接続詞": ["また", "かつ"]}

    pair = make_pair(
        "雨が降った。医療および臨床の仕事がある。",
        "接続詞",
        vocabulary,
        char_count,
        TAGGER,
        random.Random(0),
    )

    assert pair is None


@pytest.mark.parametrize("text", ["ãƒžイクの説明", "価格はÂ£10です。", "それは\ufffdです。"])
def test_garbled_text_is_detected(text: str) -> None:
    assert is_garbled(text)


def test_ordinary_text_is_not_garbled() -> None:
    assert not is_garbled("DNA の研究は、1953 年に始まった。")


def test_conjunction_outside_the_fixed_list_is_not_chosen() -> None:
    """文の頭でも、固定の 8 語にない接続詞 (翻訳の崩れから来た「および」など) は選ばない。"""
    vocabulary = {"接続詞": ["そして", "ただし"]}

    pair = make_pair(
        "胸水は二つある。および滲出性の胸水。",
        "接続詞",
        vocabulary,
        char_count,
        TAGGER,
        random.Random(0),
    )

    assert pair is None


def write_collection(path: Path, count: int) -> None:
    path.write_text("".join(f"{i}\t文書{i}です。\n" for i in range(count)), encoding="utf-8")


def test_shuffled_documents_are_reproducible_and_cover_every_candidate(tmp_path: Path) -> None:
    """並びの偏りを避けるため、未学習の文書全体をシードで並べ替えてから先頭から使う。"""
    collection = tmp_path / "collection.tsv"
    write_collection(collection, 50)
    excluded = {"3", "7"}

    first = shuffled_documents(collection, excluded, seed=0)
    again = shuffled_documents(collection, excluded, seed=0)
    other = shuffled_documents(collection, excluded, seed=1)

    assert first == again
    assert first != other
    assert sorted(doc_id for doc_id, _ in first) == sorted(
        str(i) for i in range(50) if str(i) not in excluded
    )
    assert [doc_id for doc_id, _ in first] != [str(i) for i in range(50) if str(i) not in excluded]


def test_shuffled_documents_leave_out_garbled_text(tmp_path: Path) -> None:
    collection = tmp_path / "collection.tsv"
    collection.write_text("1\t普通の文書。\n2\t価格はÂ£10です。\n", encoding="utf-8")

    assert shuffled_documents(collection, set(), seed=0) == [("1", "普通の文書。")]


def test_count_vocabulary_counts_only_candidates_and_skips_garbled_text() -> None:
    counts = count_vocabulary(
        ["東京で会議があった。東京へ行く。", "価格はÂ£10で、東京にある。"], TAGGER
    )

    assert counts["名詞: 地名"]["東京"] == 2
    assert counts["格助詞"]["で"] == 1
    assert counts["格助詞"]["の"] == 0


def test_check_counts_refuses_a_group_short_of_pairs() -> None:
    """件数が足りないまま、既存のペアを上書きしない。"""
    pairs = {"格助詞": [{}] * 3, "接続詞": [{}] * 2}

    check_counts(pairs, 2)
    with pytest.raises(ValueError, match="格助詞"):
        check_counts(pairs, 4)


@pytest.mark.parametrize("value", ["0", "-3"])
def test_per_group_refuses_a_count_below_one(value: str) -> None:
    """0 件以下を受け付けると、件数の確認を素通りして全グループを空で上書きする。"""
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int(value)


def test_per_group_accepts_a_positive_count() -> None:
    assert positive_int("2000") == 2000


@pytest.mark.parametrize(
    ("before", "expected"),
    [
        ("手法を述べた。", True),
        ("手法を述べた.　", True),
        ("手法を述べた(図1). ", True),
        ("手法を述べた．", True),  # noqa: RUF001
        ("手法を述べた,", False),
        ("精度は3.", False),
        ("K. Tanaka et al. ", False),
        ("", False),
    ],
)
def test_sentence_starts_right_after_a_japanese_period(before: str, expected: bool) -> None:
    assert is_sentence_start(before + "また", len(before)) is expected
