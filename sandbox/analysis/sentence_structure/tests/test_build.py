"""作った組が、語や文字の一致だけでは選べず、ドメインの数がそろうことを確かめる。"""

from __future__ import annotations

from collections import Counter

import pytest
import yaml

from analysis.module_response.pairs import new_tagger
from analysis.sentence_structure.build import (
    DOCUMENT_KEYS,
    LEXICON,
    OPPOSITE_KEYS,
    Row,
    build,
    select,
)
from analysis.sentence_structure.check import is_tied, same_words
from analysis.sentence_structure.patterns import (
    DIFFERENT_WORDS,
    FILE_NAMES,
    ONE_ORDER,
    Candidate,
    negate,
)

NO_OPPOSITE = ONE_ORDER | {"起点と着点", "属性の対応", "照応", "主題と言及"}
"""関係を逆に聞く質問を足さないパターン (ADR-0050)。"""

PER_DOMAIN = 50
TAGGER = new_tagger()


@pytest.fixture(scope="module")
def rows() -> dict[str, list[Row]]:
    return build(yaml.safe_load(LEXICON.read_text(encoding="utf-8")), PER_DOMAIN, seed=42)


def _queries(row: Row) -> list[str]:
    return [row["query"], row["reverse_query"]]


def _opposites(row: Row) -> list[str]:
    return [row[key] for key in OPPOSITE_KEYS if key in row]


def _documents(row: Row) -> list[tuple[str, str]]:
    """語順ごとの (正解, 不正解)。"""
    texts = [row[key] for key in DOCUMENT_KEYS if key in row]
    return list(zip(texts[::2], texts[1::2], strict=True))


def _tokenize(text: str) -> list[str]:
    return [word.surface for word in TAGGER(text)]


def test_verbatim_query_is_not_tied() -> None:
    documents = ("甲社が乙社を買収した。", "乙社が甲社を買収した。")
    assert not is_tied("乙社を買収した会社", *documents)
    assert is_tied("乙社はどこに買収されたか", *documents)


@pytest.mark.parametrize(
    ("verb", "negated"),
    [("使える", "使えない"), ("参加できる", "参加できない"), ("決まる", "決まらない")],
)
def test_negate_follows_the_conjugation(verb: str, negated: str) -> None:
    assert negate(verb) == negated


@pytest.mark.parametrize("pattern", FILE_NAMES)
def test_domains_have_equal_counts(rows: dict[str, list[Row]], pattern: str) -> None:
    assert set(Counter(row["domain"] for row in rows[pattern]).values()) == {PER_DOMAIN}
    assert len(rows[pattern]) == 4 * PER_DOMAIN


@pytest.mark.parametrize("pattern", FILE_NAMES)
def test_queries_and_documents_are_unique(rows: dict[str, list[Row]], pattern: str) -> None:
    queries = [query for row in rows[pattern] for query in _queries(row)]
    opposites = [query for row in rows[pattern] for query in _opposites(row)]
    documents = [text for row in rows[pattern] for order in _documents(row) for text in order]
    assert len(queries) == len(set(queries))
    assert len(opposites) == len(set(opposites))
    assert len(documents) == len(set(documents))


@pytest.mark.parametrize("pattern", [p for p in FILE_NAMES if p not in DIFFERENT_WORDS])
def test_overlap_does_not_reveal_positive(rows: dict[str, list[Row]], pattern: str) -> None:
    for row in rows[pattern]:
        for documents in _documents(row):
            assert same_words(*documents, _tokenize), row
            assert all(is_tied(query, *documents) for query in _queries(row) + _opposites(row)), row


@pytest.mark.parametrize("pattern", FILE_NAMES)
def test_structure_patterns_have_two_orders(rows: dict[str, list[Row]], pattern: str) -> None:
    orders = 1 if pattern in ONE_ORDER else 2
    assert {len(_documents(row)) for row in rows[pattern]} == {orders}


@pytest.mark.parametrize("pattern", FILE_NAMES)
def test_only_reversible_patterns_have_opposites(rows: dict[str, list[Row]], pattern: str) -> None:
    count = 0 if pattern in NO_OPPOSITE else 2
    assert {len(_opposites(row)) for row in rows[pattern]} == {count}


@pytest.mark.parametrize(
    ("pattern", "query", "opposite"),
    [
        ("能動", "患者は誰に侮辱されたか", "患者は誰を侮辱したか"),
        ("授受", "店員は誰から包装の仕方を学んだか", "店員は誰に包装の仕方を教えたか"),
        ("比較", "価格で香水を上回るのはどの商品か", "価格で香水を下回るのはどの商品か"),
        (
            "理由 (ので)",
            "なぜ工場の営業担当が辞めたか",
            "工場の営業担当が辞めた結果、何が起きたか",
        ),
        ("時間の前後", "百貨店で給与計算の前に何を行うか", "百貨店で給与計算の後に何を行うか"),
        ("条件", "出社の日に使えるのはどの端末か", "出社の日に使えないのはどの端末か"),
        ("条件", "市民が無料で入れるのはどの施設か", "市民の入場が有料になるのはどの施設か"),
        (
            "否定の範囲",
            "印紙なしで提出できるのはどの書類か",
            "印紙なしでは提出できないのはどの書類か",
        ),
        ("除外", "会員が受け取れるのはどの特典か", "会員が受け取れないのはどの特典か"),
    ],
)
def test_the_opposite_asks_the_reversed_relation(
    rows: dict[str, list[Row]], pattern: str, query: str, opposite: str
) -> None:
    # 正解と不正解を入れ替えた組では、逆クエリの方に入る
    asked = {
        question: reversed_question
        for row in rows[pattern]
        for question, reversed_question in zip(_queries(row), _opposites(row), strict=True)
    }
    assert asked[query] == opposite


def _marker(row: Row) -> str:
    """2 つのクエリで違う部分のうち、文書にそのまま出る、先頭からの最も長い部分。"""
    a, b = (_tokenize(query) for query in _queries(row))
    while a and b and a[0] == b[0]:
        a, b = a[1:], b[1:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    text = "".join(a or b)
    return next(text[:n] for n in range(len(text), 0, -1) if text[:n] in row["positive"])


# 属性の対応は、2 つのクエリの違う語 (場所) が、正解と不正解で同じ位置にある
@pytest.mark.parametrize("pattern", [p for p in FILE_NAMES if p not in ONE_ORDER | {"属性の対応"}])
def test_position_does_not_reveal_positive(rows: dict[str, list[Row]], pattern: str) -> None:
    for row in rows[pattern]:
        word = _marker(row)
        first, second = (
            # 「この郵便物は、郵便局から」のように前にも出る語があるため、最後の位置で比べる
            positive.rindex(word) < negative.rindex(word)
            for positive, negative in _documents(row)
        )
        assert first != second, row


def test_select_limits_uses_of_same_kind() -> None:
    def candidate(kind: str, i: int) -> Candidate:
        return Candidate(
            kind,
            f"問い{kind}{i}",
            f"逆の問い{kind}{i}",
            {"定義": ((f"正解{kind}{i}", f"不正解{kind}{i}"),)},
        )

    candidates = [candidate("甲", i) for i in range(5)] + [candidate("乙", i) for i in range(5)]
    kinds: Counter[str] = Counter({"乙": 1})
    selected = select(candidates, 3, set(), kinds, _tokenize)
    assert [c.kind for c in selected] == ["甲", "乙", "甲"]
    assert kinds == {"甲": 2, "乙": 2}
    with pytest.raises(ValueError, match="型を増やしてください"):
        select(candidates, 1, set(), kinds, _tokenize)


def test_same_seed_gives_same_data(rows: dict[str, list[Row]]) -> None:
    assert rows == build(yaml.safe_load(LEXICON.read_text(encoding="utf-8")), PER_DOMAIN, seed=42)
