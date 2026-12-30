"""KNP の解析結果から、入れ替えられる語を取り出す (ADR-0047)。

- 主格・補語: 解析格がガ・ヲ・ニの文節の、複合語全体。助詞・句読点・外側の括弧は含めない
- 述語: 用言が動詞の文節の動詞。「読み込む」のように続く動詞は 1 つの語とし、「名詞 + する」は
  名詞の部分だけを取り出す

途中に括弧や読点が入る複合語は、入れ替えると括弧の対応や文の区切りが崩れるので取り出さない。
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import takewhile

SUBJECT = "主格"
PREDICATE = "述語"
COMPLEMENT = "補語"
OPERATIONS = (SUBJECT, PREDICATE, COMPLEMENT)

_OPERATION_OF_CASE = {"ガ": SUBJECT, "ヲ": COMPLEMENT, "ニ": COMPLEMENT}
_CASE = re.compile("<解析格:([^>]+)>")
_LEMMA = re.compile('[ "]代表表記:([^ "]+)')
_NOUN_PARTS = {"名詞", "接頭辞", "接尾辞", "未定義語"}
_JOINERS = {"空白", "記号"}
_AFTER_NOUN = {"助詞", "判定詞", "特殊"}


@dataclass(frozen=True)
class Morpheme:
    surface: str
    base: str
    pos: str
    subpos: str
    form: str
    lemma: str
    start: int

    @property
    def end(self) -> int:
        return self.start + len(self.surface)


@dataclass(frozen=True)
class Phrase:
    """文節。tag は最後の基本句に付いた素性。"""

    tag: str
    morphemes: tuple[Morpheme, ...]


@dataclass(frozen=True)
class Candidate:
    """入れ替えられる語。

    kind が同じものどうしを入れ替える。lemma は、表記の違いを除いて同じ語かを見るのに使う。
    """

    operation: str
    kind: str
    lemma: str
    start: int
    end: int


def read_phrases(block: str, start: int) -> list[Phrase]:
    """`start` は、文が始まる位置。"""
    phrases: list[Phrase] = []
    tag, morphemes = "", list[Morpheme]()
    position = start
    for line in block.splitlines():
        if line.startswith(("# ", "@ ", ";;")):
            continue
        if line.startswith("* "):
            if morphemes:
                phrases.append(Phrase(tag, tuple(morphemes)))
            morphemes = []
        elif line.startswith("+ "):
            tag = line
        else:
            morpheme = _read_morpheme(line, position)
            morphemes.append(morpheme)
            position = morpheme.end
    if morphemes:
        phrases.append(Phrase(tag, tuple(morphemes)))
    return phrases


def _read_morpheme(line: str, start: int) -> Morpheme:
    fields = line.split(" ")
    lemma = _LEMMA.search(line)
    return Morpheme(
        surface=fields[0],
        base=fields[2],
        pos=fields[3],
        subpos=fields[5],
        form=fields[9],
        lemma=lemma[1] if lemma else fields[2],
        start=start,
    )


def candidates(phrases: Sequence[Phrase]) -> Iterator[Candidate]:
    for phrase in phrases:
        case = _CASE.search(phrase.tag)
        if case and case[1] in _OPERATION_OF_CASE and "<体言>" in phrase.tag:
            found = _noun(phrase.morphemes)
            if found:
                yield _candidate(_OPERATION_OF_CASE[case[1]], case[1], found)
        if "<用言:動>" in phrase.tag:
            yield from _verb(phrase.morphemes)


def _candidate(operation: str, kind: str, morphemes: Sequence[Morpheme]) -> Candidate:
    lemma = "+".join(m.lemma for m in morphemes)
    return Candidate(operation, kind, lemma, morphemes[0].start, morphemes[-1].end)


def _noun(morphemes: Sequence[Morpheme]) -> Sequence[Morpheme] | None:
    first, last = 0, len(morphemes)
    while last > first and morphemes[last - 1].pos in _AFTER_NOUN:
        last -= 1
    while first < last and morphemes[first].pos == "特殊":
        first += 1
    inside = morphemes[first:last]
    whole = all(m.pos in _NOUN_PARTS or m.subpos in _JOINERS for m in inside)
    return inside if inside and whole else None


def _verb(morphemes: Sequence[Morpheme]) -> Iterator[Candidate]:
    verbs = list(takewhile(lambda m: m.pos == "動詞", morphemes))
    if verbs:
        yield _candidate(PREDICATE, f"動詞 {verbs[-1].form}", verbs)
        return
    before = list(takewhile(lambda m: m.pos != "動詞", morphemes))
    if len(before) == len(morphemes) or morphemes[len(before)].base != "する":
        return
    noun = _noun(before)
    # 名詞と「する」の間に助詞などがあれば、「名詞 + する」ではない
    if noun and noun[-1] is before[-1]:
        yield _candidate(PREDICATE, f"サ変 {morphemes[len(before)].form}", noun)
