"""語の一覧から、22 パターンのクエリと、正解・不正解の文書を組み立てる。

文構造のパターンは、同じ意味の文書を 2 つの語順で作る。「質問の語が先に出る文書を選ぶ」のような、
語順だけの選び方では、両方の語順を同時に正解できないようにするため。
同じ語で比べるパターン (構文の 4 つ、因果の 2 つ) は、1 つの `Candidate` にまとめる。
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product
from typing import Any

Entry = dict[str, Any]
Names = Iterator[str]
Documents = tuple[str, str]
"""(正解, 不正解)。"""


@dataclass(frozen=True)
class Candidate:
    """`documents` は、パターン名から、語順ごとの (正解, 不正解) を引く。

    `kind` は文の型。名前や場所だけが違う候補は、同じ型になる。
    `opposites` は、`query` と `reverse_query` の、関係を逆に聞く質問 (ADR-0050)。
    """

    kind: str
    query: str
    reverse_query: str
    documents: dict[str, tuple[Documents, ...]]
    opposites: tuple[str, ...] = ()


Maker = Callable[[Entry, Names, random.Random, int], list[Candidate]]


def _mirrored(
    kind: str,
    query: Callable[[str, str], str],
    documents: dict[str, tuple[Callable[[str, str], str], ...]],
    a: str,
    b: str,
    opposite: Callable[[str, str], str] | None = None,
) -> Candidate:
    """不正解の文書と逆クエリを、2 つの語を入れ替えて作る。"""
    return Candidate(
        kind,
        query(a, b),
        query(b, a),
        {
            name: tuple((make(a, b), make(b, a)) for make in orders)
            for name, orders in documents.items()
        },
        (opposite(a, b), opposite(b, a)) if opposite else (),
    )


def _pair_kind(a: str, b: str) -> str:
    """2 つの語の組の型。並び順が逆でも同じ型にする。"""
    return "/".join(sorted((a, b)))


def _name_pairs(names: Names, suffix: str, count: int) -> list[tuple[str, str]]:
    return [(next(names) + suffix, next(names) + suffix) for _ in range(count)]


def _action(a: str, b: str, verb: str, who: str, wh: str, tail: str) -> Candidate:
    return _mirrored(
        verb,
        lambda _, b: f"{b}は{wh}に{verb}されたか",
        {
            "能動": (
                lambda a, b: f"{a}が{b}を{verb}した。",
                lambda a, b: f"{b}を{a}が{verb}した。",
            ),
            "関係節": (
                lambda a, b: f"{b}を{verb}した{a}が、{tail}。",
                lambda a, b: f"{a}が{verb}した{b}が、{tail}。",
            ),
            "名詞化": (
                lambda a, b: f"{a}による{b}の{verb}{{ending}}。",
                lambda a, b: f"{b}の、{a}による{verb}{{ending}}。",
            ),
            "受動": (
                lambda a, b: f"{b}が{a}に{verb}された。",
                lambda a, b: f"{a}に{b}が{verb}された。",
            ),
        },
        a,
        b,
        lambda _, b: f"{b}は{wh}を{verb}したか",
    )


def action_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["action"]["proper"]
    tails = entry["action"]["tails"]
    return [
        _action(a, b, e["verbs"][i % len(e["verbs"])], e["who"], e["wh"], rng.choice(tails))
        for i, (a, b) in enumerate(_name_pairs(names, e["suffix"], count))
    ]


def action_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["action"]["common"]
    tails = entry["action"]["tails"]
    return [
        _action(a, b, verb, who, wh, rng.choice(tails))
        for (a, b, who, wh), verb in product(e["pairs"], e["verbs"])
    ]


def _teach(a: str, b: str, topic: str) -> Candidate:
    return _mirrored(
        topic,
        lambda _, b: f"{b}は誰から{topic}を学んだか",
        {
            "授受": (
                lambda a, b: f"{b}が{a}に{topic}を教わった。",
                lambda a, b: f"{a}に{b}が{topic}を教わった。",
            )
        },
        a,
        b,
        lambda _, b: f"{b}は誰に{topic}を教えたか",
    )


def teach_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["teach"]
    return [
        _teach(a, b, e["topics"][i % len(e["topics"])])
        for i, (a, b) in enumerate(_name_pairs(names, e["suffix"], count))
    ]


def teach_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["teach"]
    return [_teach(a, b, topic) for (a, b), topic in product(e["pairs"], e["topics"])]


def _route(a: str, b: str, thing: str, verb: str, arrive: str) -> Candidate:
    return _mirrored(
        thing,
        lambda a, b: f"{a}を出て{b}に{arrive}のはどの{thing}か",
        {
            "起点と着点": (
                lambda a, b: f"この{thing}は、{a}から{b}へ{verb}。",
                lambda a, b: f"この{thing}は、{b}へ{a}から{verb}。",
            )
        },
        a,
        b,
    )


def route_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["route"]
    return [
        _route(a, b, *e["objects"][i % len(e["objects"])])
        for i, (a, b) in enumerate(_name_pairs(names, e["suffix"], count))
    ]


def route_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["route"]
    return [_route(a, b, *thing) for (a, b), things in e["pairs"] for thing in things]


def _compare(a: str, b: str, kind: str, adjective: str, measure: str) -> Candidate:
    return _mirrored(
        adjective,
        lambda _, b: f"{measure}で{b}を上回るのはどの{kind}か",
        {
            "比較": (
                lambda a, b: f"{a}は、{b}より{adjective}。",
                lambda a, b: f"{b}より{a}の方が、{adjective}。",
            )
        },
        a,
        b,
        lambda _, b: f"{measure}で{b}を下回るのはどの{kind}か",
    )


def compare_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["compare"]["proper"]
    return [
        _compare(a, b, e["kind"], *e["scales"][i % len(e["scales"])])
        for i, (a, b) in enumerate(_name_pairs(names, e["suffix"], count))
    ]


def compare_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["compare"]["common"]
    return [_compare(a, b, e["kind"], *scale) for (a, b), scale in product(e["pairs"], e["scales"])]


def relation_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["relation"]

    def make(a: str, b: str, thing: str, act: str) -> Candidate:
        return _mirrored(
            _pair_kind(a, b),
            lambda a, b: f"{a}から見て{b}にあたる人{act}のはどの{thing}か",
            {"「AのB」": (lambda a, b: f"この{thing}は、{a}の{b}{act}。",)},
            a,
            b,
        )

    return [make(*rng.sample(pair, 2), *scene) for pair, scene in product(e["pairs"], e["scenes"])]


def _layout(e: Entry, locations: tuple[str, str], contents: tuple[str, str]) -> Candidate:
    here, there = locations
    place, use = e["place"], e["use"]

    def query(content: str, location: str) -> str:
        return f"{content}を{location}で{use}のはどの{place}か"

    def document(a: str, b: str) -> str:
        return f"この{place}では、{here}に{a}が、{there}に{b}がある。"

    def reordered(a: str, b: str) -> str:
        return f"この{place}では、{there}に{b}が、{here}に{a}がある。"

    a, b = contents
    return Candidate(
        _pair_kind(a, b),
        query(a, here),
        query(a, there),
        {"属性の対応": ((document(a, b), document(b, a)), (reordered(a, b), reordered(b, a)))},
    )


def layout_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["layout"]
    return [
        _layout(e, locations, e["contents"][i % len(e["contents"])])
        for i, locations in enumerate(_name_pairs(names, e["suffix"], count))
    ]


def layout_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["layout"]
    return [
        _layout(e, locations, contents)
        for locations, contents in product(e["locations"], e["contents"])
    ]


def condition_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    # condition は (条件, 逆の条件, 条件の聞き方, 逆の条件の聞き方, 場面) の並び。
    # 場面は (物, つなぎの形, 言い切りの形, 逆の言い切りの形, 逆のつなぎの形)。
    # 逆の言い切りの形で聞くと助詞が合わない場面は、その 2 つの条件の聞き方を最後に足す
    return [
        Candidate(
            _pair_kind(a, b),
            f"{when}{verb}のはどの{thing}か",
            f"{otherwise}{verb}のはどの{thing}か",
            {
                "条件": (
                    (
                        f"この{thing}は、{a}なら{joined}、{b}なら{opposite}。",
                        f"この{thing}は、{b}なら{joined}、{a}なら{opposite}。",
                    ),
                    (
                        f"この{thing}は、{b}なら{opposite_joined}、{a}なら{verb}。",
                        f"この{thing}は、{a}なら{opposite_joined}、{b}なら{verb}。",
                    ),
                )
            },
            tuple(f"{asked}{opposite}のはどの{thing}か" for asked in reworded or (when, otherwise)),
        )
        for a, b, when, otherwise, frames in entry["condition"]
        for thing, joined, verb, opposite, opposite_joined, *reworded in frames
    ]


def _cause(frame: list[str], name: str, rng: random.Random) -> Candidate:
    cause, effect = rng.sample(_filled(frame, name), 2)
    return _mirrored(
        _pair_kind(*frame),
        lambda _, effect: f"なぜ{effect}か",
        {
            "理由 (ので)": (
                lambda cause, effect: f"{cause}ので、{effect}。",
                lambda cause, effect: f"{effect}のは、{cause}ためだ。",
            ),
            "接続詞の因果": (
                lambda cause, effect: f"{cause}。そのため、{effect}。",
                lambda cause, effect: f"{effect}。これは、{cause}ためだ。",
            ),
        },
        cause,
        effect,
        lambda _, effect: f"{effect}結果、何が起きたか",
    )


def _subjects(entry: Entry, names: Names, count: int) -> list[str]:
    return [next(names) + entry["suffix"] for _ in range(count)]


def _split(frame: list[Any], default: list[Any]) -> tuple[list[str], list[Any]]:
    """型を、文の部分と、普通名詞のときに組み合わせてよい語に分ける。"""
    if isinstance(frame[-1], list):
        return frame[:-1], frame[-1]
    return frame, default


def _with_subjects(frames: list[Any], subjects: list[Any]) -> list[tuple[Any, list[str]]]:
    return [
        (subject, texts)
        for frame in frames
        for texts, allowed in [_split(frame, subjects)]
        for subject in allowed
    ]


def _filled(templates: Any, name: str) -> list[str]:
    return [template.replace("{N}", name) for template in templates]


def cause_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["cause"]
    return [
        _cause(_split(e["frames"][i % len(e["frames"])], [])[0], name, rng)
        for i, name in enumerate(_subjects(e, names, count))
    ]


def cause_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["cause"]
    return [_cause(frame, name, rng) for name, frame in _with_subjects(e["frames"], e["subjects"])]


def _order(place: str, a: str, b: str) -> Candidate:
    return _mirrored(
        _pair_kind(a, b),
        lambda _, b: f"{place}で{b}の前に何を行うか",
        {
            "時間の前後": (
                lambda a, b: f"{place}では、{a}を行った後に、{b}を行う。",
                lambda a, b: f"{place}では、{b}を行う前に、{a}を行う。",
            )
        },
        a,
        b,
        lambda _, b: f"{place}で{b}の後に何を行うか",
    )


def order_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["order"]
    return [
        _order(place, *rng.sample(_split(e["pairs"][i % len(e["pairs"])], [])[0], 2))
        for i, place in enumerate(_subjects(e, names, count))
    ]


def order_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["order"]
    return [
        _order(place, *rng.sample(pair, 2))
        for place, pair in _with_subjects(e["pairs"], e["subjects"])
    ]


def negate(verb: str) -> str:
    """「使える」を「使えない」、「決まる」を「決まらない」にする。"""
    stem = verb.removesuffix("る")
    is_ichidan = stem[-1] in "いきぎしじちにびみりえけげせぜてでねべめれ"
    return f"{stem}{'' if is_ichidan else 'ら'}ない"


def negation_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["negation"]
    use, not_use = e["verb"]

    def make(a: str, b: str, thing: str, possible: str) -> Candidate:
        return _mirrored(
            _pair_kind(a, b),
            lambda _, b: f"{b}なしで{possible}のはどの{thing}か",
            {
                "否定の範囲": (
                    lambda a, b: f"この{thing}は、{a}を{use}が、{b}は{not_use}。",
                    lambda a, b: f"この{thing}は、{b}は{not_use}が、{a}を{use}。",
                )
            },
            a,
            b,
            lambda _, b: f"{b}なしでは{negate(possible)}のはどの{thing}か",
        )

    return [make(*rng.sample(pair, 2), *frame) for pair, frames in e["pairs"] for frame in frames]


def exclusion_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["exclusion"]

    def make(group: str, thing: str, stem: str) -> Candidate:
        return _mirrored(
            _pair_kind(thing, stem),
            lambda a, _: f"{a}が{stem}るのはどの{thing}か",
            {
                "除外": (
                    lambda a, b: f"この{thing}は、{a}は{stem}、{b}は{stem}ない。",
                    lambda a, b: f"この{thing}は、{b}は{stem}ず、{a}は{stem}る。",
                )
            },
            f"{group}以外",
            group,
            lambda a, _: f"{a}が{stem}ないのはどの{thing}か",
        )

    return [make(group, *frame) for group, frame in _with_subjects(e["frames"], e["groups"])]


def _attribute_query(name: str, attribute: str, wh: str) -> str:
    return f"{name}の{attribute}は{wh}"


def anaphora_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["anaphora"]
    candidates = []
    for i, (a, b) in enumerate(_name_pairs(names, e["suffix"], count)):
        attribute, value, wh = e["attributes"][i % len(e["attributes"])]
        first, second = rng.sample(e["first"], 2)
        forward = f"{a}は{first}。{b}は{second}。"
        backward = f"{b}は{second}。{a}は{first}。"
        latter = f"後者の{attribute}は{value}だ。"
        former = f"前者の{attribute}は{value}だ。"
        candidates.append(
            Candidate(
                attribute,
                _attribute_query(b, attribute, wh),
                _attribute_query(a, attribute, wh),
                {
                    "照応": (
                        (forward + latter, backward + latter),
                        (backward + former, forward + former),
                    )
                },
            )
        )
    return candidates


def _mention(a: str, b: str, main: str, aside: str, attribute: str, wh: str) -> Candidate:
    return _mirrored(
        main,
        lambda a, _: _attribute_query(a, attribute, wh),
        {
            "主題と言及": (
                lambda a, b: f"{a}は{main}。{b}{aside}。",
                lambda a, b: f"{b}{aside}{a}は、{main}。",
            )
        },
        a,
        b,
    )


def mention_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["mention"]
    return [
        _mention(a, b, *e["frames"][i % len(e["frames"])])
        for i, (a, b) in enumerate(_name_pairs(names, e["suffix"], count))
    ]


def mention_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["mention"]
    return [
        _mention(a, b, *frame) for (a, b), frame in _with_subjects(e["common_frames"], e["pairs"])
    ]


def _definition(name: str, definition: str, text: str, question: str) -> Candidate:
    return Candidate(
        definition,
        f"{name}とは何か",
        question.replace("{N}", name),
        {"定義": ((f"{name}は、{definition}である。", f"{name}は、{text}。"),)},
    )


def definition_proper(
    entry: Entry, names: Names, rng: random.Random, count: int
) -> list[Candidate]:
    e = entry["definition"]
    return [
        _definition(name, *e["frames"][i % len(e["frames"])])
        for i, name in enumerate(_subjects(e, names, count))
    ]


def definition_common(
    entry: Entry, names: Names, rng: random.Random, count: int
) -> list[Candidate]:
    e = entry["definition"]
    # 別の観点の文も、同じものを 2 回までにする
    mentions = rng.sample(e["mentions"] * 2, len(e["terms"]))
    return [
        _definition(term, definition, *mention)
        for (term, definition), mention in zip(e["terms"].items(), mentions, strict=True)
    ]


def _reason(frame: list[str], name: str) -> Candidate:
    event, reason, time = _filled(frame, name)
    return Candidate(
        frame[0],
        f"なぜ{event}のか",
        f"{event}のはいつか",
        {"理由": ((f"{event}のは、{reason}ためである。", f"{event}のは、{time}である。"),)},
    )


def reason_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["reason"]
    return [
        _reason(_split(e["frames"][i % len(e["frames"])], [])[0], name)
        for i, name in enumerate(_subjects(e, names, count))
    ]


def reason_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["reason"]
    return [_reason(frame, name) for name, frame in _with_subjects(e["frames"], e["subjects"])]


def _method(frame: list[str], name: str) -> Candidate:
    goal, step, mention, question = _filled(frame, name)
    return Candidate(
        frame[0],
        f"どうやって{goal}か",
        f"{goal}{question}",
        {"方法": ((f"{goal}には{step}。", f"{goal}{mention}。"),)},
    )


def method_proper(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["method"]
    return [
        _method(_split(e["frames"][i % len(e["frames"])], [])[0], name)
        for i, name in enumerate(_subjects(e, names, count))
    ]


def method_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    e = entry["method"]
    return [_method(frame, name) for name, frame in _with_subjects(e["frames"], e["subjects"])]


def synonym_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    # frames は (問い方, 言い換えた語で書いた答え, 別の観点, その問い方, その答え) の並び
    return [
        Candidate(
            _pair_kind(word, reworded),
            f"{word}{ask}",
            f"{word}の{other}{other_ask}",
            {
                "同義語": (
                    (
                        f"{answer.replace('{S}', reworded)}。",
                        f"{word}の{other}{other_answer}。",
                    ),
                )
            },
        )
        for synonym in entry["synonyms"]
        for word, reworded in [synonym["words"]]
        for ask, answer, other, other_ask, other_answer in synonym["frames"]
    ]


def hyponym_common(entry: Entry, names: Names, rng: random.Random, count: int) -> list[Candidate]:
    # hyponyms は (下位語, 上位語, 問い方, 答えの続き, 別の問い方, その答えの続き) の並び
    return [
        Candidate(
            f"{word}{ask}",
            f"{word}{ask}",
            f"{word}{other_ask}",
            {"上位語と下位語": ((f"{broader}{answer}。", f"{word}{other_answer}。"),)},
        )
        for word, broader, ask, answer, other_ask, other_answer in entry["hyponyms"]
    ]


FAMILIES: list[tuple[tuple[str, ...], dict[str, Maker]]] = [
    (("定義",), {"固有名詞": definition_proper, "普通名詞": definition_common}),
    (("理由",), {"固有名詞": reason_proper, "普通名詞": reason_common}),
    (("方法",), {"固有名詞": method_proper, "普通名詞": method_common}),
    (("主題と言及",), {"固有名詞": mention_proper, "普通名詞": mention_common}),
    (
        ("能動", "関係節", "名詞化", "受動"),
        {"固有名詞": action_proper, "普通名詞": action_common},
    ),
    (("起点と着点",), {"固有名詞": route_proper, "普通名詞": route_common}),
    (("比較",), {"固有名詞": compare_proper, "普通名詞": compare_common}),
    (("「AのB」",), {"普通名詞": relation_common}),
    (("属性の対応",), {"固有名詞": layout_proper, "普通名詞": layout_common}),
    (("条件",), {"普通名詞": condition_common}),
    (("理由 (ので)", "接続詞の因果"), {"固有名詞": cause_proper, "普通名詞": cause_common}),
    (("授受",), {"固有名詞": teach_proper, "普通名詞": teach_common}),
    (("時間の前後",), {"固有名詞": order_proper, "普通名詞": order_common}),
    (("否定の範囲",), {"普通名詞": negation_common}),
    (("除外",), {"普通名詞": exclusion_common}),
    (("照応",), {"固有名詞": anaphora_proper}),
    (("同義語",), {"普通名詞": synonym_common}),
    (("上位語と下位語",), {"普通名詞": hyponym_common}),
]
"""同じ語で比べるパターンの組と、名詞の種類ごとの作り方。"""

ENDINGS = {"名詞化": ("があった", "が話題になった")}
"""文書の {ending} に、組の並び順で交互に入れる文末。"""
DIFFERENT_WORDS = frozenset({"定義", "理由", "方法", "同義語", "上位語と下位語"})
"""正解と不正解で語も違うパターン。"""
ONE_ORDER = DIFFERENT_WORDS | {"「AのB」"}
"""語順を 1 つしか作らないパターン。文構造の結論には使わず、参考にする。"""
FILE_NAMES = {
    "定義": "definition",
    "理由": "reason",
    "方法": "method",
    "主題と言及": "topic_mention",
    "能動": "active",
    "関係節": "relative_clause",
    "名詞化": "nominalization",
    "受動": "passive",
    "起点と着点": "source_goal",
    "比較": "comparison",
    "「AのB」": "genitive",
    "属性の対応": "attribute_binding",
    "条件": "condition",
    "理由 (ので)": "cause_clause",
    "接続詞の因果": "cause_conjunction",
    "授受": "receiving",
    "時間の前後": "temporal_order",
    "否定の範囲": "negation",
    "除外": "exclusion",
    "照応": "anaphora",
    "同義語": "synonym",
    "上位語と下位語": "hyponym",
}
