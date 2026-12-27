"""The check of the Eval Builder with a real model, here with a scripted one: what counts as
right, what its cases hold, and that a model that stops is counted and never ends the check."""

from __future__ import annotations

import copy
import functools
import json
from typing import TYPE_CHECKING, Any

import pytest

from evals import builder
from evals.replay_evals import TABLES
from iterate.core import evals
from iterate.core.eval_words import Reading
from iterate.schemas.llm import ChatResponse, Message, ToolCall, ToolSpec
from tests.unit import evals_fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_CASES = json.loads(builder.CASES.read_text(encoding="utf-8"))
_WORSE = (
    "they use it to: call them\n{first}: a call\n{second}: a loss\nworse mistake: {worse}, because"
)


class _Model:
    """Says ``worse`` of the two mistakes, or what a talk with these words in it is answered
    with."""

    model = "scripted"

    def __init__(self, worse: str = "missed", **answers: str) -> None:
        self.worse, self.answers = worse, answers
        self.asked: list[str] = []

    def chat(
        self, messages: list[Message], *, tools: list[ToolSpec] | None = None, **_: Any
    ) -> ChatResponse:
        said = str(messages[-1].content)
        self.asked.append(said)
        if tools is not None:
            first = tools[0].name
            given = {"kind": self.answers.get("kind", "evals")} if first == "route_message" else {}
            name = first if given else "write_evals"
            return ChatResponse(
                model=self.model, tool_calls=[ToolCall(id="1", name=name, arguments=given)]
            )
        return ChatResponse(model=self.model, content=self._lines(said))

    def _lines(self, said: str) -> str:
        if "THE TWO MISTAKES" in said:
            first, second = (
                line[2:].partition(": ")[0] for line in said.splitlines() if line[:6] == "- real"
            )
            worse = {"missed": second, "false alarm": first}.get(self.worse, self.worse)
            return _WORSE.format(first=first, second=second, worse=worse) + " it costs more"
        if "THE VALUES OF" in said:
            return "A: it burst\nB: it held"
        if "Now pick the groups" in said:
            return "watch: group 1"
        return self.answers.get("typed", "one row is: a pipe\n1: a pipe")


@functools.cache
def _table() -> dict[str, Any]:
    """A table with codes for labels, and enough rows of both in a small holdout."""
    codes = [table for table in _CASES["tables"] if table["rarer"].isdigit()]
    return dict(max(codes, key=lambda table: table["share_of_rarer"]))


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(builder, "TRAIN", 600)
    monkeypatch.setattr(builder, "HELD", 300)


# ─── its tables ──────────────────────────────────────────────────────────────


def test_a_made_up_table_has_the_share_and_the_columns_it_says() -> None:
    table = _table()
    one, again, other = (builder.rows_of(table, seed) for seed in (0, 0, 1))
    assert one.data_hash == again.data_hash != other.data_hash
    assert (one.n_train, one.n_test) == (builder.TRAIN, builder.HELD)
    named = [column["name"] for column in table["numbers"] + table["texts"]]
    assert [*one.train_features.columns] == named
    share = (one.train_target.astype(str) == table["rarer"]).mean()
    assert share == pytest.approx(table["share_of_rarer"], abs=0.02)


def test_the_cases_are_whole() -> None:
    tables, screens, sentences = _CASES["tables"], _CASES["screens"], _CASES["sentences"]
    costs = [builder.COSTS_MORE[table["costs_more"]] for table in tables]
    assert {side: costs.count(side) for side in builder.SIDES} == {
        "missed": 9,
        "false alarm": 9,
        "neither": 6,
    }
    assert all(table["use_where_a_miss_costs_more"] for table in tables)
    assert all(table["use_where_a_false_alarm_costs_more"] for table in tables)
    assert {*screens} == {each["table"] for each in sentences} <= {*TABLES}
    asks = [builder.asks_for(each) for each in sentences]
    assert len(asks) == 84
    assert asks.count("typed: other changes") == 48
    assert asks.count("typed: nothing to change") == 18
    assert len({each["id"] for each in sentences}) == 84


# ─── the first screen ────────────────────────────────────────────────────────


@pytest.mark.usefixtures("small")
def test_a_table_is_asked_about_seven_times() -> None:
    model = _Model("missed")
    got = builder.ask_screen(model, _table())
    want = builder.SIDES[builder.COSTS_MORE[_table()["costs_more"]]]
    assert [answer.asks for answer in got] == [
        "first screens it wrote",
        *["what a label stands for"] * 2,
        *[f"its guess, where {want}"] * 2,
        "your line on its use, where a miss costs more",
        "your line on its use, where a false alarm costs more",
    ]
    assert [answer.right for answer in got[-2:]] == [True, False]
    assert {answer.right for answer in got[1:3]} == {None}
    assert (got[1].got, got[1].want) == ("it burst", _table()["meaning_of_rarer"])
    # The second guess is on other rows, with what the first screen said of the labels.
    second = [said for said in model.asked if "THE TWO MISTAKES" in said][1]
    assert "it burst" in second


@pytest.mark.usefixtures("small")
def test_a_model_that_stops_is_counted_as_wrong_and_says_why() -> None:
    class Gone(_Model):
        def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
            raise TimeoutError("no answer")

    got = builder.ask_screen(Gone(), _table())
    assert [answer.right for answer in got] == [False] * 5
    assert all("no answer" in answer.got for answer in got)


# ─── what people type ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def screen() -> builder.Screen:
    look = fx.look()
    return builder.Screen(look, evals.by_code(look))


_NOT_RED = "watch y = no where colour in ['blue', 'green']"


def _said(*readings: list[str]) -> dict[str, Any]:
    return {"id": "x-1", "typed": "the yearly ones, please", "readings": [*readings]}


@pytest.mark.parametrize(
    ("typed", "readings", "right", "got"),
    [
        # Two rules for the same rows are one wish.
        ("watch y = no where colour != 'red'", [[_NOT_RED]], True, ""),
        ("watch y = no where colour == 'red'", [[_NOT_RED]], False, "misread: "),
        ("say: They are on it.", [["y = no must not get worse"]], False, "nothing changed: "),
        ("say: They are on it.", [[]], True, "nothing changed: "),
        ("y = no must not get worse", [["drop group 1"], ["y = no must not get worse"]], True, ""),
    ],
)
def test_a_sentence_is_held_against_what_it_may_come_to(
    screen: builder.Screen, typed: str, readings: list[list[str]], right: bool, got: str
) -> None:
    answer = builder.ask_words(_Model(typed=typed), _said(*readings), screen)
    assert answer.right is right, answer
    assert answer.got.startswith(got)


def test_what_code_reads_costs_no_call(screen: builder.Screen) -> None:
    model = _Model()
    line = "y = no must not get worse"
    answer = builder.ask_words(model, _said([line]) | {"typed": line}, screen)
    assert (answer.right, model.asked) == (True, [])


def test_a_wish_that_cannot_be_done_is_right_when_the_person_is_told(
    screen: builder.Screen,
) -> None:
    few = "watch y = yes where x > 4.2"
    want = screen.after([few])
    (why,) = want.refused
    assert want.evals == screen.now
    assert screen.is_it(Reading(said=why), want)
    assert screen.is_it(Reading(said="There are too few of those rows."), want)
    assert not screen.is_it(Reading(said="No."), want)
    dropped = screen.after(["drop group 1"]).evals
    assert not screen.is_it(Reading(dropped, why), want)
    both = screen.after(["drop group 1", few])
    assert screen.is_it(Reading(dropped, why), both)
    assert not screen.is_it(Reading(dropped), both)


@pytest.mark.parametrize(
    ("kind", "readings", "right"),
    [
        ("evals", [["drop group 1"]], True),
        ("rule", [["drop group 1"]], False),
        ("rule", [[]], None),
    ],
)
def test_a_line_typed_while_a_run_goes_is_a_change_or_not(
    kind: str, readings: list[list[str]], right: bool | None
) -> None:
    answer = builder.ask_kinds(_Model(kind=kind), _said(*readings), "f1 of yes")
    assert (answer.right, answer.got) == (right, kind)


# ─── the page ────────────────────────────────────────────────────────────────


def test_the_page_counts_each_question_and_lists_what_was_wrong() -> None:
    answers = [
        builder.Answer("a", "one", True, "x", seconds=2.0),
        builder.Answer("a", "two", False, "misread: group 1 is gone", "watch it", 9.0),
        builder.Answer("a", "three", False, "nothing changed: no", "watch it", 3.0),
        builder.Answer("b", "four, 1", None, "it burst", "a pipe that broke"),
        builder.Answer("b", "four, 0", None, "it held", "one that did not"),
        *[builder.Answer("c", str(n), None, "rule") for n in range(3)],
    ]
    assert builder.page(answers) == [
        "a: 1 of 3, 1 misread, 1 not understood, 2 to 9 s each",
        "  two\n      misread: group 1 is gone\n      want: watch it",
        "  three\n      nothing changed: no\n      want: watch it",
        "b: 2",
        "  four, 1: it burst   (it is: a pipe that broke)",
        "  four, 0: it held   (it is: one that did not)",
        "c: 3: 3 rule",
    ]


@pytest.mark.usefixtures("small")
def test_a_whole_check_names_what_it_leaves_out_and_keeps_every_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = copy.deepcopy(_CASES)
    cases["tables"] = [_table()]
    cases["sentences"] = [each for each in cases["sentences"] if each["table"] != "churn"][:3]
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    monkeypatch.setattr(builder, "CASES", tmp_path / "cases.json")
    asked: list[tuple[str, str | None]] = []

    def build(backend: str, *, model: str, base_url: str | None, api_key: str | None) -> _Model:
        asked.append((backend, base_url))
        return _Model()

    monkeypatch.setattr("iterate.llm.factory.build_client", build)

    kept, examples = tmp_path / "kept.json", str(tmp_path)
    assert builder.main(["scripted", "--examples", examples, "--json", str(kept)]) == 0

    said = capsys.readouterr().out
    assert "scripted: no API fees" in said
    assert f"left out, not in {examples}: churn, adult, heart, phones, laptops" in said
    assert "first screens it wrote: 1 of 1" in said
    assert "$0.0000" in said
    answers = json.loads(kept.read_text())["answers"]
    assert len(answers) == 7 + 3
    assert {"asks", "case", "right", "got", "want", "seconds"} == {*answers[0]}

    there = ["--backend", "openai-compatible", "--base-url", "http://localhost:1/v1"]
    assert builder.main(["scripted", "--only", "kinds", *there, "--examples", examples]) == 0
    assert asked == [("ollama", None), ("openai-compatible", "http://localhost:1/v1")]
