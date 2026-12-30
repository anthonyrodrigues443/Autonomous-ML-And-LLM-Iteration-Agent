"""The Eval Builder: what it asks a model, what it takes of the answers and what it never tells.
A made-up model plays every answer, beside bases that miss the rows a test says."""

from __future__ import annotations

import _thread
import asyncio
import functools
import json
import re
import signal
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import httpx
import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import dataset_from_frames
from iterate.core import eval_builder, eval_words, evals, weak_spots
from iterate.core.eval_builder import EvalBuilder, Stopped, can_ask
from iterate.core.evals import Evals, Look, Meaning, Notes
from iterate.core.groups import read
from iterate.schemas.llm import ChatResponse, Message, ToolCall, ToolSpec
from tests.unit import evals_fixtures as fx
from tests.unit.ollama_fixtures import body_of, error_of

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit


# ─── a model that plays its answers ──────────────────────────────────────────


class Sent(NamedTuple):
    """One call: the step it belongs to, and what the model was sent."""

    step: str
    messages: list[Message]
    tools: list[ToolSpec]
    temperature: float | None
    most: int | None

    @property
    def text(self) -> str:
        return "\n".join(message.content or "" for message in self.messages)

    @property
    def last(self) -> str:
        return self.messages[-1].content or ""

    @property
    def of_tools(self) -> str:
        """What the tools it could call say of themselves."""
        return "\n".join(f"{tool.description} {tool.parameters}" for tool in self.tools)

    @property
    def wrote(self) -> list[str]:
        """What stands in the fields of the calls it made."""
        calls = (call for message in self.messages for call in message.tool_calls)
        return [str(value) for call in calls for value in call.arguments.values()]


def one_of_each(messages: Sequence[Message]) -> str:
    """A watch line for the first group of each label on the list."""
    listed = (messages[1].content or "").partition("THE WEAK GROUPS CODE FOUND")[2]
    return "\n".join(
        f"watch: {one}" for one in re.findall(r"(?m)^(?:\S.*)?\n  (group \d+)", listed)
    )


# What tells the steps apart, the later one of a talk first.
ASKS = {
    "groups": "Now pick the groups to watch.",
    "means": "\nTHE VALUES OF ",
    "question": "\nTHE TWO MISTAKES ",
    "danger": "\nmost dangerous to overlook: LABEL OR none, ",
    "names": "\nTHE RULES\n",
}
ABOUT = "Reply with one word: wish, question, mistake, both or label."
ANSWERS: dict[str, Any] = {
    "about": "wish",
    "means": "A: they left\nB: they stayed",
    "look": ("write_evals", {}),
    "question": "they use it to: call them\nworse mistake: neither, because both cost the same",
    "danger": "most dangerous to overlook: none, because nobody is hurt",
    "groups": one_of_each,
    "names": "",
}


class Model:
    """A model that answers each step from a list of its own, the last answer again where that
    list is over. An answer is a text, a tool call as its name and fields, an error to raise, or
    a function of the messages that gives one of these."""

    model = "gemma4:12b"

    def __init__(self, **steps: Any) -> None:
        self.answers = {
            step: [*said] if isinstance(said, list) else [said]
            for step, said in (ANSWERS | steps).items()
        }
        self.sent: list[Sent] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        asked = [message.content or "" for message in messages if message.role == "user"]
        step = next((s for s, words in ASKS.items() if any(words in x for x in asked)), "look")
        step = "about" if (messages[0].content or "").endswith(ABOUT) else step
        self.sent.append(Sent(step, [*messages], [*(tools or [])], temperature, max_tokens))
        left = self.answers[step]
        said = left.pop(0) if len(left) > 1 else left[0]
        if callable(said):
            said = said(messages)
        if isinstance(said, BaseException):
            raise said
        if isinstance(said, ChatResponse):
            return said
        if isinstance(said, str):
            return ChatResponse(content=said, model=self.model)
        name, fields = said
        call = ToolCall(id=f"call {len(self.sent)}", name=name, arguments=fields)
        return ChatResponse(tool_calls=[call], model=self.model)

    def asked(self, step: str) -> list[Sent]:
        return [one for one in self.sent if one.step == step]


class Clock:
    """A clock that goes on only where a test says so."""

    now = 0.0

    def __call__(self) -> float:
        return self.now

    def after(self, seconds: float, said: Any) -> Callable[[Sequence[Message]], Any]:
        """An answer that takes so long, and a moment of the test's own time."""

        def answer(messages: Sequence[Message]) -> Any:
            self.now += seconds
            time.sleep(0.03)
            return said(messages) if callable(said) else said

        return answer


class Cells:
    """A Python session that prints the same for every cell, and runs no empty one."""

    said, missed, labels = "base_said", "wrong", (1, 0)

    def __init__(self, prints: str = "3 rows", rows: int = 1200) -> None:
        self.prints, self.rows = prints, rows
        self.ran: list[tuple[str, float]] = []

    def run(self, code: str, seconds: float) -> str:
        if code:
            self.ran.append((code, seconds))
        return self.prints


# ─── tables beside a made-up base ────────────────────────────────────────────


def beside(data: TabularDataset, said: Any, rows: np.ndarray | None = None) -> Look:
    """What code sees beside a base that gives these answers. ``rows``: the ones it was asked
    about, where that is not all of them."""
    rows = np.arange(data.n_train) if rows is None else rows
    truth, said, odds = data.train_target.to_numpy()[rows], np.asarray(said)[rows], None
    if data.task == "classification":
        truth, said = (np.array([str(x) for x in side], dtype=object) for side in (truth, said))
        odds = pd.DataFrame(0.5, index=range(len(truth)), columns=sorted({*truth}))
    first = weak_spots.First(said, truth, odds, rows)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weak_spots, "first_answers", lambda dataset: first)
        return evals.look_at(data)


def two_files(change: Callable[[pd.DataFrame], pd.DataFrame], share: float = 0.3) -> TabularDataset:
    """``fx.frame`` as a user's own two files, each with this change."""
    train, held = fx.frame(1200, share=share), fx.frame(600, share=share, seed=1)
    return dataset_from_frames(change(train), change(held), "y")


def mostly_wrong_in_year(data: TabularDataset) -> np.ndarray:
    """The rows a base misses that is good where plan is month and bad where it is year."""
    shares = np.where(data.train_features["plan"] == "year", 0.6, 0.05)
    return np.asarray(np.random.default_rng(3).random(len(shares)) < shares)


@functools.cache
def table(rare: str = "1", common: str = "0", share: float = 0.3) -> Look:
    """Two labels, and a base that mixes them up where plan is year."""
    names = {"yes": rare, "no": common}
    data = two_files(lambda rows: rows.assign(y=rows["y"].map(names)), share)
    truth, wrong = data.train_target.astype(str), mostly_wrong_in_year(data)
    return beside(data, np.where(wrong, truth.map({rare: common, common: rare}), truth))


@functools.cache
def three_labels() -> Look:
    data = two_files(lambda rows: rows.assign(y=np.where(rows["y"] == "yes", 2, rows["z"] > 0)))
    truth = data.train_target.astype(int)
    return beside(data, np.where(mostly_wrong_in_year(data), (truth + 1) % 3, truth))


@functools.cache
def a_number() -> Look:
    """A target that is a number, and a base that is further off where plan is year."""
    data = two_files(lambda rows: rows.assign(y=(100 * rows["x"] + 500).round(1)))
    off = np.random.default_rng(4).normal(0, 1, data.n_train)
    year = data.train_features["plan"] == "year"
    return beside(data, data.train_target + off * np.where(year, 60, 5))


@functools.cache
def many_kinds() -> Look:
    """A base that misses label 1 on many kinds of rows, ``a`` the biggest, ``b`` and ``c`` behind
    it, ``e`` the smallest, and label 0 on one small kind, ``f``."""

    def rows(many: int, seed: int) -> pd.DataFrame:
        rng, shares = np.random.default_rng(seed), {"a": 0.3, "b": 0.24, "c": 0.19, "d": 0.15}
        kinds = {
            kind: np.where(rng.random(many) < share, "on", "off")
            for kind, share in (shares | {"e": 0.12, "f": 0.1}).items()
        }
        z, y = rng.normal(size=many), (rng.random(many) < 0.35).astype(int)
        return pd.DataFrame({**kinds, "z": z, "y": y})

    data = dataset_from_frames(rows(3000, 0), rows(1500, 1), "y")
    x, truth = data.train_features, data.train_target
    on = (x[[*"abcde"]] == "on").any(axis=1)
    shares = np.where(truth == 1, np.where(on, 0.7, 0.02), np.where(x["f"] == "on", 0.25, 0.01))
    return beside(data, np.where(np.random.default_rng(5).random(3000) < shares, 1 - truth, truth))


@functools.cache
def six_labels() -> Look:
    """A base that is wrong where plan is year, on each of six labels."""
    kinds = np.array(["ash", "birch", "cedar", "elm", "fir", "oak"], dtype=object)
    draws = np.random.default_rng(6)
    data = two_files(lambda rows: rows.assign(y=kinds[draws.integers(0, 6, len(rows))]))
    at = np.searchsorted(kinds.astype(str), data.train_target.astype(str))
    return beside(data, kinds[(at + mostly_wrong_in_year(data)) % 6])


def on(kind: str) -> str:
    return f'{kind} == "on"'


YES, NO = {"label": "1"}, {"label": "0"}


def written(model: Model, look: Look, told: Notes | None = None, **agent: Any) -> Evals:
    """The evals it writes on top of code's own."""
    return EvalBuilder(model, **agent).write(look, evals.by_code(look), told)


def answered(look: Look, *calls: Any, **agent: Any) -> list[str]:
    """What each of these tool calls is answered with."""
    model = Model(look=[*calls, ("write_evals", {})])
    written(model, look, **agent)
    talk = model.asked("groups")[0].messages
    return [message.content or "" for message in talk if message.role == "tool"]


# ─── whether there is something to ask ───────────────────────────────────────


def each_so_often(labels: Sequence[Any], train: int, held: int) -> Look:
    """A table that has each of these labels this often on both sides, beside a base that is
    always right."""
    data = fx.sides([*labels] * train, [*labels] * held)
    return beside(data, data.train_target)


HALVES = [n + 0.5 for n in range(20)]


def test_there_is_something_to_ask_only_where_a_group_or_a_mistake_can_be_judged() -> None:
    assert can_ask(each_so_often([0, 1], 20, 30))
    assert not can_ask(each_so_often([0, 1], 60, 29))
    assert can_ask(each_so_often([0, 1, 2], 60, 30))
    assert not can_ask(each_so_often([0, 1, 2], 59, 30))
    assert can_ask(each_so_often(HALVES, 3, 2))
    assert not can_ask(each_so_often(HALVES, 3, 1))
    assert not can_ask(each_so_often(HALVES, 2, 2))


def test_a_table_too_small_for_a_group_is_asked_for_its_mistakes_alone() -> None:
    model = Model(question="they use it to: call\nworse mistake: real 1, said 0")
    out = written(model, each_so_often([0, 1], 59, 30))
    assert [sent.step for sent in model.sent] == ["means", "question"]
    assert (out.groups, out.mistake, out.by) == ((), "missed", "agent")


def test_there_is_nothing_to_ask_where_no_group_and_no_mistake_can_be_judged() -> None:
    rows = [f"answer {n}" for n in range(120)]
    free_text = Look(fx.sides(rows, rows[:60]), first=table().first)
    too_few = Look(fx.sides([0, 1] * 60, [0, 1] * 20), first=table().first)
    assert free_text.free_text
    assert not can_ask(free_text)
    assert not can_ask(too_few)
    assert not can_ask(replace(table(), first=None))
    assert can_ask(table())
    assert can_ask(three_labels())
    assert can_ask(a_number())


# ─── a whole job ─────────────────────────────────────────────────────────────


def test_its_evals_hold_what_it_decided_and_what_it_went_by() -> None:
    look, rule = table(), 'plan == "year" and z > 0'
    model = Model(
        means="A: the customer left\nB: the customer stayed",
        look=[("test_group", {"rule": rule, "label": "1"}), ("write_evals", {})],
        question="they use it to: call those who may leave\n"
        "worse mistake: real 1, said 0, because a lost customer costs more than a call",
        groups='watch: group 1\nwatch: y = 0 where plan == "year"',
        names="one row is: a customer\n1: customers who pay by the year\n2: yearly customers",
    )
    out = written(model, look)
    here, elsewhere = (f"{100 * x:.0f}" for x in _wrong(look, rule, "1"))
    records = int((look.rule(rule).mask(look.dataset.train_features) & (look.truth == "1")).sum())
    assert out == Evals(
        "f1 of 1",
        (evals.Bar("1"),),
        (
            evals.Group(
                'plan == "year"', "1", "plan is year", "customers who pay by the year", "agent"
            ),
            evals.Group('plan == "year"', "0", "plan is year", "yearly customers", "agent"),
        ),
        "agent",
        "a lost customer costs more than a call",
        main_by="agent",
        mistake="missed",
        notes=Notes(
            "gemma4:12b",
            "call those who may leave",
            "agent",
            (Meaning("1", "the customer left"), Meaning("0", "the customer stayed")),
            (
                f"{rule}: {records} training rows with y = 1; the base gets {here} of 100 wrong, "
                f"{elsewhere} elsewhere. WEAK: clearly worse here",
            ),
        ),
    )
    assert Evals.read(out.kept()) == out


def _wrong(look: Look, rule: str, label: str) -> tuple[float, float]:
    """How often the base is wrong on the rows of a label inside a rule, and on its others."""
    assert look.first is not None
    its, missed = look.truth == label, look.first.said != look.truth
    inside = look.rule(rule).mask(look.dataset.train_features)
    return float(missed[its & inside].mean()), float(missed[its & ~inside].mean())


def test_each_step_is_said_in_one_short_line_with_the_numbers_that_count() -> None:
    look, rule, steps = table(), 'plan == "year" and z > 0', list[str]()
    model = Model(
        look=[
            ("look_at_column", {"column": "x"}),
            ("test_group", {"rule": rule, "label": "1"}),
            ("run_cell", {"code": "print(3)"}),
            ("write_evals", {}),
        ],
        names="1: customers who pay by the year",
    )
    written(model, look, python=Cells(), say=steps.append)
    here, elsewhere = (f"{100 * x:.0f}" for x in _wrong(look, rule, "1"))
    assert steps == [
        "read what y = 1 and 0 may stand for",
        "looked at x",
        f"tested y = 1 where plan is year and z over 0: wrong on {here} of 100, elsewhere"
        f" {elsewhere}",
        "ran Python",
        "weighed the two mistakes",
        "picked 2 groups",
        "named 1 of 2",
    ]


@pytest.mark.parametrize(
    ("kinds", "said"),
    [
        ("abcf", "picked 4 groups"),
        ("af", "picked 2 groups, code added 2"),
        ("a", "picked 1 group, code added 3"),
        ("", "picked no group, code added 4"),
    ],
)
def test_the_step_on_the_groups_counts_as_many_as_the_screen_shows(kinds: str, said: str) -> None:
    steps = list[str]()
    lines = [f"watch: y = {int(kind != 'f')} where {on(kind)}" for kind in kinds]
    out = written(Model(groups="\n".join(lines) or "Sorry."), many_kinds(), say=steps.append)
    assert said in steps
    assert len(out.groups) == 4


def test_the_step_of_a_group_with_too_few_rows_has_no_numbers() -> None:
    look, steps = table(), list[str]()
    model = Model(look=[("test_group", {"rule": "z > 2.4", "label": "1"}), ("write_evals", {})])
    written(model, look, say=steps.append)
    assert steps[1] == "tested y = 1 where z over 2.4: too few rows to judge"


def test_a_step_keeps_its_numbers_where_the_rule_is_too_long_for_the_line() -> None:
    look, steps = table(), list[str]()
    rule = 'plan == "year" and z > -1.5 and x > -1.5 and colour in ["red", "green"] and z <= 2.5'
    model = Model(look=[("test_group", {"rule": rule, "label": "1"}), ("write_evals", {})])
    written(model, look, say=steps.append)
    here, elsewhere = (f"{100 * x:.0f}" for x in _wrong(look, rule, "1"))
    assert re.fullmatch(
        rf"tested y = 1 where plan is year and .+\.\.\.: wrong on {here} of 100, elsewhere {elsewhere}",
        steps[1],
    )
    assert len(steps[1]) <= 90


def test_a_number_is_watched_in_its_own_unit_and_no_mistake_is_asked_for() -> None:
    look, steps = a_number(), list[str]()
    rule = 'plan == "year" and z > 0'
    model = Model(
        look=[("test_group", {"rule": rule}), ("write_evals", {})],
        names="1: offers billed by the year",
    )
    out = written(model, look, say=steps.append)
    assert [sent.step for sent in model.sent] == ["look", "look", "groups", "names"]
    assert "watch: COLUMN > 10 and COLUMN ==" in model.asked("groups")[0].last
    assert all("label" not in tool.parameters["properties"] for tool in model.sent[0].tools)
    assert 'group 1: plan == "year": off by' in model.sent[0].text
    says = r"tested plan is year and z over 0: off by \d+, rows predicted alike by \d+"
    assert re.fullmatch(says, steps[0])
    assert steps[-1] == "named it"
    assert (out.main, out.main_by, out.mistake) == ("mae", "code", "")
    assert [(group.on, group.by) for group in out.groups] == [(('plan == "year"', ""), "agent")]


def test_every_call_leaves_nothing_to_chance_and_has_room_for_its_answer() -> None:
    model = Model(look=[("look_at_column", {"column": "x"}), ("write_evals", {})])
    written(model, table())
    assert {sent.temperature for sent in model.sent} == {0.0}
    assert {sent.step: sent.most for sent in model.sent} == {
        "means": 120,
        "look": 500,
        "question": 360,
        "groups": 400,
        "names": 180,
    }


# ─── a model that is down, slow or talks nonsense ────────────────────────────

_BAD, _NO_WAY = "HTTPStatusError", "the server's answer could not be read"


def refused(status: int, body: str) -> httpx.HTTPStatusError:
    """What Ollama's client raises over an answer of the server's own."""
    asked = httpx.Request("POST", "http://127.0.0.1:1/api/chat")
    answer = httpx.Response(status, text=body, request=asked)
    return httpx.HTTPStatusError(f"{status} at {asked.url}", request=asked, response=answer)


def sent_back(body: Any) -> Exception:
    """The same as the OpenAI library has it, which hands over the error in the body."""

    class Refused(Exception):  # noqa: N818
        pass

    error = Refused("Error code: 400")
    error.body = body  # type: ignore[attr-defined]
    return error


@pytest.mark.parametrize("step", ["means", "look", "question", "groups"])
def test_a_model_that_is_down_is_told_in_one_reason_and_not_asked_again(step: str) -> None:
    model = Model(**{step: ConnectionError("Connection error.")})
    with pytest.raises(Stopped, match=r"^ConnectionError: Connection error\.$"):
        written(model, table())
    assert [sent.step for sent in model.sent].count(step) == 1


@pytest.mark.parametrize(
    ("error", "told"),
    [
        (
            RuntimeError(
                "Error code: 401 - Incorrect API key: sk-proj-abcdef123456. See docs\nmore"
            ),
            "RuntimeError: Error code: 401 - Incorrect API key: ... See docs",
        ),
        (
            RuntimeError("GET https://me:word@host.com/v1/models?key=abc123 failed"),
            "RuntimeError: GET https://host.com/v1/models failed",
        ),
        (
            ValueError("header Authorization: Bearer abc.def is bad"),
            "ValueError: header Authorization: ... is bad",
        ),
        (
            RuntimeError(
                "POST http://me:pa@ss@proxy.local:80/v1 with api_key='abc' and Basic ZXs="
            ),
            "RuntimeError: POST http://proxy.local:80/v1 with api_key=... and ...",
        ),
        (
            RuntimeError("Incorrect API key provided: 9f1c2d3e-4b5a. MY_API_KEY=let42 is bad"),
            "RuntimeError: Incorrect API key provided: ... MY_API_KEY=... is bad",
        ),
        (
            RuntimeError("user=tony pass=let42, passwd: let42 or access_token=let42"),
            "RuntimeError: user=tony pass=... passwd: ... or access_token=...",
        ),
        (RuntimeError("no key AKIAABCDEFGHIJKLMNOP here"), "RuntimeError: no key ... here"),
        (
            RuntimeError("first pass: 3 of 7, max_token: 4096, eos_token=2"),
            "RuntimeError: first pass: 3 of 7, max_token: 4096, eos_token=2",
        ),
        (TimeoutError(), "TimeoutError"),
        (OSError("x" * 500), f"OSError: {'x' * 108}..."),
        (
            refused(400, '{"error": "x does not support tools"}'),
            f"{_BAD}: x does not support tools",
        ),
        (refused(404, '{"error": {"message": "no model x"}}'), f"{_BAD}: no model x"),
        (refused(401, '{"error": "wrong key sk-abcdef123456"}'), f"{_BAD}: wrong key ..."),
        (refused(500, "<html>busy</html>"), f"{_BAD}: 500 at http://127.0.0.1:1/api/chat"),
        (refused(500, '{"error": null}'), f"{_BAD}: 500 at http://127.0.0.1:1/api/chat"),
        (sent_back({"message": "no tools", "type": "x"}), "Refused: no tools"),
        (sent_back("model x is not found"), "Refused: model x is not found"),
        (sent_back(None), "Refused: Error code: 400"),
        (json.JSONDecodeError("Expecting value", "<html>", 0), _NO_WAY),
        (AttributeError("'str' object has no attribute 'choices'"), _NO_WAY),
        (IndexError("list index out of range"), _NO_WAY),
    ],
)
def test_an_error_is_one_short_line_with_no_key_in_it(error: Exception, told: str) -> None:
    with pytest.raises(Stopped) as stopped:
        written(Model(means=error), table())
    assert str(stopped.value) == told


@pytest.mark.parametrize(
    "error", [SystemExit("out"), GeneratorExit(), asyncio.CancelledError()], ids=repr
)
@pytest.mark.parametrize("step", ["means", "look", "question", "groups"])
def test_an_error_that_would_end_the_program_ends_the_job_alone(
    step: str, error: BaseException
) -> None:
    with pytest.raises(Stopped, match=f"^{type(error).__name__}"):
        written(Model(**{step: error}), table())


@pytest.mark.parametrize("step", ["means", "look", "question", "groups", "names"])
def test_a_reply_of_any_length_leaves_every_talk_its_room(step: str) -> None:
    def long(messages: Sequence[Message]) -> Any:
        said = f"{len(messages)}: " + "word and " * 3000
        return ("test_group", {"rule": said}) if step == "look" else said

    model = Model(**{step: long})
    written(model, table())
    assert len(model.asked(step)) > 1
    for sent in model.sent:
        assert len(sent.text) + sum(map(len, sent.wrote)) <= 40_000


def test_signs_that_a_screen_or_a_file_cannot_take_are_left_out() -> None:
    bad = "\x00\x07\x1b\x9b\u200b\u202e\u2066\ufeff\ud83d"
    model = Model(
        means=f"A: they {bad}left\nB: they stayed",
        look=[
            ("run_cell", {"code": f"print({bad}1)"}),
            ("test_group", {"rule": [f'plan == "year"{bad}', "z > 0"], "label": "1"}),
            (f"look{bad}", {}),
        ],
        question=f"they use it to: call {bad}them\nworse mistake: real 1, said 0, because {bad}it",
        groups=lambda talk: f"{bad}{one_of_each(talk)}\nand {bad} more",
        names=f"1: those who pay {bad}by the year\n2: {bad}yearly customers",
    )
    steps: list[str] = []
    out = written(model, table(), python=Cells(), say=steps.append)
    assert [group.name for group in out.groups] == ["those who pay by the year", "yearly customers"]
    assert out.notes is not None
    assert (out.notes.means[0].words, out.notes.use, out.why) == ("they left", "call them", "it")
    told = [text for sent in model.sent for text in (sent.text, *sent.wrote)]
    assert not {*bad} & {*"".join([*told, *steps, str(out.kept())])}


def test_what_it_thought_aloud_before_an_answer_is_no_answer() -> None:
    thought = "<think>\nworse mistake: neither, because I am not done\n</think>\n"
    model = Model(question=f"{thought}worse mistake: real 1, said 0, because it costs more")
    out = written(model, table())
    assert (out.mistake, out.why) == ("missed", "it costs more")


@pytest.mark.parametrize(
    "said",
    [
        "",
        "I am not sure what you mean.",
        "```json\n{}\n```",
        "A:\nB:\nthey use it to:\nworse mistake:\nwatch:\n1:\n2:",
        "worse mistake: all of them\nwatch: group 99\nwatch: the rows\nwatch: y = 7 where x > 1",
        ("no_such_tool", {}),
        ("", {"": [None], "rule": {"a": []}}),
    ],
)
def test_nonsense_in_every_answer_leaves_codes_groups_and_both_labels(said: Any) -> None:
    look = table()
    out = written(Model(means=said, look=said, question=said, groups=said, names=said), look)
    assert [group.on for group in out.groups] == [group.on for group in evals.by_code(look).groups]
    assert {(group.name, group.by) for group in out.groups} == {("", "code")}
    assert (out.main, out.mistake, out.why) == ("f1_macro", "neither", "")
    assert out.notes == Notes("gemma4:12b", means=(Meaning("1", ""), Meaning("0", "")))
    evals.lines(out, look)


def test_an_error_of_its_own_ends_the_job_like_any_other(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weak_spots, "worst_part", lambda *_: 1 / 0)
    with pytest.raises(Stopped, match=r"^ZeroDivisionError: "):
        written(Model(), table())


@pytest.fixture
def interrupts() -> Iterator[None]:
    """Ctrl-C as at a terminal: a run in the background may start with it switched off."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.mark.usefixtures("interrupts")
def test_ctrl_c_gets_through_while_a_call_hangs() -> None:
    over = threading.Event()

    def hangs(_: Sequence[Message]) -> str:
        _thread.interrupt_main()
        over.wait(3)
        return ""

    with pytest.raises(KeyboardInterrupt):
        written(Model(means=hangs), table())
    over.set()


# ─── the limits ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("step", "limit"), [("means", 150), ("look", 90)])
def test_a_call_that_hangs_is_given_up_the_first_one_later(step: str, limit: int) -> None:
    clock, over, came = Clock(), threading.Event(), threading.Event()

    def hangs(_: Sequence[Message]) -> str:
        clock.now += limit
        over.wait(3)
        came.set()
        return ""

    agent = EvalBuilder(Model(**{step: hangs}), clock=clock)
    with pytest.raises(Stopped, match=rf"^gemma4:12b did not answer in {limit} s$"):
        agent.write(table(), evals.by_code(table()))
    assert not came.is_set()
    over.set()
    assert agent.seconds == limit


def test_a_slow_answer_that_comes_in_time_is_taken() -> None:
    clock = Clock()
    model = Model(means=clock.after(149, "A: they left\nB: they stayed"))
    out = written(model, table(), clock=clock)
    assert out.notes is not None
    assert [meaning.words for meaning in out.notes.means] == ["they left", "they stayed"]
    # The minute of the look was over before it began.
    assert [sent.step for sent in model.sent] == ["means", "question", "groups", "names"]


def test_a_job_is_given_up_after_three_minutes() -> None:
    clock, over, came = Clock(), threading.Event(), threading.Event()
    slow = {
        "means": clock.after(70, "A: they left\nB: they stayed"),
        "question": clock.after(70, ANSWERS["question"]),
    }
    model = Model(**slow, groups=clock.after(41, "watch: nothing"))
    with pytest.raises(Stopped, match=r"^it took over 3 minutes$"):
        written(model, table(), clock=clock)
    assert [sent.step for sent in model.sent] == ["means", "question", "groups"]

    def hangs(_: Sequence[Message]) -> str:
        clock.now += 40
        over.wait(3)
        came.set()
        return ""

    with pytest.raises(Stopped, match=r"^it took over 3 minutes$"):
        written(Model(**slow, groups=hangs), table(), clock=clock)
    assert not came.is_set()
    over.set()


def test_the_look_ends_after_a_minute_of_the_job() -> None:
    clock = Clock()
    model = Model(
        means=clock.after(10, "A: they left\nB: they stayed"),
        look=[clock.after(25, ("look_at_column", {"column": name})) for name in ("x", "z", "plan")],
    )
    written(model, table(), clock=clock)
    assert [sent.step for sent in model.sent][:4] == ["means", "look", "look", "question"]


def test_the_look_ends_at_the_twelfth_call_the_first_question_counted_in() -> None:
    ideas = [("test_group", {"rule": f"z > {n / 10}", "label": "1"}) for n in range(20)]
    model = Model(means=["", ANSWERS["means"]], look=ideas)
    written(model, table())
    assert [sent.step for sent in model.sent][:12] == ["means"] * 2 + ["look"] * 10
    assert model.sent[12].step == "question"


def test_each_job_has_the_whole_time_and_all_are_counted_together() -> None:
    clock, look = Clock(), table()
    slow = clock.after(80, "they use it to: call them\nworse mistake: neither, because x")
    model = Model(question=[slow, slow, ConnectionError("down")])
    agent = EvalBuilder(model, clock=clock)
    out = agent.write(look, evals.by_code(look))
    agent.decide(out, look)
    assert (agent.calls, agent.seconds) == (6, 160)
    with pytest.raises(Stopped):
        agent.decide(out, look)
    assert (agent.calls, agent.seconds) == (7, 160)


UNREADABLE = RuntimeError("Error code: 400 - {'error': {'code': 'tool_use_failed'}}")


def test_a_tool_call_the_provider_could_not_read_is_told_once() -> None:
    model = Model(look=[UNREADABLE, ("write_evals", {})])
    written(model, table())
    assert model.asked("look")[1].last == (
        "Your last tool call was rejected as malformed. Call one tool again, with valid JSON and "
        "a plain text in every field."
    )
    model = Model(question=[UNREADABLE, ANSWERS["question"]])
    written(model, table())
    assert "it called a tool, and there is none now" in model.asked("question")[1].last


STUCK = error_of(body_of("prediction aborted, token repeat limit reached"))


def test_a_model_that_was_cut_off_for_repeating_itself_is_told_and_goes_on() -> None:
    for model in (
        Model(look=[STUCK, ("write_evals", {})]),
        Model(question=[STUCK, ANSWERS["question"]]),
    ):
        assert [group.by for group in written(model, table()).groups] == ["agent", "agent"]
        (told,) = {sent.last for sent in model.sent if "cut off" in sent.last}
        assert told == (
            "Your last reply was cut off, because it repeated itself without end. Write it "
            "again, and shorter."
        )


@pytest.mark.parametrize("first", [UNREADABLE, STUCK])
@pytest.mark.parametrize("second", [UNREADABLE, STUCK])
def test_a_second_reply_that_cannot_be_read_ends_the_job(
    first: Exception, second: Exception
) -> None:
    model = Model(look=[first, ("write_evals", {})], question=second)
    with pytest.raises(Stopped, match=r"^gemma4:12b wrote two replies that could not be read$"):
        written(model, table())
    assert [sent.step for sent in model.sent] == ["means", "look", "look", "question"]


def test_a_talk_with_tool_calls_goes_with_its_tools_where_a_provider_wants_them() -> None:
    class Strict(Model):
        def chat(self, messages: Sequence[Message], **more: Any) -> ChatResponse:
            if more["tools"] is None and any(message.tool_calls for message in messages):
                raise RuntimeError("Requests with `tool_use` blocks must define tools")
            return super().chat(messages, **more)

    model = Strict(look=[("look_at_column", {"column": "x"}), ("write_evals", {})])
    out = written(model, table())
    assert [group.by for group in out.groups] == ["agent", "agent"]
    assert model.asked("groups")[0].tools[0].name == "look_at_column"
    model = Model(look=[("look_at_column", {"column": "x"}), ("write_evals", {})])
    written(model, table())
    assert model.asked("groups")[0].tools == []


# ─── what the labels stand for ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("labels", "asked"),
    [
        (("1", "0"), "A. y = 1 (29 of 100 rows)\nB. y = 0 (71 of 100 rows)"),
        (("yes", "no"), "A. y = yes (29 of 100 rows)\nB. y = no (71 of 100 rows)"),
        (("spam", "B"), "A. y = B (71 of 100 rows)"),
        (("spam", "ham"), ""),
    ],
)
def test_only_labels_that_are_codes_are_asked_for_their_meaning(
    labels: tuple[str, str], asked: str
) -> None:
    model = Model()
    out = written(model, table(*labels))
    assert out.notes is not None
    assert [meaning.label for meaning in out.notes.means] == re.findall(r"y = (\w+)", asked)
    if asked:
        assert f"\nTHE VALUES OF y\n{asked}\n\n" in model.asked("means")[0].last
    else:
        assert model.asked("means") == []


def test_three_codes_are_asked_for_and_seven_are_not() -> None:
    model, steps = Model(), list[str]()
    written(model, three_labels(), say=steps.append)
    assert steps[0] == "read what y = 0, 1 and 2 may stand for"
    assert re.findall(r"\n([A-C])\. y = (\d)", model.sent[0].last) == [
        *zip("ABC", "012", strict=True)
    ]
    rows = [*range(7)] * 40
    seven = beside(fx.sides(rows, rows), [(y + (n % 9 == 0)) % 7 for n, y in enumerate(rows)])
    model = Model()
    written(model, seven)
    assert model.asked("means") == []


@pytest.mark.parametrize(
    ("line", "words"),
    [
        ("A: Customers who left.", "customers who left"),
        ("**A.** *Customers who left* :", "customers who left"),
        ("- A) y = 1: `Customers who left`", "customers who left"),
        ("Sure, here it is.\n\nA : VAT was paid", "VAT was paid"),
        ("A: customers who left B: customers who stayed", "customers who left"),
        ("A: customers who left\nA: somebody else", "customers who left"),
        ("A:\ncustomers who left", "customers who left"),
        ("A: I1 clarity", "I1 clarity"),
        ("A: I lost them", "I lost them"),
        ("A: iPhone owners", "iPhone owners"),
        ("A: A customer who left", "a customer who left"),
        (f"A: they {'really ' * 60}left", f"they {'really ' * 27}rea..."),
    ],
)
def test_a_meaning_is_kept_as_a_screen_shows_it(line: str, words: str) -> None:
    out = written(Model(means=f"{line}\nB: they stayed"), table())
    assert out.notes is not None
    assert out.notes.means[0] == Meaning("1", words)


def test_a_meaning_that_says_nothing_is_asked_again_with_how_those_rows_differ() -> None:
    model = Model(means=["A: rows with a y value of 1\nB: they stayed", "A: y is 1"])
    out = written(model, table())
    assert out.notes is not None
    assert out.notes.means == (Meaning("1", ""), Meaning("0", "they stayed"))
    again = model.asked("means")[1].last
    assert again.startswith(
        "Not taken: rows with a y value of 1. That only says the column and the value again. This "
        "may help you see which value stands for what:\nHOW ROWS WITH y = 1 DIFFER FROM THE REST\n"
        "- x: typically "
    )
    assert again.endswith("Write all the lines again.")
    assert len(model.asked("means")) == 2


def test_two_meanings_that_are_the_same_but_for_the_label_say_nothing() -> None:
    model = Model(
        means=["A: pipes marked 1\nB: pipes that are 0", "A: pipes that leak\nB: pipes that are 0"]
    )
    out = written(model, table())
    assert out.notes is not None
    assert out.notes.means == (Meaning("1", "pipes that leak"), Meaning("0", ""))
    assert model.asked("means")[1].last.startswith(
        "Not taken: pipes marked 1; pipes that are 0. That only says the column and the value again"
    )


@pytest.mark.parametrize(
    ("one", "other", "alike"),
    [
        ("tracks with has_vocals set to 1", "tracks with has_vocals set to 0", True),
        ("tracks with 1 voice", "tracks marked 0", False),
        ("tracks somebody sings on", "tracks nobody sings on", False),
        ("tracks that are sung", "tracks that are not sung", False),
    ],
)
def test_two_meanings_are_alike_only_where_each_names_its_own_label(
    one: str, other: str, alike: bool
) -> None:
    said = eval_builder._alike({"1": one, "0": other}, "has_vocals")
    assert said == ({"1", "0"} if alike else set())


def test_a_no_in_plain_words_is_a_meaning() -> None:
    said = {"no": "calls with no real caller", "yes": "calls with a real caller"}
    assert eval_builder._alike(said, "genuine") == set()


@pytest.mark.parametrize("said", ["unknown", "I don't know what this is", "-", "N/A", "Not sure."])
def test_a_model_that_cannot_tell_gives_no_meaning(said: str) -> None:
    out = written(Model(means=f"A: {said}\nB: they stayed"), table())
    assert out.notes is not None
    assert out.notes.means == (Meaning("1", ""), Meaning("0", "they stayed"))


def test_a_meaning_that_compares_another_column_is_asked_again() -> None:
    model = Model(means=["A: people with a higher plan\nB: they stayed", "A: they left"])
    out = written(model, table())
    assert out.notes is not None
    assert out.notes.means == (Meaning("1", "they left"), Meaning("0", "they stayed"))
    assert model.asked("means")[1].last.startswith(
        "Not taken: people with a higher plan. That describes other columns. Say what the value"
    )


def test_a_line_that_is_missing_is_asked_for_once() -> None:
    model = Model(means=["A: they left\nB:", "A: other words\nB: they stayed"])
    out = written(model, table())
    assert out.notes is not None
    assert out.notes.means == (Meaning("1", "they left"), Meaning("0", "they stayed"))
    assert model.asked("means")[1].last.startswith("Not taken: a line is missing. ")


def test_what_the_owner_said_a_label_stands_for_is_told_and_never_asked() -> None:
    theirs = Meaning("1", "cancelled last month", "you")
    model = Model(means="A: they stayed")
    told = Notes(use="an old guess", means=(theirs, Meaning("0", "an old guess")))
    out = written(model, table(), told)
    assert out.notes is not None
    assert out.notes.means == (theirs, Meaning("0", "they stayed"))
    assert (out.notes.use, out.notes.use_by) == ("call them", "agent")
    said = "THE PERSON WHO OWNS THIS DATA SAYS: y = 1 means: cancelled last month\n\n"
    assert f"{said}THE VALUES OF y\nA. y = 0 (71 of 100 rows)\n\n" in model.asked("means")[0].last
    question = model.asked("question")[0].last
    assert f"{said}THE TWO MISTAKES" in question
    assert (
        "- real 1, said 0: really cancelled last month, and the model says they stayed" in question
    )
    assert "an old guess" not in "".join(sent.text for sent in model.sent)


# ─── the look ────────────────────────────────────────────────────────────────


def listed(look: Look) -> list[str]:
    """The rules on the list of weak groups, in its order."""
    model = Model()
    written(model, look)
    told = model.asked("look")[0].last
    return re.findall(r"\n  group \d+: (.+): wrong on \d+ of 100, elsewhere", told)


def test_a_group_on_the_list_has_its_worst_part_behind_it() -> None:
    look = fx.leavers()
    assert look.first is not None
    told, parts = listed(look), 0
    for spot in look.spots:
        assert str(spot.rule) in told
        if (part := weak_spots.worst_part(look.dataset, look.first, spot)) is not None:
            assert told[told.index(str(spot.rule)) + 1] == str(part.rule)
            parts += 1
    assert len(told) == len(look.spots) + parts > len(look.spots)


def test_a_long_list_keeps_codes_own_groups_and_drops_the_smallest_of_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert listed(many_kinds()) == [on(kind) for kind in "abcef"]
    monkeypatch.setattr(eval_builder, "LISTED", 4)
    assert {group.rule for group in evals.by_code(many_kinds()).groups} == {*map(on, "abcf")}
    assert listed(many_kinds()) == [on(kind) for kind in "abcf"]


def test_a_column_is_answered_part_by_part_for_one_label() -> None:
    look = table()
    assert look.first is not None
    rows = look.dataset.train_features.assign(missed=look.first.said != look.truth)
    ones = rows[look.truth == "1"]
    by_plan, by_x = answered(
        look,
        ("look_at_column", {"column": "plan", "label": "1"}),
        ("look_at_column", {"column": "x", "label": "y = 0"}),
    )
    parts = {
        plan: f"plan {plan}: {len(its)} rows, {100 * its['missed'].mean():.0f} of 100 wrong"
        for plan, its in ones.groupby("plan")
    }
    overall = f"{100 * ones['missed'].mean():.0f}"
    assert by_plan.splitlines() == [
        f"Rows with y = 1, the base gets {overall} of 100 wrong overall.",
        parts["month"],
        parts["year"],
    ]
    head, *fifths = by_x.splitlines()
    assert head.startswith("Rows with y = 0, ")
    assert len(fifths) == 5
    for fifth in fifths:
        rule, many = re.fullmatch(r"(x .+): (\d+) rows, \d+ of 100 wrong", fifth).groups()
        low, high = (re.search(rf"{word} (-?[\d.]+)", rule) for word in ("over", "at most"))
        there = rows["x"][look.truth == "0"]
        inside = there.gt(float(low[1]) if low else -9) & there.le(float(high[1]) if high else 9)
        assert int(many) == inside.sum()


def test_the_rows_where_a_column_holds_nothing_are_a_part_of_their_own() -> None:
    gaps = {
        column: lambda rows, c=column: rows[c].where(rows["x"] < 2) for column in ("colour", "z")
    }
    data = two_files(lambda rows: rows.assign(**gaps))
    truth = data.train_target
    look = beside(data, np.where(mostly_wrong_in_year(data), "no", truth))
    its = data.train_features["x"].ge(2) & (truth == "yes")
    missed = 100 * mostly_wrong_in_year(data)[its].mean()
    for column in gaps:
        (told,) = answered(look, ("look_at_column", {"column": column, "label": "yes"}))
        assert f"\n{column} is empty: {its.sum()} rows, {missed:.0f} of 100 wrong" in told


def test_a_base_asked_about_a_part_of_the_rows_is_measured_on_those() -> None:
    whole, rule = table(), 'plan == "year" and z > 0'
    assert whole.first is not None
    rows = np.flatnonzero(np.random.default_rng(8).random(1200) < 0.7)
    look = beside(whole.dataset, whole.first.said, rows)
    by_plan, tested = answered(
        look,
        ("look_at_column", {"column": "plan", "label": "1"}),
        ("test_group", {"rule": rule, "label": "1"}),
    )
    its = (whole.truth == "1")[rows]
    year = (whole.dataset.train_features["plan"] == "year").to_numpy()[rows]
    z = whole.dataset.train_features["z"].to_numpy()[rows] > 0
    assert f"\nplan year: {(its & year).sum()} rows, " in by_plan
    assert tested.startswith(f"{(its & year & z).sum()} training rows with y = 1; the base gets ")


@pytest.mark.parametrize(
    ("rule", "verdict"),
    [
        ('plan == "year" and z > 0', "WEAK: clearly worse here"),
        (
            'plan == "month"',
            "The base does BETTER here than elsewhere, so this is NOT a weak group",
        ),
        ("x < -1", "too few rows with y = 1 to judge a model by"),
        ('plan == "year" or z > 0', "too big: more than half of these rows"),
        ("z is not empty", "it holds none of these rows, or all of them"),
        ('colour == "red"', "no clear difference"),
    ],
)
def test_a_group_it_names_is_measured_and_judged(rule: str, verdict: str) -> None:
    (told,) = answered(table(), ("test_group", {"rule": rule, "label": "1"}))
    assert told == verdict or told.endswith(f" elsewhere. {verdict}")
    if told != verdict:
        here, elsewhere = (f"{100 * x:.0f}" for x in _wrong(table(), rule, "1"))
        assert f"with y = 1; the base gets {here} of 100 wrong, {elsewhere} elsewhere" in told


def test_without_a_label_a_group_is_measured_for_every_label_that_has_rows_in_it() -> None:
    (told,) = answered(three_labels(), ("test_group", {"rule": 'plan == "year" and z > 0'}))
    assert [re.findall(r"with y = (\d)", line) for line in told.splitlines()] == [["1"], ["2"]]


@pytest.mark.parametrize("kind", ["two", "number"])
def test_a_group_of_a_few_rows_is_told_without_a_count_or_a_share(kind: str) -> None:
    label = {"two": "1", "number": ""}[kind]
    calls = [
        ("test_group", {"rule": rule, "label": label})
        for rule in ("pay < -900000 or pay > 900000", "note is not empty and z > 2.2")
    ]
    model = Model(look=[*calls, ("write_evals", {})])
    out = written(model, marked(kind))
    told = [m.content for m in model.asked("groups")[0].messages if m.role == "tool"]
    rows = {"two": "rows with y = 1", "number": "rows"}[kind]
    assert told == [f"too few {rows} to judge a model by"] * 2
    assert out.notes is not None
    assert [line.rpartition(": ")[2] for line in out.notes.seen] == told


def test_a_part_of_a_few_rows_is_told_without_a_count_or_a_share() -> None:
    (told,) = answered(marked("two"), ("look_at_column", {"column": "town", "label": "0"}))
    _, *parts, last = told.splitlines()
    assert last == "every other part: too few rows"
    assert len(parts) == 2
    assert all(int(re.findall(r": (\d+) rows, ", part)[0]) >= 30 for part in parts)


def test_a_value_on_a_few_rows_of_the_label_is_told_without_its_numbers() -> None:
    def sold(rows: pd.DataFrame) -> pd.DataFrame:
        return rows.assign(shop=["north" if n % 20 else "south" for n in range(len(rows))])

    known = eval_builder._Table(beside(data := two_files(sold), data.train_target))
    south = data.train_target[data.train_features["shop"] == "south"].value_counts()
    assert south["yes"] < 30 <= south["no"]
    _, north, others = known.parts("shop", "yes").splitlines()
    assert north.startswith("shop north: ")
    assert others == "every other part: too few rows"
    _, *both = known.parts("shop", "no").splitlines()
    assert [part.partition(":")[0] for part in both] == ["shop north", "shop south"]


def test_a_rule_of_the_list_is_measured_for_the_labels_it_does_not_stand_there_for() -> None:
    every, for_0, for_1 = answered(
        many_kinds(), *(("test_group", {"rule": on("a")} | more) for more in ({}, NO, YES))
    )
    listed, measured = every.splitlines()
    assert listed == "for y = 1 it is group 1 of the list"
    assert measured == for_0
    assert re.match(r"\d+ training rows with y = 0; the base gets ", for_0)
    assert for_1.startswith("That is group 1 of the list, measured already.")


@functools.cache
def ten_labels() -> Look:
    """A base that is wrong where plan is year, more often from label to label."""
    draws = np.random.default_rng(6)
    sides = (fx.frame(rows, seed=seed) for rows, seed in ((3000, 0), (1500, 1)))
    data = dataset_from_frames(*(x.assign(y=draws.integers(10, 20, len(x))) for x in sides), "y")
    truth, year = data.train_target.to_numpy(), data.train_features["plan"] == "year"
    wrong = np.random.default_rng(3).random(len(truth)) < year * (truth - 9) / 11
    return beside(data, np.where(wrong, 10 + (truth - 9) % 10, truth))


def test_of_many_labels_the_ones_a_rule_is_the_worst_for_are_told() -> None:
    look, rule = ten_labels(), 'plan == "year" and z > -1'
    (told,) = answered(look, ("test_group", {"rule": rule}))
    *lines, last = told.splitlines()
    gap = {}
    for label in look.judged:
        here, elsewhere = _wrong(look, rule, label)
        gap[label] = here - elsewhere
    worst = sorted(sorted(gap, key=gap.__getitem__)[-6:])
    assert [re.findall(r"with y = (\d+);", line) for line in lines] == [[x] for x in worst]
    assert last == "4 more labels, and it is no worse for any of them"


def test_a_group_of_the_list_and_a_rule_that_is_none_are_told_as_such() -> None:
    on_the_list, no_column, no_value, no_rule = answered(
        table(),
        ("test_group", {"rule": 'plan == "year"', "label": "1"}),
        ("look_at_column", {"column": "tenure"}),
        ("test_group", {"rule": 'colour == "purple"'}),
        ("test_group", {"rule": "the ones that are late"}),
    )
    assert on_the_list.startswith("That is group 1 of the list, measured already.")
    assert no_column == "There is no such column. The columns: x, plan, colour, z"
    head, _, values = no_value.partition("; it has ")
    assert head == "That rule cannot be read: colour has no value 'purple'"
    assert {*values.split(", ")} == {"red", "green", "blue"}
    assert no_rule.startswith("That rule cannot be read: ")


@pytest.mark.parametrize(
    ("name", "fields", "meant"),
    [
        ("functions.look_at_column", {"column": "x"}, ("look_at_column", {"column": "x"})),
        ("LookAtColumn", {"Column": "x"}, ("look_at_column", {"column": "x"})),
        ("look-at-columns", {"name": "x"}, ("look_at_column", {"column": "x"})),
        ("look_at_column", {"arguments": {"column": ["x"]}}, ("look_at_column", {"column": "x"})),
        ("testGroup", {"input": '{"rule": "z > 0"}'}, ("test_group", {"rule": "z > 0"})),
        ("test_groups", {"condition": "z > 0"}, ("test_group", {"rule": "z > 0"})),
        (
            "test_group",
            {"rule": ["z > 0", 'plan == "year"'], "label": 1, "why": "to see"},
            ("test_group", {"rule": 'z > 0 and plan == "year"', "label": "1"}),
        ),
        ("run_cells", {"python": ["a = 1", "print(a)"]}, ("run_cell", {"code": "a = 1\nprint(a)"})),
    ],
)
def test_a_call_with_a_small_slip_is_read_as_it_was_meant(
    name: str, fields: dict[str, Any], meant: tuple[str, dict[str, Any]]
) -> None:
    model = Model(look=[(name, fields), ("write_evals", {})])
    written(model, table(), python=Cells())
    *_, called, told = model.asked("look")[1].messages
    assert [(call.name, call.arguments) for call in called.tool_calls] == [meant]
    assert (told.name, told.tool_call_id) == (meant[0], called.tool_calls[0].id)
    assert "There is no" not in (told.content or "")
    assert "cannot be read" not in (told.content or "")


def test_a_call_of_no_tool_is_told_the_tools_there_are() -> None:
    (told,) = answered(table(), ("search_the_web", {"q": "churn"}))
    assert told == ("There is no tool search_the_web. Use: look_at_column, test_group, write_evals")


def test_a_reply_with_more_than_one_call_is_told_that_the_first_alone_was_run() -> None:
    """A live look asked for four groups at once and for three. Two were measured, and nothing
    said that the others were not. The talk keeps the first call alone, so it names the rest."""
    calls = [
        ToolCall(id=column, name="look_at_column", arguments={"column": column})
        for column in ("x", "plan", "tenure")
    ]
    several = ChatResponse(tool_calls=calls, model="gemma4:12b")
    model = Model(look=[several, ("look_at_column", {"column": "plan"}), ("write_evals", {})])
    written(model, table())
    first, alone = (m.content for m in model.asked("look")[-1].messages if m.role == "tool")
    assert first is not None
    assert alone is not None
    said = (
        "One tool call at a time: only the first of that reply was run. Not run: "
        'look_at_column with {"column": "plan"}; look_at_column with {"column": "tenure"}\n'
    )
    assert first.startswith(said)
    assert len(first) > len(said)
    assert "One tool call" not in alone


def test_a_call_made_twice_is_told_so_and_a_refused_one_gets_the_right_shape() -> None:
    bad, good = ("test_group", {"rule": "tenure"}), ("look_at_column", {"column": "x"})
    model = Model(look=[good, bad, bad, good, good])
    written(model, table())
    *_, again, done = (m.content for m in model.asked("groups")[0].messages if m.role == "tool")
    assert again is not None
    assert again.startswith(
        "The same call was refused already. A call that works looks like this: "
    )
    assert re.search(r'this: test_group with \{"rule": "x > [\d.]+ and plan == .+"\}$', again)
    assert done is not None
    assert done.startswith("You did this already, the answer is above.")
    # The second repeat ended the look before a fifth call.
    assert len(model.asked("look")) == 4


def test_a_cell_can_come_again_once_another_one_has_run_and_not_for_ever() -> None:
    class Session(Cells):
        def run(self, code: str, seconds: float) -> str:
            just_now = bool(self.ran) and self.ran[-1][0] == code
            return "just now" if just_now else super().run(code, seconds)

    count, cut = (("run_cell", {"code": c}) for c in ("len(train)", "train = train[:9]"))
    cells, model = Session(), Model(look=[count, cut, count, ("write_evals", {})])
    written(model, table(), python=cells)
    assert [code for code, _ in cells.ran] == ["len(train)", "train = train[:9]", "len(train)"]
    cells, model = Session(), Model(look=count)
    written(model, table(), python=cells)
    assert (len(cells.ran), len(model.asked("look"))) == (1, 4)


def test_a_call_that_works_is_shown_only_of_a_tool_that_is_there() -> None:
    cell = ("run_cell", {"code": "len(train)"})
    first, again = answered(table(), cell, cell)
    assert first == "There is no tool run_cell. Use: look_at_column, test_group, write_evals"
    assert ' looks like this: test_group with {"rule": ' in again
    empty = ("run_cell", {"code": ""})
    _, _, again = answered(table(), cell, empty, empty, python=Cells(""))
    assert again.startswith("You did this already")
    column = ("look_at_column", {"column": "tenure"})
    _, again = answered(table(), column, column)
    assert again.endswith('look_at_column with {"column": "x"}')


def test_the_right_shape_of_a_refused_call_can_be_read() -> None:
    for look in (table(), three_labels(), a_number(), fx.leavers()):
        bad = ("test_group", {"rule": "tenure"})
        _, shape = answered(look, bad, bad)
        found = re.search(r'\{"rule": "(.+)"\}$', shape)
        assert found is not None
        assert look.rule(found[1].replace('\\"', '"')).ways


def test_talk_without_a_call_is_asked_for_one() -> None:
    model = Model(look=["Let me think.", "", ("write_evals", {})])
    written(model, table())
    assert [(m.role, m.content) for m in model.asked("look")[2].messages[2:]] == [
        ("assistant", "Let me think."),
        ("user", "Call one tool."),
        ("user", "Call one tool."),
    ]


def test_of_two_calls_in_one_reply_the_first_is_answered() -> None:
    calls = [
        ToolCall(id=str(n), name="look_at_column", arguments={"column": column})
        for n, column in enumerate(("x", "z"))
    ]
    model = Model(look=[ChatResponse(tool_calls=calls, model="m"), ("write_evals", {})])
    written(model, table())
    *_, called, told = model.asked("look")[1].messages
    assert (called.tool_calls, told.tool_call_id) == (calls[:1], "0")


def test_python_is_offered_only_where_there_is_a_session_and_its_print_is_told_as_it_is() -> None:
    without = Model()
    written(without, table())
    assert [tool.name for tool in without.asked("look")[0].tools] == [
        "look_at_column",
        "test_group",
        "write_evals",
    ]
    cells, clock = Cells("  3\n\n4 "), Clock()
    cell = clock.after(20, ("run_cell", {"code": "print(3)"}))
    model = Model(look=[cell, ("write_evals", {})])
    written(model, table(), python=cells, clock=clock)
    offered = {tool.name: tool.description for tool in model.asked("look")[0].tools}
    assert [*offered] == ["look_at_column", "test_group", "run_cell", "write_evals"]
    for words in ("`y` (its values: 1, 0)", "`base_said`", "`wrong` (1 where the base is wrong"):
        assert words in offered["run_cell"]
    assert model.asked("look")[1].last == "  3\n\n4 "
    assert cells.ran == [("print(3)", 160)]


@pytest.mark.parametrize(
    ("rows", "words"),
    [(1200, "every training row"), (1000, "1,000 of the training rows, picked at random")],
)
def test_python_is_told_how_many_of_the_rows_it_has(rows: int, words: str) -> None:
    model = Model(look=("write_evals", {}))
    written(model, table(), python=Cells(rows=rows))
    (told,) = (tool for tool in model.asked("look")[0].tools if tool.name == "run_cell")
    assert f"a pandas DataFrame with {words}: the columns above" in told.description


def test_only_a_cell_that_ran_is_said_to_have_run() -> None:
    said: list[str] = []
    cells = Cells()
    calls = [("run_cell", {"code": ""}), ("run_cell", {"code": "print(3)"}), ("write_evals", {})]
    written(Model(look=calls), table(), python=cells, say=said.append)
    assert said.count("ran Python") == len(cells.ran) == 1


def talk_of(code: str) -> tuple[list[Message], list[str]]:
    """The talk after a look of eleven long cells, and what each was answered with."""
    model = Model(look=[("run_cell", {"code": f"{code}{n}"}) for n in range(11)])
    written(model, table(), python=Cells("word " * 900))
    talk = model.asked("groups")[0].messages
    return talk, [message.content or "" for message in talk if message.role == "tool"]


def test_a_long_answer_is_cut_and_a_long_talk_loses_its_oldest_answers() -> None:
    talk, told = talk_of("x" * 1500)
    assert len(told) == 11
    assert max(map(len, told)) == 3000
    assert told[-1].endswith("\n(cut)")
    assert told[0] == "(an earlier answer, left out to save room)"
    wrote = sum(len(call.arguments["code"]) for message in talk for call in message.tool_calls)
    assert 36_000 < wrote + sum(len(message.content or "") for message in talk) <= 40_000


def test_the_two_newest_answers_and_calls_stay_whole_however_long_the_talk_is() -> None:
    talk, told = talk_of("x" * 4000)
    assert [len(one) for one in told[-2:]] == [3000] * 2
    assert {*told[:-2]} == {"(an earlier answer, left out to save room)"}
    wrote = [len(call.arguments["code"]) for message in talk for call in message.tool_calls]
    assert (wrote[0], wrote[-2:]) == (90, [3000, 3000])
    assert sum(wrote) + sum(len(message.content or "") for message in talk) <= 40_000


# ─── the one question ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("worse", "mistake", "main", "bars"),
    [
        ("real 1, said 0", "missed", "f1 of 1", []),
        ("real 0, said 1", "false alarm", "precision of 1", ["1"]),
        ("neither", "neither", "f1_macro", []),
    ],
)
def test_each_answer_to_the_one_question_gives_its_score_and_its_bar(
    worse: str, mistake: str, main: str, bars: list[str]
) -> None:
    said = f"they use it to: call them\nworse mistake: {worse}, because it costs more."
    out = written(Model(question=said), table(share=0.47))
    assert (out.mistake, out.main, out.main_by) == (mistake, main, "agent")
    assert [bar.label for bar in out.bars] == bars
    assert out.why == "it costs more"
    # A label that is rare keeps its bar whatever is worse.
    assert [bar.label for bar in written(Model(question=said), table()).bars] == ["1"]


def test_the_false_alarm_stands_first_in_the_question_and_names_the_meanings() -> None:
    model = Model()
    written(model, table())
    (asked,) = model.asked("question")
    assert (
        "THE TWO MISTAKES A MODEL CAN MAKE\n"
        "- real 0, said 1: really they stayed, and the model says they left\n"
        "- real 1, said 0: really they left, and the model says they stayed\n\n"
    ) in asked.last
    assert "You cannot ask that person, so think of what they most likely do" in asked.last
    assert "worse mistake: real 0, said 1 OR real 1, said 0 OR neither, because WHY" in asked.last
    assert len(asked.messages) == 2


@pytest.mark.parametrize(
    "said",
    [
        "I cannot tell which.",
        "worse mistake: both of them, because both cost money",
        "worse mistake: real 10, said 0, because it costs more",
        "worse mistake: real 0, said 1 OR real 1, said 0 OR neither, because WHY",
    ],
)
def test_an_answer_that_cannot_be_read_twice_makes_neither_mistake_the_worse(said: str) -> None:
    model = Model(question=said)
    out = written(model, table())
    assert (out.mistake, out.main, out.why) == ("neither", "f1_macro", "")
    first, second = model.asked("question")
    assert second.messages[:2] == first.messages
    assert second.last.startswith("Not taken: the reply needs a line that starts with `they use it")
    assert "I could not tell which mistake is worse" in str(evals.lines(out, table()))


def test_what_either_answer_said_stands() -> None:
    use, worse = "they use it to: to call them.", "Worse mistake: `real 1, said 0`"
    for answers in ([use, worse], [worse, use], [f"{use}\n{worse}"]):
        out = written(Model(question=answers), table())
        assert out.notes is not None
        assert (out.mistake, out.why, out.notes.use) == ("missed", "", "call them")


def test_an_answer_on_the_line_under_its_key_is_read() -> None:
    said = "**they use it to:**\ncall them\n\nworse mistake:\nreal 1, said 0, because it costs more"
    model = Model(
        means="A:\nthey left\nB:\nthey stayed",
        question=said,
        names="one row is:\na customer\n1:\nthose who pay by the year\n2.\nyearly customers",
    )
    out = written(model, table())
    assert out.notes is not None
    assert (out.mistake, out.why, out.notes.use) == ("missed", "it costs more", "call them")
    assert [m.words for m in out.notes.means] == ["they left", "they stayed"]
    assert [group.name for group in out.groups] == ["those who pay by the year", "yearly customers"]
    assert len(model.asked("names")) == 1


@pytest.mark.parametrize(
    ("worse", "mistake"),
    [
        ("real ok, said OK", "missed"),
        ("real OK, said ok", "false alarm"),
        ("Real OK, said ok", "false alarm"),
        ("neither", "neither"),
        ("Neither", "neither"),
    ],
)
def test_two_labels_that_differ_in_their_capitals_alone_are_told_apart(
    worse: str, mistake: str
) -> None:
    out = written(Model(question=f"worse mistake: {worse}, because it hurts"), table("ok", "OK"))
    assert (out.mistake, out.why) == (mistake, "it hurts")


@pytest.mark.parametrize("worse", ["real a, said a", "real  a, said a", "neither"])
def test_no_reply_tells_two_labels_apart_that_differ_in_a_blank_alone(worse: str) -> None:
    """Whichever mistake it names, it could be the other one."""
    said = f"they use it to: call them\nworse mistake: {worse}, because it hurts"
    out = written(Model(question=said), table(" a", "a"))
    assert out.notes is not None
    assert (out.main, out.mistake, out.why) == ("f1_macro", "neither", "")
    assert out.notes.use == "call them"


@pytest.mark.parametrize("asked", ["a", " a", "'a'", '"a"'])
def test_of_names_that_differ_in_blanks_or_quotes_the_one_asked_for_is_shown(asked: str) -> None:
    rows = pd.DataFrame({name: [f"in {name!r}"] * 40 for name in ("a", " a", "'a'", '"a"')})
    data = dataset_from_frames(*[rows.assign(y=["yes", "no"] * 20)] * 2, "y")
    assert eval_builder._Table(evals.look_at(data)).column(asked) == asked


def test_a_name_in_quotes_is_the_one_inside_them() -> None:
    rows = pd.DataFrame({name: [f"in {name!r}"] * 40 for name in (" a", "a")})
    data = dataset_from_frames(*[rows.assign(y=["yes", "no"] * 20)] * 2, "y")
    assert eval_builder._Table(evals.look_at(data)).column("'a'") == "a"


@pytest.mark.parametrize(
    ("labels", "said", "meant"),
    [
        ((" a", "a"), "a", "a"),
        ((" a", "a"), " a", " a"),
        ((" a", "a"), "y = a", "a"),
        ((" a", "b"), "a", " a"),
        (("1", "0"), "y = 1.0", "1"),
        (('"A"', "B"), '"A"', '"A"'),
        (('"A"', "B"), "A", '"A"'),
        (("ok", "OK"), "ok", "ok"),
        (("ok", "OK"), "y = OK", "OK"),
    ],
)
def test_a_label_is_known_by_its_name(labels: tuple[str, str], said: str, meant: str) -> None:
    assert eval_builder._Table(table(*labels)).label(said) == meant


def test_a_label_with_a_line_break_stands_on_one_line_in_the_question() -> None:
    said = "they use it to: call them\nworse mistake: real left us, said stayed, because it hurts"
    out = written(model := Model(question=said), table("left\nus", "stayed"))
    (asked,) = model.asked("question")
    assert "- real left us, said stayed" in asked.last
    assert (out.mistake, out.main) == ("missed", "f1 of left\nus")


def test_the_form_given_back_is_no_use_of_the_answers() -> None:
    form = "they use it to: WHAT THEY MOST LIKELY DO WITH THE ANSWER, in a few everyday words"
    out = written(Model(question=f"{form}\nworse mistake: neither, because WHY"), table())
    assert out.notes is not None
    assert (out.mistake, out.why, out.notes.use) == ("neither", "", "")


def test_what_the_owner_uses_it_for_is_judged_by_and_stays_as_typed() -> None:
    typed = "I use it to {call} them, 10 dollars a call"
    told = Notes(use=typed, use_by="you")
    model = Model(
        question="they use it to: call people\nworse mistake: real 0, said 1, because you pay"
    )
    out = written(model, table(), told)
    assert out.notes is not None
    assert (out.notes.use, out.notes.use_by, out.why) == (typed, "you", "you pay")
    (asked,) = model.asked("question")
    assert f"\n\nTHE PERSON WHO OWNS THIS DATA SAYS: {typed}\n\nTHE TWO MISTAKES" in asked.last
    assert "Judge by what that person said, not by what others do with such data." in asked.last
    assert asked.last.endswith(
        " in one short sentence of everyday words, said to that person as `you`"
    )


@pytest.mark.parametrize(
    ("look", "metric", "main"),
    [
        (three_labels, None, "f1_macro"),
        (a_number, None, "mae"),
        (table, "recall of 1", "recall of 1"),
    ],
)
def test_no_mistake_is_asked_for_where_none_can_decide(
    look: Callable[[], Look], metric: str | None, main: str
) -> None:
    model, code = Model(), evals.by_code(look(), metric)
    out = EvalBuilder(model).write(look(), code)
    assert model.asked("question") == []
    assert (out.main, out.main_by, out.why, out.mistake) == (main, code.main_by, code.why, "")
    assert out.by == "agent"


# ─── the groups to watch ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "line",
    [
        "watch: group 9",
        "watch: y = 1 where tenure > 10",
        "watch: y = 1 where plan is",
        "watch: y = 7 where x > 1",
        'watch: y = 1 where plan == "month"',
        'watch: y = 1 where colour == "red"',
        'watch: y = 1 where plan == "year" and z > -2.5',
        "watch: the ones that pay by the year",
    ],
)
def test_a_pick_that_cannot_be_right_is_dropped_and_the_rest_stands(line: str) -> None:
    model = Model(groups=f"watch: group 1\n{line}\nwatch: group 2")
    out = written(model, table())
    assert [group.on for group in out.groups] == [('plan == "year"', "1"), ('plan == "year"', "0")]
    assert len(model.asked("groups")) == 1


def test_a_label_left_out_is_asked_for_and_a_dropped_line_named_beside_it() -> None:
    model = Model(
        groups=["watch: group 1\nwatch: group 9\nGood luck!", "watch: group 1", one_of_each]
    )
    out = written(model, table())
    assert [group.label for group in out.groups] == ["1", "0"]
    assert model.asked("groups")[1].last == (
        "Not taken:\n- Good luck!: this is none of the lines\n- no watch line is about y = 0, and "
        "the list has a weak group of it. A model that wins on one label often pays for it on the "
        "other, so add one\n- watch: group 9: there is no group 9 on the list\nWrite all the lines "
        "again, without these mistakes."
    )
    assert len(model.asked("groups")) == 3


@pytest.mark.parametrize(
    "line",
    [
        "watch group 1",
        "1. Watch: group 1: those who pay by the year",
        "- `watch: group 1`",
        "**watch: group 1**",
        'watch: rows with y = 1 where plan == "year"',
        "watch: y == '1' and plan == \"year\".",
        "`- watch: group 1`",
        "**watch:** group 1",
        "* Watch: **group 1**",
        "• watch: group 1",
    ],
)
def test_a_watch_line_is_read_in_the_ways_models_write_it(line: str) -> None:
    model = Model(groups=f"main: f1 of 1\n1 means: they left\n{line}\nwatch: group 2")
    out = written(model, table())
    assert [(group.on, group.by) for group in out.groups] == [
        (('plan == "year"', "1"), "agent"),
        (('plan == "year"', "0"), "agent"),
    ]
    assert len(model.asked("groups")) == 1


@pytest.mark.parametrize(
    ("rare", "common"),
    [("rock and roll", "where it is, and how"), ("a where b", "a"), ('"new" and used', "it's")],
)
def test_a_label_that_holds_the_words_of_a_watch_line_is_read_whole(rare: str, common: str) -> None:
    lines = [f'watch: y = {label} where plan == "year"' for label in (rare, f'"{common}"')]
    model = Model(groups="\n".join(lines))
    out = written(model, table(rare, common))
    assert [(group.on, group.by) for group in out.groups] == [
        (('plan == "year"', rare), "agent"),
        (('plan == "year"', common), "agent"),
    ]
    assert len(model.asked("groups")) == 1


@pytest.mark.parametrize(
    ("line", "why"), [("idea {n}", "this is none of the lines"), ("watch: group {n}", "no group ")]
)
def test_of_many_refused_lines_five_are_told(line: str, why: str) -> None:
    said = "\n".join(line.format(n=n) for n in range(100, 160))
    model = Model(groups=[said, one_of_each])
    written(model, table())
    assert model.asked("groups")[1].last.count(why) == 5


def test_a_group_of_the_list_is_taken_by_its_rule_though_an_own_one_would_be_too_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eval_builder, "SMALLEST", 0.9)
    model = Model(groups='watch: y = 1 where plan == "year"\nwatch: group 2')
    out = written(model, table())
    assert [(group.label, group.by) for group in out.groups] == [("1", "agent"), ("0", "agent")]


def test_a_weak_rule_of_its_own_is_watched_in_words_of_its_own() -> None:
    rule = 'plan == "year" and x <= 2.5'
    model = Model(groups=f"watch: y = 1 where {rule}\nwatch: group 1\nwatch: group 2")
    out = written(model, table())
    assert [(group.rule, group.words, group.by) for group in out.groups if group.label == "1"] == [
        ('plan == "year"', "plan is year", "agent"),
        (rule, "plan is year and x at most 2.5", "agent"),
    ]


def watched(*rules: str) -> list[tuple[str, str]]:
    """The groups watched where the agent writes these rules, and who picked each."""
    lines = [f"watch: y = {int(rule[0] != 'f')} where {rule}" for rule in rules]
    out = written(Model(groups="\n".join(lines)), many_kinds())
    return [(group.rule, group.by) for group in out.groups]


def test_of_more_than_four_groups_one_of_each_label_stays() -> None:
    model = Model(groups="\n".join(f"watch: y = 1 where {on(kind)}" for kind in "abce"))
    model.answers["groups"][0] += f"\nwatch: y = 0 where {on('f')}"
    out = written(model, many_kinds())
    assert [(group.rule, group.by) for group in out.groups] == [(on(k), "agent") for k in "abcf"]
    assert len(model.asked("groups")) == 1


def test_with_weak_groups_on_six_labels_four_lines_are_enough_and_as_many_are_asked_for() -> None:
    def first(many: int) -> Any:
        return lambda messages: "\n".join(one_of_each(messages).splitlines()[:many])

    model = Model(groups=first(4))
    out = written(model, six_labels())
    assert len({group.label for group in out.groups}) == 4
    (asked,) = model.asked("groups")
    assert "differ from each other, each for another label." in asked.last

    model = Model(groups=[first(3), first(4)])
    written(model, six_labels())
    assert model.asked("groups")[1].last.count("no watch line is about ") == 1


def test_groups_stand_by_label_and_the_one_with_the_most_mistakes_first() -> None:
    assert watched(on("f"), on("c"), on("a"), on("b")) == [(on(kind), "agent") for kind in "abcf"]


def test_codes_groups_come_back_the_biggest_first_where_too_many_mistakes_are_left_out() -> None:
    assert watched(on("a"), on("f")) == [
        (on("a"), "agent"),
        (on("b"), "code"),
        (on("c"), "code"),
        (on("f"), "agent"),
    ]


def test_the_last_group_of_a_label_stays_though_it_holds_the_fewest_mistakes() -> None:
    now = watched(f"{on('a')} and z > 0", f"{on('a')} and z <= 0", on("f"))
    assert len(now) == 4
    assert (on("f"), "agent") in now
    assert {(on("b"), "code"), (on("c"), "code")} < {*now}


@pytest.mark.parametrize(("rule", "by"), [("z > -0.2", ["code", "agent"]), ("z > -0.5", ["agent"])])
def test_codes_groups_stay_away_where_the_agents_hold_nine_in_ten_of_the_same_mistakes(
    rule: str, by: list[str]
) -> None:
    model = Model(groups=f'watch: y = 1 where plan == "year" and {rule}\nwatch: group 2')
    out = written(model, table())
    assert [group.by for group in out.groups if group.label == "1"] == by


def test_a_group_of_codes_that_is_nearly_one_of_the_agents_does_not_come_back() -> None:
    out = written(Model(groups='watch: plan == "year" and z > -0.7'), a_number())
    assert [(group.rule, group.by) for group in out.groups] == [
        ('plan == "year" and z > -0.7', "agent")
    ]


@functools.cache
def by_luck() -> Look:
    """A base whose misses fall anywhere, so no group is weak."""
    data = two_files(lambda rows: rows.assign(y=(rows["y"] == "yes").astype(int)))
    wrong = np.random.default_rng(6).random(data.n_train) < 0.2
    return beside(data, np.where(wrong, 1 - data.train_target, data.train_target))


@pytest.mark.parametrize("said", ["", "None.", "watch: none"])
def test_where_code_found_no_group_none_is_an_answer(said: str) -> None:
    model = Model(groups=said)
    out = written(model, by_luck())
    (asked,) = model.asked("groups")
    assert asked.messages[1].content is not None
    assert asked.messages[1].content.endswith("\n\nTHE WEAK GROUPS CODE FOUND\nnone")
    assert "Code found no weak group. Write a watch line only for a rule that" in asked.last
    assert "watch: group 1" not in asked.last
    assert (out.groups, out.by) == ((), "agent")
    assert model.asked("names") == []


def test_the_best_of_its_answers_stands_where_none_can_be_used_whole() -> None:
    model = Model(groups=["watch: group 9", f"watch: y = 1 where {on('a')}", "Sorry."])
    out = written(model, many_kinds())
    assert (on("a"), "agent") in [(group.rule, group.by) for group in out.groups]
    assert len(model.asked("groups")) == 3


# ─── their names ─────────────────────────────────────────────────────────────

LONG, YEARLY = "tenure > 10", 'Contract in ["One year", "Two year"]'
SECURE = 'OnlineSecurity in ["Yes", "No internet service"]'
DSL, NOT_DSL = 'InternetService == "DSL"', 'InternetService != "DSL"'


def held_against(name: str, rule: str, row: str = "") -> str:
    """What is held against a name for a rule on churn, "" where nothing is."""
    known = eval_builder._Table(fx.leavers())
    its = read(rule, fx.churn().train_features)
    return eval_builder._not_a_name(name, its, known, ["customers who stay"], row)


@pytest.mark.parametrize(
    ("rule", "name", "why"),
    [
        (LONG, "tenure over 10", "that is the rule again. Say WHO or WHAT these rows are"),
        (LONG, "customers with a high total_charge", "say total_charge in everyday words"),
        (LONG, "customers on a contract for over 10", "it says 'contract' (Contract), which the"),
        (LONG, "customers with fiber for over 10", "it says 'fiber' (InternetService is Fiber"),
        (LONG, "customers on DSL for over 10", "it says 'dsl' (InternetService is DSL"),
        (LONG, "customers with tenure over 12", "it says 12, which the rule does not"),
        (LONG, "customers with tenure under 10", "it says 'under' and the rule goes the other"),
        ("tenure <= 10", "customers with a long tenure", "it says 'long' and the rule goes the"),
        (LONG, "customers above the limit", "say the rule's own number or values instead"),
        (LONG, "long-time customers", "it says 'long' and the rule holds 72 of 100 rows, so"),
        (LONG, "Customers who stay", "another rule has that name"),
        (
            YEARLY,
            "customers on a one year contract",
            "it names 'One year' only, and the rule holds",
        ),
        (SECURE, "customers with no internet or security", "it reads as if they had neither"),
        (SECURE, "customers with online security", "it names 'Yes' only, and the rule holds 'No"),
        (DSL, "customers without DSL", "it says the opposite of `InternetService is DSL`"),
        (DSL, "customers not on DSL", "it says the opposite of `InternetService is DSL`"),
        (NOT_DSL, "customers on DSL", "it says the opposite of `InternetService is not DSL`"),
        (LONG, "customers", "that fits every row of the table. Say what the rule says of these"),
        (LONG, "customers with " + "a long and " * 5, "that is too long. Three to nine words"),
        (LONG, "x" * 200, "that is too long"),
        ("MonthlyCharges > 70.35", "customers who pay over 71", "it says 71, which the rule"),
    ],
)
def test_a_name_that_says_something_else_than_its_rule_is_refused(
    rule: str, name: str, why: str
) -> None:
    assert held_against(name, rule, "a customer").startswith(why)


@pytest.mark.parametrize(
    ("rule", "name"),
    [
        (LONG, "customers with tenure over 10"),
        ("tenure > 30", "long-time customers"),
        (YEARLY, "customers on a one or two year contract"),
        (SECURE, "customers with online security or no internet"),
        ("MonthlyCharges > 70.35", "customers who pay over 70 a month"),
        ("TotalCharges > 1400", "customers who paid over 1,400 in total"),
        ('gender == "Female"', "women"),
        ('InternetService == "DSL"', "customers on DSL"),
        (LONG, "customers who have had it for over 10"),
        (LONG, "customers with over 10 months of tenure"),
        (SECURE, "customers with online security or without internet"),
        (SECURE, "customers who have no internet service, or security"),
        (NOT_DSL, "customers not on DSL"),
        (NOT_DSL, "customers on anything but DSL"),
        (f"{LONG} and MonthlyCharges <= 95", "customers with tenure over 10 who pay up to 95"),
        (f"{LONG} and MonthlyCharges <= 95", "customers paying up to 95 a month"),
    ],
)
def test_a_name_that_says_its_rule_in_everyday_words_is_taken(rule: str, name: str) -> None:
    assert held_against(name, rule) == ""


def test_the_word_for_a_row_is_no_word_of_another_column() -> None:
    data = two_files(lambda rows: rows.assign(customer_age=(40 + 9 * rows["z"]).round()))
    known = eval_builder._Table(Look(data))
    rule = read("x > 1", known.frame)
    for name, row, why in (
        ("customers with x over 1", "a customer", ""),
        ("customers with x over 1", "", "it says 'customers' (customer_age), which the rule does"),
        ("people of an age with x over 1", "a customer", ""),
        ("customers with x over 1", "one of the many customers we have", "it says 'customers'"),
    ):
        said = eval_builder._not_a_name(name, rule, known, [], row)
        assert said.startswith(why) if why else said == ""


def test_a_share_can_stand_in_a_name_as_a_percentage() -> None:
    known, rule = eval_builder._Table(table()), read("z <= 0.14", table().dataset.train_features)
    for name, why in (
        ("rows of up to 14 percent", ""),
        ("rows of up to 14%", ""),
        ("rows of up to 14", "it says 14, which the rule does not"),
        ("rows of up to 15%", "it says 15, which the rule does not"),
    ):
        assert eval_builder._not_a_name(name, rule, known, [], "") == why


def test_a_refused_name_is_asked_again_with_what_one_row_is_and_left_empty_at_last() -> None:
    names = [
        "one row is: a customer\n1: plan is year 2: `Those who pay by the year`.",
        "1: customers in the year 2020\n2: customers of the second kind",
        "1: customers with a green plan",
    ]
    model = Model(names=names)
    out = written(model, table())
    assert [group.name for group in out.groups] == ["", "those who pay by the year"]
    first, second, third = model.asked("names")
    assert "\n\nTHE RULES\n1. plan is year (43 of 100 rows)\n2. plan is year (43 of" in first.last
    assert second.last == (
        "Not taken:\n1: plan is year: that is the rule again. Say WHO or WHAT these rows are: "
        "start with what one row is (a customer)\nWrite only those lines again."
    )
    assert "1: customers in the year 2020: it says 2020, which the rule does not\n" in third.last


def test_an_ids_words_say_what_a_row_is_so_a_name_may_use_them() -> None:
    known = eval_builder._Table(marked("two"))
    rule = read("x > 1", known.frame)
    assert eval_builder._not_a_name("each note with x over 1", rule, known, [], "") == ""
    why = eval_builder._not_a_name("colours with x over 1", rule, known, [], "")
    assert why == "it says 'colours' (colour), which the rule does not"


@pytest.mark.parametrize("fails", [ConnectionError("down"), "it takes too long"])
def test_names_that_do_not_come_cost_the_evals_nothing_else(fails: Any) -> None:
    clock, steps = Clock(), list[str]()
    if isinstance(fails, str):
        fails = clock.after(500, "1: the first group in the list")
    good = "1: customers who pay by the year\n2: plan is year"
    model = Model(question="worse mistake: real 1, said 0", names=[good, fails])
    out = written(model, table(), clock=clock, say=steps.append)
    assert [group.name for group in out.groups] == ["customers who pay by the year", ""]
    assert (out.main, out.by, len(out.groups)) == ("f1 of 1", "agent", 2)
    assert steps[-1] == "named 1 of 2"


# ─── what no message holds ───────────────────────────────────────────────────


@functools.cache
def marked(kind: str) -> Look:
    """A table with marks to look for: words and numbers only the holdout has, and texts and
    numbers one or a few training rows have. Its ``y`` is of this kind."""

    def side(rows: pd.DataFrame, rare: str, high: float) -> pd.DataFrame:
        many = len(rows)
        town = np.where(rows["z"] > 0.4, "Oslo", "Bergen {fjord}").astype(object)
        pay = np.round(3000 + 400 * rows["z"], 1)
        town[: many // 150], pay[:3] = rare, [high, -high, high + 1]
        rows = rows.assign(town=town, pay=pay, note=[f"{rare} street {n}" for n in range(many)])
        if kind == "two":
            y = rows["y"].map({"yes": 1, "no": 0})
        elif kind == "three":
            y = np.where(rows["y"] == "yes", 2, rows["x"] > 0)
        else:
            y = np.where(np.arange(many) == 5, high, 100 * rows["x"] + 500)
        return rows.assign(y=y)

    train, held = (
        side(fx.frame(1200), "Atlantis", 987_654.5),
        side(fx.frame(617, seed=1), "Zanzibar", 777_777.5),
    )
    held["town"] = held["town"].where(np.arange(617) % 9 > 0, "Zanzibar")
    data = dataset_from_frames(train, held, "y")
    truth, wrong = data.train_target, mostly_wrong_in_year(data)
    others = {"two": 1 - truth, "three": (truth + 1) % 3, "number": truth + 80}
    return beside(data, np.where(wrong, others[kind], truth))


@pytest.mark.parametrize("kind", ["two", "three", "number"])
def test_no_word_and_no_count_of_the_holdout_and_no_rare_text_is_in_any_message(kind: str) -> None:
    look, columns = marked(kind), ["town", "pay", "note", "plan", "x", "colour"]
    rules = ['plan == "year" and town != "Atlantis"', 'town == "Nowhere"', 'note == "somewhere"']
    calls = [("look_at_column", {"column": column}) for column in columns]
    calls += [("test_group", {"rule": rule}) for rule in rules]
    label = {"two": "y = 1 where ", "three": "y = 2 where ", "number": ""}[kind]
    model = Model(
        means=["A: value 1", "A: value 1"],
        look=calls,
        question=["what?", "worse mistake: neither"],
        groups=["Good luck!", lambda talk: f"watch: {label}{rules[0]}\n{one_of_each(talk)}"],
        names=["1: plan is year\n2: Oslo", "1: customers"],
    )
    steps: list[str] = []
    out = EvalBuilder(model, say=steps.append).write(look, evals.by_code(look))
    if look.pair is not None:
        EvalBuilder(model).decide(out, look, "I use it to call them")
    told = [m.content or "" for sent in model.sent for m in sent.messages if m.role != "assistant"]
    said = "\n".join(told + [sent.of_tools for sent in model.sent])
    assert 'town: "Bergen {fjord}", "Oslo" and 1 rare ones' in said
    assert "town is not a rare value" in model.asked("names")[1].text
    for word in ("Atlantis", "987", "988"):
        assert word not in said
    said += "\n".join(steps)
    for word in ("Zanzibar", "777"):
        assert word not in said
    held = {look.dataset.n_test, *look.held.values()}
    held |= {spot.holdout for spot in look._known.values() if spot is not None}
    counts = {many for many in held if many > 100}
    assert counts
    assert not counts & {int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", said) if x != ","}


def test_what_is_held_against_a_name_quotes_no_value_that_few_rows_share() -> None:
    known, rows = eval_builder._Table(marked("two")), marked("two").dataset.train_features
    for name, rule, why in (
        (
            "people of atlan with x over 1",
            "x > 1",
            "it says 'atlan' (town), which the rule does not",
        ),
        (
            "people in Oslo",
            'town in ["Oslo", "Atlantis"]',
            "it names 'Oslo' only, and the rule holds 'a rare value' too",
        ),
        (
            "people not in Oslo",
            'town in ["Oslo", "Atlantis"]',
            "it names 'Oslo' only, and the rule holds 'a rare value' too",
        ),
        (
            "people without Oslo or Atlantis",
            'town in ["Oslo", "Atlantis"]',
            "it says the opposite of `town is Oslo or a rare value`",
        ),
    ):
        assert eval_builder._not_a_name(name, read(rule, rows), known, [], "") == why


def test_a_rule_on_the_most_common_of_many_texts_is_told_without_them() -> None:
    def shops(rows: pd.DataFrame) -> pd.DataFrame:
        return rows.assign(shop=[f"shop {n % 4 if n % 2 else n // 6}" for n in range(len(rows))])

    data = two_files(shops)
    known = eval_builder._Table(Look(data))
    for which in ("one", "not one"):
        two, forty = (f"shop is {which} of its {n} most common values" for n in (2, 40))
        assert '"shop 1", "shop 3"' in known.rule(read(two, data.train_features))
        assert known.rule(read(forty, data.train_features)) == forty


def test_a_label_only_the_holdout_has_is_in_no_message() -> None:
    train, held = fx.frame(1200), fx.frame(600, seed=1)
    held.loc[:59, "y"] = "zebra"
    data = dataset_from_frames(train, held, "y")
    truth, wrong = data.train_target, mostly_wrong_in_year(data)
    look = beside(data, np.where(wrong, truth.map({"yes": "no", "no": "yes"}), truth))
    model = Model(look=[("test_group", {"rule": "z > 0"}), ("write_evals", {})])
    written(model, look)
    assert "zebra" in look.labels
    assert "one of yes, no" in model.asked("look")[0].of_tools
    assert "zebra" not in "".join(sent.text + sent.of_tools for sent in model.sent)


def test_what_the_owner_says_of_a_label_that_few_rows_have_is_not_passed_on() -> None:
    train, held = fx.frame(1200), fx.frame(600, seed=1)
    held.loc[:3, "y"] = "zebra"
    data = dataset_from_frames(train, held, "y")
    truth, wrong = data.train_target, mostly_wrong_in_year(data)
    look = beside(data, np.where(wrong, truth.map({"yes": "no", "no": "yes"}), truth))
    typed = Meaning("yes", "people who left", "you"), Meaning("zebra", "people who moved", "you")
    model = Model()
    agent = EvalBuilder(model)
    out = agent.write(look, evals.by_code(look), Notes(means=typed))
    agent.decide(replace(out, notes=Notes(means=typed)), look, "I use it to call them")
    said = "".join(sent.text for sent in model.sent)
    assert said.count("y = yes means: people who left") >= 2
    assert "zebra" not in said
    assert "moved" not in said


def test_how_the_rows_of_a_label_differ_is_told_of_ten_rows_or_more() -> None:
    def facts(rows: int) -> str:
        y = [1] * rows + [0] * (400 - rows), [1] * 60 + [0] * 140
        pay = {
            "pay": lambda n: [900 + i if i < rows else 100 + i % 50 for i in range(n)],
            "town": lambda n: ["Pune" if i < rows or not i % 20 else "Delhi" for i in range(n)],
        }
        data = fx.sides(*y, **pay)
        return eval_builder._Table(beside(data, data.train_target)).facts()

    assert facts(9) == ""
    assert "- pay: typically " in facts(10)
    assert "- town is Pune: 100 of 100, elsewhere 5" in facts(10)


@pytest.mark.parametrize("filled", [9, 10])
def test_a_column_that_is_filled_in_for_few_rows_of_a_label_is_not_among_how_they_differ(
    filled: int,
) -> None:
    y = [1] * 100 + [0] * 300, [1] * 60 + [0] * 140
    dose = {
        "dose": lambda n: (
            [900.0 + i if i < filled else np.nan for i in range(100)]
            + [100.0 + i % 50 for i in range(n - 100)]
        )
    }
    data = fx.sides(*y, **dose)
    facts = eval_builder._Table(beside(data, data.train_target)).facts()
    assert ("- dose: typically " in facts) == (filled == 10)


def test_a_number_that_few_rows_have_is_not_told_in_a_rule() -> None:
    known, rows = eval_builder._Table(marked("two")), marked("two").dataset.train_features
    for typed, told in (
        ("pay is 987654.5", "pay is a rare value"),
        ("pay is not 987654.5", "pay is not a rare value"),
        ("pay over 987654", "pay over 987654"),
    ):
        assert known.rule(read(typed, rows), eval_builder._in_words) == told


def test_a_label_that_few_rows_have_is_in_no_message() -> None:
    rare = "maria.quill@private.example"

    def signed(rows: pd.DataFrame) -> pd.DataFrame:
        y = np.where(rows["y"] == "yes", "left", np.where(rows["z"] > 0, "stayed", "moved"))
        return rows.assign(y=[rare, rare, *y[2:]])

    data = two_files(signed)
    truth, wrong = data.train_target, mostly_wrong_in_year(data)
    look = beside(data, np.where(wrong, rare, truth))
    assert rare in look.labels
    calls = [
        ("look_at_column", {"column": "plan", "label": rare}),
        ("test_group", {"rule": "z > 0"}),
        ("test_group", {"rule": "z > 1", "label": rare}),
        ("write_evals", {}),
    ]
    model = Model(means=["", "?"], look=calls, groups=["watch: y = x where z > 0", one_of_each])
    agent = EvalBuilder(model)
    out = agent.write(look, evals.by_code(look))
    agent.read("the last one can go, I use it to call them", out, look)
    told = [text for sent in model.sent for text in (sent.text, sent.of_tools)]
    assert "a rare one" in told[0]
    assert not re.search("maria|quill|private", "\n".join(told))


def test_a_name_or_a_text_with_a_line_break_is_told_on_one_line_and_read_back() -> None:
    def broken(rows: pd.DataFrame) -> pd.DataFrame:
        plan = rows["plan"].map({"year": "one\nyear", "month": "month"})
        return rows.assign(plan=plan).rename(columns={"plan": "the\nplan", "z": "z\r\n(in  cm)"})

    data, wrong = two_files(broken), mostly_wrong_in_year(two_files(lambda rows: rows))
    truth = data.train_target
    look = beside(data, np.where(wrong, truth.map({"yes": "no", "no": "yes"}), truth))
    rule = 'the plan == "one year" and `z (in cm)` > 0'
    calls = [
        ("look_at_column", {"column": "the plan", "label": "yes"}),
        ("look_at_column", {"column": "z (in cm)", "label": "yes"}),
        ("test_group", {"rule": rule, "label": "yes"}),
        ("look_at_column", {"column": "nothing"}),
        ("test_group", {"rule": 'the plan == "nothing"'}),
        ("write_evals", {}),
    ]
    model = Model(look=calls, groups=f"watch: y = yes where {rule}\nwatch: group 2")
    steps: list[str] = []
    out = written(model, look, say=steps.append)
    of_plan, of_z, tested, no_column, no_value = (
        m.content or "" for m in model.asked("groups")[0].messages if m.role == "tool"
    )
    assert re.search(r"\nthe plan one year: \d+ rows, ", of_plan)
    assert "\nz (in cm) at most " in of_z
    assert re.match(r"\d+ training rows with y = yes; ", tested)
    assert no_column == "There is no such column. The columns: x, the plan, colour, z (in cm)"
    assert no_value.endswith("the plan has no value 'nothing'; it has month, one year")
    for said in [text for sent in model.sent for text in (sent.text, sent.of_tools)]:
        assert not re.search(r"the\nplan|one\nyear|z\r?\n|in  cm", said)
    assert not any("\n" in step for step in steps)
    assert [(group.words, group.by) for group in out.groups] == [
        ("the plan is one year", "code"),
        ("the plan is one year and z (in cm) over 0", "agent"),
        ("the plan is one year", "agent"),
    ]


def test_the_largest_number_of_a_short_column_is_not_mixed_into_its_ends() -> None:
    cells = pd.Series([-987_654.0, *range(1000, 1048), 987_654.0, np.nan])
    assert eval_builder._mostly(cells) == "a number, mostly 1000 to 1047, half at most 1024"


def test_a_minus_zero_is_told_as_a_zero() -> None:
    cells = pd.Series([-0.0] * 60 + [5.0] * 40)
    assert eval_builder._mostly(cells) == "a number, mostly 0 to 5, half at most 0"


def test_a_number_that_few_rows_have_is_told_without_its_values() -> None:
    def paid(rows: pd.DataFrame) -> pd.DataFrame:
        few = np.where(np.arange(len(rows)) < 11, 4321.0 + np.arange(len(rows)), np.nan)
        return rows.assign(pay=few, tip=np.where(np.arange(len(rows)) < 12, few, np.nan))

    known = eval_builder._Table(beside(data := two_files(paid), data.train_target))
    assert known.least == 12
    assert "\npay: a number, on very few rows" in known.columns
    assert "43" not in known.columns
    _, empty, others = known.parts("pay", "yes").splitlines()
    assert re.match(r"pay is empty: \d+ rows, ", empty)
    assert others == "every other part: too few rows"


def test_a_number_is_told_by_its_middle_and_never_by_its_ends() -> None:
    model = Model()
    written(model, marked("number"))

    def mostly(numbers: pd.Series) -> str:
        low, middle, high = (float(f"{x:.2g}") for x in np.quantile(numbers, [0.01, 0.5, 0.99]))
        return f"a number, mostly {low:g} to {high:g}, half at most {middle:g}"

    data = marked("number").dataset
    assert data.train_target.max() > 987_654
    said = model.sent[0].text
    assert f"\npay: {mostly(data.train_features['pay'])}\n" in said
    assert f"THE DATA\ny is {mostly(data.train_target)}. x tells the most about it.\n\n" in said


def test_a_wide_table_is_told_by_the_forty_columns_that_tell_the_most() -> None:
    def wide(rows: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(len(rows))
        noise = {f"c{n}": rng.normal(size=len(rows)) for n in range(60)}
        return pd.concat([pd.DataFrame(noise), rows], axis=1)

    data = two_files(wide)
    truth = data.train_target
    look = beside(data, np.where(mostly_wrong_in_year(data), "no", truth))
    model = Model()
    written(model, look)
    columns = model.sent[0].text.partition("THE COLUMNS (target: y)\n")[2].partition("\n\n")[0]
    told = [line.partition(":")[0] for line in columns.splitlines()]
    assert len(told) == 40
    assert "x" in told
    assert told == [column for column in data.train_features if column in told]


def test_a_column_is_told_in_one_line_however_long_its_texts_are() -> None:
    long = {"a" * 200: 0.4, "b" * 200: 0.3, "c" * 200: 0.3}
    data = two_files(
        lambda rows: rows.assign(
            text=np.random.default_rng(0).choice([*long], len(rows), p=[*long.values()]),
            empty=np.nan,
        )
    )
    known = eval_builder._Table(Look(data))
    text, empty = known.columns.splitlines()[-2:]
    assert len(text) == 400
    assert text.endswith("...")
    assert empty == "empty: empty on every row"


# ─── weighed again, and read from typed words ────────────────────────────────


def test_a_typed_use_is_weighed_by_and_kept_as_it_was_typed() -> None:
    look, typed = table(), "I use it to call people, 10 dollars a call"
    first = written(Model(groups='watch: y = 1 where plan == "year" and z > 0'), look)
    model = Model(question="they use it to: call\nworse mistake: real 0, said 1, because you pay")
    out = EvalBuilder(model).decide(first, look, typed)
    (asked,) = model.sent
    assert asked.step == "question"
    assert f"THE PERSON WHO OWNS THIS DATA SAYS: {typed}\n\nTHE TWO MISTAKES" in asked.last
    assert asked.last.endswith("said to that person as `you`")
    assert (out.main, out.mistake, out.why) == ("precision of 1", "false alarm", "you pay")
    assert out.main_by == "agent"
    assert first.notes is not None
    assert out.notes == replace(first.notes, use=typed, use_by="you")
    assert out.groups == first.groups


def test_a_meaning_typed_later_is_weighed_beside_the_use_typed_before() -> None:
    use = "I use it to call them"
    means = (Meaning("1", "cancelled last month", "you"), Meaning("0", "they stayed"))
    before = replace(evals.by_code(table()), notes=Notes("m", use, "you", means, ("an idea",)))
    model = Model(question="they use it to: call\nworse mistake: real 1, said 0")
    out = EvalBuilder(model).decide(before, table())
    asked = model.sent[0].last
    assert (
        f"THE PERSON WHO OWNS THIS DATA SAYS: {use}\n"
        "THE PERSON WHO OWNS THIS DATA SAYS: y = 1 means: cancelled last month\n\nTHE TWO"
    ) in asked
    assert "- real 0, said 1: really they stayed, and the model says cancelled last month" in asked
    assert out.notes == before.notes
    assert out.mistake == "missed"


def test_its_own_guess_at_the_use_is_made_anew_and_stays_a_guess() -> None:
    means = (Meaning("1", "cancelled last month", "you"),)
    before = replace(evals.by_code(table()), notes=Notes("m", "an old guess", means=means))
    model = Model(question="they use it to: send offers\nworse mistake: neither, because x")
    out = EvalBuilder(model).decide(before, table())
    assert out.notes == Notes("m", "send offers", "agent", means)
    assert "an old guess" not in model.sent[0].text
    assert "You cannot ask that person" in model.sent[0].last


def test_typed_words_are_read_with_the_columns_and_a_guarded_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got: dict[str, Any] = {}

    def reads(
        typed: str, now: Evals, look: Look, *, columns: str, ask: Any, labels: bool
    ) -> eval_words.Reading:
        talk = (Message(role="user", content=typed),)
        got.update(columns=columns, now=now, said=[ask(talk, 300), ask(talk, 300)])
        return eval_words.Reading(said="done")

    monkeypatch.setattr(eval_words, "read", reads)
    code = evals.by_code(table())
    # Each of the two talks has a second chance of its own.
    model = Model(about=[UNREADABLE, "wish"], look=[UNREADABLE, " drop group 1 \n", "drop group 2"])
    agent = EvalBuilder(model)
    assert agent.read("the first one can go", code, table()).said == "done"
    assert got["said"] == ["drop group 1", "drop group 2"]
    assert got["now"] is code
    assert '\nplan: "month", "year"\n' in got["columns"]
    assert {(sent.temperature, sent.most, len(sent.tools)) for sent in model.sent} == {
        (0.0, 300, 0)
    }
    assert agent.calls == 5
    for step in ("about", "look"):
        model = Model(**{step: ConnectionError("down")})
        with pytest.raises(Stopped, match=r"^ConnectionError: down$"):
            EvalBuilder(model).read("x", code, table())
        monkeypatch.undo()


def test_typed_words_on_the_worse_mistake_are_weighed() -> None:
    said = "worse mistake: real 0, said 1, because a call costs a day"
    model = Model(about="mistake", question=f"they use it to: call them\n{said}")
    typed, code = "a wrong yes costs me a day", evals.by_code(table())
    out = EvalBuilder(model).read(typed, code, table()).evals
    assert out is not None
    assert (out.mistake, out.main, out.why) == (
        "false alarm",
        "precision of 1",
        "a call costs a day",
    )
    assert out.notes == Notes(said=typed)
    assert [sent.step for sent in model.sent] == ["about", "question"]
    assert f"THE PERSON WHO OWNS THIS DATA SAYS: {typed}\n" in model.sent[1].text


def test_words_on_the_mistakes_are_weighed_with_what_the_answers_are_used_for() -> None:
    said = "worse mistake: real 0, said 1, because a coupon costs money"
    model = Model(about="mistake", question=f"they use it to: send coupons\n{said}")
    agent, seen, now = EvalBuilder(model), table(), evals.by_code(table())
    use = "I use it to send everyone it marks a coupon"
    now = agent.decide(now, seen, use)
    for typed in ("a wrong one costs 2 euros", "a wrong one costs 3 euros"):
        read = agent.read(typed, now, seen).evals
        assert read is not None
        now = read
        assert now.notes == Notes(use=use, use_by="you", said=typed)
        assert f"THIS DATA SAYS: {use}. {typed}\n" in model.sent[-1].text
    # Asked anew it still knows both, and a new use takes the place of both.
    again = agent.write(seen, evals.by_code(seen), now.notes).notes
    assert again is not None
    assert (again.use, again.use_by, again.said) == (use, "you", typed)
    assert f"THIS DATA SAYS: {use}. {typed}\n" in model.asked("question")[-1].text
    assert agent.decide(now, seen, "I use it to call them").notes == Notes(
        use="I use it to call them", use_by="you"
    )


@pytest.mark.parametrize(
    ("about", "steps", "lines"),
    [
        ("mistake", ["about", "question", "question", "look"], False),
        ("both", ["about", "look"], False),
        ("label", ["about", "look"], True),
        ("wish", ["about", "look"], False),
        ("question", ["about", "look"], False),
        ("no idea", ["about", "look"], False),
    ],
)
def test_typed_words_are_read_by_what_they_are(about: str, steps: list[str], lines: bool) -> None:
    seen = three_labels() if about == "both" else table()
    model = Model(about=about, question="It depends.", look="say: So.")
    out = EvalBuilder(model).read("so", evals.by_code(seen), seen)
    assert out == eval_words.Reading(said="So.", on_a_mistake=about in ("mistake", "both"))
    assert [sent.step for sent in model.sent] == steps
    assert ("\n1 means ...   " in model.sent[-1].text) == lines


def test_words_that_say_both_are_as_bad_need_no_weighing() -> None:
    model = Model(about="both")
    out = EvalBuilder(model).read("wrong is wrong", evals.by_code(table()), table()).evals
    assert out is not None
    assert (out.mistake, out.main, out.main_by) == ("neither", "f1_macro", "you")
    assert [sent.step for sent in model.sent] == ["about"]


def test_a_model_that_cannot_tell_which_is_worse_moves_no_main_score() -> None:
    said = "worse mistake: neither, because you have not said"
    model = Model(about="mistake", question=f"they use it to: call them\n{said}", look="say: Hm.")
    out = EvalBuilder(model).read("hang on, the phone", evals.by_code(table()), table())
    assert out == eval_words.Reading(said="Hm.", on_a_mistake=True)


def test_with_three_labels_no_mistake_is_weighed() -> None:
    for about in ("mistake", "both"):
        model = Model(about=about, look="say: So.")
        EvalBuilder(model).read("a miss is worse", evals.by_code(three_labels()), three_labels())
        assert [sent.step for sent in model.sent] == ["about", "look"]


def test_codes_own_evals_can_be_weighed_again_too() -> None:
    code = evals.by_code(table())
    out = EvalBuilder(Model(question="worse mistake: neither")).decide(
        code, table(), "I use it to call them"
    )
    assert (out.mistake, out.why, out.main) == ("neither", "", "f1_macro")
    assert out.notes == Notes(use="I use it to call them", use_by="you")
    assert out.groups == code.groups


@pytest.mark.parametrize("use", ["", "I use it to call them"])
@pytest.mark.parametrize("said", ["", "It depends on what you do.", ("no_such_tool", {})])
def test_an_answer_that_names_no_mistake_changes_nothing(said: Any, use: str) -> None:
    model = Model(question=said)
    before = replace(evals.by_code(table()), notes=Notes("m", means=(Meaning("1", "they left"),)))
    with pytest.raises(Stopped, match=r"^gemma4:12b gave no answer to that$"):
        EvalBuilder(model).decide(before, table(), use)
    assert len(model.asked("question")) == 2


# ─── names and labels of any shape ───────────────────────────────────────────


@functools.cache
def spaced() -> Look:
    """A file with a blank after each comma: every name and every word starts with one."""

    def change(rows: pd.DataFrame) -> pd.DataFrame:
        words = {name: " " + rows[name].astype(str) for name in ("y", "plan")}
        return rows.assign(**words).rename(columns={"y": " y", "plan": " plan"})

    data = dataset_from_frames(change(fx.frame(1200)), change(fx.frame(600, seed=1)), " y")
    truth = data.train_target.astype(str)
    wrong = np.random.default_rng(3).random(len(truth)) < np.where(
        data.train_features[" plan"] == " year", 0.6, 0.05
    )
    return beside(data, np.where(wrong, truth.map({" yes": " no", " no": " yes"}), truth))


def test_a_file_with_a_blank_after_each_comma_is_read_like_any_other() -> None:
    model = Model(
        look=[
            ("look_at_column", {"column": "plan"}),
            ("test_group", {"rule": 'plan == "year" and z > 0', "label": "yes"}),
            ("write_evals", {}),
        ],
        question="they use it to: call them\nworse mistake: real yes, said no, because it costs us",
        groups="watch: y = yes where plan is year\nwatch:  y =  no where  plan is  year",
    )
    out = written(model, spaced())
    looked, tested = (m.content for m in model.asked("groups")[0].messages if m.role == "tool")
    assert looked == (
        "Rows with  y =  yes, the base gets 28 of 100 wrong overall.\n"
        "plan month: 197 rows, 4 of 100 wrong\n"
        "plan year: 146 rows, 60 of 100 wrong"
    )
    assert str(tested).startswith("73 training rows with  y =  yes; the base gets 58 of 100 wrong")
    assert (out.main, out.mistake, out.why) == ("f1 of  yes", "missed", "it costs us")
    assert {(group.label, group.by) for group in out.groups} == {
        (" yes", "agent"),
        (" no", "agent"),
    }
    assert len(model.asked("groups")) == 1


def odd() -> Look:
    """A table with names and values that mean something in a template or a pattern, and a
    target of 1.0 and 0.0, as pandas writes a column that once had an empty cell."""

    def change(rows: pd.DataFrame) -> pd.DataFrame:
        y = (rows["y"] == "yes").astype(float)
        rows = rows.assign(plan=rows["plan"].map({"year": "{year}", "month": "a (month)"}))
        return rows.drop(columns="y").rename(columns={"z": "z {x} [%]"}).assign(**{"left? {y}": y})

    data = dataset_from_frames(change(fx.frame(1200)), change(fx.frame(600, seed=1)), "left? {y}")
    truth, rng = data.train_target, np.random.default_rng(3)
    year = data.train_features["plan"] == "{year}"
    wrong = rng.random(len(truth)) < np.where(year, 0.6, 0.05)
    return beside(data, np.where(wrong, 1 - truth, truth))


def test_names_with_braces_and_labels_like_1_0_are_read_and_told_as_they_stand() -> None:
    calls = [
        ("look_at_column", {"column": "z {x} [%]", "label": "1"}),
        ("test_group", {"rule": 'plan == "{year}" and x <= 2.5', "label": "left? {y} = 1"}),
        ("test_group", {"rule": "nonsense {"}),
        ("test_group", {"rule": "nonsense {"}),
        ("write_evals", {}),
    ]
    model = Model(
        means="A: left? {y} = 1: they left\nB: left? {y} is 0",
        look=calls,
        question="they use it to: call {them}\nworse mistake: real 1, said 0, because {it}",
        groups='watch: left? {y} = 1 where plan == "{year}" and x <= 2.5\nwatch: group 2',
        names="1: customers who pay by the year\n2: customers who pay by the year",
    )
    out = written(model, odd())
    assert out.notes is not None
    assert out.notes.means == (Meaning("1.0", "they left"), Meaning("0.0", ""))
    assert (out.main, out.mistake, out.why) == ("f1 of 1.0", "missed", "{it}")
    assert out.notes.use == "call {them}"
    assert {group.label for group in out.groups} == {"1.0", "0.0"}
    assert ('plan == "{year}" and x <= 2.5', "1.0") in [group.on for group in out.groups]
    told = [message.content or "" for message in model.asked("groups")[0].messages]
    assert '\nplan: "a (month)", "{year}"\n' in told[1]
    assert "\nz {x} [%]: a number, mostly " in told[1]
    column, tested, _, shape = (
        m.content for m in model.asked("groups")[0].messages if m.role == "tool"
    )
    assert column is not None
    assert column.startswith("Rows with left? {y} = 1.0, the base gets ")
    assert "\nz {x} [%] at most " in column
    assert tested is not None
    assert " training rows with left? {y} = 1.0; the base gets " in tested
    assert shape is not None
    assert '{"rule": ' in shape
