"""The question to the model on the column to predict: what it is told, which is the user's line
and the names and kinds of the columns, and what is taken of its reply. A made-up model answers."""

from __future__ import annotations

import re
import threading
import time
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pandas as pd
import pytest

from iterate.core import operating
from iterate.core.columns import Column, look
from iterate.core.eval_builder import EvalBuilder, pick_target
from iterate.prompts import PROMPTS
from iterate.schemas.llm import ChatResponse

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iterate.schemas.llm import Message

pytestmark = pytest.mark.unit

LINE = "which customers are about to leave us"
NAMES = ["tenure", "MonthlyCharges", "Contract", "Churn"]
BOTH = "predict: {}, because it says who left\nalso possible: none"


class Model:
    """Answers from a list. An error in it is raised, and a function of the messages is called.
    It keeps every word that it was sent."""

    model = "gemma4:12b"

    def __init__(self, *says: Any) -> None:
        self.says, self.sent = [*says], list[str]()
        self.most: list[int | None] = []

    def chat(
        self, messages: Sequence[Message], *, max_tokens: int | None = None, **rest: Any
    ) -> ChatResponse:
        self.sent.append(f"{[message.model_dump() for message in messages]} {rest['tools']}")
        self.most.append(max_tokens)
        said = self.says.pop(0)
        if callable(said):
            said = said(messages)
        if isinstance(said, BaseException):
            raise said
        return ChatResponse(content=said, model=self.model)


def col(name: str, kind: str = "number", aside: str = "") -> Column:
    return Column(name, kind, aside, "", "")


def cols(*names: str) -> list[Column]:
    """An id in front of columns that could all be the answer."""
    return [col("customerID", "row name", "names its row"), *map(col, names)]


def picked(*says: Any, names: Sequence[str] = NAMES) -> tuple[str, str] | None:
    return pick_target(Model(*says), LINE, cols(*names))


# ─── What the model is told ──────────────────────────────────────────────────


def bookings() -> pd.DataFrame:
    """A column of every kind, with no cell that is a word of the question."""
    rng, rows = np.random.default_rng(7), 137
    words = np.array(["quorble", "vintrap", "skelm", "drusk", "plimsy", "horvat"])
    return pd.DataFrame(
        {
            "bookingID": [f"BK-{n:05d}" for n in range(4100, 4100 + rows)],
            "price": rng.normal(7341.25, 912.5, rows).round(2),
            "nights": rng.integers(31, 36, rows),
            "weight": [f"{n}.5kg" for n in rng.integers(211, 899, rows)],
            "city": rng.choice(["Quarzheim", "Zutphenau", "Oxmoorville"], rows),
            "arrival": pd.date_range("2031-03-09", periods=rows).strftime("%Y-%m-%d"),
            "photo": [f"shot{n}.jpg" for n in range(900, 900 + rows)],
            "review": [" ".join(rng.permutation(words)) + f" {n}" for n in range(500, 500 + rows)],
            "guest": [" ".join(rng.permutation(words)[:3]) for _ in range(rows)],
            "season": ["midwinterly"] * rows,
            "notes": [None] * rows,
            "cancelled": rng.choice(["zorp", "quib"], rows, p=[0.29, 0.71]),
        }
    )


def test_no_value_no_count_and_no_range_of_the_file_is_sent() -> None:
    table = bookings()
    refused = BOTH.format("the stay")
    model = Model(refused, BOTH.format("cancelled"))
    assert pick_target(model, LINE, look(table)) == ("cancelled", "it says who left")
    sent = "\n".join(model.sent)
    assert len(model.sent) == 2
    assert all(name in sent for name in table)
    assert LINE in sent
    cells = {str(cell) for name in table for cell in table[name].dropna()}
    parts = {part for cell in cells for part in re.split(r"[\s-]+", cell)}
    assert [part for part in parts if part.lower() in sent.lower()] == []
    # A count, a share or an end of a range would be a digit, and the question has none.
    assert re.findall(r"\d+", sent) == []


def test_of_a_column_only_the_name_and_the_kind_are_sent() -> None:
    told = [
        Column("bill", "number", "", "WHY-ONE", "HOLDS-ONE"),
        Column("land", "one value", "ASIDE-TWO", "WHY-TWO", "HOLDS-TWO"),
    ]
    model = Model(BOTH.format("land"), BOTH.format("bill"))
    assert pick_target(model, "", told) == ("bill", "it says who left")
    assert "bill: a number\\nland: the same on every row\\n" in model.sent[0]
    assert re.findall(r"(?:WHY|HOLDS|ASIDE)-\w+", "\n".join(model.sent)) == []


def test_the_question_says_a_kind_in_words_for_every_kind_that_code_gives() -> None:
    kinds = [column.kind for column in look(bookings())]
    assert sorted({*kinds}) == sorted(PROMPTS["eval_builder"]["target"]["kinds"])


def test_the_users_line_is_sent_as_one_line_and_left_out_where_there_is_none() -> None:
    model = Model(BOTH.format("Churn"), BOTH.format("Churn"))
    pick_target(model, " who will\n  {leave}? ", cols(*NAMES))
    pick_target(model, "  \n", cols(*NAMES))
    said = "THE PERSON WHO OWNS THIS DATA SAYS: "
    assert f"{said}who will {{leave}}?\\n\\nWHICH COLUMN" in model.sent[0]
    assert said not in model.sent[1]


def test_a_wide_table_is_told_by_its_ends_and_the_names_between() -> None:
    names = [f"c{n}" for n in range(1, 60)]
    model = Model(BOTH.format("c30"))
    wide = [*map(col, names)]
    wide[24] = col("c25", "row name", "names its row")
    assert pick_target(model, LINE, wide) == ("c30", "it says who left")
    between = ", ".join(name for name in names[20:39] if name != "c25")
    assert f"c20: a number\\nmore columns: {between}\\nc40: a number" in model.sent[0]
    assert "c59: a number\\n" in model.sent[0]


# ─── What is taken of its reply ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("says", "names", "taken"),
    [
        (BOTH.format("Churn"), NAMES, ("Churn", "it says who left")),
        ("**predict:** `Churn` - They left.", NAMES, ("Churn", "they left")),
        ("Predict: Churn \u2014 it says who left", NAMES, ("Churn", "it says who left")),
        ("predict:\nCHURN because of the name", NAMES, ("Churn", "of the name")),
        ("predict: the Churn column, because so", NAMES, ("Churn", "so")),
        ("predict: COLUMN: Churn, because so", NAMES, ("Churn", "so")),
        ("predict: Churn", NAMES, ("Churn", "")),
        ("predict: Churn, because so, also possible: none", NAMES, ("Churn", "so")),
        ("<think>predict: tenure</think>predict: Churn, because so", NAMES, ("Churn", "so")),
        (
            "predict: Price, in euros, because so",
            ["Price", "Price, in euros"],
            ("Price, in euros", "so"),
        ),
        (
            "predict: the column `Price, in euros`, because so",
            ["Price", "Price, in euros"],
            ("Price, in euros", "so"),
        ),
        ("predict: the end, because so", ["end", "the end"], ("the end", "so")),
        ("predict: size (cm), because so", ["size", "size (cm)"], ("size (cm)", "so")),
        ("predict: class, because so", ["Class", "class"], ("class", "so")),
        ("predict: total bill, because so", ["total\n bill", "tip"], ("total\n bill", "so")),
        ("predict: {x}, because so", ["{x}", "y"], ("{x}", "so")),
        ("predict: not sure, because so", ["not sure", "y"], ("not sure", "so")),
        ("predict: monthly charges, because so", NAMES, ("MonthlyCharges", "so")),
        ("predict: MonthlyCharge, because so", NAMES, ("MonthlyCharges", "so")),
        ("predict: x_1, because so", ["x_1", "x_2"], ("x_1", "so")),
    ],
)
def test_a_reply_names_a_column_of_the_file(
    says: str, names: list[str], taken: tuple[str, str]
) -> None:
    model = Model(says)
    assert pick_target(model, LINE, cols(*names)) == taken
    assert len(model.sent) == 1


@pytest.mark.parametrize(
    ("says", "names", "told"),
    [
        ("I think it is Churn.", NAMES, "the reply needs a line that starts with `predict:`"),
        ("", NAMES, "the reply needs a line that starts with `predict:`"),
        ("predict: COLUMN, because WHY, in one short", ["column"], "the reply needs a line"),
        ("predict: churned, because so", NAMES, "there is no column churned."),
        ("predict: Churn or tenure, because so", NAMES, "there is no column Churn or tenure."),
        ("predict: Contract length, because so", NAMES, "there is no column Contract length."),
        ("predict: glucose_4, because so", ["glucose_1", "glucose_2"], "no column glucose_4."),
        (
            "predict: Glucose fasted 2, because so",
            ["glucose_fasted_1"],
            "no column Glucose fasted 2.",
        ),
        ("predict: is_male, because so", ["is_female", "tip"], "no column is_male."),
        ("predict: CLASS, because so", ["Class", "class"], "there is no column CLASS."),
        (
            "predict: household_incomes, because so",
            ["household_income", "households_income"],
            "there is no column household_incomes.",
        ),
        ("predict: customerID, because so", NAMES, "customerID cannot be the one."),
        ("predict: customer id, because so", NAMES, "customerID cannot be the one."),
    ],
)
def test_a_name_that_is_no_column_to_predict_is_sent_back_once(
    says: str, names: list[str], told: str
) -> None:
    model = Model(says, BOTH.format(names[-1]))
    assert pick_target(model, LINE, cols(*names)) == (names[-1], "it says who left")
    assert told in model.sent[1]
    model = Model(says, says)
    assert pick_target(model, LINE, cols(*names)) is None
    assert len(model.sent) == 2


def test_the_names_sent_back_are_those_that_could_be_the_answer() -> None:
    model = Model(BOTH.format("customerID"), BOTH.format("Churn"))
    assert pick_target(model, LINE, cols(*NAMES)) is not None
    assert f"It can be one of these: {', '.join(NAMES)}. Write both lines again." in model.sent[1]


@pytest.mark.parametrize(
    "says",
    [
        "predict: not sure\nalso possible: none",
        "predict: Not really sure, because the names say nothing",
        "**predict:** I'm not sure.",
        "predict: unsure",
        "predict: none, because so",
        "predict: Churn, but I am not sure, because so",
    ],
)
def test_a_model_that_is_not_sure_is_heard_at_once(says: str) -> None:
    model = Model(says)
    assert pick_target(model, LINE, cols(*NAMES)) is None
    assert len(model.sent) == 1


def test_not_sure_in_the_reason_is_no_doubt_of_the_models() -> None:
    found = picked("predict: Churn, because you are not sure who will leave")
    assert found == ("Churn", "you are not sure who will leave")


def test_the_reason_is_one_short_line_that_a_terminal_can_take() -> None:
    signs = "\x1b\x07\x9b\u202e\u200b"
    found = picked(f"predict: Churn, because it {signs}says\t who\u2028 left {'so ' * 200}")
    assert found is not None
    assert found[1].startswith("it says who left so so")
    assert found[1].isprintable()
    assert found[1].endswith(" so...")
    assert len(found[1]) <= 200


# ─── Its limits ──────────────────────────────────────────────────────────────

STUCK = RuntimeError("token repeat limit reached")


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionError("nobody there"),
        httpx.ReadTimeout("slow"),
        RuntimeError("Error code: 401 - Incorrect API key"),
        KeyError("content"),
        SystemExit(3),
        MemoryError(),
        lambda _: threading.Lock(),
    ],
)
def test_a_call_that_fails_gives_no_column_and_raises_nothing(failure: Any) -> None:
    model = Model(failure)
    assert pick_target(model, LINE, cols(*NAMES)) is None
    assert len(model.sent) == 1


def test_an_error_of_its_own_gives_no_column_either(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("iterate.core.eval_builder._by_kind", lambda _: 1 / 0)
    model = Model()
    assert pick_target(model, LINE, cols(*NAMES)) is None
    assert model.sent == []


def test_ctrl_c_gets_through() -> None:
    with pytest.raises(KeyboardInterrupt):
        picked(KeyboardInterrupt())


def test_a_reply_that_cannot_be_read_uses_up_the_second_chance() -> None:
    good, bad = BOTH.format("Churn"), "no idea"
    for says, calls, found in (
        ([STUCK, good], 2, ("Churn", "it says who left")),
        ([STUCK, bad, good], 2, None),
        ([STUCK, STUCK, good], 2, None),
        ([bad, STUCK, good], 2, None),
    ):
        model = Model(*says)
        assert pick_target(model, LINE, cols(*NAMES)) == found
        assert len(model.sent) == calls


def test_a_table_with_no_column_that_could_be_it_asks_nobody() -> None:
    model = Model()
    assert pick_target(model, LINE, cols()) is None
    assert pick_target(model, LINE, []) is None
    assert model.sent == []


def test_the_first_call_has_150_seconds_and_the_second_90() -> None:
    now, over = [0.0], threading.Event()

    def after(seconds: float, says: str) -> Any:
        def answer(_: Any) -> str:
            now[0] += seconds
            # Long enough for the wait to look at the clock.
            (over.wait(3) if not says else time.sleep(0.03))
            return says

        return answer

    good = BOTH.format("Churn")
    for says, seconds, found in (
        ([after(149, good)], 149, ("Churn", "it says who left")),
        ([after(150, "")], 150, None),
        ([after(20, "no idea"), after(89, good)], 109, ("Churn", "it says who left")),
        ([after(20, "no idea"), after(90, "")], 110, None),
        ([after(120, "no idea"), after(60, "")], 180, None),
    ):
        now[0] = 0.0
        agent = EvalBuilder(Model(*says), clock=lambda: now[0])
        assert agent.pick_target(LINE, cols(*NAMES)) == found
        assert (agent.calls, agent.seconds) == (len(says), seconds)
    over.set()


def test_its_calls_are_counted_as_the_eval_builders() -> None:
    price, _ = operating.harness_price("ollama", "gemma4:12b", None)
    harness = operating.Harness.of("ollama", "gemma4:12b", None, price=price)
    tally = operating.OperatingTally(harness)
    model = Model("no idea", BOTH.format("Churn"))
    counted = operating.RoleClient(model, operating.EVAL_BUILDER, tally)
    assert pick_target(counted, LINE, cols(*NAMES)) is not None
    assert {role: counts.calls for role, counts in tally.by_role().items()} == {
        operating.EVAL_BUILDER: 2
    }
    assert model.most == [160, 160]
