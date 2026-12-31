"""The columns that give the answer away: what is proposed, what only gets a line, and what is
left alone. Nothing here asks a model."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import TabularDataset, read_table, split_frame
from iterate.core import giveaway, profile, weak_spots
from iterate.core.columns import look, proposed
from iterate.core.giveaway import find, strong
from iterate.targets.model import ModelTarget

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit

EXAMPLES = Path(__file__).parents[2] / "examples"
VOTES = {"neither", "offensive_language", "hate_speech"}
MANY = 1_200


def table(target: str = "left", *, seed: int = 0, **columns: Any) -> pd.DataFrame:
    """Two honest columns that tell something of ``target``, which is yes on 3 rows in 10, and
    ``columns`` beside them: a list, or what makes one out of the answers and a generator."""
    rng = np.random.default_rng(seed)
    y = pd.Series(np.where(rng.random(MANY) < 0.3, "yes", "no"))
    honest = {
        "months": rng.integers(1, 60, MANY) + 20 * (y == "no"),
        "plan": np.where(rng.random(MANY) < 0.6, np.where(y == "yes", "basic", "pro"), "basic"),
    }
    more = {name: made(y, rng) if callable(made) else made for name, made in columns.items()}
    return pd.DataFrame({**honest, **more, target: y})


def told(frame: pd.DataFrame, target: str = "left", **how: Any) -> dict[str, str]:
    return {one.column: one.kind for one in find(split_frame(frame, target, **how))}


def why(frame: pd.DataFrame, target: str = "left") -> list[str]:
    return [one.why for one in find(split_frame(frame, target))]


def line(frame: pd.DataFrame, target: str = "left", **how: Any) -> str:
    data = split_frame(frame, target)
    return strong(data, profile.study(data), **how)


@functools.cache
def example(name: str, target: str) -> TabularDataset:
    """A file of the project as the run has it: without the names of its rows."""
    frame = read_table(EXAMPLES / name)
    return split_frame(frame.drop(columns=[*proposed(look(frame), target)]), target)


def counted(monkeypatch: pytest.MonkeyPatch) -> list[TabularDataset]:
    """The data of each time that the first model is asked from here on."""
    asked: list[TabularDataset] = []
    answer = ModelTarget.answer

    def answers(self: ModelTarget, *args: Any, **how: Any) -> Any:
        asked.append(self._dataset)
        return answer(self, *args, **how)

    monkeypatch.setattr(ModelTarget, "answer", answers)
    return asked


# ─── The project's own files and honest tables ───────────────────────────────


def test_the_votes_behind_the_tweets_are_named_together() -> None:
    found = find(example("hate_speech_davidson/labeled_data.csv", "class"))
    assert {one.column for one in found} == VOTES
    assert {(one.kind, one.why) for one in found} == {("answer", "together they give class away")}


def test_the_answers_a_caller_has_lead_to_the_same_columns() -> None:
    data = example("hate_speech_davidson/labeled_data.csv", "class")
    assert find(data, weak_spots.first_answers(data)) == find(data)


@pytest.mark.parametrize("name", ["data.csv", "data.clean.csv"])
def test_no_column_of_the_churn_file_is_named(name: str) -> None:
    data = example(f"churn_tabular/{name}", "Churn")
    assert find(data) == ()
    assert strong(data, profile.study(data)) == ""


@pytest.mark.parametrize("name", ["iris", "wine", "breast_cancer", "diabetes", "digits"])
def test_no_column_of_an_honest_table_is_named(name: str) -> None:
    from sklearn import datasets

    data = split_frame(getattr(datasets, f"load_{name}")(as_frame=True).frame, "target")
    first = weak_spots.first_answers(data) if name in ("iris", "wine") else None
    assert find(data) == find(data, first) == ()
    assert strong(data, profile.study(data)) == ""


@pytest.mark.parametrize("label", [0, 2])
def test_a_question_that_is_easy_without_its_best_columns_names_none(label: int) -> None:
    from sklearn import datasets

    frame = datasets.load_iris(as_frame=True).frame
    frame["target"] = np.where(frame["target"] == label, "yes", "no")
    assert told(frame, "target") == {}


# ─── The answer written another way ──────────────────────────────────────────


@pytest.mark.parametrize(
    "cells",
    [
        lambda y, rng: y.map({"yes": "closed", "no": "open"}),
        lambda y, rng: y.map({"yes": 7, "no": 3}),
        lambda y, rng: y.map({"yes": "closed", "no": None}),
        lambda y, rng: y.map({"yes": " closed", "no": "open"}).where(rng.random(MANY) > 0.004, "?"),
    ],
    ids=["words", "numbers", "empty for one", "a few cells off"],
)
def test_the_answer_in_other_words_is_a_copy(cells: Callable[..., Any]) -> None:
    frame = table(status=cells)
    assert told(frame) == {"status": "copy"}
    assert why(frame) == ["it is left written another way"]


def test_a_column_that_is_wrong_on_1_row_in_50_is_no_copy() -> None:
    def status(y: pd.Series, rng: np.random.Generator) -> np.ndarray:
        return np.where((y == "yes") ^ (rng.random(MANY) < 0.02), "closed", "open")

    assert told(table(status=status)) == {}


def test_a_column_with_a_few_values_for_each_label_gives_it_away() -> None:
    def kind(y: pd.Series, rng: np.random.Generator) -> np.ndarray:
        return np.where(y == "yes", rng.choice(["price", "moved", "other"], MANY), "stayed")

    # An honest column beside it does nearly as well, so the first model has no say in it.
    seen = {"sign": lambda y, rng: np.where((y == "yes") ^ (rng.random(MANY) < 0.03), "x", "z")}
    assert told(table(**seen, kind=kind)) == {"kind": "answer"}
    assert why(table(**seen, kind=kind)) == ["it gives left away"]
    # One row in 200 off, and it is only a strong one.
    off = table(kind=kind)
    off.loc[::200, "kind"] = "price"
    assert "copy" not in told(off).values()
    # With few rows behind each value one label is luck.
    towns = [f"town {n}" for n in range(MANY // 2)] * 2
    assert told(table(**seen, town=lambda y, rng: towns)) == {}


def test_a_target_with_one_label_is_given_away_by_nothing() -> None:
    frame = table(kind=lambda y, rng: rng.choice([*"abc"], MANY)).assign(left="no")
    assert told(frame) == {}


def test_a_number_that_is_there_for_one_label_alone_is_a_copy() -> None:
    assert told(table(gone=lambda y, rng: y.map({"yes": 1.0, "no": None}))) == {"gone": "copy"}


def test_an_honest_mark_beside_a_rare_label_is_no_copy() -> None:
    rare = np.zeros(MANY, int)
    rare[:5] = 1
    test = rare.copy()
    test[4:7] = 1 - rare[4:7]
    frame = table().drop(columns="left").assign(test=test, fraud=rare)
    assert (frame["test"] == frame["fraud"]).mean() > 0.99
    assert told(frame, "fraud") == {}


def test_a_row_number_beside_answers_that_are_nearly_all_different_is_no_copy() -> None:
    answers = [f"answer {n}" for n in range(400)]
    frame = pd.DataFrame({"n": range(400), "word": ["a", "b"] * 200, "said": answers})
    assert find(split_frame(frame, "said", stratify=False)) == ()


def prices(**columns: Any) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    price = pd.Series(rng.normal(3_000, 900, MANY).round(2))
    more = {name: made(price, rng) for name, made in columns.items()}
    return pd.DataFrame({"rooms": rng.integers(1, 9, MANY), **more, "price": price})


@pytest.mark.parametrize(
    ("cells", "copy"),
    [
        (lambda y, rng: (1.19 * y + 5).round(1), True),
        (lambda y, rng: -y, True),
        (lambda y, rng: [f"€{v:,.2f}" for v in 1.19 * y], True),
        (lambda y, rng: y.where(rng.random(MANY) > 0.05), True),
        (lambda y, rng: y.where(rng.random(MANY) > 0.004, rng.permutation(y)), True),
        (lambda y, rng: y.where(rng.random(MANY) > 0.05, rng.permutation(y)), False),
        (lambda y, rng: (1.19 * y).where(rng.random(MANY) > 0.15, np.inf), True),
        (lambda y, rng: y + rng.normal(0, 90, MANY), False),
        (lambda y, rng: rng.permutation(y), False),
    ],
    ids=[
        *("with tax", "turned", "as text", "with gaps", "4 in 1,000 off", "5 in 100 off"),
        *("with infinite cells", "noisy", "of others"),
    ],
)
def test_a_number_on_one_line_with_the_target_is_a_copy(
    cells: Callable[..., Any], copy: bool
) -> None:
    assert told(prices(gross=cells), "price") == ({"gross": "copy"} if copy else {})


def test_an_amount_that_is_mostly_the_same_is_told_and_not_proposed() -> None:
    """What was asked for and what was granted: 8 in 100 are cut."""
    rng = np.random.default_rng(12)
    asked = pd.Series(rng.integers(20, 400, MANY) * 100)
    cut = (asked * rng.uniform(0.3, 0.9, MANY)).round()
    granted = asked.where(rng.random(MANY) > 0.08, cut)
    frame = pd.DataFrame({"age": rng.integers(18, 80, MANY), "asked": asked, "granted": granted})
    assert told(frame, "granted") == {}
    assert line(frame, "granted").startswith("asked alone tells nearly everything about granted.")


def test_a_target_of_25_numbers_is_compared_on_the_line() -> None:
    rng = np.random.default_rng(8)
    price = pd.Series(rng.integers(1, 26, MANY) * 100)
    frame = pd.DataFrame({"rooms": rng.integers(1, 9, MANY), "price": price})
    gross = (1.19 * price + rng.normal(0, 1, MANY)).round(2)
    assert told(frame.assign(gross=gross), "price", task="regression") == {"gross": "copy"}


def test_a_few_rows_off_zero_say_nothing() -> None:
    rng = np.random.default_rng(2)
    claim = np.zeros(MANY)
    claim[:24] = rng.normal(900, 200, 24)
    frame = pd.DataFrame({"age": rng.integers(18, 80, MANY), "dollars": claim * 2, "claim": claim})
    assert told(frame, "claim") == {}


def test_a_plan_that_sets_the_price_is_no_copy() -> None:
    rng = np.random.default_rng(10)
    plan = pd.Series(rng.integers(1, 10, MANY))
    price = (plan * 9.99).where(rng.random(MANY) > 0.004, (rng.random(MANY) * 30).round(2))
    assert told(pd.DataFrame({"plan": plan, "price": price}), "price") == {}


def test_one_huge_answer_does_not_make_a_noisy_column_a_copy() -> None:
    frame = prices(gross=lambda y, rng: y + rng.normal(0, 90, MANY))
    frame.loc[:3, "price"] = 1e7
    assert told(frame, "price") == {}


def test_two_columns_that_are_0_on_most_rows_are_no_copies() -> None:
    rng = np.random.default_rng(2)
    claim, before = (np.where(rng.random(MANY) < 0.96, 0, rng.normal(900, 200, MANY)) for _ in "ab")
    frame = pd.DataFrame({"age": rng.integers(18, 80, MANY), "before": before, "claim": claim})
    assert told(frame, "claim") == {}
    assert told(frame.assign(dollars=claim * 1.09), "claim") == {"dollars": "copy"}


def test_a_target_of_a_few_numbers_is_compared_value_by_value() -> None:
    rng = np.random.default_rng(3)
    rooms = pd.Series(rng.integers(1, 7, MANY))
    frame = pd.DataFrame({"area": rooms * 9 + rng.normal(0, 9, MANY), "rooms": rooms})
    size = rooms.map(dict(enumerate("abcdef", 1)))
    assert told(frame.assign(size=size), "rooms", task="regression") == {"size": "copy"}
    assert told(frame, "rooms", task="regression") == {}


# ─── Filled only once the answer is known ────────────────────────────────────


def reason(y: pd.Series, rng: np.random.Generator) -> pd.Series:
    return pd.Series(rng.choice(["price", "moved"], MANY)).where(
        (y == "yes") & (rng.random(MANY) < 0.6)
    )


def test_a_column_filled_for_one_label_is_named_with_its_rows() -> None:
    data = split_frame(table(reason=reason), "left")
    (one,) = find(data)
    many = data.train_features["reason"].notna().sum()
    assert (one.column, one.kind) == ("reason", "later")
    assert one.why == f"it is filled on {many} training rows, and all of them have left = yes"
    # A cell of spaces is an empty one.
    assert told(table(reason=lambda *a: reason(*a).fillna("  "))) == {"reason": "later"}


def test_the_part_of_the_rows_is_said_where_it_is_not_all() -> None:
    def nearly(y: pd.Series, rng: np.random.Generator) -> pd.Series:
        return reason(y, rng).where(pd.Series(rng.random(MANY)) > 0.003, "other")

    assert " 98 of 100 of them have left = yes" in why(table(reason=nearly))[0]


@pytest.mark.parametrize(
    "cells",
    [
        # On rows of both labels.
        lambda y, rng: pd.Series("x", y.index).where(rng.random(MANY) < 0.3),
        # On a few rows of one, which says little.
        lambda y, rng: pd.Series("x", y.index).where((y == "yes") & (rng.random(MANY) < 0.06)),
        # On rows of one for the most part.
        lambda y, rng: pd.Series("x", y.index).where(
            rng.random(MANY) < np.where(y == "yes", 0.6, 0.03)
        ),
    ],
    ids=["both", "few", "mostly one"],
)
def test_a_column_with_gaps_of_its_own_is_not_named(cells: Callable[..., Any]) -> None:
    assert told(table(note=cells)) == {}


def test_a_note_beside_a_number_is_not_held_against_it() -> None:
    rng = np.random.default_rng(9)
    claim = pd.Series(np.where(rng.random(MANY) < 0.6, 0.0, rng.normal(900, 200, MANY).round(2)))
    note = pd.Series("x", claim.index).where((claim == 0) & (rng.random(MANY) < 0.5))
    frame = pd.DataFrame({"age": rng.integers(18, 80, MANY), "note": note, "claim": claim})
    assert told(frame, "claim") == {}


def test_a_long_label_is_cut() -> None:
    frame = table(reason=reason)
    label = "moved to another town far away and so on"
    frame["left"] = frame["left"].map({"yes": label, "no": "no"})
    assert why(frame)[0].endswith(f"have left = {label[:30]}")


def test_a_label_that_nearly_every_row_has_is_no_news() -> None:
    rng = np.random.default_rng(4)

    def noted(usual: float, rows: float) -> pd.DataFrame:
        """A note on this part of the rows that are ok, and on no other."""
        ok = rng.random(MANY) < usual
        note = pd.Series("x", range(MANY)).where(ok & (rng.random(MANY) < rows))
        state = np.where(ok, "ok", "broken")
        return pd.DataFrame({"heat": rng.random(MANY), "note": note, "state": state})

    assert told(noted(0.93, 0.7), "state") == {}
    # Forty such rows can be luck, and four hundred cannot.
    assert told(noted(0.85, 0.05), "state") == {}
    assert told(noted(0.85, 0.5), "state") == {"note": "later"}


# ─── Columns that hold the answer together ───────────────────────────────────


def votes(y: pd.Series, rng: np.random.Generator) -> dict[str, np.ndarray]:
    # Now and then most of them are wrong, so no count of votes goes with one label alone.
    right = rng.random((9, MANY)) < 0.74
    yes = np.where(right, y == "yes", rng.random((9, MANY)) < 0.5).sum(0)
    return {"votes yes": yes, "votes no": 9 - yes}


def test_a_leak_is_named_once_and_what_is_left_is_looked_at_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = table(status=lambda y, rng: y.map({"yes": 1, "no": 0}))
    data = split_frame(frame, "left")
    asked = counted(monkeypatch)
    # With the copy the first model is right about everything, and that is not held against others.
    assert [one.column for one in find(data, weak_spots.first_answers(data))] == ["status"]
    assert all("status" in its.features for its in asked)
    more = frame.assign(**votes(frame["left"], np.random.default_rng(5)))
    assert told(more) == {"status": "copy", "votes yes": "answer", "votes no": "answer"}


def test_one_column_that_the_first_model_needs_is_named_alone() -> None:
    frame = table(risk=lambda y, rng: (y == "yes") + rng.normal(0, 0.1, MANY))
    assert told(frame) == {"risk": "answer"}
    assert why(frame) == ["it gives left away"]


@pytest.mark.parametrize("rare", [0.3, 0.04])
def test_an_amount_that_is_0_for_one_label_is_named(rare: float) -> None:
    rng = np.random.default_rng(13)
    lost = rng.random(3 * MANY) < rare
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 80, 3 * MANY),
            "back": np.where(lost, rng.uniform(40, 900, 3 * MANY).round(2), 0),
            "lost": np.where(lost, "yes", "no"),
        }
    )
    assert told(frame, "lost") == {"back": "answer"}
    # Neither of two hides the other.
    late = np.where(lost, rng.integers(90, 300, 3 * MANY), 0)
    assert told(frame.assign(late=late), "lost") == {"back": "answer", "late": "answer"}


def test_a_column_beside_one_that_does_nearly_as_well_is_a_plain_question() -> None:
    def sign(y: pd.Series, rng: np.random.Generator) -> np.ndarray:
        return np.where((y == "yes") ^ (rng.random(MANY) < 0.03), "x", "z")

    risk = table(sign=sign, risk=lambda y, rng: (y == "yes") + rng.normal(0, 0.1, MANY))
    assert told(risk) == {}


def test_votes_are_found_on_a_small_table_too() -> None:
    frame = table()
    frame = frame.assign(**votes(frame["left"], np.random.default_rng(5)))[:200]
    assert (split_frame(frame, "left").train_target == "yes").sum() < 3 * giveaway.FEWEST
    assert told(frame) == {"votes yes": "answer", "votes no": "answer"}


def test_many_columns_that_each_tell_nearly_everything_are_a_plain_question() -> None:
    def sees(y: pd.Series, rng: np.random.Generator) -> np.ndarray:
        return (y == "yes") + rng.normal(0, 0.2, MANY)

    few = {f"sign {n}": sees for n in range(3)}
    assert told(table(**few)) == dict.fromkeys(few, "answer")
    assert told(table(**{f"sign {n}": sees for n in range(giveaway.MOST + 1)})) == {}


def test_a_column_that_decides_nearly_everything_gets_a_line_and_no_proposal() -> None:
    rng = np.random.default_rng(6)
    score = rng.integers(300, 850, MANY)
    approved = np.where((score > 620) ^ (rng.random(MANY) < 0.02), "yes", "no")
    frame = pd.DataFrame({"score": score, "age": rng.integers(18, 80, MANY), "approved": approved})
    assert told(frame, "approved") == {}
    said = "score alone tells nearly everything about approved. If you only know it afterwards, "
    assert line(frame, "approved") == f"{said}type: leave out score"
    assert line(frame.rename(columns={"score": "the score"}), "approved", asks=False) == (
        f"the {said}add: --drop 'the score'"
    )
    assert line(frame, "approved", told=["score"]) == ""


def test_the_smell_of_a_mushroom_is_not_proposed() -> None:
    rng = np.random.default_rng(7)
    eat = pd.Series(np.where(rng.random(MANY) < 0.5, "yes", "no"))

    def tells(off: float) -> np.ndarray:
        seen = np.where(rng.random(MANY) < off, rng.permutation(eat), eat)
        return np.where(seen == "yes", rng.choice([*"abc"], MANY), rng.choice([*"def"], MANY))

    frame = pd.DataFrame({"smell": tells(0.01), **{f"part {n}": tells(0.2) for n in range(9)}})
    data = split_frame(frame.assign(eat=eat), "eat")
    first = weak_spots.first_answers(data)
    assert giveaway._right(first.said, first.truth) >= giveaway.PERFECT
    assert profile.study(data).tells[0][1] >= giveaway.HOLDS
    assert find(data, first) == find(data) == ()


def test_a_line_needs_a_column_far_ahead_of_the_next_one() -> None:
    data = split_frame(table(), "left")
    study = profile.study(data)

    def said(*tells: tuple[str, float]) -> bool:
        return strong(data, replace(study, tells=tells)) != ""

    assert said(("a", 0.95), ("b", 0.4))
    assert said(("a", 0.95))
    assert not said(("a", 0.95), ("b", 0.8))
    assert not said(("a", 0.85), ("b", 0.1))
    assert not said()
    assert strong(data, None) == ""


def test_to_be_right_about_nearly_every_row_is_no_leak_beside_a_rare_label() -> None:
    truth = np.array(["no"] * 996 + ["yes"] * 4, dtype=object)
    said = truth.copy()
    said[-2:] = "no"
    assert (said == truth).mean() == 0.998
    assert giveaway._right(said, truth) == 0
    many = np.repeat(truth, 20)
    assert giveaway._right(np.repeat(said, 20), many) < 0.9
    assert giveaway._right(many, many) == 1


def test_a_first_model_that_is_often_wrong_is_not_asked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = table()
    data = split_frame(frame.assign(**votes(frame["left"], np.random.default_rng(5))), "left")
    assert len(find(data)) == 2
    first = weak_spots.first_answers(data)
    wrong = replace(first, said=np.where(np.arange(len(first.said)) % 9, first.said, "no"))
    asked = counted(monkeypatch)
    assert find(data, wrong) == ()
    assert asked == []


def test_beside_a_number_the_first_model_is_not_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = prices(gross=lambda y, rng: y + rng.normal(0, 30, MANY))
    data = split_frame(frame.assign(price=frame["price"].round(-2)), "price", task="regression")
    assert profile.study(data).tells[0][1] >= giveaway.HOLDS
    asked = counted(monkeypatch)
    assert (find(data), asked) == ((), [])


def _voted(rows: int) -> TabularDataset:
    frame = table()
    votes_too = frame.assign(**votes(frame["left"], np.random.default_rng(5)))
    return split_frame(votes_too[:rows], "left")


def test_of_a_small_table_the_first_model_is_asked_about_every_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _voted(1_000)
    asked = counted(monkeypatch)
    find(data)
    assert len(asked) == 6
    rows = pd.concat([one.test_target for one in asked[:3]]).index
    assert {*rows} == {*data.train_target.index}


def test_each_label_has_a_third_of_its_rows_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = table()
    frame = frame.assign(**votes(frame["left"], np.random.default_rng(5)))
    data = split_frame(frame.sort_values("left")[:-300], "left")
    asked = counted(monkeypatch)
    find(data)
    assert asked
    for one in asked:
        fit, held = one.train_target.value_counts(), one.test_target.value_counts()
        assert all(abs(fit[label] - 2 * held[label]) <= 3 for label in fit.index)


def test_how_the_first_model_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []
    answer = ModelTarget.answer

    def answers(self: ModelTarget, spec: Any, **how: Any) -> Any:
        asked.append((spec, how))
        return answer(self, spec, **how)

    monkeypatch.setattr(ModelTarget, "answer", answers)
    find(_voted(MANY))
    assert asked
    assert all(one == ({}, {"least": weak_spots.LEAST_ROWS}) for one in asked)
    asked.clear()
    rng = np.random.default_rng(11)
    y = pd.Series(rng.integers(0, 12, 3_000))
    seen = y.where(rng.random(3_000) > 0.02, rng.integers(0, 12, 3_000)).map(lambda n: f"s{n}")
    x = rng.normal(size=3_000)
    find(split_frame(pd.DataFrame({"seen": seen, "x": x, "kind": y.map("k{}".format)}), "kind"))
    assert asked
    assert all(spec == weak_spots.FOREST for spec, _ in asked)


def test_with_many_labels_the_first_model_is_not_asked_for_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 40, 6_000))
    area = y.where(rng.random(6_000) > 0.02, rng.integers(0, 40, 6_000)).map("a{}".format)
    frame = pd.DataFrame({"area": area, "x": rng.random(6_000), "city": y.map("c{}".format)})
    data = split_frame(frame, "city")
    asked = counted(monkeypatch)
    find(data)
    rows = len(asked[0].train_target) + len(asked[0].test_target)
    asked.clear()
    monkeypatch.setattr(weak_spots, "MOST_CELLS", 40 * rows - 1)
    assert (find(data), asked) == ((), [])


# ─── What it never does ──────────────────────────────────────────────────────


@pytest.mark.parametrize("target", ["left", "price"])
def test_the_holdout_is_never_read(target: str) -> None:
    frame = table(status=lambda y, rng: y.map({"yes": 1, "no": 0}), reason=reason)
    frame = frame.assign(**votes(frame["left"], np.random.default_rng(5)))
    data = split_frame(frame if target == "left" else prices(gross=lambda y, rng: 2 * y), target)
    x, y = data.test_features, data.test_target
    other = replace(data, test_features=pd.DataFrame("?", x.index, x.columns), test_target=y[::-1])
    assert find(other) == find(data) != ()


def test_a_large_table_is_drawn_from_and_keeps_its_rare_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = example("hate_speech_davidson/labeled_data.csv", "class")
    rows = np.r_[
        np.flatnonzero(data.train_target == 0)[:120], np.flatnonzero(data.train_target != 0)
    ]
    x, y = data.train_features.iloc[rows], data.train_target.iloc[rows]
    asked = counted(monkeypatch)
    assert len(find(replace(data, train_features=x, train_target=y))) == 3
    assert 0 < len(asked) <= 2
    for one in asked:
        given = pd.concat([one.train_target, one.test_target])
        assert len(given) <= giveaway.ROWS + giveaway.EACH
        assert (given == 0).sum() == giveaway.EACH
        assert given.index.isin(y.index).all()


def test_where_nothing_else_is_left_a_copy_is_still_named_and_votes_are_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller says that nothing else is left to learn from. Votes need the first model, which
    has no other column to be asked with."""
    frame = table(status=lambda y, rng: y.map({"yes": 1, "no": 0}))[["status", "left"]]
    assert told(frame) == {"status": "copy"}
    assert line(frame) == ""
    asked = counted(monkeypatch)
    both = votes(frame["left"], np.random.default_rng(5))
    assert told(pd.DataFrame({**both, "left": frame["left"]})) == {}
    assert asked == []


def test_rows_without_an_answer_are_not_looked_at() -> None:
    data = split_frame(table(status=lambda y, rng: y.map({"yes": 1, "no": 0})), "left")
    gaps = data.train_target.where(np.arange(data.n_train) % 4 > 0)
    assert [one.column for one in find(replace(data, train_target=gaps))] == ["status"]


def test_a_handful_of_rows_says_nothing() -> None:
    frame = pd.DataFrame({"a": range(30), "b": [0, 1] * 15, "left": ["no", "yes"] * 15})
    assert split_frame(frame, "left").n_train < giveaway.FEWEST
    assert told(frame) == {}


def test_a_look_that_fails_costs_the_columns_and_not_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = table(status=lambda y, rng: y.map({"yes": 1, "no": 0}))
    data = split_frame(frame.assign(**votes(frame["left"], np.random.default_rng(5))), "left")

    def fails(*args: Any, **how: Any) -> Any:
        raise ValueError("no")

    monkeypatch.setattr(ModelTarget, "answer", fails)
    assert [one.column for one in find(data)] == ["status"]
    monkeypatch.setattr(giveaway, "_one_by_one", fails)
    assert find(data) == ()


def test_the_data_is_left_as_it_was() -> None:
    data = split_frame(table(reason=reason), "left")
    x, y = data.train_features.copy(), data.train_target.copy()
    find(data)
    pd.testing.assert_frame_equal(data.train_features, x)
    pd.testing.assert_series_equal(data.train_target, y)


def test_a_strong_column_with_a_line_break_stays_on_one_line() -> None:
    data = split_frame(table(), "left")
    study = replace(profile.study(data), tells=(("the\nscore", 0.95),))
    assert strong(data, study).startswith("the score alone tells")


def test_a_name_with_a_line_break_stays_on_one_line() -> None:
    frame = table(status=lambda y, rng: y.map({"yes": 1, "no": 0})).rename(columns={"left": "l\nt"})
    assert why(frame, "l\nt") == ["it is l t written another way"]


# ─── Whole patients held back ────────────────────────────────────────────────


def _patients(people: int, each: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Visits of patients who all have a label, an age and a height of their own, with whose each
    row is and whether they are sick."""
    rng = np.random.default_rng(0)
    who, sick = np.repeat(np.arange(people), each), rng.random(people) < 0.5
    frame = pd.DataFrame(
        {
            "patient_id": who,
            "height": rng.normal(170, 10, people).round(2)[who],
            "pulse": rng.normal(size=len(who)).round(3),
            "left": np.where(sick, "yes", "no")[who],
        }
    )
    return frame, who, sick[who]


def test_what_each_patient_has_of_their_own_gives_no_answer_of_a_new_one_away() -> None:
    frame, _, sick = _patients(25, 50)
    # Filled for one of the sick, on fifty rows.
    frame["dose"] = np.where(frame["patient_id"] == frame["patient_id"][sick].iloc[0], 1.5, np.nan)
    assert told(frame) == {"patient_id": "answer", "height": "answer", "dose": "later"}
    assert told(frame, split_by="patient_id") == {}


def test_what_gives_it_away_of_a_new_patient_too_is_named() -> None:
    frame, who, sick = _patients(100, 10)
    rng = np.random.default_rng(1)
    frame["state"] = np.where(sick, "closed", "open")
    frame["closed_on"] = np.where(sick & (rng.random(len(who)) < 0.5), 3.0, np.nan)
    frame["stage"] = np.where(sick, rng.choice(["b", "c"], len(who)), "a")
    named = {"state": "copy", "closed_on": "later", "stage": "answer"}
    assert told(frame, split_by="patient_id") == named


@pytest.mark.parametrize(
    ("each", "sick", "filled"),
    [(10, 0.2, 15), (20, 0.85, 40)],
    ids=["too few patients", "luck gives it to forty of them"],
)
def test_a_column_filled_for_one_label_is_counted_by_patients(
    each: int, sick: float, filled: int
) -> None:
    who = np.repeat(np.arange(100), each)
    dose = pd.Series(np.where(who < filled, 1.5, np.nan))
    left = pd.Series(np.where(who < 100 * sick, "yes", "no"))
    assert giveaway._filled_for_one(dose, left) is not None
    assert giveaway._filled_for_one(dose, left, who) is None


def test_a_height_that_tells_who_it_is_does_not_hide_a_vote() -> None:
    """By rows the first model does well without the vote too, for it knows each patient."""
    frame, who, sick = _patients(60, 20)
    votes = np.random.default_rng(1).random(len(who))
    frame["votes"] = np.where(sick, 1 + votes, -votes).round(4)
    assert told(frame) == {}
    assert told(frame, split_by="patient_id") == {"votes": "answer"}
