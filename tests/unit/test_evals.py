"""How every try is judged: the main score and the bars code writes from the data, the reason
the screen gives for each, and which tries a bar throws out. What a person types at the pause
has a file of its own."""

from __future__ import annotations

import functools
import json
import logging
import re
import shlex
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    f1_score,
    get_scorer,
    get_scorer_names,
    jaccard_score,
    make_scorer,
    precision_score,
    recall_score,
)

from iterate.adapters.data.tabular import dataset_from_frames, split_frame
from iterate.core import codegen, evals, groups
from iterate.core.scoring import REGISTRY
from iterate.core.weak_spots import First, Spot
from tests.unit.evals_fixtures import base, churn_look, judged, look, moved, sides, tried

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from iterate.schemas.experiment import Experiment, ExperimentResult

pytestmark = pytest.mark.unit

YEAR = 'plan == "year"'
NO_IN_YEAR = evals.Bar("no", YEAR, by="you", words="plan is year")
OFF_IN_YEAR = evals.Bar("", YEAR, by="you", words="plan is year")


# ─── files, looks and judges ─────────────────────────────────────────────────


def _counted(train: Mapping[Any, int], holdout: Mapping[Any, int]) -> evals.Look:
    """A file with this many rows of each label, looked at without asking the base."""
    both = [[y for y, many in side.items() for _ in range(many)] for side in (train, holdout)]
    return evals.Look(sides(*both))


def _weak(seen: evals.Look, *found: tuple[Any, ...]) -> evals.Look:
    """With these groups found, the surest first: a rule, its label, how it reads, what the base
    misses there and elsewhere, and how many records it holds where that is not 50."""
    rows = seen.dataset.train_features
    spots = [
        Spot(groups.read(rule, rows), label, words, *(many or [50]), 30, here, elsewhere, 5.0)
        for rule, label, words, here, elsewhere, *many in found
    ]
    return replace(seen, spots=tuple(spots))


@functools.cache
def _quiet() -> evals.Look:
    """Nothing tells the label, so the base finds almost none of the rare one and is no worse
    on one kind of row than on another."""

    def rows(many: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        x, plan = rng.normal(size=many), rng.choice(["month", "year"], many)
        return pd.DataFrame(
            {"x": x, "plan": plan, "y": np.where(rng.random(many) < 0.12, "yes", "no")}
        )

    return evals.look_at(dataset_from_frames(rows(600, 1), rows(400, 101), "y"))


@functools.cache
def _prices() -> evals.Look:
    """A number to predict, which the base is further off on where plan is year."""

    def rows(many: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        x, year = rng.uniform(0, 10, many), rng.random(many) < 0.3
        y = 10 * x + rng.normal(size=many) * np.where(year, 6, 1)
        return pd.DataFrame({"x": x, "plan": np.where(year, "year", "month"), "y": y})

    return evals.look_at(dataset_from_frames(rows(600, 0), rows(300, 1), "y"))


@functools.cache
def _texts() -> evals.Look:
    """Free text. Ten answers stand on two training rows each and in the holdout too."""
    said = [f"answer {n}" for n in range(300)]
    return evals.look_at(sides([*said[:190], *said[:10]], [*said[:10], *said[200:]]))


@functools.cache
def _blank() -> evals.Look:
    """A file the base cannot learn from: its one column is empty."""
    rows = pd.DataFrame({"gone": [np.nan] * 200, "y": ["no", "no", "no", "yes"] * 50})
    return evals.look_at(dataset_from_frames(rows, rows.copy(), "y"))


@functools.cache
def _said_by_the_base(seen: Callable[[], evals.Look]) -> np.ndarray:
    dataset = seen().dataset
    said = evals.answers_of(base(dataset, "mae" if seen().numbers else "accuracy"))
    assert said is not None
    return said


def _in_year(seen: evals.Look) -> np.ndarray:
    return (seen.dataset.test_features["plan"] == "year").to_numpy()


def _screen(evals_: evals.Evals, seen: evals.Look) -> dict[str, list[Any]]:
    return dict(evals.lines(evals_, seen))


def _typed(seen: evals.Look, metric: str | None, *said: str) -> evals.Evals:
    """What code writes, changed by these lines typed at the pause."""
    out = evals.by_code(seen, metric)
    for line in said:
        changed = evals.read_reply(line, out, seen)
        assert isinstance(changed, evals.Evals), changed
        out = changed
    return out


def _try(seen: evals.Look, answers: Sequence[Any]) -> Experiment:
    return tried(seen.dataset, answers, "mae" if seen.numbers else "accuracy")


def _start(seen: evals.Look, answers: Sequence[Any]) -> ExperimentResult:
    result = _try(seen, answers).result
    assert result is not None
    return result


def _judge(seen: evals.Look, answers: Sequence[Any], *bars: evals.Bar) -> evals.Judge:
    """A judge of these bars, in a run whose base gave these answers."""
    return judged(replace(evals.by_code(seen), bars=bars), seen, _start(seen, answers))


def _finding(seen: evals.Look, label: str, many: int) -> np.ndarray:
    """Answers that find this many of a label's holdout records, and all of the others."""
    truth = seen.dataset.test_target
    return moved(truth, truth, label, lost=seen.held[label] - many)


# ─── the main score ──────────────────────────────────────────────────────────

ENOUGH = {"no": 70, "yes": 30}
FOUR = dict.fromkeys("abcd", 30)
NUMBERS = {n + 0.5: 1 for n in range(60)}
ANSWERS = {f"answer {n}": 1 for n in range(200)}


@pytest.mark.parametrize(
    ("train", "holdout", "main"),
    [
        pytest.param({"no": 667, "yes": 333}, ENOUGH, "f1 of yes", id="under a third"),
        pytest.param({"no": 600, "yes": 300}, ENOUGH, "f1_macro", id="a third"),
        pytest.param({"no": 666, "yes": 334}, ENOUGH, "f1_macro", id="over a third"),
        pytest.param({"no": 200, "yes": 800}, ENOUGH, "f1 of no", id="the rare one sorts first"),
        pytest.param({0: 700, 1: 300}, {0: 70, 1: 30}, "f1 of 1", id="labels that are numbers"),
        pytest.param({"no": 667, "yes": 333}, ENOUGH | {"yes": 29}, "f1_macro", id="29 held"),
        pytest.param(
            {"a": 640, "b": 300, "c": 60}, {"a": 60, "b": 60, "c": 30}, "f1_macro", id="three"
        ),
        pytest.param(
            {"a": 640, "b": 300, "c": 60},
            {"a": 60, "b": 60, "c": 29},
            "f1 of b",
            id="three, one too small",
        ),
        pytest.param(
            {"a": 470, "b": 470, "c": 60},
            {"a": 60, "b": 60, "c": 29},
            "f1_macro",
            id="three, one too small and the others as common",
        ),
        pytest.param(dict.fromkeys("abcd", 250), FOUR, "f1_macro", id="four"),
        pytest.param(ANSWERS, ANSWERS, "f1_macro", id="free text"),
        pytest.param(NUMBERS, NUMBERS, "mae", id="a number"),
    ],
)
def test_the_main_score_by_the_table(
    train: dict[Any, int], holdout: dict[Any, int], main: str
) -> None:
    assert evals.by_code(_counted(train, holdout)).main == main


LOWEST = "The lowest wins."


@pytest.mark.parametrize(
    ("train", "holdout", "line"),
    [
        (
            {"no": 700, "yes": 300},
            ENOUGH,
            "f1 of y = yes, because that label is rare: a try that finds none of them is still"
            " right 70 of 100 times.",
        ),
        (
            {"no": 1990, "yes": 10},
            ENOUGH,
            "f1 of y = yes, because that label is rare: a try that finds none of them is still"
            " right over 99 of 100 times.",
        ),
        (
            {"no": 600, "yes": 400},
            ENOUGH,
            "f1_macro, the average of f1 over both labels, so both labels count the same.",
        ),
        (
            {"no": 500, "yes": 500},
            ENOUGH,
            "f1_macro, the average of f1 over both labels, because no label is rare and each"
            " counts the same.",
        ),
        (
            {"no": 700, "yes": 300},
            ENOUGH | {"yes": 29},
            "f1_macro, the average of f1 over both labels, because y = yes has too few holdout"
            " rows for an f1 of its own.",
        ),
        (
            {"no": 700, "yes": 300},
            {"no": 70, "other": 30},
            "f1_macro, the average of f1 over both labels, because y = yes has too few holdout"
            " rows for an f1 of its own.",
        ),
        (
            {"a": 500, "b": 300, "c": 200},
            FOUR,
            "f1_macro, the average of f1 over the labels, so a rare label counts as much as a"
            " common one.",
        ),
        # With a out, c holds .19 of the .40 left, which is no rare share of two labels.
        (
            {"a": 600, "b": 210, "c": 190},
            {"a": 29, "b": 60, "c": 60},
            "f1_macro, the average of f1 over the labels, so a rare label counts as much as a"
            " common one.",
        ),
        (
            {"a": 500, "b": 400, "c": 100},
            {"a": 29, "b": 60, "c": 60},
            "f1 of y = c, because that label is rare: a try that finds none of them is still"
            " right 50 of 100 times.",
        ),
        (
            dict.fromkeys("abcd", 250),
            FOUR,
            "f1_macro, the average of f1 over the labels, because no label is rare and each counts"
            " the same.",
        ),
        (
            ANSWERS,
            ANSWERS,
            "f1_macro, the average of f1 over the labels, so every answer counts the same.",
        ),
        # The 2 rows of 200 furthest from the middle hold 4.1 * 4.1 / (99 + 4.1 * 4.1) = 0.145
        # of the squared distance, and 0.151 where they are at 4.2.
        (
            {1.0: 99, -1.0: 99, 4.1: 1, -4.1: 1},
            NUMBERS,
            "mae, how far off a prediction of y is on average, because it reads in the unit of"
            " your column. The lowest wins.",
        ),
        (
            {1.0: 99, -1.0: 99, 4.2: 1, -4.2: 1},
            NUMBERS,
            "mae, how far off a prediction of y is on average, because in rmse a few very large"
            " misses would decide. The lowest wins.",
        ),
    ],
)
def test_every_main_line_says_why_and_which_way(
    train: dict[Any, int], holdout: dict[Any, int], line: str
) -> None:
    seen = _counted(train, holdout)
    assert _screen(evals.by_code(seen), seen)["main"][0] == line


@pytest.mark.parametrize("rows", [ENOUGH, NUMBERS], ids=["labels", "a number"])
def test_a_main_score_of_yours_says_which_way_too(rows: dict[Any, int]) -> None:
    """scikit-learn puts neg_ before the name of a score whose lowest wins."""
    lowest = {n.removeprefix("neg_") for n in get_scorer_names() if n.startswith("neg_")}
    lowest |= {"mae", "mse", "rmse", "brier", "max_error"}
    seen = _counted(rows, rows)
    task = "regression" if seen.numbers else "classification"
    asked = [n for n, spec in REGISTRY.items() if spec.task == task and "_samples" not in n]
    assert len(asked) > 15
    for metric in asked:
        main = evals.by_code(seen, metric).main
        line = _screen(evals.Evals(main, why=evals.AS_ASKED), seen)["main"][0]
        assert ", as you asked." in line
        assert line.endswith(LOWEST) == (metric in lowest), line


@pytest.mark.parametrize(
    ("other", "last", "offer"),
    [
        ("no", "yes", '--metric "f1 of no"'),
        ("$5", "free", "--metric 'f1 of $5'"),
    ],
)
def test_the_main_line_says_which_label_was_taken(other: str, last: str, offer: str) -> None:
    seen = _counted({other: 700, last: 300}, {other: 70, last: 30})
    typed = evals.by_code(seen, "f1")
    taken = "the label that sorts last, because you typed f1 and no label"
    assert _screen(typed, seen)["main"][0] == (
        f"f1 of y = {last}, {taken}. For the other, type: main is f1 of {other} (in a script:"
        f" {offer})."
    )
    _, metric = shlex.split(offer)
    for got in (_typed(seen, "f1", f"main is f1 of {other}"), evals.by_code(seen, metric)):
        assert got.main == f"f1 of {other}"
        assert _screen(got, seen)["main"][0] == f"f1 of y = {other}, as you asked."


def test_a_score_of_yours_that_takes_no_label_names_none() -> None:
    four = _counted(FOUR, FOUR)
    said = "f1_macro, the average of f1 over the labels, as you asked."
    assert _screen(evals.by_code(four, "f1"), four)["main"][0] == said


def test_an_average_of_yours_with_no_score_is_one_of_f1() -> None:
    two = _counted({"no": 700, "yes": 300}, ENOUGH)
    weighted = evals.by_code(replace(two, average="weighted"))
    assert (weighted.main, weighted.why) == ("f1_weighted", "as you asked")
    binary = evals.by_code(replace(two, average="binary"))
    assert binary.main == "f1 of yes"
    assert "because you typed --average binary and no label" in binary.why
    assert evals.by_code(replace(_counted(NUMBERS, NUMBERS), average="weighted")).main == "mae"


def test_free_text_has_no_label_to_pick() -> None:
    """A label is an answer of the sealed holdout there."""
    why = (
        "'y' has 190 different answers in 200 training rows and reads as free text, so there is"
        " no label to pick"
    )
    with pytest.raises(ValueError, match=f"^{why}$"):
        evals.main_score("f1 of answer 7", _texts())


CAREFUL = "Careful: a model that gives every row the same answer gets {:.2f} on it."


@pytest.mark.parametrize(
    ("metric", "careful"),
    [
        ("accuracy", [CAREFUL.format(0.73)]),
        ("recall of 1", [CAREFUL.format(1)]),
        ("f1_macro", []),
        ("f1", []),
        ("roc_auc", []),
        ("average_precision of 0", []),
        ("log_loss", []),
        ("brier", []),
    ],
)
def test_an_easy_score_gets_a_careful_line(metric: str, careful: list[str]) -> None:
    seen = churn_look()
    assert _screen(evals.by_code(seen, metric), seen)["main"][1:] == careful


ONE_LABEL = {
    "f1": f1_score,
    "precision": precision_score,
    "recall": recall_score,
    "jaccard": jaccard_score,
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "rows",
    [{"a": 60, "b": 140}, {"a": 100, "b": 100}, {"a": 90, "b": 60, "c": 50}, {"a": 270, "b": 30}],
    ids=str,
)
def test_the_careful_line_agrees_with_scikit_learn(rows: dict[str, int]) -> None:
    """On the most that any one answer for every row gets, for each score that reads labels."""
    seen = _counted(rows, rows)
    truth = seen.dataset.train_target.to_numpy()
    blank = np.zeros((len(truth), 1))
    same = [DummyClassifier(strategy="constant", constant=one).fit(blank, truth) for one in rows]
    asked = {
        f"{name} of {label}": make_scorer(
            score, labels=[label], average="macro", pos_label=None, zero_division=0
        )
        for name, score in ONE_LABEL.items()
        for label in rows
    }
    for name, spec in REGISTRY.items():
        reads_labels = spec.task == "classification" and not spec.needs_proba
        if reads_labels and name not in ONE_LABEL and "_samples" not in name:
            asked[name] = get_scorer(name)
    assert len(asked) > 15
    for main, scorer in asked.items():
        best = max(float(scorer(model, blank, truth)) for model in same)
        said = _screen(evals.Evals(main, why=evals.AS_ASKED), seen)["main"][1:]
        said = [line for line in said if "a few sure rows" not in line]
        assert said == ([CAREFUL.format(best)] if best > 0.5 else []), main


def test_the_careful_line_counts_every_label_of_a_big_file() -> None:
    """It reads 10,000 rows with these shares, where b would hold a third of a row."""
    seen = _counted({"a": 29_999, "b": 1}, {"a": 60, "b": 30})
    said = _screen(evals.Evals("recall of b", why=evals.AS_ASKED), seen)["main"][1:]
    assert said == [CAREFUL.format(1)]


@pytest.mark.parametrize(
    ("rare", "gets"), [(12, "0.99"), (9, "over 0.99"), (1, "over 0.99")], ids=str
)
def test_a_near_perfect_answer_for_every_row_is_not_called_perfect(rare: int, gets: str) -> None:
    seen = _counted({"no": 2000 - rare, "yes": rare}, ENOUGH)
    said = _screen(evals.by_code(seen, "accuracy"), seen)["main"][1:]
    assert said == [CAREFUL.format(0).replace("0.00", gets)]


def test_labels_too_small_to_count_are_named() -> None:
    three = _counted({"a": 640, "b": 300, "c": 60}, {"a": 128, "b": 60, "c": 12})
    head = "Too few holdout rows for a bar or a group"
    assert _screen(evals.by_code(three), three)["main"][1:] == [
        f"{head}: y = c (12). 30 are needed."
    ]
    small = {label: 20 - n for n, label in enumerate("cdefghi")}
    nine = _counted({"a": 500, "b": 300} | small, {"a": 100, "b": 60} | small)
    rarest = "y = e (18), y = f (17), y = g (16), y = h (15), y = i (14)"
    assert _screen(evals.by_code(nine), nine)["main"][1:] == [
        f"{head}: {rarest} and 2 more. 30 are needed."
    ]


@pytest.mark.parametrize(
    ("seen", "metric", "line"),
    [
        (look, None, "accuracy, and f1, precision and recall of every label"),
        (look, "accuracy", "f1, precision and recall of every label"),
        (_prices, None, "rmse, mse, r2"),
        (_prices, "rmse", "mae, mse, r2"),
        (_texts, None, "accuracy, and the averages of f1, precision and recall"),
    ],
)
def test_the_other_scores_are_said_to_decide_nothing(
    seen: Callable[[], evals.Look], metric: str | None, line: str
) -> None:
    measured = _screen(evals.by_code(seen(), metric), seen())["measured"]
    assert measured[0] == f"{line}. They decide nothing."


_THREE = {"a": 640, "b": 300, "c": 60}
_NUMBERS = [float(n) for n in range(90)]


@pytest.mark.parametrize(
    ("seen", "metric", "line"),
    [
        (
            look,
            None,
            "roc_auc, average_precision, log_loss and brier too, where a try's model gives them.",
        ),
        (look, "roc_auc", "average_precision, log_loss and brier too."),
        (
            lambda: _counted(_THREE, {"a": 128, "b": 60, "c": 12}),
            None,
            "roc_auc, average_precision and log_loss too, where a try's model gives them.",
        ),
        (lambda: _counted(_THREE, {"a": 128, "b": 60}), None, None),
        (lambda: evals.Look(sides(_NUMBERS, _NUMBERS)), None, None),
        (_texts, None, None),
    ],
    ids=["two labels", "one of them is main", "three", "one is not held", "a number", "texts"],
)
def test_the_scores_from_probabilities_are_named_where_a_try_can_have_them(
    seen: Callable[[], evals.Look], metric: str | None, line: str | None
) -> None:
    measured = _screen(evals.by_code(seen(), metric), seen())["measured"]
    assert measured[1:] == ([] if line is None else [line])


# ─── the bar code puts on, and the groups it watches ─────────────────────────

RARE = ({"no": 700, "yes": 300}, ENOUGH)
UNEVEN = {"a": 500, "b": 200, "c": 180, "d": 120}


@pytest.mark.parametrize(
    ("train", "holdout", "metric", "bar"),
    [
        ({"no": 576, "yes": 424}, ENOUGH, None, "yes"),
        ({"no": 575, "yes": 425}, ENOUGH, None, None),
        ({"no": 576, "yes": 424}, ENOUGH | {"yes": 29}, None, None),
        ({"a": 263, "b": 263, "c": 262, "d": 212}, FOUR, None, "d"),
        ({"a": 263, "b": 262, "c": 262, "d": 213}, FOUR, None, None),
        (UNEVEN, FOUR, None, "d"),
        (UNEVEN, FOUR | {"d": 29}, None, "c"),
        ({"a": 600, "b": 200, "c": 200}, FOUR | {"b": 29}, None, "c"),
        ({"a": 600, "b": 210, "c": 190}, FOUR | {"a": 29}, None, "c"),
        (NUMBERS, NUMBERS, None, None),
        (*RARE, "f1", "yes"),
        (*RARE, "f1 of no", "yes"),
        (*RARE, "accuracy", "yes"),
        (*RARE, "recall_macro", "yes"),
        (*RARE, "recall of no", "yes"),
        (*RARE, "recall of yes", None),
        (*RARE, "recall", None),
        (*RARE, "roc_auc", None),
        (*RARE, "average_precision", None),
        (*RARE, "average_precision of no", None),
        (*RARE, "log_loss", None),
        (*RARE, "brier", None),
    ],
)
def test_the_rare_labels_bar(
    train: dict[Any, int], holdout: dict[Any, int], metric: str | None, bar: str | None
) -> None:
    """Rare is under 85 of 100 of an even share: under 42.5 of 100 rows with two labels, under
    21.25 with four."""
    got = evals.by_code(_counted(train, holdout), metric).bars
    assert got == ((evals.Bar(bar),) if bar else ())


def test_a_common_label_with_few_holdout_rows_takes_no_bar_away() -> None:
    """Two files of the user's own can hold the labels in other shares."""
    seen = _counted({"no": 900, "yes": 100}, {"no": 29, "yes": 40})
    assert evals.by_code(seen).bars == (evals.Bar("yes"),)


def test_no_bar_that_can_never_act_is_offered() -> None:
    """The base finds none of a label no training row has, so a try cannot find fewer."""
    train, holdout = ["no", "no", "no", "yes"] * 50, ["no", "no", "other"] * 40
    seen = evals.look_at(sides(train, holdout, x=lambda many: [n % 7 for n in range(many)]))
    (line,) = _screen(evals.by_code(seen), seen)["important"]
    assert "y = other must not get worse" not in line


def test_four_groups_are_watched_one_of_each_label_first() -> None:
    """On the screen they stand by label."""
    rows = {"one": 40, "two": 30, "three": 30}
    labels = ["one", "one", "one", "two", "one", "three"]
    found = [(f"a > {n}", label, "", 0.9, 0.1) for n, label in enumerate(labels)]
    watched = evals.by_code(_weak(_counted(rows, rows), *found)).groups
    assert [(group.rule, group.label) for group in watched] == [
        ("a > 0", "one"),
        ("a > 1", "one"),
        ("a > 5", "three"),
        ("a > 3", "two"),
    ]


def test_the_groups_with_the_most_mistakes_are_the_ones_watched() -> None:
    """Counted beside as many rows elsewhere: 0.5 over on 30 records is 15 mistakes, and 0.2 over
    on 200 is 40, though the first is the surer one."""
    rows = {"no": 60, "yes": 60}
    found = [
        ("a > 0", "yes", "", 0.9, 0.4, 30),
        ("a > 1", "yes", "", 0.5, 0.3, 200),
        ("a > 2", "yes", "", 0.6, 0.3, 100),
        ("a > 3", "yes", "", 0.4, 0.3, 50),
        ("a > 4", "no", "", 0.2, 0.1, 40),
    ]
    watched = evals.by_code(_weak(_counted(rows, rows), *found)).groups
    # "a > 3" holds more than "a > 4", which is the only one of its label.
    assert [(group.rule, group.label) for group in watched] == [
        ("a > 4", "no"),
        ("a > 1", "yes"),
        ("a > 2", "yes"),
        ("a > 0", "yes"),
    ]


def _based(label_said: Mapping[tuple[str, str], int], held: int = 400) -> evals.Look:
    """A file whose base says these: how many rows have a true label and an answer."""
    truth, said = zip(*[x for x, many in label_said.items() for _ in range(many)], strict=True)
    seen = _counted(
        Counter(truth), {y: held * many // len(truth) for y, many in Counter(truth).items()}
    )
    first = First(np.array(said, object), np.array(truth, object), None, np.arange(len(truth)))
    return replace(seen, first=first)


@pytest.mark.parametrize(
    ("found", "false", "main"),
    [
        # Of 200 "yes" in 1,000 one answer for every row gets f1 2 * 0.2 / 1.2 = 0.333.
        pytest.param(100, 100, "f1 of yes", id="f1 0.5"),
        pytest.param(60, 82, "f1_macro", id="f1 0.351"),
        pytest.param(60, 20, "f1 of yes", id="f1 0.429"),
        pytest.param(0, 0, "f1_macro", id="finds none"),
    ],
)
def test_a_score_that_one_answer_wins_is_not_picked(found: int, false: int, main: str) -> None:
    seen = _based(
        {
            ("yes", "yes"): found,
            ("yes", "no"): 200 - found,
            ("no", "yes"): false,
            ("no", "no"): 800 - false,
        }
    )
    written = evals.by_code(seen)
    assert written.main == main
    line = _screen(written, seen)["main"][0]
    assert ("a try that says yes for every row would do about as well" in line) is (
        main == "f1_macro"
    )
    # What the user typed is theirs.
    assert evals.by_code(seen, "f1 of yes").main == "f1 of yes"


@pytest.mark.parametrize(
    ("found", "false", "held", "wins"),
    [
        pytest.param(100, 100, 400, False, id="right on 50 of 100 it calls"),
        pytest.param(100, 320, 400, True, id="right on 24 of 100, the label is 20 of 100"),
        pytest.param(40, 35, 400, False, id="30 of the holdout called"),
        pytest.param(40, 34, 400, True, id="29.6 of the holdout called"),
        pytest.param(40, 34, 1000, False, id="the same on a larger holdout"),
        pytest.param(0, 0, 400, True, id="calls none"),
    ],
)
def test_precision_needs_a_base_that_calls_enough_rows(
    found: int, false: int, held: int, wins: bool
) -> None:
    seen = _based(
        {
            ("yes", "yes"): found,
            ("yes", "no"): 200 - found,
            ("no", "yes"): false,
            ("no", "no"): 800 - false,
        },
        held,
    )
    assert evals.one_answer_wins("precision of yes", seen) is wins


def test_a_score_of_no_one_label_is_not_won_by_one_answer() -> None:
    seen = _based({("yes", "no"): 200, ("no", "no"): 800})
    assert not evals.one_answer_wins("f1_macro", seen)
    assert not evals.one_answer_wins("f1 of yes", replace(seen, first=None))
    # The base is asked about a part of a big file, and that part can miss a label.
    assert seen.first is not None
    unseen = replace(seen.first, truth=np.array(["no"] * 1000, object))
    assert evals.one_answer_wins("f1 of yes", replace(seen, first=unseen))


@pytest.mark.parametrize(
    ("rows", "labels"),
    [
        ({"no": 70, "yes": 30}, ("yes", "no")),
        ({"no": 50, "yes": 50}, ("no", "yes")),
        ({"a": 50, "b": 10, "c": 40}, ("b", "c", "a")),
        ({10: 50, 9: 50, 1: 50}, ("1", "9", "10")),
    ],
)
def test_labels_stand_the_rarest_first_or_in_their_own_order(
    rows: dict[Any, int], labels: tuple[str, ...]
) -> None:
    assert _counted(rows, rows).labels == labels


# ─── the reasons on the screen ───────────────────────────────────────────────


@pytest.mark.skipif(
    tuple(map(int, sklearn.__version__.split(".")[:2])) >= (1, 9),
    reason="scikit-learn 1.9 builds another base, which is weak on other rows",
)
def test_the_screen_of_churn() -> None:
    seen = churn_look()
    assert evals.lines(evals.by_code(seen), seen) == [
        (
            "your data",
            [
                "27 of 100 rows have Churn = 1. Contract, tenure and OnlineSecurity tell the most"
                " about it.",
                "8 cells of TotalCharges are empty, and 15 rows repeat an earlier one.",
            ],
        ),
        (
            "main",
            [
                "f1 of Churn = 1, because that label is rare: a try that finds none of them is"
                " still right 73 of 100 times."
            ],
        ),
        (
            "important",
            [
                "Code put a bar on Churn = 1, because a better f1 can hide a loss there. A try that finds"
                " clearly fewer than the base is thrown out."
            ],
        ),
        (
            "measured",
            [
                "accuracy, and f1, precision and recall of every label. They decide nothing.",
                "roc_auc, average_precision, log_loss and brier too, where a try's model gives"
                " them.",
            ],
        ),
        (
            "groups",
            [
                "The base gets these wrong more often than the rest. They decide nothing until you give one a bar.",
                "of 100 with Churn = 1 it gets wrong",
                ("  1  ", "tenure over 10", "  66 (elsewhere 30)"),
                ("  2  ", "OnlineSecurity is No internet service or Yes", "  82 (elsewhere 38)"),
                ("  3  ", "InternetService is DSL", "  70 (elsewhere 40)"),
                "of 100 with Churn = 0 it gets wrong",
                ("  4  ", "Contract is Month-to-month", "  24 (elsewhere 1)"),
            ],
        ),
    ]


NO_WORSE = "A try that finds clearly fewer than the base is thrown out."
IF_MISSED = "If the base misses it, a try that reaches it wins, even with a lower main score."
ONLY_MAIN = "so only the main score decides."


@pytest.mark.parametrize(
    ("seen", "metric", "typed", "line"),
    [
        (
            look,
            None,
            [],
            f"Code put a bar on y = yes, because a better f1 can hide a loss there. {NO_WORSE}",
        ),
        (
            look,
            "accuracy",
            [],
            f"Code put a bar on y = yes, because a better accuracy can hide a loss there. {NO_WORSE}",
        ),
        (
            _quiet,
            None,
            [],
            f"Code put a bar on y = yes, because a better f1_macro can hide a loss there. {NO_WORSE} But"
            " the base finds {finds} of 100, so this can hardly stop a try. You can ask for a"
            " number, such as: find at least 1 in 10 of y = yes",
        ),
        (
            look,
            None,
            ["drop all bars", "y = no must not get worse"],
            f"y = no has a bar, as you asked. {NO_WORSE}",
        ),
        (
            look,
            None,
            ["drop all bars", "group 2 must not get worse"],
            "Group 2 has a bar, as you asked. A try that finds clearly fewer there than the base"
            " is thrown out.",
        ),
        (
            look,
            None,
            ["find at least 90% of y = yes"],
            "y = yes has a bar, as you asked: a try must find at least 90 of 100. The base finds"
            f" {{finds}} of 100. {IF_MISSED}",
        ),
        (
            look,
            None,
            ["find at least 1 in 10 of y = yes"],
            "y = yes has a bar, as you asked: a try must find at least 10 of 100. The base finds"
            " {finds} of 100. A try may then find fewer than the base, as long as it finds that"
            " many.",
        ),
        (
            look,
            None,
            ["drop all bars", "find at least 1 in 4 of group 1"],
            "Group 1 has a bar, as you asked: a try must find at least 25 of 100 there. The base"
            f" finds {{finds_in_year}} of 100. {IF_MISSED}",
        ),
        (
            _blank,
            None,
            ["find at least 90% of y = yes"],
            f"y = yes has a bar, as you asked: a try must find at least 90 of 100. {IF_MISSED}",
        ),
        (
            _prices,
            None,
            ["group 1 must not get worse"],
            "Group 1 has a bar, as you asked. A try that is clearly further off there than the"
            " base is thrown out.",
        ),
        (
            _texts,
            None,
            [],
            "No bar and no group, because y reads as free text: a label is then an answer of the"
            " sealed holdout, so none is named.",
        ),
        (
            _prices,
            None,
            [],
            f"No bar, because a number has no rare label to lose, {ONLY_MAIN} To add one, type:"
            " group 1 must not get worse",
        ),
        (
            lambda: _counted(NUMBERS, NUMBERS),
            None,
            [],
            f"No bar, because a number has no rare label to lose, {ONLY_MAIN}",
        ),
        (
            lambda: _counted({"no": 500, "yes": 500}, ENOUGH),
            None,
            [],
            f"No bar, because no label is rare, {ONLY_MAIN} To add one, type: y = no must not get"
            " worse",
        ),
        (
            lambda: _weak(
                _counted(FOUR, FOUR),
                ("a > 9", "a", "a over 9", 0.3, 0.1),
                ("a > 5", "b", "a over 5", 0.6, 0.2),
            ),
            None,
            [],
            f"No bar, because no label is rare, {ONLY_MAIN} To add one, type: group 1 must not get"
            " worse",
        ),
        (
            lambda: _weak(_counted(FOUR, FOUR), ("a > 9", "b", "a over 9", 1.0, 0.2)),
            None,
            [],
            f"No bar, because no label is rare, {ONLY_MAIN} To add one, type: y = a must not get"
            " worse",
        ),
        (
            lambda: _counted({"no": 700, "yes": 300}, ENOUGH | {"yes": 29}),
            None,
            [],
            f"No bar, because y = yes has too few holdout rows, {ONLY_MAIN} To add one, type:"
            " y = no must not get worse",
        ),
        (
            look,
            "roc_auc",
            [],
            "No bar, because roc_auc ranks the rows and does not count who is found: a try that"
            " finds no y = yes at all can win. To stop that, type: y = yes must not get worse",
        ),
        (
            look,
            "log_loss",
            [],
            "No bar, because log_loss scores the probabilities and does not count who is found: a"
            " try that finds no y = yes at all can win. To stop that, type: y = yes must not get"
            " worse",
        ),
        (
            _quiet,
            "roc_auc",
            [],
            "No bar, because roc_auc ranks the rows and does not count who is found: a try that"
            " finds no y = yes at all can win. To stop that, type: find at least 1 in 10 of"
            " y = yes",
        ),
        (
            look,
            "recall of yes",
            [],
            "No bar, because the main score already counts how many of them are found,"
            f" {ONLY_MAIN} To add one, type: group 2 must not get worse",
        ),
        (
            look,
            None,
            ["drop the bar on y = yes"],
            f"No bar, as you asked, {ONLY_MAIN} To add one, type: group 2 must not get worse",
        ),
    ],
)
def test_every_bar_and_every_missing_bar_says_why(
    seen: Callable[[], evals.Look], metric: str | None, typed: list[str], line: str
) -> None:
    """And a line it offers adds a bar when it is typed."""
    shown = seen()
    now = _typed(shown, metric, *typed)
    if shown.first is not None and not shown.numbers:
        rows = shown.first.truth == "yes"
        year = (shown.dataset.train_features["plan"] == "year").to_numpy()
        found = shown.first.said == "yes"
        line = line.format(
            finds=round(100 * found[rows].mean()),
            finds_in_year=round(100 * found[rows & year].mean()),
        )
    assert _screen(now, shown)["important"] == [line]
    if (offer := re.search(r"(?:type|such as): (.+)$", line)) is not None:
        after = evals.read_reply(offer[1], now, shown)
        assert isinstance(after, evals.Evals)
        assert after.bars != now.bars


def test_a_score_of_the_probabilities_is_not_said_to_rank() -> None:
    """The d2 forms of the log loss and the Brier score are among them, where the highest wins."""
    seen = _counted(ENOUGH, ENOUGH)
    for metric in (name for name in REGISTRY if "log_loss" in name or "brier" in name):
        (line,) = _screen(evals.by_code(seen, metric), seen)["important"]
        assert line.startswith(f"No bar, because {metric} scores the probabilities and ")


def test_the_groups_stand_under_their_label() -> None:
    seen = _weak(
        _counted(ENOUGH, ENOUGH),
        ("a > 50", "yes", "a over 50", 0.872, 0.404),
        ("a <= 9", "yes", "a at most 9", 1.0, 0.431),
        ("a < 30", "no", "a under 30", 0.236, 0.009),
    )
    head, *rows = [
        "The base gets these wrong more often than the rest. They decide nothing until you give one a bar.",
        "of 100 with y = yes it gets wrong",
        ("  1  ", "a at most 9", "  100 (elsewhere 43)"),
        ("  2  ", "a over 50", "   87 (elsewhere 40)"),
        "of 100 with y = no it gets wrong",
        ("  3  ", "a under 30", "   24 (elsewhere 1)"),
    ]
    assert _screen(evals.by_code(seen), seen)["groups"] == [head, *rows]
    held = _typed(seen, None, "group 3 must not get worse")
    assert _screen(held, seen)["groups"] == [
        "The base gets these wrong more often than the rest. Only one with a bar can throw a try out.",
        *rows[:-1],
        ("  3  ", "a under 30", "   24 (elsewhere 1)  has a bar"),
    ]


def test_one_group_is_spoken_of_as_one() -> None:
    first, second, _ = _screen(evals.by_code(_prices()), _prices())["groups"]
    assert first == (
        "The base is further off on this one than on the rest. It decides nothing until you give"
        " it a bar."
    )
    assert second == "off by, on average, beside other rows with about the same prediction"


TOO_SMALL = "None: this file is too small to measure one. A group needs 30 holdout rows"


@pytest.mark.parametrize(
    ("seen", "typed", "line"),
    [
        (_texts, [], "None, for the same reason."),
        (_quiet, [], "None: the base is not clearly worse on any kind of row it could check."),
        (look, ["drop group 2", "drop group 1"], "None, as you asked."),
        (
            lambda: _counted(ENOUGH, {"no": 59, "yes": 30}),
            [],
            f"{TOO_SMALL} with the same label.",
        ),
        (
            lambda: _counted(ENOUGH, {"no": 59, "yes": 30, "other": 90}),
            [],
            f"{TOO_SMALL} with the same label.",
        ),
        (
            lambda: _counted(NUMBERS, dict(list(NUMBERS.items())[:59])),
            [],
            f"{TOO_SMALL}.",
        ),
    ],
    ids=[
        "free text",
        "nothing weak",
        "dropped",
        "too small",
        "too small but for a label no training row has",
        "too small, a number",
    ],
)
def test_every_missing_group_says_why(
    seen: Callable[[], evals.Look], typed: list[str], line: str
) -> None:
    shown = seen()
    assert _screen(_typed(shown, None, *typed), shown)["groups"] == [line]


def test_a_base_that_cannot_be_asked_says_what_stopped_it() -> None:
    seen = _blank()
    (line,) = _screen(evals.by_code(seen), seen)["groups"]
    said = "None could be looked for, because the base could not be asked: ValueError: "
    assert line.startswith(said)
    assert len(line) > len(said)


def test_a_study_that_fails_is_said_and_leaves_the_rest_of_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(dataset: Any) -> None:
        raise ValueError("no study")

    whole = evals.lines(evals.by_code(look()), look())
    monkeypatch.setattr(evals.profile, "study", broken)
    seen = evals.look_at(look().dataset)
    failed = ("your data", ["No summary of it could be made: ValueError: no study"])
    assert whole[0][0] == "your data"
    assert evals.lines(evals.by_code(seen), seen) == [failed, *whole[1:]]


def test_a_search_for_groups_that_fails_keeps_what_the_base_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any) -> None:
        raise ValueError("no search")

    monkeypatch.setattr(evals.weak_spots, "find", broken)
    seen = evals.look_at(look().dataset)
    screen, whole = (_screen(evals.by_code(each), each) for each in (seen, look()))
    failed = ["None could be found, because the search failed: ValueError: no search"]
    assert screen == whole | {"groups": failed}
    assert seen.finds(("", "yes")) == look().finds(("", "yes")) is not None


# ─── holding a try to a bar ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("records", "found", "won", "lost", "errors"),
    [
        (100, 60, 0, 3, 1.76),
        (100, 60, 0, 4, 2.04),
        (100, 60, 10, 20, 1.86),
        (100, 60, 10, 21, 2.02),
        (1000, 600, 10, 21, 1.98),
        (1000, 600, 10, 22, 2.13),
        (30, 30, 0, 30, 30.0),
    ],
)
def test_a_bar_breaks_past_two_errors_and_not_before(
    records: int, found: int, won: int, lost: int, errors: float
) -> None:
    """``errors`` by hand: (lost - won) / sqrt(lost + won - (lost - won) ** 2 / records), the
    root never under 1. What a try gives away of the other label is not read."""
    seen = _counted({"no": 100, "yes": 50}, {"no": 40, "yes": records})
    truth = seen.dataset.test_target
    start = _finding(seen, "yes", found)
    judge = _judge(seen, start, evals.Bar("yes"))
    said = moved(moved(start, truth, "yes", won=won, lost=lost), truth, "no", lost=40)
    experiment = _try(seen, said)
    told = judge.stamp(experiment)
    counts = [(v.found, v.records, v.against) for v in judge.broken.get(experiment.id, ())]
    if errors > 2:
        assert told == "finds clearly fewer with y = yes than the base"
        assert experiment.candidate.changes[evals.STAMP] == told
        assert counts == [(found + won - lost, records, found)]
    else:
        assert told is None
        assert evals.STAMP not in experiment.candidate.changes
        assert counts == []


def test_a_bar_on_a_group_reads_its_own_rows_only() -> None:
    seen, plain = look(), _said_by_the_base(look)
    truth, year = seen.dataset.test_target, _in_year(seen)
    judge = _judge(seen, plain, NO_IN_YEAR)
    elsewhere = moved(plain, truth, "no", lost=60, where=~year)
    assert judge.stamp(_try(seen, moved(elsewhere, truth, "yes", lost=10, where=year))) is None
    worse = _try(seen, moved(plain, truth, "no", lost=10, where=year))
    assert judge.stamp(worse) == "finds clearly fewer with y = no where plan is year than the base"
    rows = year & (truth == "no").to_numpy()
    had = int((plain[rows] == "no").sum())
    (verdict,) = judge.broken[worse.id]
    assert (verdict.found, verdict.records, verdict.against) == (had - 10, rows.sum(), had)


@pytest.mark.parametrize(
    ("starts_higher", "whose"), [(True, "the first model"), (False, "the start")], ids=str
)
def test_a_bar_is_held_against_the_lower_of_two(starts_higher: bool, whose: str) -> None:
    """A --spec run can start from another model than the one the screen is about."""
    seen, plain = look(), _said_by_the_base(look)
    truth = seen.dataset.test_target
    had, many = int((plain[(truth == "yes").to_numpy()] == "yes").sum()), seen.held["yes"]
    change = {"won": many - had} if starts_higher else {"lost": 40}
    start = moved(plain, truth, "yes", **change)
    judge = evals.Judge(evals.by_code(seen), seen, other_start=True)
    assert judge.start(_start(seen, start)) == []
    lower, count = (plain, had) if starts_higher else (start, had - 40)
    assert judge.stamp(_try(seen, lower)) is None
    worse = _try(seen, moved(lower, truth, "yes", lost=20))
    assert judge.stamp(worse) == f"finds clearly fewer with y = yes than {whose}"
    assert judge.broken[worse.id][0].against == count


@pytest.mark.parametrize(
    ("bar", "on"),
    [(NO_IN_YEAR, "group 2"), (evals.Bar("no", by="you"), "y = no")],
    ids=["a group", "a label"],
)
def test_a_typed_bar_is_held_to_the_number_on_the_screen(bar: evals.Bar, on: str) -> None:
    """The screen's numbers are the first model's, whatever the run starts from."""
    seen, plain = look(), _said_by_the_base(look)
    truth, year = seen.dataset.test_target, _in_year(seen)
    rows = (truth == "no").to_numpy() & (year | (not bar.group))
    many, first = int(rows.sum()), int((plain[rows] == "no").sum())
    watched = tuple(evals.Group(YEAR, label, "plan is year") for label in ("yes", "no"))
    both = evals.Evals("f1 of yes", (evals.Bar("yes"), bar), watched)

    judge = evals.Judge(both, seen, other_start=True)
    lower = moved(moved(plain, truth, "no", lost=60, where=year), truth, "yes", lost=60)
    assert judge.start(_start(seen, lower)) == [
        f"your bar on {on}: the start gets {first - 60} of the {many} there, the first model"
        f" {first}. A try has to get near {first} to win."
    ]
    as_good_as_the_start = _try(seen, lower)
    assert judge.stamp(as_good_as_the_start) == (
        f"finds clearly fewer with {bar.who('y')} than the first model"
    )
    assert judge.stamp(_try(seen, plain)) is None

    judge = evals.Judge(both, seen, other_start=True)
    assert judge.start(_start(seen, moved(plain, truth, "no", won=20, where=year))) == []
    assert judge.stamp(_try(seen, plain)) is None


def test_a_start_further_off_than_the_first_model_is_said() -> None:
    seen = _prices()
    truth, year = seen.dataset.test_target.to_numpy(), _in_year(seen)
    miss = _said_by_the_base(_prices).astype(float) - truth
    usual = np.abs(miss)[year].mean()
    judge = evals.Judge(replace(evals.by_code(seen), bars=(OFF_IN_YEAR,)), seen, other_start=True)
    assert judge.start(_start(seen, truth + 3 * miss)) == [
        f"your bar on group 1: the start is off by {3 * usual:.3g} there, the first model by"
        f" {usual:.3g}. A try has to get near {usual:.3g} to win."
    ]
    assert judge.stamp(_try(seen, truth + 3 * miss)) == (
        "is clearly further off on the rows where plan is year than the first model"
    )
    assert judge.stamp(_try(seen, truth + miss)) is None


@pytest.mark.parametrize(("seen", "bar"), [(look, NO_IN_YEAR), (_prices, OFF_IN_YEAR)])
def test_a_start_that_is_the_first_model_has_one_name(
    seen: Callable[[], evals.Look], bar: evals.Bar
) -> None:
    shown, plain = seen(), _said_by_the_base(seen)
    judge = evals.Judge(replace(evals.by_code(shown), bars=(bar,)), shown, other_start=True)
    assert judge.start(_start(shown, plain)) == []
    truth = shown.dataset.test_target
    if shown.numbers:
        worse = truth.to_numpy() + 3 * (plain.astype(float) - truth.to_numpy())
    else:
        worse = moved(plain, truth, "no", lost=20, where=_in_year(shown))
    told = judge.stamp(_try(shown, worse))
    assert told is not None
    assert told.endswith(" than the base")
    assert judge.base == "the base"


@pytest.mark.parametrize(
    ("asked", "records", "enough", "words"),
    [
        ("70%", 200, 140, "70 of 100"),
        ("7 in 10", 200, 140, "70 of 100"),
        ("7%", 100, 7, "7 of 100"),
        ("1 in 3", 90, 30, "33.3 of 100"),
    ],
)
def test_a_bar_with_your_number(asked: str, records: int, enough: int, words: str) -> None:
    """The mark lets a try win with a lower main score, so it goes only to one that reaches
    what the base does not."""
    seen = _counted(ENOUGH, {"no": 100, "yes": records})
    (bar,) = _typed(seen, None, f"find at least {asked} of y = yes").bars
    judge = _judge(seen, _finding(seen, "yes", enough - 1), bar)
    short, there = (_try(seen, _finding(seen, "yes", many)) for many in (enough - 1, enough))
    assert judge.stamp(short) == f"finds under {words} with y = yes"
    assert judge.broken[short.id][0].why == (
        f"finds {enough - 1} of the {records} with y = yes, under the {words} you asked for"
    )
    assert evals.REACHED not in short.candidate.changes
    assert judge.stamp(there) is None
    assert there.candidate.changes[evals.REACHED] == (
        f"finds at least {words} with y = yes, which the base does not"
    )

    judge = _judge(seen, _finding(seen, "yes", enough), bar)
    there = _try(seen, _finding(seen, "yes", enough))
    assert judge.stamp(there) is None
    assert evals.REACHED not in there.candidate.changes


def test_a_mark_names_what_the_base_misses_and_goes_to_no_thrown_out_try() -> None:
    seen = _counted(ENOUGH, {"no": 100, "yes": 100})
    truth = seen.dataset.test_target
    bars = (evals.Bar("no", floor=0.5, by="you"), evals.Bar("yes", floor=0.8, by="you"))
    judge = _judge(seen, _finding(seen, "yes", 60), *bars)
    reached = _finding(seen, "yes", 80)
    good, bad = _try(seen, reached), _try(seen, moved(reached, truth, "no", lost=51))
    assert judge.stamp(good) is None
    assert good.candidate.changes[evals.REACHED] == (
        "finds at least 80 of 100 with y = yes, which the base does not"
    )
    assert judge.stamp(bad) == "finds under 50 of 100 with y = no"
    assert evals.REACHED not in bad.candidate.changes


def test_your_number_is_asked_of_the_model_the_run_starts_from() -> None:
    """The first model finds over 60 of 100, and this start does not."""
    seen, plain = look(), _said_by_the_base(look)
    start = moved(plain, seen.dataset.test_target, "yes", lost=60)
    bar = evals.Bar("yes", floor=0.6, by="you")
    judge = evals.Judge(replace(evals.by_code(seen), bars=(bar,)), seen, other_start=True)
    assert judge.start(_start(seen, start)) == []
    experiment = _try(seen, plain)
    assert judge.stamp(experiment) is None
    assert experiment.candidate.changes[evals.REACHED] == (
        "finds at least 60 of 100 with y = yes, which the start does not"
    )


@pytest.mark.parametrize(
    ("unit", "off", "usual"),
    [(1, "259", "216"), (0.001, "0.259", "0.216"), (10, "2,590", "2,160")],
    ids=["as it is", "under 1", "over 1,000"],
)
def test_a_bar_on_a_number(unit: float, off: str, usual: str) -> None:
    """The base is off by 216 on each of the 36 rows. A try 129 further off on 24 of them and
    129 nearer on 12 is 2.09 standard errors worse, and 1.71 with 23 and 13."""
    plan = ["year"] * 36 + ["month"] * 14
    rows = pd.DataFrame({"n": range(50), "plan": plan, "y": unit * (np.arange(50) + 1000.5)})
    seen = evals.Look(dataset_from_frames(rows, rows.copy(), "y"))
    seen = _weak(seen, (YEAR, "", "plan is year", 259 * unit, 216 * unit))
    held = replace(evals.by_code(seen), bars=(OFF_IN_YEAR,))
    counts = f"  {off} (elsewhere {usual})  has a bar"
    assert _screen(held, seen)["groups"][-1] == ("  1  ", "plan is year", counts)

    year, truth = np.flatnonzero(_in_year(seen)), seen.dataset.test_target.to_numpy()
    side = np.where(np.arange(50) % 2, 1, -1)

    def missing(size: np.ndarray, elsewhere: int) -> np.ndarray:
        by = np.full(50, elsewhere)
        by[year] = size
        return truth + unit * side * by

    judge = _judge(seen, missing(np.full(36, 216), 0), OFF_IN_YEAR)
    near, far = (
        _try(seen, missing(np.where(np.arange(36) < many, 345, 87), 5000)) for many in (23, 24)
    )
    assert judge.stamp(near) is None
    assert judge.stamp(far) == (
        "is clearly further off on the rows where plan is year than the base"
    )
    assert judge.broken[far.id][0].why == (
        f"is off by {off} on the rows where plan is year (36 of them), the base by {usual}"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"artifacts": {}},
        {"artifacts": {codegen.ANSWERS_JSON: json.dumps(["no"] * 10)}},
        {"error": "it crashed"},
        None,
    ],
    ids=["not kept", "of other rows", "a failed try", "no result"],
)
def test_a_try_with_no_answers_is_held_to_nothing(change: dict[str, Any] | None) -> None:
    seen = look()
    judge = _judge(seen, _said_by_the_base(look), evals.Bar("yes"))
    whole, lost = (_try(seen, ["no"] * seen.dataset.n_test) for _ in range(2))
    assert lost.result is not None
    lost.result = None if change is None else lost.result.model_copy(update=change)
    assert judge.stamp(whole) is not None
    assert judge.stamp(lost) is None
    assert lost.candidate.changes == {"code": "..."}
    assert list(judge.broken) == [whole.id]


@pytest.mark.parametrize(("other", "whose"), [(False, "the base"), (True, "the start")])
def test_a_base_with_no_answers_holds_nobody_and_says_so(other: bool, whose: str) -> None:
    seen = look()
    start = _start(seen, _said_by_the_base(look)).model_copy(update={"artifacts": {}})
    bars = (evals.Bar("yes"), evals.Bar("yes", floor=0.1, by="you"))
    judge = evals.Judge(evals.Evals("accuracy", bars), seen, other_start=other)
    assert judge.start(start) == [f"the answers of {whose} were not kept, so no bar holds a try"]
    for answer in ("no", "yes"):
        experiment = _try(seen, [answer] * seen.dataset.n_test)
        assert judge.stamp(experiment) is None
        assert experiment.candidate.changes == {"code": "..."}
    assert evals.Judge(evals.Evals("accuracy"), seen).start(start) == []


@pytest.mark.parametrize(
    ("seen", "bar", "told", "why", "reached"),
    [
        (
            look,
            evals.Bar("yes"),
            "finds clearly fewer with y = yes than the base",
            "finds {now} of the {records} with y = yes, the base {before}",
            None,
        ),
        (
            look,
            evals.Bar("no", by="you"),
            "finds clearly fewer with y = no than the base",
            "finds {now} of the {records} with y = no, the base {before}",
            None,
        ),
        (
            look,
            NO_IN_YEAR,
            "finds clearly fewer with y = no where plan is year than the base",
            "finds {now} of the {records} with y = no where plan is year, the base {before}",
            None,
        ),
        (
            look,
            evals.Bar("yes", floor=0.9, by="you"),
            "finds under 90 of 100 with y = yes",
            "finds {now} of the {records} with y = yes, under the 90 of 100 you asked for",
            "finds at least 90 of 100 with y = yes, which the base does not",
        ),
        (
            look,
            replace(NO_IN_YEAR, floor=0.9),
            "finds under 90 of 100 with y = no where plan is year",
            "finds {now} of the {records} with y = no where plan is year, under the 90 of 100 you"
            " asked for",
            "finds at least 90 of 100 with y = no where plan is year, which the base does not",
        ),
        (
            _prices,
            OFF_IN_YEAR,
            "is clearly further off on the rows where plan is year than the base",
            "is off by {now} on the rows where plan is year ({records} of them), the base by"
            " {before}",
            None,
        ),
    ],
)
def test_the_agents_never_read_a_count(
    seen: Callable[[], evals.Look],
    bar: evals.Bar,
    told: str,
    why: str,
    reached: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The marks on a try and the log say which bar it is. Only the user reads by how much."""
    shown, plain = seen(), _said_by_the_base(seen)
    truth, year = shown.dataset.test_target, _in_year(shown)
    rows = year | (not bar.group)
    if shown.numbers:
        real = truth.to_numpy()
        said = real + 3 * (plain.astype(float) - real)
        now, before = (
            f"{np.abs(answers.astype(float) - real)[rows].mean():.3g}" for answers in (said, plain)
        )
    else:
        said = moved(moved(plain, truth, "no", lost=70, where=year), truth, "yes", lost=70)
        rows = rows & (truth == bar.label).to_numpy()
        now, before = (str(int((answers[rows] == bar.label).sum())) for answers in (said, plain))
    judge = _judge(shown, plain, bar)
    worse, perfect = _try(shown, said), _try(shown, truth)
    with caplog.at_level(logging.INFO, "iterate.core.evals"):
        evals.hold(judge, worse)
        evals.hold(judge, perfect)
    assert worse.candidate.changes == {"code": "...", evals.STAMP: told}
    assert perfect.candidate.changes.get(evals.REACHED) == reached
    assert caplog.messages == [f"evals: iteration 1 is thrown out: it {told}"]
    (verdict,) = judge.broken[worse.id]
    assert verdict.told == told
    assert verdict.why == why.format(now=now, records=rows.sum(), before=before)


def test_two_broken_bars_are_both_told() -> None:
    seen, plain = look(), _said_by_the_base(look)
    judge = _judge(seen, plain, evals.Bar("yes"), evals.Bar("yes", floor=0.9, by="you"))
    assert judge.stamp(_try(seen, ["no"] * seen.dataset.n_test)) == (
        "finds clearly fewer with y = yes than the base and finds under 90 of 100 with y = yes"
    )


def test_the_line_that_lets_a_try_win_is_one_the_pause_can_read() -> None:
    """Typed as the screen writes it, "y = no " could be the other label."""
    seen = _counted({"no": 300, "no ": 100, "yes": 100}, {"no": 120, "no ": 60, "yes": 60})
    truth, bars = seen.dataset.test_target, [evals.Bar(label) for label in ("yes", "no ")]
    offered = []
    for label in ("yes", "no "):
        judge = _judge(seen, truth, *bars)
        worse = _try(seen, moved(truth, truth, label, lost=30))
        assert judge.stamp(worse) is not None
        offered.append(judge.to_drop(worse.id))
    assert offered == ["drop the bar on y = yes", "drop all bars"]
    dropped = evals.read_reply(offered[1], judge.evals, seen)
    assert isinstance(dropped, evals.Evals)
    assert dropped.bars == ()


def test_a_count_over_a_thousand_is_written_with_its_comma() -> None:
    bar = evals.Bar("0", by="you")
    verdict = evals.Verdict(bar, 796, 1035, 1027, "Churn", "the base")
    assert verdict.why == "finds 796 of the 1,035 with Churn = 0, the base 1,027"


# ─── the file, and the steps the loops take ──────────────────────────────────


def test_words_with_a_sign_that_no_file_takes_are_written_all_the_same(tmp_path: Path) -> None:
    said = evals.Evals("f1", notes=evals.Notes(use="I use it to call them \ud83d", use_by="you"))
    path = said.write(tmp_path)
    back = evals.Evals.read(json.loads(path.read_text("utf-8")))
    assert back is not None
    assert back.notes is not None
    assert back.notes.use == "I use it to call them ?"


def test_the_evals_are_written_and_read_back_whole(tmp_path: Path) -> None:
    bars = (
        evals.Bar("yes"),
        evals.Bar("no", YEAR, 1 / 3, "you", "plan is year"),
        evals.Bar('a "café" = 1', by="you"),
    )
    watched = (evals.Group(YEAR, "yes", "plan is year"), evals.Group("x > 3", "no", "x over 3"))
    off = ((YEAR, "no"), ("", "yes"), ("", ""))
    whole = evals.Evals("f1 of yes", bars, watched, "you", "as you asked", main_by="you", off=off)
    path = whole.write(tmp_path)
    assert path == tmp_path / "evals.json"
    text = path.read_text("utf-8")
    assert "café" in text
    assert evals.Evals.read(json.loads(text)) == whole

    left = evals.Evals(whole.main, bars[1:], watched[1:], why=whole.why, main_by="you")
    part = evals.Evals("f1_macro", bars[:1], watched[:1], "you", "because", left, off=off)
    assert evals.Evals.read(json.loads(json.dumps(part.kept()))) == whole
    same_main = replace(part, aside=replace(left, main="", why=""))
    codes = replace(whole, main="f1_macro", why="because", main_by="code")
    assert evals.Evals.read(same_main.kept()) == codes


def test_the_kept_evals_hold_no_holdout_count() -> None:
    """They come back for the same training rows, where the holdout can be another one."""
    seen = _counted({"no": 700, "yes": 300}, ENOUGH | {"yes": 29})
    assert "29" not in json.dumps(evals.by_code(seen).kept())


class _Memory:
    def __init__(self, *, full: bool = False) -> None:
        self.full = full
        self.kept: list[tuple[str, str, dict[str, Any]]] = []

    def keep_evals(self, run_id: str, kept_for: str, kept: dict[str, Any]) -> None:
        if self.full:
            raise OSError("no room")
        self.kept.append((run_id, kept_for, kept))


def test_a_loss_is_named_by_the_common_values_of_the_training_rows() -> None:
    """Shop r0 is common in the holdout only, and a third of the loss is there."""
    common, rare = [f"s{at:02}" for at in range(12)], [f"r{at}" for at in range(21)]
    shops = {
        1125: [*common * 80, *rare * 5, *common * 5],
        300: [*common * 10, *["r0"] * 40, *rare[1:] * 4, *common * 5],
    }
    labels = (["no"] * (rows - 60) + ["yes"] * 60 for rows in shops)
    seen = evals.Look(sides(*labels, shop=lambda rows: shops[rows]))
    truth = seen.dataset.test_target.to_numpy(dtype=object)
    there = seen.dataset.test_features["shop"].isin(rare)

    judge = evals.Judge(evals.by_code(seen), seen)
    (no, _) = judge.paid(truth, np.where(there, "yes", truth))

    assert (no.label, no.words) == ("no", "shop is not one of its 12 most common values")
    assert (no.group, no.lost) == ((120, 120, 0), 120)


def test_a_step_that_fails_says_so_in_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    """The base's answers are torn, the memory is full, and the bar and the group are about a
    column the file does not have."""
    seen = look()
    gone = 'gone == "x"'
    evals_ = evals.Evals("f1 of yes", (evals.Bar("no", gone),), (evals.Group(gone, "no"),))
    judge = evals.Judge(evals_, seen, kept_for="these rows")
    whole, experiment = _start(seen, _said_by_the_base(look)), _try(seen, ["no"] * 600)
    torn = whole.model_copy(update={"artifacts": {codegen.ANSWERS_JSON: "["}})

    def warned() -> list[str]:
        said = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
        caplog.clear()
        return said

    memory = _Memory()
    evals.begin(judge, torn, memory, "run 1")
    (line,) = warned()
    assert line.startswith("evals: no bar holds a try in this run (JSONDecodeError: ")
    assert memory.kept == [("run 1", "these rows", evals_.kept())]

    keeps_no_evals = object()
    evals.begin(judge, whole, keeps_no_evals, "run 1")
    assert warned() == []

    evals.begin(judge, whole, _Memory(full=True), "run 1")
    assert warned() == ["evals: they are not kept for your next run (OSError: no room)"]

    evals.hold(judge, experiment)
    (line,) = warned()
    assert line.startswith("evals: iteration 1 is held to no bar (RuleError: no column 'gone'")
    assert evals.STAMP not in experiment.candidate.changes

    evals.say_who_paid(judge, None, experiment)
    (line,) = warned()
    assert line.startswith("evals: what iteration 1 gives up is not known (RuleError: ")


def test_a_run_told_that_no_bar_holds_throws_nobody_out(caplog: pytest.LogCaptureFixture) -> None:
    """The run starts from another model, and the first one cannot learn from this file."""
    seen = _blank()
    judge = evals.Judge(evals.by_code(seen), seen, other_start=True)
    evals.begin(judge, _start(seen, seen.dataset.test_target), None, "run 1")
    assert "evals: no bar holds a try in this run (ValueError: " in caplog.text
    experiment = _try(seen, ["no"] * seen.dataset.n_test)
    evals.hold(judge, experiment)
    assert evals.STAMP not in experiment.candidate.changes


def test_a_run_with_no_judge_passes_every_step(caplog: pytest.LogCaptureFixture) -> None:
    seen, memory = look(), _Memory()
    experiment = _try(seen, ["no"] * 600)
    evals.begin(None, _start(seen, ["no"] * 600), memory, "run 1")
    evals.hold(None, experiment)
    evals.say_who_paid(None, None, experiment)
    assert memory.kept == []
    assert experiment.candidate.changes == {"code": "..."}
    assert caplog.messages == []


# ─── luck, where the split holds whole patients back ─────────────────────────


def _visits(target: str) -> tuple[evals.Look, evals.Look, np.ndarray]:
    """400 visits of 40 patients with two labels each or a number, looked at as if each stood
    alone and as they are, and whose each visit of the holdout is."""
    who = np.repeat(np.arange(200), 10)
    y = np.resize(["no"] * 5 + ["yes"] * 5, 2000) if target else np.arange(2000) + 0.5
    frame = pd.DataFrame({"patient_id": who, "plan": np.resize(["year", "month"], 2000), "y": y})
    data = split_frame(frame, "y", split_by="patient_id")
    whose = data.owners_of(data.test_features)
    assert whose is not None
    return evals.Look(replace(data, owners=None)), evals.Look(data), whose


def _wrong_on(whose: np.ndarray, inside: np.ndarray, patients: int, each: int) -> np.ndarray:
    """So many of these visits of each of so many patients."""
    rows = pd.Series(np.flatnonzero(inside)).groupby(whose[inside]).head(each)
    mine = [*dict.fromkeys(whose[inside])][:patients]
    return np.asarray(rows[np.isin(whose[rows], mine)])


@pytest.mark.parametrize("label", ["yes", ""], ids=["a label", "a number"])
def test_a_bar_does_not_break_on_the_visits_of_two_patients(label: str) -> None:
    alone, whole, whose = _visits(label)
    truth = whole.dataset.test_target.to_numpy(dtype=object)
    bar = evals.Bar(label, by="you")
    inside = truth == "yes" if label else np.ones(len(truth), dtype=bool)
    assert len(truth) == 400
    for patients, each, broken in ((2, 5, False), (10, 1, True)):
        answers = truth.copy()
        wrong = _wrong_on(whose, inside, patients, each)
        answers[wrong] = "no" if label else truth[wrong] + 40
        for seen, thrown_out in ((alone, True), (whole, broken)):
            told = _judge(seen, truth, bar).stamp(_try(seen, answers))
            assert (told is not None) is thrown_out
    # A number the user typed is counted in visits, however few patients they are of.
    if label:
        answers[inside] = "no"
        floor = evals.Bar(label, floor=0.5, by="you")
        assert _judge(whole, truth, floor).stamp(_try(whole, answers)) is not None


def test_a_group_of_one_patient_breaks_no_bar_on_a_number() -> None:
    _, whole, whose = _visits("")
    data = whole.dataset
    mine = whose == whose[0]
    held = data.test_features.assign(plan=np.where(mine, "year", "month"))
    seen = evals.Look(replace(data, test_features=held))
    truth = data.test_target.to_numpy()
    assert mine.sum() == 10
    judge = _judge(seen, truth, OFF_IN_YEAR)
    assert judge.stamp(_try(seen, truth + mine * np.arange(400))) is None


def test_who_paid_for_a_new_best_is_counted_by_patients_too() -> None:
    alone, whole, whose = _visits("y")
    truth = whole.dataset.test_target.to_numpy(dtype=object)
    for patients, each, clear in ((2, 5, False), (10, 1, True)):
        answers = truth.copy()
        answers[_wrong_on(whose, truth == "yes", patients, each)] = "no"
        line = f"Worse than the base: 10 fewer of the {(truth == 'yes').sum()} with y = yes."
        for seen, said in ((alone, True), (whole, clear)):
            lines = _judge(seen, truth).who_paid(None, _try(seen, answers))
            assert lines == ([line] if said else [])
