"""Which of two mistakes costs more and the main score made from it, what a label stands for,
rows a person asks to watch, and the evals the Eval Builder writes: on the screen, kept, and
back in the next run. No model is asked here."""

from __future__ import annotations

import functools
import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import dataset_from_frames
from iterate.core import evals, weak_spots
from tests.unit.evals_fixtures import (
    beside,
    churn,
    frame,
    judged,
    leavers,
    look,
    moved,
    sides,
    tried,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    Seen = Callable[[], evals.Look]

pytestmark = pytest.mark.unit


# ─── files ───────────────────────────────────────────────────────────────────


@functools.cache
def _based(yes: int, found: int, false: int, *, held: int = 100) -> evals.Look:
    """200 training rows of which this many are "yes". The base finds so many of them and calls
    so many others "yes" too."""
    truth = np.array(["yes"] * yes + ["no"] * (200 - yes), dtype=object)
    said = np.array(["no"] * 200, dtype=object)
    said[:found] = "yes"
    said[yes : yes + false] = "yes"
    odds = pd.DataFrame({"no": np.zeros(200), "yes": np.zeros(200)})
    dataset = sides(list(truth), ["yes"] * held + ["no"] * held)
    return evals.Look(dataset, first=weak_spots.First(said, truth, odds, np.arange(200)))


def _three() -> evals.Look:
    return evals.Look(sides(list("aaabbc" * 40), list("aaabbc" * 40)))


def _numbers() -> evals.Look:
    return evals.Look(sides([float(n) for n in range(90)], [float(n) for n in range(90)]))


def _texts() -> evals.Look:
    said = [f"answer {n}" for n in range(300)]
    return evals.Look(sides(said[:200], said[190:]))


def _few() -> evals.Look:
    """Two labels, of which one has 29 holdout rows."""
    return evals.Look(sides(["no"] * 150 + ["yes"] * 50, ["no"] * 100 + ["yes"] * 29))


def _unseen() -> evals.Look:
    """Two labels to learn, and a third that only the holdout has."""
    return evals.Look(sides(["no"] * 150 + ["yes"] * 50, [*["no"] * 90, *["yes"] * 40, "maybe"]))


def _code(seen: evals.Look, typed: str = "") -> evals.Evals:
    return _after(evals.by_code(seen), seen, typed)


def _after(now: evals.Evals, seen: evals.Look, typed: str = "") -> evals.Evals:
    for line in filter(None, typed.split(", then ")):
        said = evals.read_reply(line, now, seen)
        assert isinstance(said, evals.Evals), f"{line}: {said}"
        now = said
    return now


def _screen(now: evals.Evals, seen: evals.Look) -> dict[str, list[str]]:
    return {
        k: [x if isinstance(x, str) else "".join(x) for x in v] for k, v in evals.lines(now, seen)
    }


# ─── the main score a mistake gives ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("mistake", "main"),
    [("missed", "f1 of yes"), ("false alarm", "precision of yes"), ("neither", "f1_macro")],
)
def test_the_worse_mistake_gives_the_main_score(mistake: Any, main: str) -> None:
    assert evals.main_for(mistake, _based(60, 40, 20)) == main


@pytest.mark.parametrize(
    ("labels", "rarer"),
    [
        (["a"] * 60 + ["b"] * 140, "a"),
        (["a"] * 140 + ["b"] * 60, "b"),
        (["a"] * 100 + ["b"] * 100, "b"),
        ([0] * 100 + [1] * 100, "1"),
        ([1] * 99 + [0] * 101, "1"),
    ],
)
def test_the_mistake_is_about_the_label_with_fewer_rows(labels: list[Any], rarer: str) -> None:
    """As common as each other: the one that sorts last, the one plain f1 takes."""
    seen = evals.Look(sides(labels, labels))
    assert evals.main_for("missed", seen) == f"f1 of {rarer}"
    assert evals.main_for("false alarm", seen) == f"precision of {rarer}"


@pytest.mark.parametrize("seen", [_three, _numbers, _texts, _few, _unseen])
def test_a_mistake_needs_two_labels_a_try_can_be_judged_on(seen: Seen) -> None:
    if seen is _unseen:
        assert seen().pair == ("yes", "no")
        return
    assert seen().pair is None
    with pytest.raises(ValueError, match="no two labels a try can be judged on"):
        evals.main_for("missed", seen())


@pytest.mark.parametrize(
    ("yes", "found", "false", "mistake", "main"),
    [
        # f1 of a base that finds nothing beside 0.46 for "yes" everywhere.
        (60, 0, 0, "missed", "f1_macro"),
        (60, 40, 20, "missed", "f1 of yes"),
        # Right on 18 of 60 calls, no better than calling every row.
        (60, 18, 42, "false alarm", "f1_macro"),
        # Three calls, all right: another three could win.
        (60, 3, 0, "false alarm", "f1_macro"),
        (60, 40, 20, "false alarm", "precision of yes"),
    ],
)
def test_a_score_one_answer_could_win_is_not_taken(
    yes: int, found: int, false: int, mistake: Any, main: str
) -> None:
    assert evals.main_for(mistake, _based(yes, found, false)) == main


@pytest.mark.parametrize(
    ("found", "false", "mistake", "because"),
    [
        (0, 0, "missed", "a try that says yes for every row would do about as well as the base"),
        (3, 0, "false alarm", "the base says yes so seldom that a try could win with a few rows"),
    ],
)
def test_the_screen_says_why_the_mistake_did_not_set_the_score(
    found: int, false: int, mistake: Any, because: str
) -> None:
    seen = _based(60, found, false)
    name = "f1" if mistake == "missed" else "precision"
    now = evals.by_agent(evals.by_code(seen), seen, (), evals.Notes("m"), mistake=mistake, why="w")
    main = _screen(now, seen)["main"]
    assert main[0] == "f1_macro, the average of f1 over both labels"
    assert (
        f"{name} of y = yes would be won too easily, because {because}, so both labels count."
        in main
    )
    # Typed all the same it says so again. With precision comes the bar that stops it.
    typed = _after(now, seen, f"main is {name} of yes")
    careful = [line for line in _screen(typed, seen)["main"] if line.startswith("Careful: ")]
    assert careful == [f"Careful: {because}."]
    # Where another warning stands it is enough.
    bare = _screen(_after(typed, seen, "drop all bars"), seen)["main"]
    assert sum(line.startswith("Careful: ") for line in bare) == 1


# ─── the mistake, typed ──────────────────────────────────────────────────────

_MISS = "to say 0 where Churn = 1 is worse"
_ALARM = "to say 1 where Churn = 0 is worse"
_BOTH = f"The screen names no worse mistake. Type: {_MISS}   or: {_ALARM}"
_NO_MISTAKE = (
    f"To say 1 where Churn = 1 is right, so it is no mistake. Type: {_MISS}   or: {_ALARM}"
)


@pytest.mark.parametrize(
    ("before", "typed", "main", "mistake"),
    [
        ("", _MISS, "f1 of 1", "missed"),
        ("", _ALARM, "precision of 1", "false alarm"),
        ("", "To  say 1 where churn=0 is WORSE.", "precision of 1", "false alarm"),
        ("", "say 1 where Churn = 0 is worse", "precision of 1", "false alarm"),
        ("", "to say 1 where Churn is 0 is worse", "precision of 1", "false alarm"),
        ("", "to say \"0\" where Churn = '1' is worse", "f1 of 1", "missed"),
        (_MISS, "the other mistake is worse", "precision of 1", "false alarm"),
        (_ALARM, "The other mistake is worse!", "f1 of 1", "missed"),
        (_ALARM, "both are as bad", "f1_macro", "neither"),
        (_ALARM, "Neither is worse.", "f1_macro", "neither"),
        (_ALARM, "main is accuracy", "accuracy", ""),
    ],
)
def test_a_typed_line_names_the_worse_mistake(
    before: str, typed: str, main: str, mistake: str
) -> None:
    now = _code(leavers(), f"{before}, then {typed}" if before else typed)
    assert (now.main, now.mistake, now.main_by, now.by) == (main, mistake, "you", "you")
    assert now.groups == evals.by_code(leavers()).groups


@pytest.mark.parametrize(
    ("before", "typed", "says"),
    [
        ("", "the other mistake is worse", _BOTH),
        ("both are as bad", "the other mistake is worse", _BOTH),
        ("main is accuracy", "the other mistake is worse", _BOTH),
        ("", "to say 1 where Churn = 1 is worse", _NO_MISTAKE),
        ("", "say 1 where Churn is 1 is worse", _NO_MISTAKE),
        ("", "to say \"1\" where Churn = '1' is worse", _NO_MISTAKE),
        ("", "to say 0 where Churn = 0 is worse", _NO_MISTAKE.replace("1", "0", 2)),
        ("", "a false alarm is worse", None),
        ("", "worse", None),
        ("", "neither", None),
    ],
)
def test_words_that_name_no_one_mistake_change_nothing(
    before: str, typed: str, says: str | None
) -> None:
    assert evals.read_reply(typed, _code(leavers(), before), leavers()) == says


def test_no_mistake_is_read_where_only_the_capitals_tell_two_labels_apart() -> None:
    rows = ["m"] * 100 + ["M"] * 70
    seen = evals.Look(sides(rows, rows))
    code = evals.by_code(seen)
    assert seen.pair == ("M", "m")
    exact = evals.read_line("to say m where y = M is worse", code, seen)
    assert isinstance(exact, evals.Evals)
    assert exact.mistake == "missed"
    for typed in ("To say m where y = M is worse", "to say m where y == M is worse"):
        assert evals.read_line(typed, code, seen) is None


_ONLY_TWO = (
    "The worse mistake can set the main score only where there are two labels, each with 30"
    " holdout rows or more."
)


@pytest.mark.parametrize(
    ("seen", "metric", "best"),
    [
        (_three, None, "main is accuracy"),
        (_three, "accuracy", "main is f1_macro"),
        (_few, None, "main is accuracy"),
        (_numbers, None, "main is rmse"),
        (_numbers, "rmse", "main is mae"),
    ],
)
def test_where_no_mistake_has_a_side_the_line_names_one_that_works(
    seen: Seen, metric: str | None, best: str
) -> None:
    now = evals.by_code(seen(), metric)
    for typed in ("the other mistake is worse", "both are as bad", "I use it to call them"):
        assert evals.read_reply(typed, now, seen()) == f"{_ONLY_TWO} To set it, type: {best}"
    assert _after(now, seen(), best).main == best.removeprefix("main is ") != now.main
    assert "is worse" not in evals.can_read(now, seen())


def test_the_typed_mistake_stands_on_the_screen_as_yours() -> None:
    assert _screen(_code(leavers(), _ALARM), leavers())["main"] == [
        "precision of Churn = 1: of 100 rows a try calls 1, how many are",
        "The worse mistake is to say 1 where Churn = 0, as you said.",
    ]
    assert _screen(_code(leavers(), "both are as bad"), leavers())["main"] == [
        "f1_macro, the average of f1 over both labels",
        "Either mistake is as bad, as you said.",
    ]


# ─── the bar beside precision ────────────────────────────────────────────────

_FEW_ROWS = "Careful: a try that says {} on a few sure rows only can win on it."


@pytest.mark.parametrize(
    ("typed", "bars", "careful"),
    [
        ("main is precision of 1", ["1"], []),
        ("main is precision of 0", ["1", "0"], []),
        ("main is precision of 0, then drop the bar on Churn = 1", ["0"], []),
        ("main is precision of 0, then drop the bar on Churn = 0", ["1"], ["0"]),
        ("main is precision of 1, then drop all bars", [], ["1"]),
        ("drop all bars, then main is precision of 1", [], ["1"]),
        ("main is precision of 0, then main is f1 of 0", ["1"], []),
        ("main is precision_macro", ["1"], []),
    ],
)
def test_precision_brings_a_bar_on_finding_its_label(
    typed: str, bars: list[str], careful: list[str]
) -> None:
    """Without one a try that calls a few rows, all of them right, would win."""
    now = _code(leavers(), typed)
    assert [bar.label for bar in now.bars] == bars
    main = _screen(now, leavers())["main"]
    assert [line for line in main if "a few sure rows" in line] == [
        _FEW_ROWS.format(label) for label in careful
    ]


def test_the_bar_says_what_it_is_for() -> None:
    """Only the one on the label whose precision is the main score weighs the false alarms."""
    now = _code(leavers(), "main is precision of 0")
    assert _screen(now, leavers())["important"] == [
        "Code put a bar on Churn = 1, because a better precision can hide a loss there. A try that"
        " finds clearly fewer than the base is thrown out.",
        "Code put a bar on Churn = 0, because a try could win by saying 0 on a few sure rows only."
        " A try that finds clearly fewer than the base is thrown out, unless it saves at least as"
        " many false alarms.",
    ]
    typed = _after(now, leavers(), "Churn = 0 must not get worse")
    assert _screen(typed, leavers())["important"][1] == (
        "Churn = 0 has a bar, as you asked. A try that finds clearly fewer than the base is thrown"
        " out."
    )


def test_a_label_with_few_holdout_rows_gets_no_bar_beside_its_precision() -> None:
    assert _code(_few(), "main is precision of yes").bars == ()


_PRECISE = "main is precision of yes"
_FEWER = "finds clearly fewer with y = yes than the base"


def _said(found: int, alarms: int) -> np.ndarray:
    """Answers for the holdout of ``_based``: so many of its 100 "yes" found, and so many of its
    100 "no" called "yes" too."""
    truth = _based(60, 40, 20).dataset.test_target
    return moved(moved(truth, truth, "yes", lost=100 - found), truth, "no", lost=alarms)


def _held(
    typed: str,
    found: int,
    alarms: int,
    *,
    start: tuple[int, int] = (60, 30),
    seen: evals.Look | None = None,
    **judge: Any,
) -> tuple[str | None, list[str]]:
    """What a try is told and what the user reads of it, in a run whose base has the answers
    of ``start``."""
    seen = seen or _based(60, 40, 20)
    now, dataset = _code(seen, typed), seen.dataset
    first, one = (tried(dataset, _said(*each), "accuracy") for each in (start, (found, alarms)))
    assert first.result is not None
    by = evals.Judge(now, seen, **judge)
    by.start(first.result)
    told = by.stamp(one)
    assert one.candidate.changes.get(evals.STAMP) == told
    return told, [verdict.why for verdict in by.broken.get(one.id, ())]


@pytest.mark.parametrize(
    ("found", "alarms", "saves"),
    [
        (50, 20, None),
        (50, 21, "saves only 9 false alarms"),
        (50, 29, "saves only 1 false alarm"),
        (50, 30, "saves no false alarm"),
        (50, 45, "saves no false alarm"),
        (57, 45, None),
        (30, 0, None),
        (29, 0, "saves only 30 false alarms"),
    ],
)
def test_beside_its_precision_a_try_may_find_fewer_where_it_saves_as_many_false_alarms(
    found: int, alarms: int, saves: str | None
) -> None:
    """The base finds 60 with 30 false alarms. Three fewer are not clearly fewer."""
    told, why = _held(_PRECISE, found, alarms)
    if saves is None:
        assert (told, why) == (None, [])
        return
    assert told == f"{_FEWER} without saving as many false alarms"
    assert why == [f"finds {found} of the 100 with y = yes, the base 60, and {saves}"]


@pytest.mark.parametrize(
    ("typed", "told"),
    [
        (_PRECISE, None),
        (f"{_PRECISE}, then y = yes must not get worse", _FEWER),
        (
            f"{_PRECISE}, then find at least 55 in 100 of y = yes",
            "finds under 55 of 100 with y = yes",
        ),
        ("main is f1 of yes", _FEWER),
        ("main is precision of no", _FEWER),
        ("main is precision_macro", _FEWER),
        ("both are as bad", _FEWER),
        ("to say yes where y = no is worse", None),
        ("to say no where y = yes is worse", _FEWER),
    ],
)
def test_no_other_bar_weighs_the_false_alarms(typed: str, told: str | None) -> None:
    """The try finds 10 fewer and makes none of the base's 30 false alarms."""
    now = _code(_based(60, 40, 20), typed)
    assert ("", "yes") in {bar.on for bar in now.bars}
    assert _held(typed, 50, 0)[0] == told


@pytest.mark.parametrize(
    ("typed", "unless", "told"),
    [
        (
            "to say yes where y = no is worse",
            ", unless it saves at least as many false alarms",
            None,
        ),
        ("to say no where y = yes is worse", "", _FEWER),
    ],
    ids=["a false alarm is worse", "a miss is worse"],
)
def test_the_bar_weighs_them_too_where_precision_is_won_too_easily(
    typed: str, unless: str, told: str | None
) -> None:
    """Both labels count in the main score then, and a false alarm stays the worse mistake."""
    seen = _based(60, 18, 42)
    now = _code(seen, typed)
    assert now.main == "f1_macro"
    assert _screen(now, seen)["important"] == [
        "Code put a bar on y = yes, because a better f1_macro can hide a loss there. A try that"
        f" finds clearly fewer than the base is thrown out{unless}."
    ]
    assert _held(typed, 20, 5, start=(30, 30), seen=seen)[0] == told
    strict = f"{typed}, then y = yes must not get worse"
    assert _held(strict, 20, 5, start=(30, 30), seen=seen)[0] == _FEWER


def test_the_file_marks_the_bar_that_weighs_the_false_alarms() -> None:
    now = _code(leavers(), "main is precision of 0")
    kept = json.loads(json.dumps(now.kept()))
    marks = [(bar["label"], bar["lenient"]) for bar in kept["bars"]]
    assert marks == [("1", False), ("0", True)]
    typed = _after(now, leavers(), "Churn = 0 must not get worse")
    assert [bar["lenient"] for bar in typed.kept()["bars"]] == [False, False]

    # An earlier run kept its evals without the mark.
    older = {**kept, "bars": [{k: v for k, v in b.items() if k != "lenient"} for b in kept["bars"]]}
    assert evals.Evals.read(older) == evals.Evals.read(kept) == now


def test_a_bar_on_a_group_does_not_weigh_them_either() -> None:
    seen, dataset = leavers(), leavers().dataset
    now = _code(seen, "main is precision of 1, then group 1 must not get worse")
    truth, inside = dataset.test_target, seen.rule(now.groups[0].rule).mask(dataset.test_features)
    start = moved(moved(truth, truth, "1", lost=80), truth, "0", lost=200)
    said = moved(moved(truth, truth, "1", lost=80), truth, "0", lost=100)
    first = tried(dataset, start, "accuracy").result
    assert first is not None
    judge = judged(now, seen, first)
    one = tried(dataset, moved(said, truth, "1", lost=40, where=inside), "accuracy")
    assert judge.stamp(one) == f"finds clearly fewer with {now.groups[0].who('Churn')} than the base"


@pytest.mark.parametrize(("alarms", "out"), [(10, False), (11, True)])
def test_its_false_alarms_are_held_against_the_model_its_finds_are(alarms: int, out: bool) -> None:
    """The start finds 80 with 60 false alarms, the first model 60 with 20."""
    told, why = _held(
        _PRECISE, 50, alarms, start=(80, 60), other_start=True, _plain=_said(60, 20)
    )
    assert (told is not None) == out
    assert why == [
        "finds 50 of the 100 with y = yes, the first model 60, and saves only 9 false alarms"
    ] * out


@pytest.mark.parametrize(
    ("false", "typed", "sure", "wins"),
    [
        (20, _PRECISE, 3, False),
        (35, _PRECISE, 4, False),
        (36, _PRECISE, 4, True),
        (38, _PRECISE, 3, True),
        (40, _PRECISE, 3, True),
        (40, f"{_PRECISE}, then y = yes must not get worse", 3, False),
    ],
)
def test_a_base_with_about_as_many_false_alarms_as_finds_lets_a_few_sure_rows_win(
    false: int, typed: str, sure: int, wins: bool
) -> None:
    """The base finds 40. The try says "yes" of a few sure rows, each time rightly."""
    seen = _based(60, 40, false)
    main = _screen(_code(seen, typed), seen)["main"]
    assert [x for x in main if "sure rows" in x] == [_FEW_ROWS.format("yes")] * wins
    assert (_held(typed, sure, 0, start=(40, false))[0] is None) == wins


# ─── what a label stands for ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("typed", "label", "words"),
    [
        ("1 means they left", "1", "they left"),
        ("Churn = 1 means they left", "1", "they left"),
        ("churn is 1 means they left", "1", "they left"),
        ("Churn 1 = they left", "1", "they left"),
        ("1 = they left.", "1", "they left"),
        ("0 stands for a loyal customer!", "0", "a loyal customer!"),
        ("1 means the customer = gone", "1", "the customer = gone"),
        ("Churn = 1 means Churn = 0 is better", "1", "Churn = 0 is better"),
    ],
)
def test_a_typed_meaning_is_kept(typed: str, label: str, words: str) -> None:
    code = evals.by_code(leavers())
    now = evals.read_reply(typed, code, leavers())
    assert isinstance(now, evals.Evals)
    assert now == replace(
        code, by="you", notes=evals.Notes(means=(evals.Meaning(label, words, "you"),))
    )
    ended = words if words.endswith("!") else f"{words}."
    assert _screen(now, leavers())["your data"][-1] == f"You said Churn = {label} means: {ended}"


@pytest.mark.parametrize(
    ("typed", "says"),
    [
        ("1 means ...", "Finish the line, such as: 1 means they came back"),
        ("Churn = 1 means", "Finish the line, such as: 1 means they came back"),
        ("5 means they left", None),
        ("tenure = 5 means they are new", None),
        ("1 means they left?", None),
        ("what does 1 mean", None),
        ("this means trouble", None),
    ],
)
def test_words_that_give_no_label_a_meaning(typed: str, says: str | None) -> None:
    assert evals.read_reply(typed, evals.by_code(leavers()), leavers()) == says


def test_the_last_meaning_of_a_label_is_the_one_that_counts() -> None:
    now = _code(leavers(), "1 means they left, then 0 means they stayed, then 1 means they moved")
    assert now.notes is not None
    assert [(m.label, m.words) for m in now.notes.means] == [
        ("0", "they stayed"),
        ("1", "they moved"),
    ]


def test_a_bar_or_a_score_is_never_read_as_a_meaning() -> None:
    """A label can be a word such as "main" or a column can hold "=" in its name."""
    rows = pd.DataFrame({"a": range(120), "main": ["no", "yes"] * 60})
    seen = evals.Look(dataset_from_frames(rows, rows.copy(), "main"))
    now = _after(evals.by_code(seen), seen, "main = yes must not get worse")
    assert (now.bars[-1], now.notes) == (evals.Bar("yes", by="you"), None)
    assert _code(leavers(), "main = accuracy").notes is None


# ─── what only the Eval Builder can act on ───────────────────────────────────


@pytest.mark.parametrize(
    "typed",
    [
        "I use it to visit everyone it marks, and a visit costs a day",
        "i use this for calls. Each one is cheap.",
        "We use it to pick who gets an offer",
    ],
)
def test_what_the_answers_are_used_for_goes_to_the_agent_as_typed(typed: str) -> None:
    assert evals.read_reply(typed, _code(leavers()), leavers()) == evals.Ask("use", typed)


_ONE, _OTHER = "I use it to call them", "group 1 must not get worse"


@pytest.mark.parametrize("joint", [", and ", ". ", "; ", " and ", " but also "])
def test_a_second_wish_behind_a_use_is_asked_for_on_its_own(joint: str) -> None:
    """The whole line would go to a model, and the bar in it nowhere."""
    said = evals.read_reply(f"{_ONE}{joint}{_OTHER}", _code(leavers()), leavers())
    assert said == f"Type them one at a time: {_ONE}   then: {_OTHER}"


@pytest.mark.parametrize(
    "typed",
    [
        "I use it to call people, 10 dollars a call",
        "I use it to call them. A call costs 5 dollars, and a lost customer 100",
        "I use it to watch my budget, then score by risk",
    ],
)
def test_words_behind_a_comma_are_part_of_the_use(typed: str) -> None:
    assert evals.read_reply(typed, _code(leavers()), leavers()) == evals.Ask("use", typed)


def test_two_meanings_on_one_line_are_both_taken() -> None:
    for joint in (", ", " and ", "; "):
        now = _code(leavers(), f"1 means they left{joint}0 means they stayed")
        assert now.notes is not None
        assert [(m.label, m.words) for m in now.notes.means] == [
            ("1", "they left"),
            ("0", "they stayed"),
        ]


def test_a_bar_behind_a_meaning_is_taken_with_it() -> None:
    now = _code(leavers(), f"1 means they left, and {_OTHER}")
    assert now.notes is not None
    assert [m.words for m in now.notes.means] == ["they left"]
    assert now.groups[0].on in {bar.on for bar in now.bars}


def test_a_use_behind_a_meaning_is_asked_for_on_its_own() -> None:
    said = evals.read_reply(f"1 means they left, and {_ONE}", _code(leavers()), leavers())
    assert said == f"Type them one at a time: 1 means they left   then: {_ONE}"


def test_a_comma_inside_a_meaning_ends_nothing() -> None:
    now = _code(leavers(), "1 means they left, for good, and never came back")
    assert now.notes is not None
    assert [m.words for m in now.notes.means] == ["they left, for good, and never came back"]


@pytest.mark.parametrize(
    ("words", "says"),
    [
        ("nothing given", "I read y =   as: nothing given."),
        ("", "I can't tell what y =   stands for."),
    ],
)
def test_no_hint_names_a_label_nobody_can_type(words: str, says: str) -> None:
    """A label of one space."""
    seen = evals.Look(sides([" "] * 150 + ["x"] * 90, [" "] * 90 + ["x"] * 60))
    means = (evals.Meaning(" ", words), evals.Meaning("x", "marked", "you"))
    now = replace(_code(seen), notes=evals.Notes("m", means=means))
    assert _screen(now, seen)["your data"] == ["You said y = x means: marked.", says]


def test_an_unfinished_use_is_asked_for_again() -> None:
    for typed in ("I use it to ...", "I use it to", "i use this for …"):
        said = evals.read_reply(typed, _code(leavers()), leavers())
        assert said == "Finish the line, such as: I use it to decide who gets a call"


@pytest.mark.parametrize("seen", [_three, _numbers, _texts])
def test_a_use_that_can_move_no_score_is_told_what_does(seen: Seen) -> None:
    said = evals.read_reply("I use it to plan", evals.by_code(seen()), seen())
    assert isinstance(said, str)
    told, _, line = said.partition("To set it, type: ")
    assert told == f"{_ONLY_TWO} "
    now = evals.read_reply(line, evals.by_code(seen()), seen())
    assert isinstance(now, evals.Evals)
    assert f"main is {now.main}" == line


def test_with_no_agent_the_line_back_names_three_that_work() -> None:
    said = evals.unasked(leavers())
    ways = said.partition(": ")[2].split(", ")
    mains = [_code(leavers(), way).main for way in ways]
    assert mains == ["f1 of 1", "precision of 1", "f1_macro"]


def test_words_on_a_mistake_that_came_to_nothing_get_lines_that_work() -> None:
    said = evals.of_the_mistakes(evals.by_code(leavers()), leavers())
    assert said.startswith("I could not tell which mistake that calls worse. Type one of these: ")
    assert said.endswith(evals.unasked(leavers()).partition(": ")[2])
    three = evals.of_the_mistakes(evals.by_code(_three()), _three())
    assert three.endswith(" To set it, type: main is accuracy")


@pytest.mark.parametrize(
    "typed",
    [
        "The other mistake is worse!",
        "no, the other mistake is worse",
        "No the other one is worse for us",
        "the other one's worse",
        "other mistake is much worse",
        "the other mistake is the worse one",
        "the other mistake costs us more",
        "the other one hurts far more",
        "the other mistake is worse, a visit costs us a day",
        "the other mistake is worse. We pay for each call",
        "the other mistake is worse because every call costs money",
    ],
)
def test_the_other_mistake_is_read_with_a_word_more_or_less(typed: str) -> None:
    now = _code(leavers(), "to say 0 where Churn = 1 is worse")
    turned = _after(now, leavers(), typed)
    assert (turned.mistake, turned.main) == ("false alarm", "precision of 1")
    assert _after(turned, leavers(), typed).mistake == "missed"


@pytest.mark.parametrize(
    "typed",
    [
        "the other one must not get worse",
        "the other group is worse",
        "the other mistake is worse and group 1 must not get worse",
        "the other mistake is worse, and drop group 1",
        "the other mistake is worse, a call is worse than a lost one",
        "the other mistake is worse, find 80% of them",
        "the other one is worse than the first",
        "the other one costs nothing",
        "the other mistake costs us less",
        "the other mistake is worse, but group 1 must not get worse",
    ],
)
def test_the_other_mistake_is_not_read_into_other_words(typed: str) -> None:
    now = _code(leavers(), "to say 0 where Churn = 1 is worse")
    assert evals.read_reply(typed, now, leavers()) is None


def test_a_start_over_with_nothing_to_go_back_to_asks_the_agent_anew() -> None:
    now, fresh = _code(leavers(), "drop group 1"), evals.by_code(leavers())
    assert evals.read_reply("Start over.", now, leavers()) == evals.Ask("afresh")
    assert evals.read_reply("start over", now, leavers(), fresh=fresh) is fresh


def test_undo_gives_the_evals_before_the_last_change() -> None:
    before = evals.by_code(leavers())
    now = _after(before, leavers(), "drop group 1")
    assert evals.read_reply("undo", now, leavers(), before=before) is before
    assert evals.read_reply("Undo.", now, leavers()) == "There is nothing to undo."


# ─── rows a person asks to watch ─────────────────────────────────────────────

_SENIOR = 'SeniorCitizen in ["1"]'


def _rules(now: evals.Evals) -> list[tuple[str, str, str]]:
    return [(group.words, group.label, group.by) for group in now.groups]


def test_a_rule_adds_a_group_for_each_label_after_the_others() -> None:
    code = evals.by_code(leavers())
    for typed in ("watch SeniorCitizen is 1", "Also watch the rows where SeniorCitizen is 1."):
        now = _after(code, leavers(), typed)
        assert now.groups[:4] == code.groups
        assert _rules(now)[4:] == [
            ("SeniorCitizen is 1", "1", "you"),
            ("SeniorCitizen is 1", "0", "you"),
        ]
        assert (now.bars, now.by) == (code.bars, "you")


@pytest.mark.parametrize(
    ("typed", "says"),
    [
        ("watch Churn = 1 where tenure over 10", "It is on already: group 1."),
        ("watch group 2", "It is on already: group 2."),
        ("watch group 9", "There is no group 9 on this screen, only 1 to 4."),
        (
            "watch Churn = 0",
            "Every try is measured on Churn = 0 already. For a bar, type: Churn = 0 must not get"
            " worse",
        ),
        # Code put a bar on it.
        ("watch Churn = 1", "Every try is measured on Churn = 1 already."),
        (
            "watch tenure over 500",
            "Of the rows the base was asked about, all or none are Churn = 1 where tenure over 500,"
            " so a group there tells nothing.",
        ),
        (
            "watch Churn = 1 where tenure over 71",
            "The holdout has 1 row with Churn = 1 where tenure over 71, and a group needs 30.",
        ),
    ],
)
def test_rows_that_cannot_be_watched_get_the_reason(typed: str, says: str) -> None:
    assert evals.read_reply(typed, evals.by_code(leavers()), leavers()) == says


@pytest.mark.parametrize(
    ("typed", "words"),
    [
        ("only watch group 2", ["OnlineSecurity is Yes or No internet service"]),
        ("only watch Churn = 0", ["Contract is Month-to-month"]),
        ("only watch Churn = 1 where SeniorCitizen is 1", ["SeniorCitizen is 1"]),
    ],
)
def test_only_watch_drops_the_others_for_good(typed: str, words: list[str]) -> None:
    code = evals.by_code(leavers())
    now = _after(code, leavers(), typed)
    assert [group.words for group in now.groups] == words
    assert {group.on for group in code.groups} - {g.on for g in now.groups} == set(now.off)


def test_a_bar_on_rows_nobody_watched_adds_the_group() -> None:
    now = _code(leavers(), "Churn = 1 where SeniorCitizen is 1 must not get worse")
    (group,) = now.groups[4:]
    assert (group.words, group.label, group.by) == ("SeniorCitizen is 1", "1", "you")
    assert now.bars[-1] == evals.Bar("1", group.rule, None, "you", "SeniorCitizen is 1")
    assert "Group 5 has a bar, as you asked." in _screen(now, leavers())["important"][1]
    # The same rows in other words are the same group.
    again = _after(now, leavers(), "drop the bar on Churn = 1 where SeniorCitizen = 1")
    assert (again.groups, len(again.bars)) == (now.groups, 1)


@pytest.mark.parametrize(
    ("typed", "offers"),
    [
        (
            "Contract is Month-to-month must not get worse",
            "Churn = 1 where Contract is Month-to-month must not get worse",
        ),
        (
            "find at least 70% of SeniorCitizen is 1",
            "find at least 70 in 100 of Churn = 1 where SeniorCitizen is 1",
        ),
    ],
)
def test_a_bar_with_no_label_is_asked_for_one(typed: str, offers: str) -> None:
    said = evals.read_reply(typed, evals.by_code(leavers()), leavers())
    assert said == f"Of which label? Type, for example: {offers}"
    assert len(_code(leavers(), offers).bars) == 2


def test_a_group_of_a_number_has_no_label() -> None:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"x": rng.normal(size=400), "kind": list("aabc") * 100})
    rows["y"] = 5 * rows["x"] + rng.normal(size=400) * np.where(rows["kind"] == "c", 9, 1)
    seen = evals.look_at(dataset_from_frames(rows.iloc[:240], rows.iloc[240:], "y"))
    now = _code(seen, "drop all groups, then watch kind is a, then kind is a must not get worse")
    assert [(g.words, g.label) for g in now.groups] == [("kind is a", "")]
    assert now.bars == (evals.Bar("", now.groups[0].rule, None, "you", "kind is a"),)


def test_a_group_nobody_searched_for_has_its_own_numbers() -> None:
    seen = leavers()
    now = _code(seen, "watch Churn = 1 where SeniorCitizen is 1")
    spot = seen.spot(now.groups[-1].on)
    assert spot is not None
    assert seen.first is not None
    old = churn().train_features["SeniorCitizen"].astype(str).to_numpy() == "1"
    left = seen.first.truth == "1"
    missed = seen.first.said != "1"
    assert spot.here == pytest.approx(missed[left & old].mean())
    assert spot.elsewhere == pytest.approx(missed[left & ~old].mean())
    held = churn().test_features["SeniorCitizen"].astype(str) == "1"
    assert spot.holdout == int((held & (churn().test_target.astype(str) == "1")).sum())


def test_rows_are_not_named_on_free_text_or_without_a_base() -> None:
    now = evals.by_code(_texts())
    assert evals.read_reply("watch a over 3", now, _texts()) is None
    assert "reads as free text" in evals.can_read(now, _texts(), "watch a over 3")
    seen = evals.Look(sides(list("ab" * 60), list("ab" * 60)))
    assert evals.read_reply("watch y = a where a over 30", evals.by_code(seen), seen) == (
        "The base could not be asked, so a group on some of the rows has no number."
    )


@pytest.mark.parametrize(
    ("typed", "why"),
    [
        ("watch tenure > abc", "tenure > needs a number, not 'abc'"),
        ("watch out for monthly", "no column 'out'"),
        ("watch Contract is Weekly", "Weekly"),
        ("use a random forest", ""),
    ],
)
def test_words_that_name_no_rows_say_why(typed: str, why: str) -> None:
    now = evals.by_code(leavers())
    assert evals.read_reply(typed, now, leavers()) is None
    said = evals.can_read(now, leavers(), typed)
    assert said.startswith(f"I could not read that{': ' if why else '.'}")
    assert why in said.partition(". I can read: ")[0]
    assert why in evals.why_not(typed, now, leavers())


def test_a_model_is_told_no_count_of_the_holdout() -> None:
    now = evals.by_code(leavers())
    few = evals.read_reply("watch Churn = 1 where tenure over 71", now, leavers())
    low = evals.read_reply("group 3 must not get worse", now, leavers())
    assert isinstance(few, str)
    assert isinstance(low, str)
    assert evals.without_counts(few) == (
        "There are too few rows with Churn = 1 where tenure over 71 for a group."
    )
    assert low.endswith(" Then a try needs 5 of the 45.")
    assert evals.without_counts(low) == low.removesuffix(" Then a try needs 5 of the 45.")


@pytest.mark.parametrize(
    ("head", "kind", "label"),
    [("kind", "old\nvan", "gone"), ("the\nkind", "van", "gone"), ("kind", "van", "on\nhold")],
)
def test_no_count_is_told_where_a_name_holds_a_line_break(head: str, kind: str, label: str) -> None:
    column = {head: lambda n: [kind if i < 34 else "car" for i in range(n)]}
    seen = evals.look_at(sides([label, "in"] * 200, [label, "in"] * 60, **column))
    typed = " ".join(f"y = {label} where {head} is {kind} must not get worse".split())
    said = evals.read_reply(typed, evals.by_code(seen), seen)
    assert isinstance(said, str)
    assert said.startswith("The holdout has 17 rows with y = ")
    told = evals.without_counts(said)
    assert told.startswith("There are too few rows with y = ")
    assert "17" not in told


def test_a_share_of_a_few_training_rows_is_not_told() -> None:
    # The rows of 9 or 10 training rows and of 80 holdout rows are vans.
    def screen(vans: int) -> str:
        kind = {
            "kind": lambda n: ["van" if i < (vans if n == 400 else 80) else "car" for i in range(n)]
        }
        yes = [*["yes"] * 100, *["no"] * 300], [*["yes"] * 100, *["no"] * 100]
        seen = beside(sides(*yes, **kind), np.full(400, 0.5))
        now = evals.by_code(seen)
        for line in (
            "watch y = yes where kind is van",
            "find at least 1 in 2 of y = yes where kind is van",
        ):
            changed = evals.read_line(line, now, seen)
            assert isinstance(changed, evals.Evals), changed
            now = changed
        return "\n".join(
            row if isinstance(row, str) else "".join(row)
            for _, rows in evals.lines(now, seen)
            for row in rows
        )

    few, enough = screen(9), screen(10)
    assert "  kind is van  (too few training rows to say)  has a bar" in few
    assert re.search(r"  kind is van +\d+ \(elsewhere \d+\)  has a bar", enough)
    assert "Every try is counted on this one. " in few
    assert "The base gets this one wrong more often than the rest. " in enough
    asks = "a try must find at least 50 of 100 there."
    assert f"{asks} If the base misses it" in few
    assert f"{asks} The base finds " in enough


def test_too_few_rows_of_a_number_are_named_as_rows() -> None:
    rows = [float(n) for n in range(90)]
    seen = evals.look_at(sides(rows, rows, kind=lambda n: ["van"] * 5 + ["car"] * (n - 5)))
    said = evals.read_reply("kind is van must not get worse", evals.by_code(seen), seen)
    assert said == "The holdout has 5 rows where kind is van, and a bar needs 30."
    assert evals.without_counts(said) == "There are too few rows where kind is van for a bar."


# ─── the evals of the Eval Builder ───────────────────────────────────────────

_USE = "find customers likely to leave and offer them a reason to stay"
_NOTES = evals.Notes(
    "gpt-6-luna",
    _USE,
    means=(evals.Meaning("1", "customers who churned"),),
    seen=("customers with tenure over 10 are missed more often: 65 of 100, elsewhere 31",),
)
_NAMES = (
    "customers with tenure over 10",
    "customers with online security or no internet service",
    "customers on a long contract",
    "month-to-month contract customers",
)


def _agents(
    mistake: Any = "missed", why: str = "losing one costs more", **notes: Any
) -> evals.Evals:
    code = evals.by_code(leavers())
    named = [replace(g, name=n, by="agent") for g, n in zip(code.groups, _NAMES, strict=True)]
    told = replace(_NOTES, **notes)
    return evals.by_agent(code, leavers(), named, told, mistake=mistake, why=why)


def test_the_screen_of_the_agents_evals() -> None:
    shown = _screen(_agents(), leavers())
    assert shown["your data"][-1] == (
        "I read Churn = 1 as: customers who churned. Wrong? Type: 1 means ..."
    )
    assert shown["main"] == [
        "f1 of Churn = 1",
        f"I assume you use this to {_USE}.",
        "The worse mistake is then to say 0 where Churn = 1: losing one costs more.",
        "Something else? Type: the other mistake is worse   or: I use it to ...",
    ]
    assert shown["groups"] == [
        "The base gets these wrong more often than the rest. They decide nothing until you give one"
        " a bar.",
        "of 100 with Churn = 1 it gets wrong",
        "  1  customers with tenure over 10  65 (elsewhere 31)",
        "  2  customers with online security or no internet service (OnlineSecurity is Yes or No"
        " internet service)  78 (elsewhere 40)",
        "  3  customers on a long contract (Contract is One year or Two year)  99 (elsewhere 41)",
        "of 100 with Churn = 0 it gets wrong",
        "  4  month-to-month contract customers (Contract is Month-to-month)  25 (elsewhere 1)",
    ]


@pytest.mark.parametrize(
    ("mistake", "why", "notes", "main"),
    [
        (
            "false alarm",
            "a visit costs you a day",
            {"use": "I use it to visit everyone it marks", "use_by": "you"},
            [
                "precision of Churn = 1: of 100 rows a try calls 1, how many are",
                "You said: I use it to visit everyone it marks.",
                "The worse mistake is then to say 1 where Churn = 0: a visit costs you a day.",
                "Read you wrong? Type: the other mistake is worse",
            ],
        ),
        (
            "neither",
            "both cost a call",
            {},
            [
                "f1_macro, the average of f1 over both labels",
                f"I assume you use this to {_USE}.",
                "Either mistake is then as bad: both cost a call.",
                f"Is one of them worse? Type: {_MISS}   or: {_ALARM}",
            ],
        ),
        (
            "neither",
            "",
            {"use": ""},
            [
                "f1_macro, the average of f1 over both labels",
                "I could not tell which mistake is worse, so both labels count the same.",
                f"Is one of them worse? Type: {_MISS}   or: {_ALARM}",
            ],
        ),
        (
            "",
            "",
            {},
            [
                "f1 of Churn = 1, because that label is rare: a try that finds none of them is"
                " still right 73 of 100 times."
            ],
        ),
    ],
    ids=["you said", "neither", "could not tell", "not asked"],
)
def test_the_main_lines_for_each_answer(
    mistake: str, why: str, notes: dict[str, Any], main: list[str]
) -> None:
    now = _agents(mistake, why, **notes)
    assert _screen(now, leavers())["main"] == main
    for line in main:
        ways = line.partition("Type: ")[2].split("   or: ")
        for way in filter(None, ways):
            ends = way.replace("...", "phone them")
            assert evals.read_reply(ends, now, leavers()) is not None


@pytest.mark.parametrize(
    ("means", "says"),
    [
        (
            (evals.Meaning("1", "left"), evals.Meaning("0", "stayed")),
            ["I read Churn = 1 as: left; 0 as: stayed. Wrong? Type: 1 means ..."],
        ),
        (
            (evals.Meaning("1", "left", "you"), evals.Meaning("0", "stayed")),
            [
                "You said Churn = 1 means: left.",
                "I read Churn = 0 as: stayed. Wrong? Type: 0 means ...",
            ],
        ),
        ((evals.Meaning("1", ""),), ["I can't tell what Churn = 1 stands for. Type: 1 means ..."]),
        ((evals.Meaning("7", "gone"),), []),
    ],
    ids=["both read", "one is yours", "could not tell", "a label the file has not"],
)
def test_each_meaning_says_whose_it_is(means: tuple[evals.Meaning, ...], says: list[str]) -> None:
    data = _screen(_agents(means=means), leavers())["your data"]
    assert data == [*_screen(evals.by_code(leavers()), leavers())["your data"], *says]


def test_a_typed_mistake_takes_the_agents_guess_off_the_screen() -> None:
    now = _after(_agents(), leavers(), "the other mistake is worse")
    assert _screen(now, leavers())["main"] == [
        "precision of Churn = 1: of 100 rows a try calls 1, how many are",
        "The worse mistake is to say 1 where Churn = 0, as you said.",
    ]
    assert now.notes is not None
    assert (now.notes.use, now.notes.model, now.notes.means) == ("", "gpt-6-luna", _NOTES.means)
    # What the person said themselves stays.
    yours = _agents(use="I use it to call them", use_by="you")
    again = _after(yours, leavers(), "the other mistake is worse")
    assert "You said: I use it to call them." in _screen(again, leavers())["main"]


@pytest.mark.parametrize(
    ("name", "words", "shown"),
    [
        ("", "tenure over 10", "tenure over 10"),
        ("customers with Tenure over 10", "tenure over 10", "customers with Tenure over 10"),
        ("old customers", "tenure over 10", "old customers (tenure over 10)"),
        ("old customers", "", "old customers (tenure > 10)"),
    ],
)
def test_the_rule_stands_beside_a_name_that_does_not_hold_it(
    name: str, words: str, shown: str
) -> None:
    assert evals.Group("tenure > 10", "1", words, name).shown == shown


# ─── kept, and back in the next run ──────────────────────────────────────────


def test_the_agents_evals_are_kept_and_read_back_whole() -> None:
    now = _after(_agents(), leavers(), "0 means they stayed, then group 4 must not get worse")
    kept = json.loads(json.dumps(now.kept()))
    assert evals.Evals.read(kept) == now
    assert kept["eval_builder"] == {
        "model": "gpt-6-luna",
        "use": _USE,
        "use_by": "agent",
        "labels": [
            {"label": "1", "means": "customers who churned", "by": "agent"},
            {"label": "0", "means": "they stayed", "by": "you"},
        ],
        "seen": list(_NOTES.seen),
        "said": "",
    }
    assert "eval_builder" not in evals.by_code(leavers()).kept()


def test_what_was_said_of_the_mistakes_stands_beside_the_use_and_is_kept() -> None:
    use, said = "I use it to send everyone it marks a coupon", "a wrong one costs 2 euros"
    now = _agents()
    assert now.notes is not None
    notes = replace(now.notes, use=use, use_by="you", said=said)
    now = replace(now, notes=notes)
    assert f"You said: {use}. {said}." in dict(evals.lines(now, leavers()))["main"]
    assert evals.Evals.read(json.loads(json.dumps(now.kept()))) == now
    alone = replace(notes, use="a guess", use_by="agent")
    assert alone.typed == said


def test_the_evals_of_day_2_still_open() -> None:
    """A row an older version kept: no name, no mistake and no notes in it."""
    old = {
        "main": "accuracy",
        "why": "as you asked",
        "bars": [{"label": "1", "group": "", "at_least": None, "by": "code", "words": ""}],
        "groups": [{"rule": "tenure > 10", "label": "1", "words": "tenure over 10"}],
        "by": "you",
        "main_by": "you",
        "taken_off": [{"group": 'Contract == "x"', "label": "0"}],
        "left_out": {
            "main": "",
            "why": "",
            "main_by": "code",
            "bars": [],
            "groups": [{"rule": "tenure > 60", "label": "1", "words": "tenure over 60"}],
        },
    }
    read = evals.Evals.read(old)
    assert read == evals.Evals(
        "accuracy",
        (evals.Bar("1"),),
        (
            evals.Group("tenure > 10", "1", "tenure over 10"),
            evals.Group("tenure > 60", "1", "tenure over 60"),
        ),
        "you",
        "as you asked",
        main_by="you",
        off=(('Contract == "x"', "0"),),
    )
    assert evals.Evals.read(read.kept()) == read


def test_the_agents_evals_come_back_whole_on_the_same_rows() -> None:
    seen = leavers()
    typed = _after(_agents(), seen, "the other mistake is worse, then drop group 2")
    for saved in (_agents(), _agents("neither", ""), typed):
        back = evals.again(evals.Evals.read(saved.kept()), evals.by_code(seen), seen)
        assert back == saved
        assert back.writer == "gpt-6-luna"


def test_evals_of_code_alone_make_way_for_the_ones_of_now() -> None:
    assert evals.again(evals.by_code(leavers()), _agents(), leavers()) == _agents()


def test_what_this_holdout_cannot_measure_waits_for_the_next() -> None:
    """The training rows of ``look()`` with 20 "yes" in the holdout: no side for a mistake."""
    held = frame(600, seed=1)
    few = [held[held["y"] == "no"].head(200), held[held["y"] == "yes"].head(20)]
    small = evals.look_at(dataset_from_frames(frame(1200), pd.concat(few), "y"))
    code = evals.by_code(look())
    named = [replace(g, name="rows on a plan", by="agent") for g in code.groups]
    saved = evals.by_agent(code, look(), named, _NOTES, mistake="false alarm", why="w")

    back = evals.again(saved, evals.by_code(small), small)

    assert (back.main, back.main_by, back.mistake) == ("f1_macro", "code", "")
    assert back.aside is not None
    assert (back.aside.main, back.aside.mistake) == ("precision of yes", "false alarm")
    assert {g.on for g in (*back.groups, *back.aside.groups)} == {g.on for g in saved.groups}
    assert all(group.name == "rows on a plan" for group in back.groups)
    assert evals.again(evals.Evals.read(back.kept()), evals.by_code(look()), look()) == saved


def test_the_mistake_gives_the_score_anew_on_another_holdout() -> None:
    """What the owner loses stays the same, the score one answer wins can be another one."""
    easy, hard = _based(60, 40, 20), _based(60, 3, 0)
    saved = evals.by_agent(evals.by_code(easy), easy, (), _NOTES, mistake="false alarm", why="w")
    assert saved.main == "precision of yes"
    back = evals.again(saved, evals.by_code(hard), hard)
    assert (back.main, back.mistake) == ("f1_macro", "false alarm")


def test_a_metric_on_the_command_line_stands_beside_the_agents_groups() -> None:
    seen = leavers()
    code = evals.by_code(seen, "accuracy")
    named = [replace(g, name="n", by="agent") for g in code.groups]
    saved = evals.by_agent(code, seen, named, _NOTES)
    assert (saved.main, saved.why, saved.main_by) == ("accuracy", "as you asked", "command")
    assert evals.again(saved, code, seen) == saved


def test_what_you_typed_over_codes_evals_is_laid_over_the_agents() -> None:
    """An earlier run had no model to ask."""
    seen = leavers()
    typed = (
        "1 means they left us, then drop group 3, then watch Churn = 1 where SeniorCitizen is 1,"
        " then group 4 must not get worse, then main is accuracy"
    )
    saved = _code(seen, typed.replace(",\n", ","))
    back = evals.again(evals.Evals.read(saved.kept()), _agents(), seen)

    assert (back.main, back.by, back.writer) == ("accuracy", "you", "gpt-6-luna")
    assert {g.shown.partition(" (")[0]: g.by for g in back.groups} == {
        _NAMES[0]: "agent",
        _NAMES[1]: "agent",
        "SeniorCitizen is 1": "you",
        _NAMES[3]: "agent",
    }
    assert [bar.by for bar in back.bars] == ["code", "you"]
    assert back.notes == replace(_NOTES, means=(evals.Meaning("1", "they left us", "you"),))


# ─── a sentence, read back ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("typed", "reads", "spelled"),
    [
        ("group 4 must not get worse", "", "group 4 (Churn = 0 where {}) must not get worse"),
        ("find at least 7 in 10 of Churn = 1", "find at least 70 in 100 of Churn = 1", None),
        ("find at least 1 in 3 of group 1", "find at least 33.3 in 100 of group 1", ""),
        ("Churn = 1 where SeniorCitizen is 1 must not get worse", "", None),
        ("drop the bar on Churn = 1", "", None),
        ("drop group 4", "", "drop group 4 (Churn = 0 where {})"),
        ("watch Churn = 0 where SeniorCitizen is 1", "", None),
        ("only watch group 4", "drop group 1. Drop group 2. Drop group 3", ""),
        ("1 means they left us", "Churn = 1 means they left us", None),
        ("main is accuracy", "", None),
        (
            "main is accuracy, then drop the bar on Churn = 1",
            "main is accuracy. Drop the bar on Churn = 1",
            None,
        ),
        (
            "main is accuracy, then drop all bars",
            "main is accuracy. Drop the bar on Churn = 1",
            None,
        ),
        ("main is recall of 1", "main is recall of Churn = 1", None),
        ("main is f1 of 0", "main is f1 of Churn = 0", None),
        ("both are as bad", "main is f1_macro. Either mistake is then as bad", None),
        (
            "the other mistake is worse",
            "main is precision of Churn = 1. The worse mistake is then to say 1 where Churn = 0",
            None,
        ),
    ],
)
def test_a_change_is_said_in_the_lines_a_person_types(
    typed: str, reads: str, spelled: str | None
) -> None:
    """``spelled``: where the numbers of the pause are out of sight. None: the same."""
    now = _after(_agents(), leavers(), typed)
    assert evals.read_as(_agents(), now, leavers()) == (reads or typed)
    whole = evals.read_as(_agents(), now, leavers(), spelled=True)
    if spelled != "":
        want = (spelled or reads or typed).format("Contract is Month-to-month")
        assert whole == want


def test_the_bar_that_comes_and_goes_with_a_score_is_no_change_of_its_own() -> None:
    """Where no label is rare the evals of code have no bar."""
    even = _based(90, 60, 30)
    code, now = _code(even), _code(even, "to say yes where y = no is worse")
    assert (code.bars, [bar.by for bar in now.bars]) == ((), ["code"])
    assert evals.read_as(code, now, even) == (
        "main is precision of y = yes. The worse mistake is then to say yes where y = no"
    )
    back = _after(now, even, "both are as bad")
    assert not back.bars
    said = "main is f1_macro. Either mistake is then as bad"
    assert evals.read_as(now, back, even) == said


def test_the_reason_of_a_mistake_comes_back_as_it_was_and_not_as_a_score_you_typed() -> None:
    fresh = evals.by_code(leavers(), "accuracy")
    saved = evals.with_mistake(fresh, leavers(), "false alarm", "a visit costs a day", "agent")
    back = evals.again(saved, fresh, leavers())
    assert (back.main, back.why) == ("precision of 1", "a visit costs a day")
    says = "as you asked in that run, in place of accuracy"
    for line in ("main is f1_macro", "to say 1 where Churn = 0 is worse"):
        assert evals.again(_after(fresh, leavers(), line), fresh, leavers()).why == says


@pytest.mark.parametrize("use_by", ["agent", "you"])
def test_the_agents_guess_does_not_stand_beside_a_mistake_you_named_before(use_by: str) -> None:
    saved = _after(_code(leavers()), leavers(), "to say 1 where Churn = 0 is worse")
    back = evals.again(saved, _agents(use_by=use_by), leavers())
    assert (back.main, back.main_by) == ("precision of 1", "you")
    assert back.notes is not None
    assert back.notes.use == ("" if use_by == "agent" else _USE)


def test_what_a_label_means_is_answered_by_who_picked_the_main_score() -> None:
    later = "At your next run, type that before you say yes."
    stays = f"The main score stays while a run goes, for every try was picked by it. {later}"
    helps = f"What a label means helps to pick the main score. {stays}"
    nothing = f"What a label means changes nothing while a run goes. {later}"
    yours = _after(_agents(), leavers(), "main is accuracy")
    typed = "1 means they left"
    for now, says in ((_agents(), helps), (yours, nothing), (_code(leavers()), nothing)):
        judge = evals.Judge(now, leavers())
        # Read by code, and read by a model.
        assert judge.read(typed) == judge.stays(_after(now, leavers(), typed)) == says


@pytest.mark.parametrize("typing", [True, False])
def test_a_run_that_asks_nobody_shows_no_line_to_type_that_cannot_count(typing: bool) -> None:
    now = _agents()
    shown = dict(evals.lines_unasked(now, leavers(), typing=typing))
    assert shown["your data"][-1] == "I read Churn = 1 as: customers who churned."
    assert shown["main"] == _screen(now, leavers())["main"][:-1]
    # A bar can be typed while the run goes too.
    ranks = _after(now, leavers(), "main is roc_auc")
    bars = dict(evals.lines_unasked(ranks, leavers(), typing=typing))["important"]
    assert str(bars[0]).endswith(" To stop that, type: Churn = 1 must not get worse") == typing


def test_what_was_typed_ends_in_one_sign_where_it_is_read_back() -> None:
    now = _after(_agents(), leavers(), "1 means they left!")
    says = "I read that as: Churn = 1 means they left!   (undo takes it back)"
    assert evals.read_back(_agents(), now, leavers()) == says
    use = replace(_agents(use="I use it to call them.", use_by="you"))
    assert "You said: I use it to call them." in _screen(use, leavers())["main"]


def test_the_name_of_a_column_keeps_its_first_letter() -> None:
    code, typed = _code(look()), "yes means they took it, then no means they did not"
    now = _after(code, look(), typed)
    said = "y = yes means they took it. y = no means they did not"
    assert evals.read_as(code, now, look()) == said


@pytest.mark.parametrize(
    ("mistake", "why", "said"),
    [
        (
            "missed",
            "you never call the ones it misses",
            "the worse mistake is still to say 0 where Churn = 1: you never call the ones it"
            " misses",
        ),
        (
            "neither",
            "a call costs what a customer brings",
            "either mistake is still as bad: a call costs what a customer brings",
        ),
        ("neither", "", "either mistake is still as bad"),
    ],
)
def test_a_mistake_weighed_the_same_again_is_said_with_its_reason(
    mistake: evals.Mistake, why: str, said: str
) -> None:
    first = evals.with_mistake(_agents(), leavers(), mistake, "of a guess", "agent")
    now = evals.with_mistake(first, leavers(), mistake, why, "agent")
    line = f"I read that as: {said}.   (undo takes it back)"
    assert evals.read_back(first, now, leavers()) == line


@pytest.mark.parametrize(
    ("main_by", "by", "weighed"),
    [
        ("agent", "you", True),
        ("code", "you", True),
        ("you", "you", False),
        ("command", "you", False),
        ("agent", "agent", False),
    ],
)
def test_only_what_you_say_of_a_label_has_the_mistake_weighed_again(
    main_by: evals.By, by: evals.By, weighed: bool
) -> None:
    means = (evals.Meaning("1", "they cancelled", by),)
    old = replace(_agents(), main_by=main_by)
    new = replace(old, notes=replace(_NOTES, means=means))
    assert evals.meaning_typed(old, new, leavers()) is weighed
    assert not evals.meaning_typed(new, new, leavers())


def test_the_agents_reason_is_said_with_the_mistake() -> None:
    now = evals.with_mistake(
        _agents(), leavers(), "false alarm", "a visit costs you a day", "agent"
    )
    assert evals.read_as(_agents(), now, leavers()) == (
        "main is precision of Churn = 1. The worse mistake is then to say 1 where Churn = 0: a"
        " visit costs you a day"
    )
    assert evals.read_as(now, now, leavers()) == ""
