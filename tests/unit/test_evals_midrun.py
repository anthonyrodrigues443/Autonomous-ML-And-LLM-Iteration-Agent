"""The evals changed while the run goes: what a typed line makes of them, every finished try
judged again by the new ones, the words of what moved, and the lines offered at a new best and
at a try thrown out. The loop around it has its tests in test_agent_loop."""

from __future__ import annotations

import copy
import functools
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from iterate.core import evals
from iterate.core.supervisor import best_of_run
from tests.unit.evals_fixtures import (
    base,
    beside,
    judged,
    leavers,
    moved,
    sides,
    table,
    tried,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from iterate.schemas.experiment import Experiment, ExperimentResult

pytestmark = pytest.mark.unit

_F1 = "f1 of yes"


@functools.cache
def look() -> evals.Look:
    """What code sees beside a base that is often wrong on a yearly plan, on either label."""
    dataset = table()
    year = dataset.train_features["plan"] == "year"
    yes = dataset.train_target.astype(str) == "yes"
    says = np.where(yes, np.where(year, 0.4, 0.95), np.where(year, 0.3, 0.05))
    return beside(dataset, says)


# ─── what a typed line makes of them ─────────────────────────────────────────


def _judge(typed: str = "") -> evals.Judge:
    now = evals.by_code(leavers())
    for line in filter(None, typed.split(", then ")):
        changed = evals.read_reply(line, now, leavers())
        assert isinstance(changed, evals.Evals)
        now = changed
    return evals.Judge(now, leavers())


@pytest.mark.parametrize(
    "typed",
    [
        "group 4 must not get worse",
        "Group 4 must not get worse.",
        "Churn = 0 must not get worse",
        "find at least 70% of Churn = 1",
        "drop the bar on Churn = 1",
        "drop all bars",
        "watch SeniorCitizen is 1",
        "Churn = 0 where SeniorCitizen is 1 must not get worse",
    ],
)
def test_a_bar_or_one_more_group_is_taken_as_at_the_pause(typed: str) -> None:
    judge = _judge()
    now = judge.read(typed)
    assert isinstance(now, evals.Evals)
    assert now == evals.read_reply(typed, judge.evals, leavers())
    assert now.groups[:4] == judge.evals.groups


_LATER = "At your next run, type that before you say yes."
_SPLIT = f"The rows were split before the first try, and that stays while a run goes. {_LATER}"
_SCORE = f"The main score stays while a run goes, for every try was picked by it. {_LATER}"
_NUMBERS = (
    "The groups keep their numbers while a run goes. Take them off at your next run, before you"
    " say yes, by the numbers they have there."
)


@pytest.mark.parametrize(
    ("before", "typed", "says"),
    [
        ("", "main is accuracy", _SCORE),
        ("", "split by SeniorCitizen", _SPLIT),
        ("", "split by patient_id and doctor_id", _SPLIT),
        ("", "use f1_macro.", _SCORE),
        ("", '--metric "f1 of 0"', _SCORE),
        ("", "main is rmse", _SCORE),
        ("", "to say 1 where Churn = 0 is worse", _SCORE),
        ("", "both are as bad", _SCORE),
        (
            "",
            "to say 1 where Churn = 1 is worse",
            "To say 1 where Churn = 1 is right, so it is no mistake.",
        ),
        # Two lines to type would be offered, and neither counts while a run goes.
        ("", "the other mistake is worse", _SCORE),
        ("", "I use it to visit everyone it marks", _SCORE),
        ("", "Start over", _SCORE),
        ("", "1 means they left", f"What a label means changes nothing while a run goes. {_LATER}"),
        ("", "drop group 3", _NUMBERS),
        ("", "drop all groups", _NUMBERS),
        ("", "only watch group 1", _NUMBERS),
        ("", "undo", "There is nothing to undo."),
        ("", "group 9 must not get worse", "There is no group 9 on this screen, only 1 to 4."),
        ("", "watch group 2", "It is on already: group 2."),
        ("", "drop the bar on group 3", "There is no bar on it."),
        (
            "group 4 must not get worse",
            "drop the bar",
            "There are 2 bars. Type one of these: drop the bar on Churn = 1, drop the bar on group"
            " 4, drop all bars",
        ),
        ("group 4 must not get worse", "group 4 must not get worse", "That changes nothing."),
        (
            "group 4 must not get worse, then find at least 1 in 2 of Churn = 1",
            "group 4 must not get worse",
            "That changes nothing.",
        ),
        ("drop all bars", "drop all bars", "That changes nothing."),
    ],
)
def test_a_line_about_the_evals_that_changes_none_is_answered(
    before: str, typed: str, says: str
) -> None:
    assert _judge(before).read(typed) == says


def test_a_split_typed_while_a_run_goes_is_answered_on_a_table_alone() -> None:
    judge, line = _judge(), "split by SeniorCitizen"
    prompt = replace(judge, look=replace(judge.look, asked="who will leave"))
    assert prompt.read(line) is None
    # Your own two files cannot be split another way, so there is nothing to type next time.
    own = replace(judge.look.dataset, user_split=True)
    said = replace(judge, look=replace(judge.look, dataset=own)).read(line)
    assert said == _SPLIT.removesuffix(f" {_LATER}")


@pytest.mark.parametrize("typed", ["the other mistake is worse", "both are as bad"])
@pytest.mark.parametrize(
    "labels",
    [["a", "b", "c"], [float(n) for n in range(60)]],
    ids=["three labels", "a number"],
)
def test_a_worse_mistake_named_where_there_is_none_is_no_hint(
    labels: list[Any], typed: str
) -> None:
    """The pause says what sets the score there. No line can while the run goes."""
    seen = evals.Look(sides(labels * 100, labels * 100))
    now = evals.by_code(seen)
    why = (
        "The worse mistake can set the main score only where there are two labels, each with 30"
        " holdout rows or more."
    )
    assert str(evals.read_reply(typed, now, seen)).startswith(f"{why} To set it, type: ")
    assert evals.Judge(now, seen).read(typed) == why


@pytest.mark.parametrize(
    "typed",
    [
        "why did group 4 get worse?",
        "is main the best?",
        "main is the best?",
        "what is the main score",
        "use a random forest",
        "drop the learning rate",
        "watch the learning rate",
        "watch out for the monthly customers",
        "find more of Churn = 1",
        "start over with a forest",
        "1 means they left?",
        "customers with a monthly contract must not get worse",
        "budget $50",
        "yes",
        "no",
        "stop",
        "ok",
        "",
    ],
)
def test_any_other_words_go_on_to_the_supervisor(typed: str) -> None:
    assert _judge().read(typed) is None


# ─── every finished try, judged again ────────────────────────────────────────


def _base_said() -> np.ndarray:
    said = evals.answers_of(base(look().dataset, "accuracy"))
    assert said is not None
    return said


def _tries(*more: Any) -> list[Experiment]:
    """Four tries: 1 wins 45 "yes" and loses 12 of the "no" on a yearly plan, 2 loses 40
    "yes", 3 wins 20 "yes" and gives nothing up, 4 kept no answers."""
    dataset, truth = look().dataset, look().dataset.test_target
    year = (dataset.test_features["plan"] == "year").to_numpy()
    said = _base_said()
    paid = moved(moved(said, truth, "yes", won=45), truth, "no", lost=12, where=year)
    each = [paid, moved(said, truth, "yes", lost=40), moved(said, truth, "yes", won=20)]
    out = [tried(dataset, answers, _F1, iteration=n) for n, answers in enumerate(each, 1)]
    without = tried(dataset, said, _F1, iteration=4)
    assert without.result is not None
    silent = without.result.model_copy(update={"artifacts": {}})
    return [*out, without.model_copy(update={"result": silent}), *more]


def _start(answers: Sequence[Any]) -> ExperimentResult:
    result = tried(look().dataset, answers, _F1).result
    assert result is not None
    return result


def _run(*typed: str) -> tuple[evals.Judge, list[Experiment], ExperimentResult]:
    """A run whose four tries were held to code's own evals, with these lines typed since."""
    start = _start(_base_said())
    judge = judged(evals.by_code(look()), look(), start)
    tries = _tries()
    for one in tries:
        evals.hold(judge, one)
    for line in typed:
        _type(judge, tries, line)
    return judge, tries, start


def _type(judge: evals.Judge, tries: list[Experiment], line: str) -> list[int]:
    """The line taken as the loop takes it. The tries whose marks moved."""
    now = judge.read(line)
    assert isinstance(now, evals.Evals), now
    return [one.iteration for one in judge.take(*_again(judge, now, tries))]


def _again(judge: evals.Judge, now: evals.Evals, tries: list[Experiment]) -> tuple[Any, ...]:
    new, copies = judge.again(now, tries)
    return new, tries, copies


def _marks(tries: Sequence[Experiment]) -> list[str]:
    kinds = {evals.STAMP: "out", evals.REACHED: "reached"}
    each = [[word for key, word in kinds.items() if key in one.candidate.changes] for one in tries]
    return [" ".join(words) for words in each]


_NO_WORSE = "group 2 must not get worse"


def test_the_groups_of_this_file() -> None:
    now = evals.by_code(look())
    assert [(g.words, g.label) for g in now.groups] == [
        ("plan is year", "yes"),
        ("plan is year", "no"),
    ]


def test_a_bar_judges_the_finished_tries_too() -> None:
    judge, tries, start = _run()
    assert _marks(tries) == ["", "out", "", ""]
    assert best_of_run(tries, start) is tries[0]

    assert _type(judge, tries, _NO_WORSE) == [1]

    assert _marks(tries) == ["out", "out", "", ""]
    assert best_of_run(tries, start) is tries[2]
    assert set(judge.broken) == {tries[0].id, tries[1].id}
    assert tries[0].candidate.changes[evals.STAMP] == (
        "finds clearly fewer with y = no where plan is year than the base"
    )


def test_what_would_move_is_worked_out_on_copies() -> None:
    judge, tries, _ = _run()
    before = copy.deepcopy((judge.evals, judge.broken, [one.candidate.changes for one in tries]))
    now = judge.read(_NO_WORSE)
    assert isinstance(now, evals.Evals)

    new, copies = judge.again(now, tries)

    assert (_marks(copies), set(new.broken)) == (["out", "out", "", ""], {tries[0].id, tries[1].id})
    assert (judge.evals, judge.broken, [one.candidate.changes for one in tries]) == before
    assert (judge.before, judge.changed) == ([], [])


@pytest.mark.parametrize("other_start", [False, True])
@pytest.mark.parametrize(
    "lines",
    [
        [_NO_WORSE],
        ["drop all bars"],
        ["find at least 9 in 10 of y = yes"],
        ["find at least 1 in 10 of y = yes"],
        [_NO_WORSE, "drop the bar on y = yes"],
        ["y = no must not get worse", "drop all bars", "y = no where z over 0 must not get worse"],
    ],
    ids=lambda lines: ", then ".join(lines),
)
def test_the_marks_are_those_of_a_run_that_had_these_evals_all_along(
    lines: list[str], other_start: bool
) -> None:
    truth = look().dataset.test_target
    start = _start(moved(_base_said(), truth, "yes", won=30) if other_start else _base_said())
    code = evals.by_code(look())
    # With no bar at first the first model has not been asked when the line comes.
    for first in (code, replace(code, bars=())):
        judge = evals.Judge(first, look(), other_start=other_start)
        judge.start(start)
        tries = _tries()
        for one in tries:
            evals.hold(judge, one)
        for line in lines:
            now = judge.read(line)
            if isinstance(now, evals.Evals):
                judge.take(*_again(judge, now, tries))

        fresh = evals.Judge(judge.evals, look(), other_start=other_start)
        fresh.start(start)
        others = _tries()
        for one in others:
            evals.hold(fresh, one)
        assert [one.candidate.changes for one in tries] == [o.candidate.changes for o in others]
        assert [judge.broken.get(one.id) for one in tries] == [
            fresh.broken.get(o.id) for o in others
        ]
        # A try that ends after the change is held to the new evals too.
        late, too = _tries()[0], _tries()[0]
        evals.hold(judge, late)
        evals.hold(fresh, too)
        assert late.candidate.changes == too.candidate.changes


def test_undo_takes_the_last_change_back() -> None:
    judge, tries, _ = _run()
    first = judge.evals
    assert _type(judge, tries, _NO_WORSE) == [1]
    second = judge.evals
    assert _type(judge, tries, "drop the bar on y = yes") == [2]
    assert (_marks(tries), judge.said_of_changes) == (
        ["out", "", "", ""],
        "You changed the bars after try 4. Every try here is judged by the new ones.",
    )

    assert _type(judge, tries, "undo") == [2]
    assert (judge.evals, _marks(tries)) == (second, ["out", "out", "", ""])
    assert _type(judge, tries, "Undo.") == [1]
    assert (judge.evals, _marks(tries)) == (first, ["", "out", "", ""])
    assert (judge.read("undo"), judge.said_of_changes) == ("There is nothing to undo.", "")


def test_the_table_says_when_the_bars_changed() -> None:
    judge, tries, _ = _run()
    assert judge.said_of_changes == ""
    _type(judge, [], _NO_WORSE)
    # No try was judged by the ones before.
    assert judge.said_of_changes == "You changed the bars before the first try."
    _type(judge, tries[:2], "drop all bars")
    _type(judge, tries[:2], "y = no must not get worse")
    _type(judge, tries, "drop all bars")
    assert judge.said_of_changes == (
        "You changed the bars before the first try and after try 2 and after try 4. Every try here"
        " is judged by the new ones."
    )


def test_a_change_leaves_the_other_marks_of_a_try() -> None:
    judge, tries, _ = _run()
    tries[0].candidate.changes["critic_rejected"] = "it reads the answers"
    kept = dict(tries[0].candidate.changes)
    _type(judge, tries, _NO_WORSE)
    stamped = tries[0].candidate.changes.pop(evals.STAMP)
    assert (tries[0].candidate.changes, bool(stamped)) == (kept, True)


# ─── the words of what moved ─────────────────────────────────────────────────


def _moves(typed: str, *before: str, would: bool = False, rejected: int = 0) -> str:
    judge, tries, start = _run(*before)
    if rejected:
        tries[rejected - 1].candidate.changes["critic_rejected"] = "a leak"
    now = judge.read(typed)
    assert isinstance(now, evals.Evals)
    _, copies = judge.again(now, tries)
    best = best_of_run(tries, start), best_of_run(copies, start)
    return evals.what_moves(tries, copies, best, "the base", would=would)


@pytest.mark.parametrize(
    ("typed", "before", "says", "would"),
    [
        (
            _NO_WORSE,
            [],
            "Try 1 is thrown out, and try 3 is the best now.",
            "Try 1 would be thrown out, and try 3 would be the best now.",
        ),
        (
            "find at least 99% of y = yes",
            [],
            "Tries 1 and 3 are thrown out, and the base is the best again.",
            "Tries 1 and 3 would be thrown out, and the base would be the best again.",
        ),
        (
            "drop all bars",
            [_NO_WORSE],
            "Tries 1 and 2 count again, and try 1 is the best now.",
            "Tries 1 and 2 would count again, and try 1 would be the best now.",
        ),
        (
            "drop the bar on y = yes",
            [],
            "Try 2 counts again, and try 1 stays the best.",
            "Try 2 would count again, and try 1 would stay the best.",
        ),
        (
            "y = yes where z over 0 must not get worse",
            [],
            "Try 1 stays the best.",
            "Try 1 would stay the best.",
        ),
        (
            _NO_WORSE,
            ["drop the bar on y = yes"],
            "Try 1 is thrown out, and try 3 is the best now.",
            "Try 1 would be thrown out, and try 3 would be the best now.",
        ),
    ],
)
def test_what_moved_is_said(typed: str, before: list[str], says: str, would: str) -> None:
    assert _moves(typed, *before) == says
    assert _moves(typed, *before, would=True) == would


def test_a_try_that_could_not_win_anyway_is_not_named() -> None:
    assert _moves(_NO_WORSE, rejected=1) == "Try 3 stays the best."


def test_before_the_first_try_nothing_moves() -> None:
    assert evals.what_moves([], [], (None, None), "the base") == (
        "No try has finished yet, so nothing moves."
    )


def test_many_tries_are_listed() -> None:
    dataset, said = look().dataset, _base_said()
    tries = [tried(dataset, said, _F1, iteration=n) for n in (2, 4, 7)]
    judged_ = [one.model_copy(deep=True) for one in tries]
    for one in judged_:
        one.candidate.changes[evals.STAMP] = "finds fewer"
    assert evals.what_moves(tries, judged_, (None, None), "the start") == (
        "Tries 2, 4 and 7 are thrown out, and the start stays the best."
    )


# ─── what is offered while a line can be typed ───────────────────────────────


def _said(caplog: pytest.LogCaptureFixture) -> list[str]:
    lines = [record.getMessage() for record in caplog.records]
    caplog.clear()
    return lines


def test_a_new_best_names_the_line_that_takes_the_win_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    judge, tries, start = _run()
    caplog.set_level(logging.INFO)
    evals.say_who_paid(judge, None, tries[0])
    assert [line.partition(" than")[0] for line in _said(caplog)] == [
        "evals: Better",
        "evals: Worse",
    ]
    evals.say_how_to_refuse(judge, None, tries[0])
    assert _said(caplog) == [f"evals: Not fine with you? Type: {_NO_WORSE}"]

    _type(judge, tries, _NO_WORSE)
    assert best_of_run(tries, start) is not tries[0]
    # It is on now, and a try that gives nothing up has nothing to offer.
    for by, one in ((judge, tries[0]), (judge, tries[2]), (None, tries[0])):
        evals.say_how_to_refuse(by, None, one)
    assert _said(caplog) == []


def test_a_line_that_would_not_stop_the_win_is_not_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    judge, tries, _ = _run()
    monkeypatch.setattr(evals.Judge, "to_stop", lambda *_, **__: "y = yes must not get worse")
    assert judge.offer(None, tries[0]) is None
    monkeypatch.setattr(evals.Judge, "to_stop", lambda *_, **__: "no line at all")
    assert judge.offer(None, tries[0]) is None


def test_where_a_bar_on_the_group_would_not_stop_the_win_the_whole_label_is_offered() -> None:
    """In group 2 it wins 6 beside the 14 it loses, too many for a bar there to be clear."""
    judge, _, _ = _run()
    held, truth = look().dataset.test_features, look().dataset.test_target
    year = (held["plan"] == "year").to_numpy()
    said = moved(_base_said(), truth, "yes", won=30)
    said = moved(said, truth, "no", won=6, lost=14, where=year)
    said = moved(said, truth, "no", lost=2, where=~year)
    one = tried(look().dataset, said, _F1)

    (paid,) = (line for line in judge.who_paid(None, one) if "with y = no" in line)
    assert "of them are in group 2" in paid
    assert judge.offer(None, one) == "y = no must not get worse"


@pytest.mark.parametrize(
    ("in_group", "line"),
    [(False, "y = no must not get worse"), (True, "group 2 must not get worse")],
)
def test_a_win_by_the_false_alarms_it_saves_can_be_taken_back(
    in_group: bool, line: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Code's bar beside a precision lets it through. One that is typed, on the label or on the
    group that lost most of it, does not."""
    main, dataset, truth = "precision of no", look().dataset, look().dataset.test_target
    year = (dataset.test_features["plan"] == "year").to_numpy()
    before = moved(_base_said(), truth, "yes", lost=40)
    start = tried(dataset, before, main).result
    assert start is not None
    judge = judged(evals.by_code(look(), main), look(), start)
    said = moved(before, truth, "yes", won=40)
    said = moved(said, truth, "no", lost=20, where=year if in_group else ~year)
    tries = [tried(dataset, said, main)]
    evals.hold(judge, tries[0])
    assert (_marks(tries), best_of_run(tries, start)) == ([""], tries[0])

    caplog.set_level(logging.INFO)
    evals.say_how_to_refuse(judge, None, tries[0])
    assert _said(caplog) == [f"evals: Not fine with you? Type: {line}"]
    assert _type(judge, tries, line) == [1]
    assert (_marks(tries), best_of_run(tries, start)) == (["out"], None)
    evals.say_how_to_refuse(judge, None, tries[0])
    assert _said(caplog) == []


def _wins_by(
    judge: evals.Judge, tries: list[Experiment], start: ExperimentResult
) -> Callable[[str], Experiment | None]:
    """The try that is the best by a line."""

    def winner(line: str) -> Experiment | None:
        now = judge.read(line)
        assert isinstance(now, evals.Evals)
        best = best_of_run(judge.again(now, tries)[1], start)
        return next((one for one in tries if best is not None and one.id == best.id), None)

    return winner


def test_a_thrown_out_try_names_the_line_that_lets_it_win(caplog: pytest.LogCaptureFixture) -> None:
    judge, tries, start = _run(_NO_WORSE)
    winner = _wins_by(judge, tries, start)
    caplog.set_level(logging.INFO)
    evals.say_how_to_let_in(judge, tries[0], winner)
    assert _said(caplog) == ["evals: To let it win, type: drop the bar on group 2"]
    # The second would not win by its line either, and the third was never thrown out.
    for by, one in ((judge, tries[1]), (judge, tries[2]), (None, tries[0])):
        evals.say_how_to_let_in(by, one, winner)
    assert _said(caplog) == []
    _type(judge, tries, "drop the bar on group 2")
    assert best_of_run(tries, start) is tries[0]


def test_a_line_that_lets_a_better_try_in_names_that_one(caplog: pytest.LogCaptureFixture) -> None:
    judge, tries, start = _run(_NO_WORSE)
    held, truth = look().dataset.test_features, look().dataset.test_target
    year = (held["plan"] == "year").to_numpy()
    less = moved(moved(_base_said(), truth, "yes", won=30), truth, "no", lost=12, where=year)
    tries.append(tried(look().dataset, less, _F1, iteration=5))
    evals.hold(judge, tries[-1])
    caplog.set_level(logging.INFO)

    evals.say_how_to_let_in(judge, tries[-1], _wins_by(judge, tries, start))

    assert _said(caplog) == ["evals: To let try 1 win, type: drop the bar on group 2"]
    _type(judge, tries, "drop the bar on group 2")
    assert best_of_run(tries, start) is tries[0]


def test_an_offer_that_fails_costs_no_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    judge, tries, start = _run(_NO_WORSE)

    def boom(*_: Any, **__: Any) -> str:
        raise KeyError("gone")

    monkeypatch.setattr(evals.Judge, "to_drop", boom)
    monkeypatch.setattr(evals.Judge, "offer", boom)
    evals.say_how_to_let_in(judge, tries[0], _wins_by(judge, tries, start))
    evals.say_how_to_refuse(judge, None, tries[0])
    monkeypatch.setattr(evals.Judge, "who_paid", boom)
    evals.say_who_paid(judge, None, tries[0])
    said = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert said == [
        "evals: how to let iteration 1 win is not known (KeyError: 'gone')",
        "evals: how to take back the win of iteration 1 is not known (KeyError: 'gone')",
        "evals: what iteration 1 gives up is not known (KeyError: 'gone')",
    ]
