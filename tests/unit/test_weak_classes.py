"""What a photo network gets wrong: the classes and the mix-ups code finds in the counts of a
session, the lines a person reads once in a run, and who reads none of it. The counts in
``called.json`` are of networks that earlier runs saved, on photos they had not learned from."""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from iterate.core import codegen, evals
from iterate.core import weak_spots as ws
from iterate.core.agent_loop import run_supervised
from iterate.core.coder import Cell, CodingResult
from iterate.core.critic import Verdict
from iterate.core.memory import InMemoryMemory, SqliteMemory
from iterate.core.terminator import MaxIterations
from iterate.deliver import cases, leaderboard
from tests.unit import evals_fixtures as fx
from tests.unit.test_agent_loop import _judged_loop, _one_bar
from tests.unit.test_cases import _csv, _finished, _printed
from tests.unit.test_vision_roles import (
    BASELINE,
    BENCH,
    RECIPE,
    Scripted,
    fit_cell,
    submit_cell,
    vision_supervisor,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import Experiment, ExperimentResult

pytestmark = pytest.mark.unit

_CALLED: dict[str, dict[str, dict[str, int]]] = json.loads(
    (Path(__file__).parents[1] / "fixtures/photos/called.json").read_text()
)
_UNSEEN = "training photos it did not learn from"
_AT_THE_END = "The table at the end counts these on the holdout, for every try."
_PLANTS = [
    f"What this network gets wrong, counted on 760 {_UNSEEN}, not on the holdout:",
    "label = Loose Silky-bent: 95 of 105 right, the other classes 637 of 655",
    "label = Black-grass: 34 of 42 right, the other classes 698 of 718",
    "Mixed up: label = Loose Silky-bent, 10 of 105 called Black-grass; label = Black-grass, 7 of 42"
    " called Loose Silky-bent",
    _AT_THE_END,
]


def _lines(called: Mapping[str, Mapping[str, int]], **given: Any) -> list[str]:
    return ws.wrong_lines(ws.gets_wrong(called), "label", **given)


def _even(*classes: tuple[int, int], rest: int = 1000, missed: int = 0) -> dict[str, Any]:
    """Counts of ``a``, ``b`` and so on with so many photos and so many of them wrong, beside ten
    classes that hold ``rest`` photos and ``missed`` mistakes. The mistakes of a class go to the
    ten one after the other, so no two classes are mixed up."""
    others = [f"other {n}" for n in range(10)]
    called: dict[str, Any] = {}

    def add(label: str, photos: int, wrong: int, to: Sequence[str]) -> None:
        each = {name: len(range(n, wrong, len(to))) for n, name in enumerate(to)}
        called[label] = {label: photos - wrong} | {x: many for x, many in each.items() if many}

    for name, (photos, wrong) in zip("abcdefgh", classes, strict=False):
        add(name, photos, wrong, others)
    for n, name in enumerate(others):
        add(name, rest // 10, len(range(n, missed, 10)), [x for x in others if x != name])
    return called


# ─── which classes and which pairs stand out ─────────────────────────────────


def test_a_recorded_plants_network_is_weak_on_the_two_grasses_it_mixes_up() -> None:
    wrong = ws.gets_wrong(_CALLED["plants"])

    assert (wrong.photos, wrong.missed, wrong.classes, wrong.few) == (760, 28, 12, 0)
    assert [(x.label, x.right, x.photos) for x in wrong.weak] == [
        ("Loose Silky-bent", 95, 105),
        ("Black-grass", 34, 42),
    ]
    assert [round(x.others, 3) for x in wrong.weak] == [0.973, 0.972]
    # Both ways are one pair, which begins with the one more photos of are mistaken.
    assert wrong.mixed == (ws.MixUp("Loose Silky-bent", "Black-grass", 10, 105, 7, 42),)


def test_no_class_of_a_recorded_satellite_network_stands_out() -> None:
    wrong = ws.gets_wrong(_CALLED["eurosat"])
    assert (wrong.photos, wrong.missed, wrong.weak, wrong.mixed) == (4320, 77, (), ())


def test_at_most_three_of_each_are_named_and_those_with_the_most_mistakes() -> None:
    """Four classes and nine pairs of this weak network stand out."""
    wrong = ws.gets_wrong(_CALLED["paddy small"])

    assert [(x.label, x.photos - x.right) for x in wrong.weak] == [
        ("hispa", 101),
        ("brown_spot", 75),
        ("tungro", 71),
    ]
    assert [(x.one, x.other, x.there + x.back) for x in wrong.mixed] == [
        ("normal", "hispa", 41),
        ("blast", "downy_mildew", 33),
        ("hispa", "downy_mildew", 29),
    ]


@pytest.mark.parametrize(
    ("called", "weak"),
    [
        pytest.param(_even((9, 9), missed=10), [], id="9 photos, all wrong"),
        pytest.param(_even((10, 6), missed=10), ["a"], id="10 photos, 6 wrong"),
        pytest.param(_even((1000, 59), missed=10), [], id="4.9 points under"),
        pytest.param(_even((1000, 60), missed=10), ["a"], id="5 points under"),
        pytest.param(_even((40, 5), missed=30), [], id="9.5 points under, which luck can do"),
        pytest.param(_even((40, 8), missed=30), ["a"], id="17 points under"),
        pytest.param(_even((500, 100), (300, 90), missed=0), ["a", "b"], id="the most mistakes"),
        pytest.param({"a": {"a": 100}, "b": {"b": 1, "a": 8}}, [], id="9 photos beside it"),
    ],
)
def test_a_class_is_weak_with_enough_photos_clearly_under_the_others(
    called: dict[str, Any], weak: list[str]
) -> None:
    assert [x.label for x in ws.gets_wrong(called).weak] == weak


def test_the_more_classes_are_looked_at_the_clearer_a_weak_one_has_to_be() -> None:
    """4 of 40 wrong beside 990 photos with 10 mistakes: these lie in five classes, in 99, or in
    110 with too few photos to be looked at."""

    def named(photos: int) -> list[str]:
        many = 990 // photos
        called = {"a": {"a": 36, "0": 4}}
        for n in range(many):
            wrong = len(range(n, 10, many))
            called[f"{n}"] = {f"{n}": photos - wrong, **({"a": wrong} if wrong else {})}
        return [x.label for x in ws.gets_wrong(called).weak]

    assert [named(photos) for photos in (198, 10, 9)] == [["a"], [], ["a"]]


@pytest.mark.parametrize(
    ("photos", "called_b", "back", "named"),
    [
        (29, 20, 0, False),
        (30, 20, 0, True),
        (1000, 49, 0, False),
        (1000, 50, 0, True),
        (60, 3, 0, False),
        (60, 9, 0, True),
        (60, 9, 4, True),
    ],
    ids=[
        *("29 photos", "30 photos", "4.9 in 100", "5 in 100", "5 in 100, which luck can do"),
        *("15 in 100", "and the other way round"),
    ],
)
def test_two_classes_are_mixed_up_where_one_is_clearly_called_the_other(
    photos: int, called_b: int, back: int, named: bool
) -> None:
    called = _even((photos, 0), (400, 0), missed=300)
    called["a"] = {"a": photos - called_b, "b": called_b}
    called["b"] = {"b": 400 - back, "a": back}
    pair = ws.MixUp("a", "b", called_b, photos, back, 400)
    assert ws.gets_wrong(called).mixed == ((pair,) if named else ())


def test_the_two_mistakes_of_a_good_network_are_no_mix_up() -> None:
    """2 of 40 are 5 in 100, and one pair of the twelve gets them by luck often enough."""
    called = {x: {x: 40} for x in "acd"} | {"b": {"b": 38, "a": 2}}
    assert ws.gets_wrong(called).mixed == ()


def test_a_class_whose_mistakes_go_everywhere_alike_is_mixed_up_with_none() -> None:
    """Its pairs beat an even spread of all mistakes only because it has so many of its own."""
    names = ["rust", "blight", "mildew", "scab", "mosaic", "rot", "canker", "wilt", "spot", "well"]
    called = {}
    for n, name in enumerate(names):
        others = [x for x in names if x != name]
        called[name] = {name: 98, others[n % 9]: 1, others[(n + 4) % 9]: 1}
    others = names[1:]
    called["rust"] = {"rust": 50} | {x: 6 if n < 5 else 5 for n, x in enumerate(others)}
    wrong = ws.gets_wrong(called)
    assert [x.label for x in wrong.weak] == ["rust"]
    assert wrong.mixed == ()


@pytest.mark.parametrize(
    ("classes", "photos", "missed"), [(4, 40, 2), (20, 30, 20), (20, 30, 60), (12, 63, 28)]
)
def test_luck_alone_names_a_class_or_a_pair_in_few_networks(
    classes: int, photos: int, missed: int
) -> None:
    """A hundred networks that make each mistake as often as any other."""
    rng, named = np.random.default_rng(0), 0
    for _ in range(100):
        called = {k: {k: photos} for k in range(classes)}
        for true in rng.permutation(np.repeat(np.arange(classes), photos))[:missed].tolist():
            said = (true + 1 + int(rng.integers(classes - 1))) % classes
            called[true][true] -= 1
            called[true][said] = called[true].get(said, 0) + 1
        wrong = ws.gets_wrong(called)  # type: ignore[arg-type]
        named += bool(wrong.weak or wrong.mixed)
    assert named <= 10


def test_of_two_classes_no_pair_is_named_beside_the_class() -> None:
    """Each mistake calls one the other, so the class says it all."""
    wrong = ws.gets_wrong({"crack": {"crack": 30, "sound": 12}, "sound": {"sound": 290, "crack": 3}})
    assert [x.label for x in wrong.weak] == ["crack"]
    assert wrong.mixed == ()


# ─── the lines ───────────────────────────────────────────────────────────────


def test_the_lines_of_a_network_that_mixes_up_two_classes() -> None:
    assert _lines(_CALLED["plants"]) == _PLANTS


@pytest.mark.parametrize(
    ("called", "says"),
    [
        (
            _CALLED["eurosat"],
            f"No class stands out: of 4,320 {_UNSEEN}, this network gets 77 wrong, and no class"
            " clearly more often than the others.",
        ),
        (
            {"a": {"a": 30}, "b": {"b": 40}},
            f"No class stands out: of 70 {_UNSEEN}, this network gets none wrong.",
        ),
        (
            {"a": {"a": 30, "b": 1}, "b": {"b": 40}, "c": {"c": 9}},
            f"No class stands out: of 80 {_UNSEEN}, this network gets 1 wrong, and no class"
            " clearly more often than the others. 1 of the 3 classes has too few photos to tell.",
        ),
        (
            {"a": {"a": 30}, "b": {"b": 38, "a": 2}, "c": {"c": 9}, "d": {"d": 1}},
            f"No class stands out: of 80 {_UNSEEN}, this network gets 2 wrong, and no class"
            " clearly more often than the others. 2 of the 4 classes have too few photos to tell.",
        ),
        (
            {"a": {"a": 3, "b": 5}, "b": {"b": 90}},
            "Too few photos to tell which classes this network gets wrong most: that takes 10 of a"
            f" class among the {_UNSEEN}.",
        ),
    ],
    ids=["spread out", "none wrong", "one wrong", "a class with one photo", "too few photos"],
)
def test_where_nothing_stands_out_one_line_says_so(called: dict[str, Any], says: str) -> None:
    assert _lines(called) == [says]


def test_the_lines_say_what_is_known_of_an_own_network_and_of_two_classes() -> None:
    called = {"crack": {"crack": 30, "sound": 12}, "sound": {"sound": 290, "crack": 3}}
    assert _lines(called, own=True) == [
        "What this network gets wrong, counted on 335 training photos its code was told not to"
        " learn from, not on the holdout:",
        "label = crack: 30 of 42 right, the other class 290 of 293",
        _AT_THE_END,
    ]


@pytest.mark.parametrize(
    ("one", "other", "says"),
    [
        ("1", "2", "Mixed up: label = 1, 20 of 60 called 2"),
        ("a/b", "/tmp/a", "Mixed up: label = a/b, 20 of 60 called /tmp/a"),
        ("class_[/x] (new)", "[red]", "Mixed up: label = class_[/x] (new), 20 of 60 called [red]"),
        (
            "\u0915\u093e\u0932\u0940 \u0918\u093e\u0938",
            "\u0917\u0947\u0939\u0942\u0901",
            "Mixed up: label = \u0915\u093e\u0932\u0940 \u0918\u093e\u0938, 20 of 60 called"
            " \u0917\u0947\u0939\u0942\u0901",
        ),
        ("two\nlines", "a\tb", "Mixed up: label = two lines, 20 of 60 called a b"),
    ],
    ids=["a number", "a path", "brackets", "Hindi", "a line break"],
)
def test_a_class_is_named_as_it_is_called_whatever_its_name_looks_like(
    one: str, other: str, says: str
) -> None:
    called = _even((60, 0), (400, 0), missed=10)
    called[one] = {one: 40, other: 20}
    called[other] = {other: 400}
    lines = _lines(called)
    assert says in lines
    assert f"{says.partition(': ')[2].partition(', ')[0]}: 40 of 60 right" in lines[1]
    assert not any("\n" in line for line in lines)


@pytest.mark.parametrize("name", _CALLED)
def test_no_line_offers_a_number_for_a_bar_or_speaks_of_your_classes(name: str) -> None:
    """What a network finds of a class here is not what it finds on the holdout, so a bar with
    that number could throw the very same network out."""
    said = " ".join(_lines(_CALLED[name]))
    assert not re.search(r"type|find at least|must not|\byour?\b|hard", said, re.I)


# ─── once in a run, whoever won ──────────────────────────────────────────────


@functools.cache
def _album() -> evals.Look:
    """The classes of the plants network, five training photos and a holdout photo and a quarter
    for each photo it was counted on."""
    many = {label: sum(said.values()) for label, said in _CALLED["plants"].items()}
    train = {label: 5 * n for label, n in many.items()}
    return fx.album("plants", train, {label: round(1.25 * n) for label, n in many.items()})


def _judge(seen: evals.Look | None = None) -> evals.Judge:
    seen = seen or _album()
    return evals.Judge(evals.by_code(seen), seen)


def _try(
    called: Any = None,
    *,
    iteration: int = 1,
    recipe: dict[str, Any] | None = None,
    error: str | None = None,
    **changes: Any,
) -> Experiment:
    """A finished try whose session left these counts beside the recipe it submitted."""
    tried = fx.passed(["x"], iteration=iteration)
    assert tried.result is not None
    kept = recipe or {"backbone": "resnet18"}
    kept = kept if called is None else {**kept, codegen.VAL_CALLED: called}
    tried.result.artifacts[codegen.RECIPE_JSON] = json.dumps(kept)
    tried.candidate.changes.update(changes)
    if error is not None:
        failed = {"error": error, "metrics": None}
        tried = tried.model_copy(update={"result": tried.result.model_copy(update=failed)})
    return tried


def test_what_the_first_network_gets_wrong_is_said_once() -> None:
    judge = _judge()
    assert judge.what_it_gets_wrong(_try(_CALLED["plants"], iteration=2)) == _PLANTS
    assert judge.wrong_in == 2
    assert judge.what_it_gets_wrong(_try(_CALLED["eurosat"], iteration=3)) == []
    assert (judge.wrong, judge.wrong_in) == (ws.gets_wrong(_CALLED["plants"]), 2)
    # A bar typed while the run goes judges the tries anew. The network stays what it is.
    other, _ = judge.again(evals.Evals("f1_macro"), [])
    assert other.wrong == judge.wrong


@pytest.mark.parametrize(
    "before",
    [
        _try(),
        _try({}),
        _try(_CALLED["eurosat"], error="no predictions file produced"),
        _try(_CALLED["eurosat"], critic_rejected="leak: it trains on VAL_IDX"),
    ],
    ids=["no counts", "empty counts", "a try that failed", "a try with a leak"],
)
def test_a_try_that_says_nothing_of_a_network_leaves_it_to_the_next_one(before: Experiment) -> None:
    judge = _judge()
    assert judge.what_it_gets_wrong(before) == []
    assert judge.wrong is None
    assert judge.what_it_gets_wrong(_try(_CALLED["plants"], iteration=2)) == _PLANTS


def test_a_try_a_bar_threw_out_is_looked_at_as_well() -> None:
    out = _try(_CALLED["plants"], failed_eval="finds clearly fewer with label = Maize")
    assert _judge().what_it_gets_wrong(out) == _PLANTS


def test_an_own_network_is_said_to_be_held_back_from_by_its_code() -> None:
    (head, *rest) = _judge().what_it_gets_wrong(_try(_CALLED["plants"], recipe={"model": "vit"}))
    assert head.endswith("760 training photos its code was told not to learn from, not on the holdout:")
    assert rest == _PLANTS[1:]


def test_a_run_that_predicts_a_number_names_no_class() -> None:
    """Whatever a cell wrote into the recipe."""
    storms = fx.album("storms", {n / 4: 20 for n in range(30)})
    judge = _judge(storms)
    assert judge.what_it_gets_wrong(_try(_CALLED["plants"])) == []
    assert judge.wrong is None


# ─── the table at the end ────────────────────────────────────────────────────


def _grasses(called: Any, bar: str, *, others: int = 1) -> tuple[RunResult, evals.Judge]:
    """A finished photo run on two grasses and maize, and its judge with a bar on ``bar`` alone.
    ``called``: the counts of its one try. ``others``: how many more classes of 60 photos."""
    more = {f"weed {n:03d}": 60 for n in range(others)}
    seen = fx.album("field", {"Black-grass": 200, "Silky-bent": 400, "Maize": 300} | more)
    truth = [str(label) for label in seen.dataset.test_target]

    def answers(**wrong: list[tuple[int, str]]) -> list[str]:
        """The truth, but the first photos of a class called what stands here."""
        said, nth = [], dict.fromkeys(truth, 0)
        for label in truth:
            at, nth[label] = nth[label], nth[label] + 1
            calls = [name for many, name in wrong.get(label[0], ()) for _ in range(many)]
            said.append(calls[at] if at < len(calls) else label)
        return said

    # Of 100 Black-grass and 200 Silky-bent: the base calls 60 of the first the second.
    base = fx.passed(answers(B=[(60, "Silky-bent")]))
    first = fx.passed(
        answers(B=[(15, "Silky-bent"), (5, "Maize")], S=[(10, "Black-grass")]), 0.9
    )
    judge = evals.Judge(evals.Evals("f1_macro", (evals.Bar(bar, by="you"),)), seen)
    judge.what_it_gets_wrong(_try(called))
    assert base.result is not None
    judge.start(base.result)
    return _finished(base, first, best=first), judge


_MIXES = {
    "Black-grass": {"Black-grass": 28, "Silky-bent": 12},
    "Silky-bent": {"Silky-bent": 70, "Black-grass": 8, "Maize": 2},
    "Maize": {"Maize": 60},
    "weed 000": {"weed 000": 12},
}


def test_the_table_marks_the_weak_classes_and_counts_the_photos_mixed_up() -> None:
    """A Black-grass called Maize is wrong, but not mixed up with Silky-bent. Fewer is better in
    that row, so it has no change beside it."""
    found = cases.build(*_grasses(_MIXES, "Black-grass"))
    assert found is not None
    assert _printed(cases.render(found, 100), 100)[:7] == [
        "photos each try got right                   photos   base   try 1, best   vs base",
        "─" * 81,
        "label = weed 000                                30     30            30        +0",
        "label = Black-grass  (bar, weak in try 1)      100     40            80       +40",
        "label = Maize                                  150    150           150        +0",
        "label = Silky-bent                             200    200           190       -10",
        "mixed up: Black-grass and Silky-bent           300     60            25",
    ]


def test_a_pair_the_holdout_has_no_photo_of_gets_no_row() -> None:
    nettles = {"Dock": {"Dock": 40, "Nettle": 30}, "Nettle": {"Nettle": 60}}
    run, judge = _grasses(_MIXES | nettles, "Black-grass")
    assert judge.wrong is not None
    assert ("Dock", "Nettle") in [(x.one, x.other) for x in judge.wrong.mixed]
    found = cases.build(run, judge)
    assert found is not None
    words = [line.words for line in found.lines if line.pair]
    assert words == ["mixed up: Black-grass and Silky-bent"]


@pytest.mark.parametrize("failed", [False, True], ids=["a try that won", "a try that failed"])
def test_the_summary_of_a_photo_run_counts_photos(failed: bool) -> None:
    """With no try to count there is no table below, and photos they are all the same."""
    run, judge = _grasses(_MIXES, "Black-grass")
    if failed:
        run = _finished(fx.passed([]).model_copy(update={"result": run.baseline}), _try(error="x"))
    tried = [("a try", "" if failed else leaderboard.BEST)]
    board = leaderboard.build(run, judge.dataset, "f1_macro", prompt=False, tried=tried)
    leaderboard.add_evals(board, run, judge)
    lines = _printed(leaderboard.render(board, 100), 100)
    assert lines[0] == "Run summary, 480 holdout photos. main: f1_macro, higher is better"
    assert not any(re.search(r"\brows?\b", line) for line in lines)


def test_the_csv_beside_it_has_the_marks_and_the_pairs(tmp_path: Path) -> None:
    found = cases.build(*_grasses(_MIXES, "Black-grass"))
    assert found is not None
    rows = [row for row in _csv(cases.write(found, tmp_path)) if row["iter"] == "1"]
    shown = ("label", "where", "right", "bar", "weak_in_try", "mixed_up")
    assert [tuple(row[name] for name in shown) for row in rows] == [
        ("weed 000", "", "30", "", "", ""),
        ("Black-grass", "", "80", "yes", "1", ""),
        ("Maize", "", "150", "", "", ""),
        ("Silky-bent", "", "190", "", "", ""),
        ("", "mixed up: Black-grass and Silky-bent", "", "", "", "25"),
    ]


@pytest.mark.parametrize("named", [True, False], ids=["some weak", "none weak"])
def test_of_many_classes_the_weak_ones_and_the_pairs_are_shown(named: bool) -> None:
    """The base finds every photo of the 41 other classes, and the weak one stands last."""
    called = {**_MIXES, "Silky-bent": {"Silky-bent": 40, "Black-grass": 13, "Maize": 27}}
    called = called if named else {"a": {"a": 30}, "b": {"b": 30}}
    found = cases.build(*_grasses(called, "Maize", others=40))
    assert found is not None
    lines = _printed(cases.render(found, 100), 100)
    names = [line.partition("   ")[0] for line in lines]
    assert "label = Maize  (bar)" in names
    assert ("label = Silky-bent  (weak in try 1)" in names) is named
    assert ("mixed up: Silky-bent and Black-grass" in names) is named
    first = "those with a bar and those weak in try 1" if named else "those with a bar"
    note = f" 10 of 43 labels: {first}, then the ones the base finds least of. All are in"
    assert note in " ".join(lines)
    assert not any(re.search(r"\brows?\b|\bgroups?\b(?!\.csv)", line) for line in lines)


def test_the_table_of_a_photo_run_that_predicts_a_number_names_no_class(tmp_path: Path) -> None:
    seen = fx.album("storms", {n / 4: 20 for n in range(30)})
    truth = [str(label) for label in seen.dataset.test_target]
    start, winner = fx.passed([*truth[1:], truth[0]]), fx.passed(truth, 0.9)
    judge = _judge(seen)
    assert start.result is not None
    judge.start(start.result)
    judge.what_it_gets_wrong(_try(_CALLED["plants"]))
    found = cases.build(_finished(start, winner, best=winner), judge)
    assert found is not None
    header, *_ = cases.write(found, tmp_path).read_text().splitlines()
    assert header == "iter,label,group,where,records,off_by,bar"


# ─── through the loop ────────────────────────────────────────────────────────


def _said(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("evals: ")]


def _answers(right: float) -> ExperimentResult:
    """A photo network that gets this part of the holdout right, the last photos wrong."""
    data = _album().dataset
    truth = data.test_target.astype(str).to_numpy(dtype=object)
    said = truth.copy()
    said[round(right * len(truth)) :] = truth[0]
    result = fx.tried(data, list(said), "f1_macro").result
    assert result is not None
    return result


def _photo_run(
    *tries: tuple[float, Any],
    judge: evals.Judge | None,
    client: Scripted | None = None,
    **given: Any,
) -> SimpleNamespace:
    """A photo run through the loop: the real Supervisor on a scripted model, and sessions that
    leave these counts and get this part of the holdout right."""
    networks = ("resnet18", "convnext_tiny", "resnet50")
    sessions = []
    for (right, called), network in zip(tries, networks, strict=False):
        cell, payload = fit_cell({**RECIPE, "backbone": network}, [0.8, 0.9, 0.95], 0.9, start=BENCH)
        result = _answers(right)
        recipe = json.dumps({**payload, **({codegen.VAL_CALLED: called} if called else {})})
        kept = {**result.artifacts, codegen.RECIPE_JSON: recipe}
        cells = [Cell(c["code"], c["stdout"], "", None, "agent") for c in (cell, submit_cell(payload))]
        done = result.model_copy(update={"artifacts": kept})
        sessions.append(CodingResult(result=done, cells=cells, predictions_sha256=network))
    left = iter(sessions)
    client = client or Scripted(
        "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs",
        "next: backbone: keep the recipe and swap the backbone to convnext_tiny",
    )

    class Target:
        name = "vision-model"

        def baseline(self) -> ExperimentResult:
            base = _answers(0.5)
            kept = {**base.artifacts, codegen.RECIPE_JSON: json.dumps(BASELINE)}
            return base.model_copy(update={"artifacts": kept})

        def meta_json(self) -> bytes:
            return json.dumps({"image_size": 64}).encode()

    result = run_supervised(
        target=Target(),  # type: ignore[arg-type]
        dataset=_album().dataset,
        supervisor=vision_supervisor(client),
        make_coder=lambda: SimpleNamespace(run=lambda **_: next(left)),  # type: ignore[arg-type,return-value]
        data_summary="Images: 3800 train",
        family="vision",
        judge=judge,
        **({"terminator": MaxIterations(len(tries)), "memory": InMemoryMemory()} | given),
    )
    return SimpleNamespace(result=result, client=client)


def test_the_loop_says_it_after_the_first_try_with_counts_also_one_that_did_not_win(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        run = _photo_run((0.4, _CALLED["plants"]), (0.9, _CALLED["eurosat"]), judge=_judge())

    assert [exp.iteration for exp in run.result.history] == [1, 2]
    assert run.result.best is run.result.history[1]
    said = [r.getMessage() for r in caplog.records]
    first = said.index(f"evals: {_PLANTS[0]}")
    assert said[first : first + len(_PLANTS)] == [f"evals: {line}" for line in _PLANTS]
    assert "agent loop: iteration 1 " in said[first - 1]
    assert not any("stands out" in line for line in said)


def test_no_agent_reads_which_classes_a_network_gets_wrong(tmp_path: Path) -> None:
    """The counts go with the try into the memory, whose words the next brief is made of."""
    memory = SqliteMemory(tmp_path / "memory.db")
    try:
        run = _photo_run(
            (0.9, _CALLED["plants"]), (0.95, _CALLED["plants"]), judge=_judge(), memory=memory
        )
        kept = memory.history("vision-model", run.result.run_id)
    finally:
        memory.close()
    assert kept[0].result is not None
    assert evals.called_of(kept[0].result) == _CALLED["plants"]
    read = " ".join(message.content for seen, _ in run.client.seen for message in seen)
    assert "resnet18 64px all layers" in read
    for told in (codegen.VAL_CALLED, "Black-grass", "gets wrong", "Mixed up", "95 of 105"):
        assert told not in read


def test_a_leak_the_critic_found_names_no_class(caplog: pytest.LogCaptureFixture) -> None:
    leak = SimpleNamespace(review=lambda *_, **__: Verdict(leak=True, reason="it trains on VAL_IDX"))
    with caplog.at_level(logging.INFO):
        _photo_run((0.9, _CALLED["plants"]), judge=_judge(), critic=leak)
    assert _said(caplog) == []


@pytest.mark.parametrize(
    "judge", [None, _one_bar()], ids=["no evals could be worked out", "a table"]
)
def test_where_there_are_no_counts_or_no_judge_nothing_is_said(
    judge: evals.Judge | None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        if judge is None:
            _photo_run((0.9, _CALLED["plants"]), judge=None)
        else:
            _judged_loop(judge, (62, 60), (63, 60))
    assert not any("network" in line for line in _said(caplog))


def test_counts_that_cannot_be_read_cost_the_run_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        run = _photo_run((0.9, {"a": 3}), (0.95, _CALLED["plants"]), judge=_judge())
    assert run.result.best is run.result.history[1]
    head = "evals: which classes iteration 1 gets wrong is not known (AttributeError: "
    assert _said(caplog)[0].startswith(head)
    assert _said(caplog)[-len(_PLANTS) :] == [f"evals: {line}" for line in _PLANTS]
