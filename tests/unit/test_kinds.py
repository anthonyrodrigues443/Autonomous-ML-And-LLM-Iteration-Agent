"""What the starting prompt of a prompt run gets wrong on training records: the kinds of text
that code finds in few of them, what the screen says of them, and the groups they become."""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.adapters.data.tabular import dataset_from_frames
from iterate.core import eval_builder, eval_words, evals, kinds
from iterate.core.evals import Notes
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

pytestmark = pytest.mark.unit

_IRONY = "decide whether this tweet is ironic"
_BOTH = ("ironic", "not ironic")
_SIZES = (40, 60, 80, 100)
_BY_KIND = "It gets this kind wrong more often than other records with the same label:"
_TO_TYPE = (
    "It decides nothing until you give it a bar. To add one, type: group 1 must not get worse"
)


def _tweet(n: int, size: int) -> str:
    """A text of so many letters that no other one is like."""
    return f"{n:05d}".ljust(size, "a")


def _rows(
    many: Mapping[Any, int], sizes: Sequence[int] = _SIZES, **columns: Callable[[int], Any]
) -> pd.DataFrame:
    """So many rows of each label, with as many texts of each size in every label. ``columns``:
    a cell of another column by the number of the row in its label."""
    out: dict[str, list[Any]] = {name: [] for name in ("tweet", *columns, "verdict")}
    for label, rows in many.items():
        for n in range(rows):
            out["tweet"].append(_tweet(len(out["tweet"]), sizes[n % len(sizes)]))
            out["verdict"].append(label)
            for name, cell in columns.items():
                out[name].append(cell(n))
    return pd.DataFrame(out)


def _seen(fit: pd.DataFrame, held: pd.DataFrame | None = None, task: str = _IRONY) -> evals.Look:
    """What code sees of a prompt run at its pause. ``held``: the same rows where none is given."""
    data = dataset_from_frames(fit, fit.copy() if held is None else held, "verdict")
    return evals.look_by_names(data, asked=task)


def _halves(rows: int = 200, **more: Any) -> evals.Look:
    return _seen(_rows(dict.fromkeys(_BOTH, rows), **more))


def _asked(seen: evals.Look, wrong: Callable[[Any, int], bool], each: int = 100) -> evals.Look:
    """The same once the starting prompt has answered the first so many rows of each label.
    ``wrong``: whether it gets one wrong, from the row and how many of its kind came before it."""
    rows = [
        (at, row | {"y": label})
        for at, (row, label) in enumerate(
            zip(seen.dataset.train_features.to_dict("records"), seen.truth, strict=True)
        )
    ]
    asked, before = Counter[Any](), Counter[Any]()
    places, said = [], []
    for at, row in sorted(rows, key=lambda one: one[1]["tweet"][:5]):
        label = row["y"]
        if asked[label] == each:
            continue
        asked[label] += 1
        kind = tuple(len(x) if isinstance(x, str) and len(x) > 20 else x for x in row.values())
        other = next(x for x in seen.labels if x != label)
        places.append(at)
        said.append(other if wrong(row, before[kind]) else label)
        before[kind] += 1
    return kinds.answered(seen, places, said)


def _short(row: Any, before: int) -> bool:
    """Wrong on 15 of the 25 short ironic tweets, and on 3 of the 25 of each other size."""
    return row["y"] == "ironic" and before < (15 if len(row["tweet"]) == 40 else 3)


def _now(seen: evals.Look, now: evals.Evals | None = None) -> evals.Evals:
    """The evals code wrote at the pause, with the kinds found since."""
    pause = dataclasses.replace(seen, first=None, spots=())
    return kinds.watched(now or evals.by_code(pause), seen)


def _screen(seen: evals.Look, now: evals.Evals | None = None, *, typing: bool = True) -> Any:
    shown = kinds.lines(now or _now(seen), seen, typing=typing)
    return {head: ["".join(row) for row in rows] for head, rows in shown}


# ─── the screen ──────────────────────────────────────────────────────────────


def test_the_screen_says_what_the_starting_prompt_gets_wrong() -> None:
    seen = _asked(_halves(), _short)
    assert _screen(seen) == {
        "labels": [
            "verdict = ironic: 76 of 100 right",
            "verdict = not ironic: 100 of 100 right",
            "Most often: real ironic, said not ironic, 24 times.",
        ],
        "groups": [
            _BY_KIND,
            "  1  verdict = ironic, short texts, under 56 characters: 15 of 25 wrong, the others 9"
            " of 75.",
            _TO_TYPE,
        ],
    }
    # Every number is one of the records asked, counted by hand.
    x, first = seen.dataset.train_features, seen.first
    assert first is not None
    short = x["tweet"].iloc[first.rows].str.len().to_numpy() < 56
    its, bad = first.truth == "ironic", first.said != first.truth
    assert (int((its & short & bad).sum()), int((its & short).sum())) == (15, 25)
    assert (int((its & ~short & bad).sum()), int((its & ~short).sum())) == (9, 75)


def test_where_nobody_can_type_the_screen_names_nothing_to_type() -> None:
    pause = _halves()
    seen = _asked(pause, _short)
    last = _screen(seen, typing=False)["groups"][-1]
    assert last == "It decides nothing. The table at the end counts it for every try."
    line = "watch verdict = ironic where length(tweet) > 90"
    now = _now(seen, _typed(line, pause, evals.by_code(pause)))
    last = _screen(seen, now, typing=False)["groups"][-1]
    assert last == "They decide nothing. The table at the end counts them for every try."
    now = _typed("group 1 must not get worse", seen, now)
    last = _screen(seen, now, typing=False)["groups"][-1]
    assert last == "Only one with a bar can throw a try out."


@pytest.mark.parametrize(
    ("unit", "answer", "far"),
    [
        (0.1, lambda y: str(y + 0.25), "0.25"),
        (1000, lambda y: str(y + 2500), "2,500"),
        (1, lambda y: UNPARSEABLE, "25.2"),
    ],
    ids=["stars", "an amount", "no number at all"],
)
def test_on_a_number_the_screen_has_one_line(
    unit: float, answer: Callable[[float], str], far: str
) -> None:
    """An answer that is no number counts as the middle of the training rows, as it does where
    a try is scored, and the screen says how many were none. No kind is looked for."""
    texts = [_tweet(n, 30 + n % 40) for n in range(101)]
    rows = pd.DataFrame({"review": texts, "y": [n * unit for n in range(101)]})
    seen = evals.look_by_names(dataset_from_frames(rows, rows.copy(), "y"), asked="rate this")
    truth = seen.dataset.train_target.to_numpy(dtype=float)
    now = kinds.answered(seen, range(101), [answer(y) for y in truth])
    shown = kinds.lines(_now(now), now, typing=True)
    none = "No usable answer: 101 times, each counted as the middle training value."
    lines = [f"It is off by {far} on average.", *([none] if far == "25.2" else [])]
    assert shown == [("answers", lines)]
    assert (now.spots, _now(now).groups) == ((), ())


@pytest.mark.parametrize("wrong", [0, 3], ids=["never wrong", "wrong anywhere"])
def test_a_prompt_that_fails_nowhere_more_than_elsewhere_has_no_kind(wrong: int) -> None:
    seen = _asked(_halves(), lambda row, before: before < wrong)
    assert _now(seen).groups == ()
    shown = _screen(seen)
    assert shown["groups"] == ["Nothing stands out in these 200 records."]
    assert (len(shown["labels"]) == 2) == (wrong == 0)


def test_a_holdout_too_small_for_any_kind_is_said_to_be() -> None:
    fit = _rows(dict.fromkeys(_BOTH, 200))
    seen = _asked(_seen(fit, _rows(dict.fromkeys(_BOTH, 50))), lambda row, before: before < 9)
    assert _screen(seen)["groups"] == [
        "None: 100 holdout rows are too few to measure one. A group needs 30 with the same label."
    ]


def test_a_kind_with_too_few_holdout_rows_is_named_and_is_no_group() -> None:
    """Other kinds have enough of them, so "nothing stands out" was said."""
    wrong = dict(zip(_SIZES, (15, 0, 5, 5), strict=True))
    fit = _rows(dict.fromkeys(_BOTH, 200))
    seen = _asked(
        _seen(fit, _rows(dict.fromkeys(_BOTH, 80))),
        lambda row, before: row["y"] == "ironic" and before < wrong[len(row["tweet"])],
    )
    assert seen.spots == ()
    assert _screen(seen)["groups"] == [
        "None: verdict = ironic, short texts, under 56 characters, stands out (15 of 25 wrong, the"
        " others 10 of 75), but a group needs 30 holdout rows with the same label."
    ]


def test_texts_that_are_missing_are_a_kind() -> None:
    rows = _rows(dict.fromkeys(_BOTH, 400))
    rows.loc[rows.index % 5 == 0, "tweet"] = None
    seen = _seen(rows)
    empty = seen.dataset.train_features["tweet"].isna().to_numpy()
    places = [*np.flatnonzero(empty)[:40], *np.flatnonzero(~empty)[:160]]
    truth = seen.truth[places]
    other = {"ironic": "not ironic", "not ironic": "ironic"}
    said = [
        other[label] if label == "ironic" and n < 40 and n % 10 < 9 else label
        for n, label in enumerate(truth)
    ]
    now = kinds.answered(seen, places, said)
    assert [(spot.label, spot.words) for spot in now.spots] == [("ironic", "tweet is empty")]


# ─── which kinds are looked for ──────────────────────────────────────────────


def _kinds(frame: pd.DataFrame) -> list[str]:
    return [words for _, words in kinds._every_kind(frame.drop(columns="verdict"))]


def test_a_text_is_cut_at_the_quarters_of_its_length_alone() -> None:
    """No number of words, no word and no trait of a text: those did not hold."""
    sizes = [10, 20, 30, 40, 50]
    assert _kinds(_rows({"ironic": 50}, sizes)) == [
        "length(tweet) under 21",
        "length(tweet) over 20",
        "length(tweet) under 31",
        "length(tweet) over 30",
        "length(tweet) under 41",
        "length(tweet) over 40",
        "length(tweet) over 20, under 31",
        "length(tweet) over 30, under 41",
    ]


def test_another_column_is_cut_by_its_values_or_its_quarters() -> None:
    frame = _rows(
        {"ironic": 40},
        [30],
        source=lambda n: ("blog", "forum")[n % 2],
        likes=lambda n: n // 2,
        shouted=lambda n: n % 4 == 0,
    )
    # Every text is as long as any other, so none of them is short.
    assert _kinds(frame.assign(id=range(40))) == [
        "source is blog",
        "source is forum",
        "likes at most 4.75",
        "likes over 4.75",
        "likes at most 9.5",
        "likes over 9.5",
        "likes at most 14.25",
        "likes over 14.25",
        "likes over 4.75, at most 9.5",
        "likes over 9.5, at most 14.25",
        "shouted is False",
        "shouted is True",
    ]


def test_long_texts_that_come_back_are_told_apart_by_their_length_and_not_named() -> None:
    pages = [_tweet(n, 200 + 100 * n) for n in range(4)]
    assert _kinds(_rows({"ironic": 40}, [30], page=lambda n: pages[n % 4]))[0] == (
        "length(page) under 276"
    )
    mixed = _rows({"ironic": 40}, [30], page=lambda n: ("a", "b", "c", pages[0])[n % 4])
    assert _kinds(mixed) == ["page is a", "page is b", "page is c"]


# ─── which of them are named ─────────────────────────────────────────────────


def _named(seen: evals.Look) -> list[tuple[str, str]]:
    return [(spot.label, spot.words) for spot in seen.spots]


def _with_a_source(share: int, rows: int = 200, held: int = 200) -> evals.Look:
    """Texts of one length, so that only their source tells them apart: one row in ``share`` is
    from the forum."""
    more: dict[str, Any] = {"source": lambda n: "forum" if n % share == 0 else "blog"}
    fit = _rows(dict.fromkeys(_BOTH, rows), [30], **more)
    return _seen(fit, _rows(dict.fromkeys(_BOTH, held), [30], **more))


def _from_the_forum(wrong: int, elsewhere: int = 0) -> Callable[[Any, int], bool]:
    """Wrong on so many ironic rows from the forum, and on so many of the others."""
    return lambda row, before: (
        row["y"] == "ironic" and before < (wrong if row["source"] == "forum" else elsewhere)
    )


_FORUM = [("ironic", "source is forum")]


@pytest.mark.parametrize(("each", "named"), [(100, _FORUM), (80, [])])
def test_a_kind_needs_five_of_the_records_asked(each: int, named: list[Any]) -> None:
    """One row in twenty is from the forum, and it gets each of those wrong."""
    seen = _asked(_with_a_source(20, 800, 800), _from_the_forum(9), each)
    x, first = seen.dataset.train_features, seen.first
    assert first is not None
    inside = (x["source"].iloc[first.rows] == "forum").to_numpy() & (first.truth == "ironic")
    assert (inside.sum() >= 5) == bool(named)
    assert _named(seen) == named


@pytest.mark.parametrize(("each", "named"), [(10, _FORUM), (9, [])])
def test_a_kind_needs_five_records_outside_it_too(each: int, named: list[Any]) -> None:
    """Every second row is from the forum, and it gets the five of them wrong and no other."""
    assert _named(_asked(_with_a_source(2), _from_the_forum(5), each)) == named


@pytest.mark.parametrize(("held", "named"), [(120, _FORUM), (116, [])])
def test_a_kind_needs_thirty_holdout_rows_of_its_label(held: int, named: list[Any]) -> None:
    """One row in four of the holdout is from the forum: 30 of 120, and 29 of 116."""
    assert _named(_asked(_with_a_source(4, held=held), _from_the_forum(12))) == named


@pytest.mark.parametrize(
    ("wrong", "elsewhere", "named"),
    [(10, 10, _FORUM), (9, 10, []), (20, 36, _FORUM), (19, 36, [])],
    ids=["clear", "not clear", "clear where much is wrong", "not clear there"],
)
def test_a_kind_is_clearly_worse_than_the_rest_of_its_label(
    wrong: int, elsewhere: int, named: list[Any]
) -> None:
    """Of the 100 ironic ones asked, 25 are from the forum. One record more there makes it
    clear, where few are wrong and where half are."""
    seen = _asked(_with_a_source(4), _from_the_forum(wrong, elsewhere))
    spot = seen.spot(("source == \"forum\"", "ironic"))
    assert spot is not None
    assert (spot.clear >= kinds.CLEAR) == bool(named)
    assert _named(seen) == named


def test_a_kind_is_never_most_of_its_label() -> None:
    """Three rows in four are not from the forum, and it gets most of those wrong."""
    assert _named(_asked(_with_a_source(4), _from_the_forum(0, 50))) == []
    half = _asked(_with_a_source(2), _from_the_forum(30))
    assert _named(half) == _FORUM


def test_ten_points_are_asked_for_too() -> None:
    """Of very many records a gap of eight points is clear, and is still not named."""
    seen = _asked(_with_a_source(4, 4000, 4000), _from_the_forum(80, 0), each=4000)
    spot = seen.spot(("source == \"forum\"", "ironic"))
    assert spot is not None
    assert spot.clear > 5
    assert spot.here - spot.elsewhere == pytest.approx(0.08)
    assert _named(seen) == []


def test_of_two_kinds_that_hold_much_the_same_records_one_is_named() -> None:
    """Both the shortest quarter and the shorter half are clearly worse."""
    wrong = {40: 16, 60: 9}
    seen = _asked(
        _halves(), lambda row, before: before < wrong.get(len(row["tweet"]), 2), each=100
    )
    looked = {words for one in kinds._labels(seen) for _, words in one.kinds}
    assert {"length(tweet) under 56", "length(tweet) under 71"} <= looked
    half = seen.spot(("length(tweet) < 71", "ironic"))
    assert half is not None
    assert half.clear > kinds.CLEAR
    assert _named(seen) == [(label, "length(tweet) under 56") for label in _BOTH]


def test_at_most_three_are_named_the_most_mistakes_first() -> None:
    """Of the four that are weak the one with the fewest mistakes is left out."""
    wrong = {"ironic": {"blog": 9, "forum": 12}, "not ironic": {"blog": 10, "forum": 11}}
    fit = _rows(
        dict.fromkeys(_BOTH, 400),
        [30],
        source=lambda n: ("blog", "forum", *("mail", "chat", "news", "shop") * 2)[n % 10],
    )
    seen = _asked(
        _seen(fit), lambda row, before: before < wrong[row["y"]].get(row["source"], 0), each=150
    )
    assert [(spot.label, spot.words, kinds._mistakes(spot)) for spot in seen.spots] == [
        ("ironic", "source is forum", 12),
        ("not ironic", "source is forum", 11),
        ("not ironic", "source is blog", 10),
    ]


def test_the_most_mistakes_come_before_the_widest_gap() -> None:
    """It gets 8 of the 10 from the blog wrong and 14 of the 30 from the forum."""
    wrong = {"blog": 8, "forum": 14}
    parts = ("blog", "forum", "forum", "forum", "mail", "chat", "news", "shop", "wiki", "list")
    fit = _rows(dict.fromkeys(_BOTH, 400), [30], source=lambda n: parts[n % 10])
    seen = _asked(
        _seen(fit), lambda row, n: row["y"] == "ironic" and n < wrong.get(row["source"], 0)
    )
    assert _named(seen) == [("ironic", "source is forum"), ("ironic", "source is blog")]


def test_luck_names_a_kind_in_few_files_however_many_columns_they_have() -> None:
    """With ten columns more, 2.6 standard errors alone would name one in half of the files."""
    rng = np.random.default_rng(1)
    named = passed = 0
    for _ in range(40):
        more = {f"c{n}": rng.integers(0, 2 + n % 5, 400).__getitem__ for n in range(10)}
        fit = _rows(dict.fromkeys(_BOTH, 200), [30], **more)
        bad = rng.random(400) < 0.25
        seen = _asked(_seen(fit), lambda row, before, bad=bad: bad[int(row["tweet"][:5]) % 400])
        named += bool(seen.spots)
        labels = kinds._labels(seen)
        passed += any((one.weigh(one.missed)[1] >= kinds.CLEAR).any() for one in labels)
    assert named <= 4
    assert passed >= 12


# ─── what the records are ────────────────────────────────────────────────────


def test_a_record_with_no_reply_is_left_out_and_an_unusable_answer_is_wrong() -> None:
    seen = _halves()
    places = [*range(200)]
    truth = seen.truth[:200]
    said = [str(x) for x in truth]
    gone, bad = [3, 50, 51], [7, 8, 9, 120]
    for at in gone:
        said[at] = NO_REPLY
    for at in bad:
        said[at] = UNPARSEABLE
    now = kinds.answered(seen, places, said)
    assert now.first is not None
    assert [*now.first.rows] == [at for at in places if at not in gone]
    lost = {label: sum(truth[at] == label for at in bad) for label in _BOTH}
    asked = {
        label: sum(truth[at] == label for at in places if at not in gone) for label in _BOTH
    }
    assert _screen(now)["labels"] == [
        *(
            f"verdict = {label}: {asked[label] - lost[label]} of {asked[label]} right"
            for label in _BOTH
        ),
        "No usable answer: 4 times.",
    ]


def test_a_row_with_no_label_of_its_own_is_no_record() -> None:
    seen = _halves()
    said = [str(x) for x in seen.truth[:30]]
    now = kinds.answered(seen, [-1, -1, *range(30)], ["ironic", "ironic", *said])
    assert now.first is not None
    assert [*now.first.rows] == [*range(30)]
    assert not now.first.missed().any()


@pytest.mark.parametrize("answers", [0, 9])
def test_too_few_answers_show_nothing(answers: int) -> None:
    said = ["ironic"] * answers + [NO_REPLY] * (200 - answers)
    with pytest.raises(ValueError, match=rf"^{answers} of 200 training records got an answer$"):
        kinds.answered(_halves(), range(200), said)


def test_a_label_with_four_records_has_its_line_and_no_kind() -> None:
    """It gets each of the four wrong, and the holdout has rows enough of that label."""
    fit = _rows({"ironic": 4, "not ironic": 396}, [40, 100])
    seen = _seen(fit, _rows(dict.fromkeys(_BOTH, 200), [40, 100]))
    seen = _asked(seen, lambda row, before: row["y"] == "ironic", each=196)
    assert _screen(seen)["labels"] == [
        "verdict = ironic: 0 of 4 right",
        "verdict = not ironic: 196 of 196 right",
        "Most often: real ironic, said not ironic, 4 times.",
    ]
    assert _named(seen) == []


def test_a_text_with_one_length_for_all_has_no_kind_by_it() -> None:
    seen = _asked(_halves(sizes=[70]), lambda row, before: before % 3 == 0)
    assert _kinds(_rows(dict.fromkeys(_BOTH, 100), [70])) == []
    assert _screen(seen)["groups"] == [
        "None: these 200 records are too few or too alike to tell kinds of them apart."
    ]


def test_too_few_records_of_each_label_are_said_to_be() -> None:
    """Forty labels with nine records each, and a holdout that is large enough."""
    labels = dict.fromkeys((f"kind {n:02d}" for n in range(40)), 160)
    seen = _asked(_seen(_rows(labels), task="which is it"), lambda row, before: True, each=9)
    assert _screen(seen)["groups"] == [
        "None: these 360 records are too few or too alike to tell kinds of them apart."
    ]


# ─── the words for a length ──────────────────────────────────────────────────

_MARKS = "An emoji, or a letter with a mark on it, can count as two characters or more."


@pytest.mark.parametrize(
    ("sign", "marks"),
    [
        ("a", False),
        ("ж", False),
        ("日", False),
        ("é", False),
        ("e\u0301", True),
        ("नि", True),
        ("ที่", True),
        ("\U0001f642", False),
        ("\U0001f44d\U0001f3fd", True),
        ("\U0001f468\u200d\U0001f469\u200d\U0001f467", True),
        ("\U0001f1ee\U0001f1f3", True),
    ],
    ids=[
        *("latin", "cyrillic", "japanese", "an accent in its letter", "an accent of its own"),
        *("hindi", "thai", "a smile", "a skin tone", "a family", "a flag"),
    ],
)
def test_a_length_is_told_in_the_characters_a_rule_counts(sign: str, marks: bool) -> None:
    """As many as the rule has, and where a person counts fewer the screen says so."""

    def text(n: int, size: int) -> str:
        return f"{n:05d}{sign * size}"

    rows = _rows(dict.fromkeys(_BOTH, 200))
    each = [text(n, size) for n, size in enumerate(rows["tweet"].str.len() // 2)]
    seen = _seen(rows.assign(tweet=each))
    longest = max(map(len, each))
    seen = _asked(seen, lambda row, before: before < (15 if len(row["tweet"]) == longest else 3))
    shown = _screen(seen)["groups"]
    spot = seen.spots[0]
    over = int(spot.rule.ways[0][0].values[0])
    inside = [x for x in seen.dataset.train_features["tweet"] if len(x) > over]
    assert {len(x) for x in inside} == {longest}
    assert f"long texts, over {over} characters: 15 of 25 wrong" in shown[1]
    assert (_MARKS in shown) == marks


def test_no_mark_is_told_of_where_no_length_is() -> None:
    fit = _rows(
        dict.fromkeys(_BOTH, 200), [30], source=lambda n: "नि" if n % 4 == 0 else "ab"
    )
    seen = _asked(_seen(fit), lambda row, before: row["source"] == "नि" and before < 20)
    assert _named(seen) == [(label, "source is नि") for label in _BOTH]
    assert _MARKS not in _screen(seen)["groups"]


def test_of_two_columns_of_texts_the_screen_says_which_is_short() -> None:
    """The middle of the replies fails, and the questions are all alike."""
    fit = _rows(dict.fromkeys(_BOTH, 200), [50], reply=lambda n: _tweet(n, _SIZES[n % 4]))
    fit = fit.assign(tweet=[f"{n:05d}".ljust(50 + n % 2, "b") for n in range(len(fit))])
    seen = _asked(
        _seen(fit), lambda row, before: row["y"] == "ironic" and len(row["reply"]) == 60
    )
    (group,) = _now(seen).groups
    assert (group.shown, group.rule) == (
        "texts of middle length in reply (length(reply) over 55, under 71)",
        "length(reply) > 55 and length(reply) < 71",
    )
    assert _screen(seen)["groups"][1] == (
        "  1  verdict = ironic, texts of middle length in reply, 56 to 70 characters: 25 of 25"
        " wrong, the others 0 of 75."
    )


def test_a_kind_by_another_column_is_told_as_a_table_tells_it() -> None:
    seen = _asked(_with_a_source(4), _from_the_forum(12))
    assert _screen(seen)["groups"][1] == (
        "  1  verdict = ironic, source is forum: 12 of 25 wrong, the others 0 of 75."
    )
    (group,) = _now(seen).groups
    assert group.shown == "source is forum"


def test_a_year_is_written_as_one() -> None:
    fit = _rows(dict.fromkeys(_BOTH, 200), [30], written=lambda n: 1990 + n % 32)
    seen = _asked(_seen(fit), lambda row, before: row["y"] == "ironic" and row["written"] < 1998)
    assert _named(seen) == [("ironic", "written at most 1997")]
    assert "verdict = ironic, written at most 1997: " in _screen(seen)["groups"][1]


def test_of_many_labels_the_weakest_have_a_line_each() -> None:
    """Thirteen of them: the ten it gets wrong most, in their own order, and the rest in one."""
    labels = [f"kind {n:02d}" for n in range(13)]
    seen = _seen(_rows(dict.fromkeys(labels, 40)), task="which kind is it")
    wrong = {label: n for n, label in enumerate(labels)}
    seen = _asked(seen, lambda row, before: int(row["tweet"][:5]) % 40 < wrong[row["y"]], each=20)
    shown = _screen(seen)["labels"]
    assert shown[:10] == [f"verdict = kind {n:02d}: {20 - n} of 20 right" for n in range(3, 13)]
    assert shown[10:] == [
        "the other 3 labels: 57 of 60 right",
        "Most often: real kind 12, said kind 00, 12 times.",
    ]


@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        (0, ["all 13 labels: 260 of 260 right"]),
        (1, ["verdict = kind 07: 19 of 20 right", "the other 12 labels: 240 of 240 right"]),
    ],
)
def test_of_many_labels_the_ones_it_gets_right_share_a_line(wrong: int, said: list[str]) -> None:
    labels = [f"kind {n:02d}" for n in range(13)]
    seen = _seen(_rows(dict.fromkeys(labels, 40)), task="which kind is it")
    seen = _asked(seen, lambda row, _: 280 <= int(row["tweet"][:5]) < 280 + wrong, each=20)
    assert _screen(seen)["labels"] == said


# ─── the groups of the run ───────────────────────────────────────────────────


def _typed(line: str, seen: evals.Look, now: evals.Evals) -> evals.Evals:
    new = evals.read_line(line, now, seen)
    assert isinstance(new, evals.Evals), new
    return new


def test_the_kinds_stand_behind_what_the_user_named_at_the_pause() -> None:
    """So that no group they saw gets another number, and none stands there twice."""
    pause = _halves()
    code = evals.by_code(pause)
    now = _typed("watch verdict = not ironic where length(tweet) > 90", pause, code)
    seen = _asked(pause, _short)
    assert [group.words for group in _now(seen, now).groups] == [
        "length(tweet) over 90",
        "length(tweet) under 56",
    ]
    # The same rows under another edge.
    now = _typed("verdict = ironic where length(tweet) <= 45 must not get worse", pause, code)
    (group,) = _now(seen, now).groups
    assert (group.rule, group.by) == ("length(tweet) <= 45", "you")
    assert _screen(seen, _now(seen, now))["groups"] == [
        "Every try is counted on this one:",
        "  1  verdict = ironic, length(tweet) at most 45: 15 of 25 wrong, the others 9 of 75. It"
        " has a bar.",
    ]


def test_a_kind_the_user_took_off_at_the_pause_stays_off() -> None:
    """It stood there with the bar they gave it in an earlier run."""
    pause = _halves()
    earlier = _typed(
        "verdict = ironic where length(tweet) < 56 must not get worse", pause, evals.by_code(pause)
    )
    now = _typed("drop group 1", pause, earlier)
    seen = _asked(pause, _short)
    assert _now(seen, now).groups == ()
    assert _screen(seen, _now(seen, now))["groups"] == ["None, as you asked."]


def test_a_group_named_by_the_user_can_hold_every_record_of_its_label() -> None:
    pause = _halves()
    now = _typed("watch verdict = ironic where length(tweet) > 9", pause, evals.by_code(pause))
    seen = _asked(pause, _short)
    assert _screen(seen, _now(seen, now))["groups"] == [
        "Every try is counted on these:",
        "  1  verdict = ironic, length(tweet) over 9: no such records to compare.",
        "  2  verdict = ironic, short texts, under 56 characters: 15 of 25 wrong, the others 9 of"
        " 75.",
        "They decide nothing until you give one a bar. To add one, type: group 1 must not get"
        " worse",
    ]


def test_a_bar_on_a_kind_can_be_typed_from_there_on() -> None:
    """And a share of its own, in the numbers of the starting prompt."""
    pause = _halves()
    seen = _asked(pause, _short)
    judge = evals.Judge(_now(seen), seen)
    now = judge.read("group 1 must not get worse")
    assert isinstance(now, evals.Evals)
    assert [(bar.label, bar.group, bar.by) for bar in now.bars] == [
        ("ironic", "", "code"),
        ("ironic", "length(tweet) < 56", "you"),
    ]
    assert _screen(seen, now)["groups"][-1].endswith("the others 9 of 75. It has a bar.")
    assert judge.read("find at least 8 in 10 of group 1") != now
    assert judge.read("drop group 1") == (
        "The groups keep their numbers while a run goes. One with no bar decides nothing."
    )
    assert judge.read("group 2 must not get worse") == (
        "There is no group 2 on this screen, only 1."
    )


def test_the_line_the_screen_offers_is_always_taken() -> None:
    """It gets 24 of the 25 short ironic ones wrong, so none fewer could be seen there."""

    def nearly_every_short_one(row: Any, before: int) -> bool:
        return row["y"] == "ironic" and len(row["tweet"]) == 40 and before < 24

    seen = _asked(_halves(), nearly_every_short_one)
    now = _now(seen)
    *_, last = _screen(seen, now)["groups"]
    offer = "find at least 1 in 10 of group 1"
    assert last == f"It decides nothing until you give it a bar. To add one, type: {offer}"
    judge = evals.Judge(now, seen)
    assert isinstance(judge.read(offer), evals.Evals)
    refused = judge.read("group 1 must not get worse")
    assert str(refused).startswith("The base finds 4 of 100 there, so it can hardly get worse.")


def test_what_was_settled_at_the_pause_is_not_judged_anew_by_the_answers() -> None:
    """The main score and the reason beside it stand as they were read, though a prompt that is
    nearly always right could not win f1 of ironic by one answer."""
    pause = _halves()
    code = evals.by_code(pause)
    notes = Notes("gemma4:12b", "find jokes")
    why = "it is taken at its word"
    settled = evals.by_agent(code, pause, (), notes, mistake="missed", why=why)
    seen = _asked(pause, lambda row, before: False)

    def main(look: evals.Look) -> list[Any]:
        return dict(evals.lines(settled, look))["main"]  # type: ignore[return-value]

    assert any("f1 of verdict = ironic would be won too easily" in str(x) for x in main(pause))
    assert main(seen) == main(pause)
    assert evals.main_for("missed", seen) == evals.main_for("missed", pause) == "f1_macro"


def test_the_model_that_reads_own_words_sees_the_groups_and_every_row() -> None:
    """Of a kind with fewer than 30 records it gets no number, and no example of its columns is
    lost with the rows that were not asked."""
    pause = _seen(_rows(dict.fromkeys(_BOTH, 200), source=lambda n: "forum" if n > 180 else "x"))
    seen = _asked(pause, _short)
    said = eval_words.screen(_now(seen), seen)
    assert "of 100 with verdict = ironic it gets wrong\n" in said
    assert "  1  short texts (length(tweet) under 56)  (too few training rows to say)" in said
    columns = eval_builder._Table(seen).columns
    assert columns == eval_builder._Table(pause).columns
    assert '"forum"' in columns
