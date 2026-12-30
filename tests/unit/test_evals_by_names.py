"""The evals of a prompt run and of a photo run, written before any model has answered: which
label the task names, which score and which bars that gives, what they do to a try, and what the
pause says and takes."""

from __future__ import annotations

import dataclasses
import json
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from iterate.core import eval_words, evals
from iterate.core.evals import Bar, Danger, Notes
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE
from tests.unit import evals_fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

pytestmark = pytest.mark.unit

_IRONY = "decide whether this tweet is ironic"
_NAMES_NONE = "detect irony"
_HALVES = {"ironic": 510, "not ironic": 490}
_CRACKS = {"crack": 120, "sound": 880}
_SKIN = {"melanoma": 160, "mole": 520, "wart": 120, "keratosis": 200}
_NOTES = Notes("gemma4:12b", "sort them")
_THROWN = "A try that finds clearly fewer than the base is thrown out."
_UNLESS = _THROWN.replace(".", ", unless it saves at least as many false alarms.")
_THE_PROMPT = "The base is the prompt this run starts from."
_THE_NETWORK = "The base is the small network this run starts with."


def _by_agent(seen: evals.Look, mistake: Any = "", why: str = "w", **more: Any) -> evals.Evals:
    return evals.by_agent(evals.by_code(seen), seen, (), _NOTES, mistake=mistake, why=why, **more)


def _bars(now: evals.Evals) -> list[tuple[str, str]]:
    """Each bar as its label, and "lenient" or who put it there where that says more."""
    return [(bar.label, "lenient" if bar.lenient else bar.by) for bar in now.bars]


def _screen(now: evals.Evals, seen: evals.Look) -> dict[str, list[str]]:
    return {head: ["".join(row) for row in rows] for head, rows in evals.lines(now, seen)}


def _typed(line: str, seen: evals.Look, now: evals.Evals | None = None) -> Any:
    return evals.read_reply(line, now or evals.by_code(seen), seen)


# ─── the label a task names ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("task", "labels", "named"),
    [
        (_IRONY, ("ironic", "not ironic"), "ironic"),
        ("find the tweets that are not ironic", ("ironic", "not ironic"), "not ironic"),
        ("not ironic means NOT IRONIC", ("ironic", "not ironic"), "not ironic"),
        ("say whether it is ironic or not ironic", ("ironic", "not ironic"), "ironic"),
        ('answer "NOT_toxic" or "toxic"', ("toxic", "not_toxic"), "toxic"),
        ("spam or non-spam?", ("Non-Spam", "spam"), "spam"),
        ("ist das ironisch oder nicht ironisch", ("ironisch", "nicht ironisch"), "ironisch"),
        ("讽刺还是不讽刺", ("讽刺", "不讽刺"), "讽刺"),
        # A third label named, and one that only begins like a no.
        ("ironic, not ironic or a quote", ("ironic", "not ironic", "quote"), ""),
        ("is it notable or able", ("notable", "able"), ""),
        ("is this noise or ise", ("noise", "ise"), ""),
        ("Is it Toxic?", ("toxic", "not toxic"), "toxic"),
        ("does this message describe a side effect?", ("side_effect", "nothing"), "side_effect"),
        ("answer side_effect or say so", ("side effect", "nothing"), "side effect"),
        ("is this hate speech", ("hate", "hate speech", "neither"), "hate speech"),
        ("is this review positive or negative", ("positive", "negative"), ""),
        (_NAMES_NONE, ("ironic", "not ironic"), ""),
        ("is this tweet non-ironic, unironic or ironical", ("ironic", "not ironic"), ""),
        ("say 1 if it is ironic and 0 if not", ("0", "1"), ""),
        ("answer yes or no", ("yes", "no"), ""),
        ("say true or false", ("true", "false"), ""),
        ("is this part ok", ("ok", "broken"), ""),
        ("is this part broken", ("ok", "broken"), "broken"),
        ("is this part broken or ok", ("ok", "broken"), ""),
        ("say yes, no or maybe", ("yes", "no", "maybe"), ""),
        ("antworte ja oder nein", ("ja", "nein"), ""),
        ("is this email spam", ("spam", "ham"), "spam"),
        ("is this email spam or not", ("spam", "not spam"), "spam"),
        ("is this email spam or not", ("spam", "no"), "spam"),
        ("is this email spam or not", ("spam", "other"), "spam"),
        ("sort this ticket like any other", ("bill", "bug", "other"), ""),
        ("say how bad the pain is, none if there is none", ("none", "mild", "severe"), ""),
        ("say how soon a doctor has to see them", ("urgent", "soon", "routine"), ""),
        ("say how soon to see an urgent one", ("urgent", "soon", "routine"), "urgent"),
        ("say how toxic this comment is", ("toxic", "fine"), "toxic"),
        # By chance: no rule on words can tell it from an urgent message.
        ("which team handles this support request", ("sales", "support", "billing"), "support"),
        ("entscheide, ob dieser Tweet ironisch ist", ("ironisch", "nicht ironisch"), "ironisch"),
        ("реши, ироничный ли этот твит", ("ироничный", "обычный"), "ироничный"),
        ("判断这条推文是否讽刺", ("讽刺", "不讽刺"), "讽刺"),
        ("判断这条推文不讽刺", ("讽刺", "不讽刺"), "不讽刺"),
        ("回答是或否", ("是", "否"), ""),
        ("这条评论是广告吗", ("是", "否"), ""),
        ("이 메일이 스팸인지 말해 줘", ("스팸", "정상"), "스팸"),
        ("บอกว่าข้อความนี้เป็นสแปมหรือไม่", ("สแปม", "ปกติ"), "สแปม"),
        ("find C++ questions", ("C++", "Rust"), "C++"),
        ("is this ham, or not", ("-", "ham"), "ham"),
        ("", ("ironic", "not ironic"), ""),
    ],
)
def test_the_one_label_a_task_names_is_read_from_its_words(
    task: str, labels: tuple[str, ...], named: str
) -> None:
    assert fx.asked(task, dict.fromkeys(labels, 100)).named == named


def test_the_task_is_kept_as_typed_on_one_line_and_its_label_stands_first() -> None:
    seen = fx.asked("  decide whether\n this tweet   is ironic ", _HALVES)
    assert (seen.asked, seen.pair) == (_IRONY, ("ironic", "not ironic"))
    # The one with fewer rows stands first where the task names none, as on a table.
    assert fx.asked(_NAMES_NONE, _HALVES).pair == ("not ironic", "ironic")


def test_a_label_the_task_names_and_no_training_row_has_is_no_side_of_a_mistake() -> None:
    held = {"ham": 60, "spam": 60, "phish": 40}
    seen = fx.asked("is this mail phish", {"ham": 100, "spam": 100}, held)
    assert (seen.named, seen.pair) == ("phish", ("spam", "ham"))
    now = _by_agent(seen, "neither")
    shown = _screen(now, seen)
    assert shown["main"][0] == "f1_macro, the average of f1 over the labels"
    assert shown["main"][-1] == (
        "Is one of them worse? Type: to say ham where verdict = spam is worse   or: to say spam"
        " where verdict = ham is worse"
    )
    why = "No bar, because no training row has verdict = {}, so only the main score decides."
    assert shown["important"][0].startswith(f"{why.format('phish')} To add one, type: verdict = ")
    # No model reads a label that only the holdout has.
    said = eval_words.screen(now, seen)
    assert why.format("a rare one") in said
    assert "phish" not in said


def test_a_table_counts_the_labels_of_its_training_rows_as_it_did() -> None:
    held = ["ham"] * 60 + ["spam"] * 60 + ["phish"] * 40
    table = evals.look_at(fx.sides(["ham", "spam"] * 100, held))
    shown = _screen(evals.by_code(table, "f1_macro"), table)
    assert shown["main"][0] == "f1_macro, the average of f1 over both labels, as you asked."


def test_a_label_too_few_to_count_leaves_a_table_judged_by_the_other_two() -> None:
    """By names it counts: nobody knows yet whether it is the one that must not be missed."""
    many = {"ham": 300, "spam": 60, "phish": 20}
    kinds = [label for label, n in many.items() for _ in range(n)]
    table = evals.look_at(fx.sides(kinds, kinds))
    assert evals.by_code(table).main == "f1 of spam"
    assert evals.by_code(fx.asked("Which kind of mail is it?", many, many)).main == "f1_macro"


def test_what_a_label_means_is_weighed_again_for_three_labels_only_by_names() -> None:
    many = {"ham": 60, "spam": 60, "phish": 60}
    kinds = [label for label, n in many.items() for _ in range(n)]
    table = evals.look_at(fx.sides(kinds, kinds))
    names = fx.asked("Which kind of mail is it?", many, many)
    for look, weighed in ((table, False), (names, True)):
        old = evals.by_code(look)
        notes = Notes(means=(evals.Meaning("phish", "it wants a password", "you"),))
        assert evals.meaning_typed(old, dataclasses.replace(old, notes=notes), look) is weighed


def test_a_table_with_few_holdout_rows_of_every_label_says_what_it_said() -> None:
    table = evals.look_at(fx.sides(["ham", "spam"] * 100, ["ham", "spam"] * 10))
    (line,) = _screen(evals.by_code(table, "accuracy"), table)["important"]
    assert line == "No bar, because no label is rare, so only the main score decides."


def test_the_paths_of_photos_are_cut_out_before_anything_is_looked_at() -> None:
    data = fx.album("walls", _CRACKS).dataset
    assert data.features == []
    assert (data.train_features.shape, data.test_features.shape) == ((1000, 0), (500, 0))


def test_a_table_and_a_photo_run_name_no_label() -> None:
    assert (fx.look().asked, fx.look().by_names, fx.look().named) == (None, False, "")
    seen = fx.album("crack", _CRACKS)
    assert (seen.named, seen.by_names, seen.rows) == ("", True, "photos")


def test_an_example_with_no_answer_is_no_label() -> None:
    data = fx.texts_of(_HALVES, _HALVES)
    empty = data.train_target.mask(np.arange(1000) < 300)
    for run in ({"asked": _IRONY}, {"photos": "tweets"}):
        seen = evals.look_by_names(dataclasses.replace(data, train_target=empty), **run)
        assert (len(seen.truth), seen.dataset.n_train, seen.dataset.n_test) == (700, 700, 1000)
        assert sorted(seen.shares.index) == ["ironic", "not ironic"]
        assert seen.pair is not None


# ─── the main score ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("make", [fx.asked, fx.album], ids=["prompt", "photos"])
@pytest.mark.parametrize(
    ("rows", "missed", "alarm"),
    [
        ({"a rose": 510, "a daisy": 490}, "f1_macro", "f1_macro"),
        ({"a rose": 100, "a daisy": 200}, "f1_macro", "f1_macro"),
        ({"a rose": 100, "a daisy": 201}, "f1 of a rose", "precision of a rose"),
        ({"a rose": 120, "a daisy": 880}, "f1 of a rose", "precision of a rose"),
    ],
    ids=["half", "a third", "just under a third", "rare"],
)
def test_only_a_label_under_a_third_of_the_rows_has_a_score_of_its_own(
    make: Callable[..., evals.Look], rows: dict[str, int], missed: str, alarm: str
) -> None:
    seen = make("which flower is this", rows)
    assert seen.pair is not None
    assert seen.pair[0] == min(rows, key=rows.__getitem__)
    got = [evals.main_for(mistake, seen) for mistake in ("missed", "false alarm", "neither")]
    assert got == [missed, alarm, "f1_macro"]


def test_a_common_label_that_the_task_names_has_no_score_of_its_own_either() -> None:
    seen = fx.asked("is this part fine", {"fine": 880, "damaged": 120})
    assert seen.pair == ("fine", "damaged")
    assert [evals.main_for(m, seen) for m in ("missed", "false alarm")] == ["f1_macro"] * 2


@pytest.mark.parametrize("make", [fx.asked, fx.album], ids=["prompt", "photos"])
@pytest.mark.parametrize(
    ("rows", "main"),
    [
        ({"a rose": 510, "a daisy": 490}, "f1_macro"),
        ({"a rose": 120, "a daisy": 880}, "f1 of a rose"),
        (_SKIN, "f1_macro"),
        ({n / 4: 20 for n in range(30)}, "mae"),
    ],
    ids=["two labels", "a rare one of two", "four labels", "a number"],
)
def test_code_picks_the_score_with_nobody_asked(
    make: Callable[..., evals.Look], rows: dict[Any, int], main: str
) -> None:
    now = evals.by_code(make("which one is this", rows))
    assert (now.main, now.main_by, now.groups, now.danger) == (main, "code", (), None)


@pytest.mark.parametrize("metric", ["f1", "precision", "recall", "jaccard"])
def test_a_plain_score_on_a_prompt_run_is_about_the_label_the_task_names(metric: str) -> None:
    seen = fx.asked(_IRONY, _HALVES)
    now = evals.by_code(seen, metric)
    assert (now.main, now.main_by) == (f"{metric} of ironic", "command")
    assert _screen(now, seen)["main"][0] == (
        f"{metric} of verdict = ironic, the label your task names, because you typed {metric} and"
        f" no label. For the other, type: main is {metric} of not ironic (in a script: --metric"
        f' "{metric} of not ironic").'
    )
    assert _typed(f"main is {metric}", seen).main == f"{metric} of ironic"
    assert _typed(f"main is {metric} of not ironic", seen).main == f"{metric} of not ironic"


def test_a_plain_score_is_about_the_last_label_where_the_task_names_none() -> None:
    for seen in (fx.asked(_NAMES_NONE, _HALVES), fx.album("ironic", _HALVES)):
        now = evals.by_code(seen, "f1")
        assert now.main == "f1 of not ironic"
        assert now.why.startswith("the label that sorts last, because you typed f1 and no label.")


@pytest.mark.parametrize(
    ("metric", "main"),
    [("accuracy", "accuracy"), ("f1_macro", "f1_macro"), ("f1 of not ironic", "f1 of not ironic")],
)
def test_a_score_that_needs_no_label_is_the_one_typed(metric: str, main: str) -> None:
    now = evals.by_code(fx.asked(_IRONY, _HALVES), metric)
    assert (now.main, now.why) == (main, "as you asked")


def test_a_plain_score_over_more_labels_stays_an_average() -> None:
    seen = fx.asked("is this melanoma", _SKIN)
    assert seen.named == "melanoma"
    assert evals.by_code(seen, "f1").main == "f1_macro"
    macro = evals.look_by_names(fx.texts_of(_HALVES, _HALVES), "macro", asked=_IRONY)
    assert evals.by_code(macro).main == "f1_macro"


def test_a_prompt_run_takes_only_scores_a_prompt_can_give() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    says = "needs probabilities, which a prompt run cannot produce. Pick a label metric such as f1,"
    for metric in ("roc_auc", "log_loss", "average_precision"):
        said = f"That cannot be the main score: '{metric}' {says} accuracy or f1_macro."
        assert _typed(f"main is {metric}", seen) == said
    can = "Some that can: accuracy, f1, f1_macro, precision, recall"
    assert _typed("main is rmse", seen).endswith(can)
    # A network gives probabilities.
    assert _typed("main is roc_auc", fx.album("cracks", _CRACKS)).main == "roc_auc"


def test_a_score_these_photos_cannot_have_is_refused_with_those_they_can() -> None:
    said = _typed("main is brier", fx.album("skin", _SKIN))
    why = "brier cannot score a 4-class label; choose one of accuracy"
    assert said.startswith(f"That cannot be the main score: {why}")


# ─── the bars ────────────────────────────────────────────────────────────────

_ALARM = [("ironic", "lenient"), ("not ironic", "code")]


@pytest.mark.parametrize(
    ("seen", "mistake", "main", "bars"),
    [
        (lambda: fx.asked(_IRONY, _HALVES), "missed", "f1_macro", [("ironic", "code")]),
        (lambda: fx.asked(_IRONY, _HALVES), "neither", "f1_macro", [("ironic", "code")]),
        (lambda: fx.asked(_IRONY, _HALVES), "false alarm", "f1_macro", _ALARM),
        # The named label is the rare one, or the other one is.
        (
            lambda: fx.asked("is it junk", {"junk": 100, "real": 900}),
            *("missed", "f1 of junk", [("junk", "code")]),
        ),
        (
            lambda: fx.asked("is it junk", {"junk": 100, "real": 900}),
            *("false alarm", "precision of junk", [("junk", "lenient"), ("real", "code")]),
        ),
        (
            lambda: fx.asked("is it junk", {"junk": 700, "real": 300}),
            *("missed", "f1_macro", [("junk", "code")]),
        ),
        # The task names none.
        (lambda: fx.asked(_NAMES_NONE, _HALVES), "missed", "f1_macro", [("not ironic", "code")]),
        (lambda: fx.asked(_NAMES_NONE, _HALVES), "false alarm", "f1_macro", [("ironic", "code")]),
        (lambda: fx.asked(_NAMES_NONE, _HALVES), "neither", "f1_macro", []),
        (
            lambda: fx.asked("say 1 or 0", {"1": 510, "0": 490}),
            *("false alarm", "f1_macro", [("1", "code")]),
        ),
        # Photos.
        (lambda: fx.album("walls", _CRACKS), "missed", "f1 of crack", [("crack", "code")]),
        (
            lambda: fx.album("walls", _CRACKS),
            *("false alarm", "precision of crack", [("crack", "lenient"), ("sound", "code")]),
        ),
        (lambda: fx.album("walls", _CRACKS), "neither", "f1_macro", [("crack", "code")]),
        (
            lambda: fx.album("food", {"edible": 400, "poisonous": 600}),
            *("false alarm", "f1_macro", [("poisonous", "code")]),
        ),
        (lambda: fx.album("pets", {"cat": 500, "dog": 500}), "neither", "f1_macro", []),
    ],
    ids=[
        *("named, a miss", "named, neither", "named, a false alarm", "named and rare, a miss"),
        *("named and rare, a false alarm", "named, the other rare"),
        *("none named, a miss", "none named, a false alarm"),
        *("none named, neither", "codes, a false alarm", "photos, a miss", "photos, a false alarm"),
        *("photos, neither, one rare", "photos, no rare one", "photos, neither"),
    ],
)
def test_the_worse_of_two_mistakes_gives_the_score_and_the_bars(
    seen: Callable[[], evals.Look], mistake: str, main: str, bars: list[tuple[str, str]]
) -> None:
    look = seen()
    now = _by_agent(look, mistake)
    assert (now.main, _bars(now), now.mistake) == (main, bars, mistake)
    # The same from the mouth of the user, and from an earlier run on these rows.
    if mistake != "neither":
        line = f"{evals.to_say(mistake, look)} is worse"
        typed = _typed(line, look)
        assert (typed.main, _bars(typed), typed.main_by) == (main, bars, "you")
        assert evals.again(evals.Evals.read(typed.kept()), evals.by_code(look), look) == typed
    kept = evals.Evals.read(json.loads(json.dumps(now.kept())))
    assert evals.again(kept, evals.by_code(look), look) == now


def test_with_nobody_asked_only_the_named_label_or_the_rare_one_has_a_bar() -> None:
    assert _bars(evals.by_code(fx.asked(_IRONY, _HALVES))) == [("ironic", "code")]
    assert _bars(evals.by_code(fx.asked(_NAMES_NONE, _HALVES))) == []
    assert _bars(evals.by_code(fx.album("walls", _CRACKS))) == [("crack", "code")]


def test_a_named_label_keeps_its_bar_beside_every_typed_score() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    for metric in ("accuracy", "f1", "f1 of not ironic", "recall of not ironic"):
        assert _bars(evals.by_code(seen, metric)) == [("ironic", "code")]
    # On precision alone three sure answers win, so there it may only lose what it saves.
    assert _bars(evals.by_code(seen, "precision")) == [("ironic", "lenient")]
    both = [("ironic", "code"), ("not ironic", "lenient")]
    assert _bars(evals.by_code(seen, "precision of not ironic")) == both
    # This score picks by it already.
    assert _bars(evals.by_code(seen, "recall")) == []


_KILLS, _HARMLESS = Danger("melanoma", "it kills"), Danger("", "nobody is hurt")


@pytest.mark.parametrize(
    ("task", "danger", "bars"),
    [
        (None, _KILLS, [("melanoma", "agent")]),
        (None, _HARMLESS, [("wart", "code")]),
        (None, None, [("wart", "code")]),
        ("is this melanoma", _HARMLESS, [("melanoma", "code"), ("wart", "code")]),
        ("is this a mole", _KILLS, [("melanoma", "agent"), ("mole", "code")]),
        ("is this melanoma", _KILLS, [("melanoma", "agent")]),
    ],
    ids=[
        *("one must not be missed", "none must not", "nobody asked"),
        *("named, and none must not", "named, and another must not"),
        "named, and that one must not",
    ],
)
def test_of_more_labels_the_dangerous_one_takes_the_place_of_the_rare_one(
    task: str | None, danger: Danger | None, bars: list[tuple[str, str]]
) -> None:
    seen = fx.album("skin", _SKIN) if task is None else fx.asked(task, _SKIN)
    assert seen.rare == "wart"
    now = _by_agent(seen, danger=danger)
    assert (now.main, _bars(now)) == ("f1_macro", bars)
    kept = evals.Evals.read(json.loads(json.dumps(now.kept())))
    assert evals.again(kept, evals.by_code(seen), seen) == now
    # Another main score leaves it where it is, and one that is dropped brings no other.
    assert _bars(_typed("main is accuracy", seen, now)) == bars
    gone = _typed(f"drop the bar on {seen.target} = {bars[0][0]}", seen, now)
    assert _bars(_typed("main is accuracy", seen, gone)) == bars[1:]


def test_the_dangerous_label_has_its_bar_beside_a_score_of_probabilities_too() -> None:
    """As a bar that is typed has. Code puts none on there."""
    seen = fx.album("skin", _SKIN)
    code = evals.by_code(seen, "roc_auc_ovr")
    assert _bars(code) == []
    now = evals.by_agent(code, seen, (), _NOTES, danger=_KILLS)
    assert (now.main, _bars(now)) == ("roc_auc_ovr", [("melanoma", "agent")])


# ─── what the bars do to a try ───────────────────────────────────────────────


def _pass(seen: evals.Look, **finds: int) -> np.ndarray:
    """A pass that finds so many records of each label, and calls the others by another one's
    name. ``_`` stands for a space."""
    truth = seen.dataset.test_target.astype(str).to_numpy(dtype=object)
    said = truth.copy()
    for name, many in finds.items():
        label = name.replace("_", " ")
        other = next(x for x in seen.labels if x != label)
        its = np.flatnonzero(truth == label)
        assert many <= len(its)
        said[its[many:]] = other
    return said


def _judged(
    seen: evals.Look, now: evals.Evals, start: Sequence[Any], answers: Sequence[Any]
) -> str | None:
    """Why this try can never win, beside a base with the answers ``start``."""
    judge = evals.Judge(now, seen)
    begun = fx.passed(start).result
    assert begun is not None
    judge.start(begun)
    return judge.stamp(fx.passed(answers))


_FEWER = "finds clearly fewer with verdict = {} than the base"
_TOO_FEW_SAVED = " without saving as many false alarms"


@pytest.mark.parametrize(
    ("mistake", "finds", "told"),
    [
        # The base finds 160 of 255 ironic tweets and 160 of 245 others.
        ("missed", {"ironic": 120, "not_ironic": 230}, _FEWER.format("ironic")),
        ("neither", {"ironic": 120, "not_ironic": 230}, _FEWER.format("ironic")),
        ("missed", {"ironic": 230, "not_ironic": 120}, None),
        ("false alarm", {"ironic": 120, "not_ironic": 230}, None),
        ("false alarm", {"ironic": 120, "not_ironic": 200}, None),
        (
            *("false alarm", {"ironic": 120, "not_ironic": 199}),
            _FEWER.format("ironic") + _TOO_FEW_SAVED,
        ),
        ("false alarm", {"ironic": 230, "not_ironic": 120}, _FEWER.format("not ironic")),
    ],
    ids=[
        *("a miss is worse", "neither is worse", "more of the named one"),
        *("fewer of it for fewer false alarms", "it saves as many", "it saves one too few"),
        "a false alarm is worse and there are more",
    ],
)
def test_a_try_on_a_prompt_run_is_held_to_the_worse_mistake(
    mistake: str, finds: dict[str, int], told: str | None
) -> None:
    seen = fx.asked(_IRONY, _HALVES)
    start = _pass(seen, ironic=160, not_ironic=160)
    assert _judged(seen, _by_agent(seen, mistake), start, _pass(seen, **finds)) == told


def test_a_try_on_photos_of_two_classes_is_held_to_the_worse_mistake() -> None:
    seen = fx.album("food", {"edible": 400, "poisonous": 600})
    start, eats = _pass(seen, edible=150, poisonous=250), _pass(seen, edible=195, poisonous=200)
    loses = "finds clearly fewer with label = poisonous than the base"
    assert _judged(seen, _by_agent(seen, "false alarm"), start, eats) == loses
    assert _judged(seen, _by_agent(seen, "neither"), start, eats) is None


def test_a_try_on_more_classes_is_held_to_the_dangerous_one_and_not_to_the_rare_one() -> None:
    seen = fx.album("skin", _SKIN)
    start = _pass(seen, melanoma=60, wart=50)
    misses, loses = _pass(seen, melanoma=30, wart=50), _pass(seen, melanoma=60, wart=20)
    kills, none = (_by_agent(seen, danger=Danger(x, "w")) for x in ("melanoma", ""))
    gone = "finds clearly fewer with label = {} than the base"
    assert _judged(seen, kills, start, misses) == gone.format("melanoma")
    assert _judged(seen, kills, start, loses) is None
    assert _judged(seen, none, start, misses) is None
    assert _judged(seen, none, start, loses) == gone.format("wart")


@pytest.mark.parametrize(
    ("others", "saves"),
    [(199, "only 39 false alarms"), (161, "only 1 false alarm"), (160, "no false alarm")],
)
def test_the_person_reads_how_many_false_alarms_a_try_saves(others: int, saves: str) -> None:
    seen = fx.asked(_IRONY, _HALVES)
    judge = evals.Judge(_by_agent(seen, "false alarm"), seen)
    begun = fx.passed(_pass(seen, ironic=160, not_ironic=160)).result
    assert begun is not None
    judge.start(begun)
    one = fx.passed(_pass(seen, ironic=120, not_ironic=others))
    judge.stamp(one)
    (verdict,) = judge.broken[one.id]
    says = "finds 120 of the 255 with verdict = ironic, the base 160, and saves"
    assert verdict.why == f"{says} {saves}"


@pytest.mark.parametrize(("alarms", "told"), [(15, None), (16, _TOO_FEW_SAVED)])
def test_the_bar_on_a_precise_label_counts_no_mix_up_of_the_others(
    alarms: int, told: str | None
) -> None:
    """The try finds 15 melanomas fewer and calls 40 patches moles that the base had right."""
    seen = fx.album("skin", _SKIN)
    now = evals.by_code(seen, "precision of melanoma")
    assert _bars(now) == [("melanoma", "lenient"), ("wart", "code")]
    truth = seen.dataset.test_target.astype(str).to_numpy(dtype=object)
    its, moles, patches = (np.flatnonzero(truth == x) for x in ("melanoma", "mole", "keratosis"))

    def says(found: int, false: int) -> np.ndarray:
        said = truth.copy()
        said[its[found:]], said[moles[:false]] = "mole", "melanoma"
        return said

    other = says(45, alarms)
    other[patches[:40]] = "mole"
    loses = "finds clearly fewer with label = melanoma than the base"
    assert _judged(seen, now, says(60, 30), other) == (told and f"{loses}{told}")


def test_a_loss_that_a_lenient_bar_lets_through_can_be_refused_with_a_typed_line() -> None:
    """A strict bar of the user's takes its place."""
    seen = fx.asked(_IRONY, _HALVES)
    judge = evals.Judge(_by_agent(seen, "false alarm"), seen)
    begun = fx.passed(_pass(seen, ironic=160, not_ironic=160)).result
    assert begun is not None
    judge.start(begun)
    winner = fx.passed(_pass(seen, ironic=120, not_ironic=230))
    assert judge.stamp(winner) is None
    line = judge.offer(None, winner)
    assert line == "verdict = ironic must not get worse"
    strict = judge.read(line)
    assert isinstance(strict, evals.Evals)
    assert _bars(strict) == [("not ironic", "code"), ("ironic", "you")]
    assert winner.id in judge.again(strict, [winner])[0].broken


# ─── records with no answer, and answers with no number ──────────────────────


def test_a_record_the_provider_never_answered_counts_for_no_side_of_a_bar() -> None:
    """A slow provider would get a good try thrown out."""
    seen = fx.asked(_IRONY, _HALVES)
    start, right = _pass(seen, ironic=200), _pass(seen)
    cut = right.copy()
    cut[np.flatnonzero(cut == "ironic")[:80]] = NO_REPLY
    now = _by_agent(seen, "missed")
    assert _judged(seen, now, start, cut) is None
    # Left out of the base's pass, a record is no win for the try.
    empty = start.copy()
    empty[np.flatnonzero(start == "ironic")[:80]] = NO_REPLY
    judge = evals.Judge(now, seen)
    begun = fx.passed(empty).result
    assert begun is not None
    judge.start(begun)
    fewer = fx.passed(_pass(seen, ironic=150))
    assert judge.stamp(fewer) == _FEWER.format("ironic")
    (verdict,) = judge.broken[fewer.id]
    assert (verdict.found, verdict.records, verdict.against) == (70, 175, 120)


def test_a_reply_that_never_came_saves_no_false_alarm() -> None:
    """The try finds 40 ironic tweets fewer, and 40 false alarms of the base got no reply."""
    seen = fx.asked(_IRONY, _HALVES)
    start, fewer = _pass(seen, ironic=160, not_ironic=160), _pass(seen, ironic=120, not_ironic=160)
    truth = seen.dataset.test_target.astype(str).to_numpy(dtype=object)
    fewer[np.flatnonzero((fewer == "ironic") & (truth != "ironic"))[:40]] = NO_REPLY
    told = _FEWER.format("ironic") + _TOO_FEW_SAVED
    assert _judged(seen, _by_agent(seen, "false alarm"), start, fewer) == told


def test_a_number_the_user_typed_is_held_against_the_answered_records_alone() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    now = _typed("find at least 9 in 10 of verdict = ironic", seen)
    cut = _pass(seen, ironic=250)
    cut[np.flatnonzero(cut == "ironic")[:80]] = NO_REPLY
    assert _judged(seen, now, _pass(seen, ironic=200), cut) is None


def test_who_paid_for_a_win_counts_no_record_without_an_answer() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    judge = evals.Judge(evals.by_code(seen), seen)
    cut = _pass(seen, not_ironic=200)
    cut[np.flatnonzero(cut == "ironic")[:80]] = NO_REPLY
    of = {p.label: (p.records, p.before, p.after) for p in judge.paid(_pass(seen), cut)}
    # 45 of the others were called ironic, and some of those are among the 80.
    assert of["ironic"] == (175, 175, 175)
    assert judge.who_paid(fx.passed(_pass(seen)), fx.passed(cut)) == [
        f"Worse than try 1: 45 fewer of the {of['not ironic'][0]} with verdict = not ironic."
    ]


_STARS = {n / 4: 20 for n in range(30)}


def test_an_unusable_rating_is_the_training_median_in_a_bar() -> None:
    """As the score has it. It cannot be read as a number, and ended the judging of the run."""
    seen = fx.asked("rate this review", _STARS)
    judge = evals.Judge(dataclasses.replace(evals.by_code(seen), bars=(Bar("", by="you"),)), seen)
    truth = seen.dataset.test_target.to_numpy()
    begun = fx.passed([str(x + 0.1) for x in truth]).result
    assert begun is not None
    judge.start(begun)
    answers = [str(x) for x in truth]
    assert judge.stamp(fx.passed([UNPARSEABLE, NO_REPLY, *answers[2:]])) is None
    bad = fx.passed([UNPARSEABLE] * 200 + answers[200:])
    assert judge.stamp(bad) == "is clearly further off on the rows where  than the base"
    (verdict,) = judge.broken[bad.id]
    middle = float(np.median(seen.dataset.train_target))
    assert verdict.found == pytest.approx(np.abs(truth[:200] - middle).sum() / 300)


# ─── the pause ───────────────────────────────────────────────────────────────


def test_the_screen_of_a_prompt_run() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    assert _screen(_by_agent(seen, "missed", "a joke is taken at its word"), seen) == {
        "your data": [
            "49 of 100 rows have verdict = not ironic. No column tells much about it by itself.",
            "tweet is different on every row.",
        ],
        "main": [
            "f1_macro, the average of f1 over both labels",
            "I assume you use this to sort them.",
            "The worse mistake is then to say not ironic where verdict = ironic: a joke is taken at"
            " its word.",
            "f1 of verdict = ironic would be won too easily, because a try that says ironic for"
            " every row gets 0.68, so both labels count.",
            "Something else? Type: the other mistake is worse   or: I use it to ...",
        ],
        "important": [
            f"Code put a bar on verdict = ironic, because your task names it. {_THROWN}",
            _THE_PROMPT,
        ],
        "measured": ["accuracy, and f1, precision and recall of every label. They decide nothing."],
        "groups": [
            "None yet, because no model has answered your rows. Once the starting prompt has, the run "
            "looks for some."
        ],
    }


def test_the_screen_says_what_a_false_alarm_changes() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    shown = _screen(_by_agent(seen, "false alarm", "a plain word is laughed at"), seen)
    assert shown["main"][3] == (
        "precision of verdict = ironic would be won too easily, because a try could win by saying"
        " ironic on a few sure rows only, so both labels count."
    )
    assert shown["important"] == [
        f"Code put a bar on verdict = ironic, because your task names it. {_UNLESS}",
        "Code put a bar on verdict = not ironic, because that is what the worse mistake loses."
        f" {_THROWN}",
        _THE_PROMPT,
    ]


def test_the_screen_of_photos_of_two_classes() -> None:
    seen = fx.album("walls", _CRACKS)
    assert _screen(_by_agent(seen, "false alarm", "a sound wall is torn down"), seen) == {
        "main": [
            "precision of label = crack: of 100 photos a try calls crack, how many are",
            "I assume you use this to sort them.",
            "The worse mistake is then to say crack where label = sound: a sound wall is torn"
            " down.",
            "Something else? Type: the other mistake is worse   or: I use it to ...",
            "Careful: where the base calls about as many photos crack by mistake as it finds, a try"
            " that says crack on a few sure photos only can win on it.",
        ],
        "important": [
            "Code put a bar on label = crack, because a try could win by saying crack on a few sure"
            f" photos only. {_UNLESS}",
            "Code put a bar on label = sound, because that is what the worse mistake loses."
            f" {_THROWN}",
            _THE_NETWORK,
        ],
        "measured": [
            "accuracy, and f1, precision and recall of every label. They decide nothing.",
            "roc_auc, average_precision, log_loss and brier too, where a try's model gives them.",
        ],
        "classes": [
            "After the first try you see which ones its network gets wrong or mixes up most.",
        ],
    }


@pytest.mark.parametrize(
    ("rows", "danger", "important"),
    [
        (
            _SKIN,
            Danger("melanoma", "it is a cancer that kills"),
            [f"label = melanoma must not be missed: it is a cancer that kills. {_THROWN}"],
        ),
        (_SKIN, Danger("melanoma", ""), [f"label = melanoma must not be missed. {_THROWN}"]),
        (
            _SKIN,
            Danger("", "a wrong name hurts nobody"),
            [
                "Code put a bar on label = wart, because a better f1_macro can hide a loss there."
                f" {_THROWN}",
                "I name no one label that must not be missed: a wrong name hurts nobody.",
            ],
        ),
        (
            {**_SKIN, "melanoma": 40},
            Danger("melanoma", "it is a cancer that kills"),
            [
                "Code put a bar on label = wart, because a better f1_macro can hide a loss there."
                f" {_THROWN}",
                "label = melanoma must not be missed: it is a cancer that kills. It has too few"
                " holdout photos for a bar.",
            ],
        ),
    ],
    ids=["one", "with no reason", "none", "one with few photos"],
)
def test_the_screen_says_which_class_must_not_be_missed(
    rows: dict[str, int], danger: Danger, important: list[str]
) -> None:
    seen = fx.album("skin", rows)
    shown = _screen(_by_agent(seen, danger=danger), seen)
    assert shown["important"] == [*important, _THE_NETWORK]
    few = "Too few holdout photos for a bar: label = melanoma (20). 30 are needed."
    assert (few in shown["main"]) == (rows["melanoma"] == 40)


@pytest.mark.parametrize(
    ("seen", "metric", "says"),
    [
        (
            lambda: fx.asked(_NAMES_NONE, _HALVES),
            None,
            "No bar, because your task names no single label and none is rare, so only the main"
            " score decides. To add one, type: verdict = ironic must not get worse",
        ),
        (
            lambda: fx.asked("say which kind this is", {f"kind {n}": 40 for n in range(41)}),
            None,
            "No bar, because no label has 30 holdout rows, so only the main score decides.",
        ),
        (
            lambda: fx.album("kinds", {f"kind {n}": 40 for n in range(41)}),
            None,
            "No bar, because no label has 30 holdout photos, so only the main score decides.",
        ),
        (
            lambda: fx.asked(_IRONY, _HALVES, {"ironic": 20, "not ironic": 200}),
            None,
            "No bar, because verdict = ironic has too few holdout rows, so only the main score"
            " decides. To add one, type: verdict = not ironic must not get worse",
        ),
        (
            lambda: fx.asked(_IRONY, _HALVES),
            "recall",
            "No bar, because the main score already counts how many of them are found, so only the"
            " main score decides. To add one, type: verdict = ironic must not get worse",
        ),
        (
            lambda: fx.album("pets", {"cat": 500, "dog": 500}),
            None,
            "No bar, because no label is rare, so only the main score decides. To add one, type:"
            " label = cat must not get worse",
        ),
        (
            lambda: fx.album("walls", {"crack": 40, "sound": 900}),
            None,
            "No bar, because label = crack has too few holdout photos, so only the main score"
            " decides. To add one, type: label = sound must not get worse",
        ),
        (
            lambda: fx.album("walls", _CRACKS),
            "roc_auc",
            "No bar, because roc_auc ranks the photos and does not count who is found: a try that"
            " finds no label = crack at all can win. To stop that, type: label = crack must not get"
            " worse",
        ),
        (
            lambda: fx.asked("rate this review", _STARS),
            None,
            "No bar, because a number has no rare label to lose, so only the main score decides.",
        ),
    ],
    ids=[
        *("none named", "41 labels", "41 classes", "named, few rows", "recall"),
        *("photos, none rare", "photos, few of one"),
        *("photos, probabilities", "a rating"),
    ],
)
def test_a_missing_bar_says_why(
    seen: Callable[[], evals.Look], metric: str | None, says: str
) -> None:
    look = seen()
    now = evals.by_code(look, metric)
    assert (now.bars, _screen(now, look)["important"]) == ((), [says])
    line = says.partition("type: ")[2]
    assert not line or isinstance(_typed(line, look, now), evals.Evals)
    dropped = dataclasses.replace(evals.by_code(look), bars=(), off=(("", ""),))
    asked_for = _screen(dropped, look)["important"][0].startswith("No bar, as you asked,")
    assert asked_for == (metric is not None)


_ALIKE = {"ant": 250, "bee": 250, "cat": 250, "melanoma": 250}


def test_the_screen_where_nothing_is_dangerous_and_nothing_is_rare() -> None:
    harmless = Danger("", "nobody is hurt")
    seen = fx.album("pets", _ALIKE)
    assert _screen(_by_agent(seen, danger=harmless), seen)["important"] == [
        "No bar, because no label is rare, so only the main score decides. To add one, type: label"
        " = ant must not get worse",
        "I name no one label that must not be missed: nobody is hurt.",
    ]
    seen = fx.asked("which animal is it", _ALIKE)
    assert _screen(_by_agent(seen, danger=harmless), seen)["important"] == [
        "No bar, because your task names no single label and none is rare, so only the main score"
        " decides. To add one, type: verdict = ant must not get worse",
        "I name no one label that must not be missed: nobody is hurt.",
    ]


@pytest.mark.parametrize("make", [fx.asked, fx.album], ids=["prompt", "photos"])
def test_a_dropped_bar_on_the_dangerous_label_is_no_bar_as_you_asked(
    make: Callable[..., evals.Look],
) -> None:
    seen = make("which one is it", _ALIKE)
    now = _by_agent(seen, danger=_KILLS)
    assert _bars(now) == [("melanoma", "agent")]
    gone = _typed(f"drop the bar on {seen.target} = melanoma", seen, now)
    (says,) = _screen(gone, seen)["important"]
    assert says.startswith("No bar, as you asked, so only the main score decides. To add one, ")


def test_a_dangerous_label_with_few_photos_is_said_to_have_too_few_once() -> None:
    seen = fx.album("plants", dict.fromkeys(("hemlock", "nettle", "daisy"), 60), {"daisy": 20})
    now = _by_agent(seen, danger=Danger("hemlock", "it is poison"))
    assert _screen(now, seen)["important"] == [
        "No bar, because label = hemlock has too few holdout photos, so only the main score"
        " decides.",
        "label = hemlock must not be missed: it is poison.",
    ]


def test_a_dangerous_label_whose_recall_is_the_main_score_is_named_with_no_bar() -> None:
    must = "must not be missed: it kills."
    for seen, bars in (
        (fx.album("skin", _SKIN), []),
        (fx.asked("is this a mole", _SKIN), [("mole", "code")]),
    ):
        code = evals.by_code(seen, "recall of melanoma")
        now = evals.by_agent(code, seen, (), _NOTES, danger=_KILLS)
        assert _bars(now) == bars
        shown = _screen(now, seen)["important"]
        if bars:
            counts = "The main score counts how many of them are found."
            assert shown[1:] == [f"verdict = melanoma {must} {counts}", _THE_PROMPT]
        else:
            assert shown[0].startswith("No bar, because the main score already counts how many of")
            assert shown[1:] == [f"label = melanoma {must}"]


def test_a_photo_run_that_predicts_a_number_names_no_class() -> None:
    seen = fx.album("storms", _STARS)
    shown = _screen(evals.by_code(seen), seen)
    assert [*shown] == ["main", "important", "measured"]
    assert shown["main"] == [
        "mae, how far off a prediction of label is on average, because it reads in the unit of your"
        " column. The lowest wins."
    ]


def _every_line(seen: evals.Look, now: evals.Evals) -> list[str]:
    """All that a photo run can show or say back about these evals."""
    lines = [
        *(f"label = {x} must not get worse" for x in seen.labels),
        *("label = crack where width > 3 must not get worse", "watch width > 300", "drop group 1"),
        *("watch label = crack", "watch the dark ones", "only watch width > 300", "drop all bars"),
        *("find at least 8 in 10 of label = crack", "group 1 must not get worse", "help", "ok"),
        *("find at least 8 in 10 of the dark ones", "the dark ones must not get worse", "undo"),
        *("main is f1", "main is accuracy", "main is precision", "main is roc_auc", "main is f2"),
        *("the other mistake is worse", "both are as bad", "I use it to sort them"),
        *("to say sound where label = crack is worse", "to say crack where label = sound is worse"),
        *("crack means a line in the wall", "image is empty must not get worse", "drop all groups"),
    ]
    changed = [x for line in lines if isinstance(x := _typed(line, seen, now), evals.Evals)]
    assert len(changed) > 5
    out = []
    for one in (now, *changed):
        out += ["".join(row) for _, rows in evals.lines(one, seen) for row in rows]
        out += [*evals.for_later(now, one, seen), json.dumps(one.kept())]
        out += [eval_words.screen(one, seen), evals.read_back(now, one, seen)]
    for line in lines:
        said = _typed(line, seen, now)
        out += [said] if isinstance(said, str) else []
        out.append(evals.can_read(now, seen, line))
        run = evals.Judge(now, seen).read(line)
        out += [run] if isinstance(run, str) else []
    return out


@pytest.mark.parametrize(
    ("rows", "danger"),
    [
        (_CRACKS, None),
        ({"crack": 40, "sound": 900}, None),
        ({**_SKIN, "crack": 50}, Danger("crack", "the roof falls")),
        ({**_SKIN, "crack": 300}, Danger("", "nobody is hurt")),
    ],
    ids=["two classes", "few of one", "a dangerous one with few photos", "none"],
)
def test_a_photo_run_shows_no_path_and_speaks_of_no_row(
    rows: dict[str, int], danger: Danger | None
) -> None:
    seen = fx.album("walls", rows)
    mistakes = ("",) if seen.pair is None else ("missed", "false alarm", "neither")
    for now in (evals.by_code(seen), *(_by_agent(seen, m, danger=danger) for m in mistakes)):
        for text in _every_line(seen, now):
            assert not re.search(r"private|/|\.png|fit|held\b", text.replace(" / ", " ")), text
            speaks = re.sub(r'has no columns|no group|"group', "", text)
            assert not re.search(r"\b(?:rows?|columns?)\b", speaks), text


_NO_COLUMNS = (
    "photo run has no columns, so a bar can stand on a class only, such as: label = sound must not"
    " get worse"
)


@pytest.mark.parametrize(
    "typed",
    [
        "watch width > 300",
        "label = crack where width > 3 must not get worse",
        "only watch the ones where it is dark",
        "find at least 8 in 10 of image is empty",
    ],
)
def test_a_rule_typed_on_a_photo_run_is_refused_with_the_true_reason(typed: str) -> None:
    seen = fx.album("walls", _CRACKS)
    assert _typed(typed, seen) == f"A {_NO_COLUMNS}"
    assert isinstance(_typed("label = sound must not get worse", seen), evals.Evals)
    assert evals.Judge(evals.by_code(seen), seen).read(typed) == f"A {_NO_COLUMNS}"


def test_own_words_on_a_photo_run_are_left_to_the_agent_with_the_reason_beside_them() -> None:
    seen = fx.album("walls", _CRACKS)
    typed = "the cracks must not get worse"
    assert _typed(typed, seen) is None
    said = evals.can_read(evals.by_code(seen), seen, typed)
    assert said.startswith(f"I could not read that: a {_NO_COLUMNS}. I can read: yes, no, ")


def test_no_line_can_name_some_photos_where_a_number_is_predicted() -> None:
    said = _typed("watch width > 300", fx.album("storms", _STARS))
    assert said == "A photo run has no columns, so no line can name some of the photos"


_HAS = "Group 1 has a bar, as you asked"


@pytest.mark.parametrize(
    ("typed", "groups", "bar"),
    [
        (
            "watch length(tweet) < 50",
            [
                "Every try is counted on these. They decide nothing until you give one a bar.",
                "with verdict = ironic",
                "  1  length(tweet) under 50  (no number yet)",
                "with verdict = not ironic",
                "  2  length(tweet) under 50  (no number yet)",
            ],
            [],
        ),
        (
            "verdict = ironic where length(tweet) < 50 must not get worse",
            ["  1  length(tweet) under 50  (no number yet)  has a bar"],
            [f"{_HAS}. A try that finds clearly fewer there than the base is thrown out."],
        ),
        (
            "find at least 8 in 10 of verdict = ironic where length(tweet) < 50",
            ["  1  length(tweet) under 50  (no number yet)  has a bar"],
            [
                f"{_HAS}: a try must find at least 80 of 100 there. If the base misses it, a try"
                " that reaches it wins, even with a lower main score."
            ],
        ),
    ],
    ids=["watched", "a bar", "a number"],
)
def test_a_group_typed_on_a_prompt_run_is_said_to_have_no_number_yet(
    typed: str, groups: list[str], bar: list[str]
) -> None:
    """It is held to its holdout rows, and those are there before any model has answered."""
    seen = fx.asked(_IRONY, _HALVES)
    now = _typed(typed, seen)
    shown = _screen(now, seen)
    assert shown["groups"][-len(groups) :] == groups
    assert [line for line in shown["important"] if line.startswith("Group")] == bar
    # While the run goes the same line gives the same.
    assert evals.Judge(evals.by_code(seen), seen).read(typed) == now


def test_a_group_typed_on_a_prompt_run_needs_its_holdout_rows() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    assert _typed("verdict = ironic where length(tweet) < 5 must not get worse", seen) == (
        "The holdout has 0 rows with verdict = ironic where length(tweet) under 5, and a bar"
        " needs 30."
    )


def test_a_group_typed_on_a_prompt_run_comes_back_in_the_next_one() -> None:
    """The kinds that code found do not: they are of the model that was asked then."""
    seen = fx.asked(_IRONY, _HALVES)
    typed = "verdict = ironic where length(tweet) < 50 must not get worse"
    kind = evals.Group("length(tweet) > 9", "ironic", "length(tweet) over 9", "long texts")
    for writer in (Notes(), _NOTES):
        pause = dataclasses.replace(evals.by_code(seen), notes=writer, by="agent")
        run = _typed(typed, seen, pause)
        run = _typed('watch verdict = ironic where tweet contains "5"', seen, run)
        run = dataclasses.replace(run, groups=(*run.groups, kind))
        saved = evals.without_kinds(evals.Evals.read(json.loads(json.dumps(run.kept()))), seen)
        now = evals.again(saved, evals.by_code(seen), seen)
        assert [group.words for group in now.groups] == [
            "length(tweet) under 50",
            "tweet contains 5",
        ]
        assert _bars(now) == [("ironic", "code"), ("ironic", "you")]
        assert now.aside is None
        # One of code's own that the user gave a bar is theirs, with the name it had.
        held = evals.Bar("ironic", kind.rule, by="you", words=kind.words)
        barred = dataclasses.replace(run, groups=(kind,), bars=(*run.bars, held))
        now = evals.again(evals.without_kinds(barred, seen), evals.by_code(seen), seen)
        assert [group.shown for group in now.groups] == ["long texts (length(tweet) over 9)"]


def test_a_table_brings_every_group_of_an_earlier_run_back() -> None:
    saved = evals.by_code(fx.look())
    assert saved.groups
    assert evals.without_kinds(saved, fx.look()) is saved


def test_a_line_on_the_two_mistakes_says_photos_where_there_are_more_classes() -> None:
    for typed in ("the other mistake is worse", "I use it to find cancer"):
        assert _typed(typed, fx.album("skin", _SKIN)) == (
            "The worse mistake can set the main score only where there are two labels, each with 30"
            " holdout photos or more. To set it, type: main is accuracy"
        )


def test_the_change_of_a_mistake_is_read_back_without_the_bars_that_come_with_it() -> None:
    seen = fx.asked(_IRONY, _HALVES)
    old = _by_agent(seen, "missed")
    new = _typed("the other mistake is worse", seen, old)
    assert (new.main, _bars(new)) == (old.main, _ALARM)
    assert evals.read_as(old, new, seen) == (
        "main is f1_macro. The worse mistake is then to say ironic where verdict = not ironic"
    )


# ─── what is kept ────────────────────────────────────────────────────────────


def test_what_must_not_be_missed_is_kept_and_a_table_keeps_what_it_kept_before() -> None:
    seen = fx.album("skin", _SKIN)
    kept = _by_agent(seen, danger=_KILLS).kept()
    assert kept["must_not_be_missed"] == {"label": "melanoma", "why": "it kills"}
    irony = fx.asked(_IRONY, _HALVES)
    alarm = _by_agent(irony, "false alarm")
    assert [bar["lenient"] for bar in alarm.kept()["bars"]] == [True, False]
    assert evals.Evals.read(json.loads(json.dumps(alarm.kept()))).bars == alarm.bars
    table = evals.by_agent(evals.by_code(fx.look()), fx.look(), (), _NOTES, mistake="missed")
    assert [*table.kept()] == [
        *("main", "why", "bars", "groups", "by", "main_by", "worse_mistake", "taken_off"),
        "eval_builder",
    ]
    (bar,) = table.kept()["bars"]
    assert [*bar] == ["label", "group", "at_least", "by", "words", "lenient"]


def test_what_every_holdout_row_is_reaches_no_model() -> None:
    seen = fx.asked(_IRONY, _HALVES, {"ironic": 40})
    now = evals.by_code(seen)
    says = (
        "Careful: every holdout row a try is scored on has verdict = ironic, so no score can tell a"
        " good try from one that always says it."
    )
    assert says in _screen(now, seen)["main"]
    assert "every holdout" not in eval_words.screen(now, seen)


def test_no_count_of_the_holdout_reaches_a_model_from_a_photo_run() -> None:
    held = {**_SKIN, "melanoma": 17, "mole": 333, "Ann Lee": 11}
    seen = fx.album("skin", {**_SKIN, "melanoma": 40, "Ann Lee": 5}, held)
    now = _by_agent(seen, danger=_KILLS)
    said = eval_words.screen(now, seen)
    few = "Too few holdout photos for a bar: label = melanoma and 1 more. 30 are needed."
    assert few in said
    assert not re.search(r"\b(?:17|333|11)\b|Ann", said)
    few = _typed("label = melanoma must not get worse", seen)
    assert few == "The holdout has 17 photos with label = melanoma, and a bar needs 30."
    says = "There are too few photos with label = melanoma for a bar."
    assert evals.without_counts(few) == says


# ─── where a sentence or a rule was untrue ───────────────────────────────────


def _uneven(*labels: str) -> tuple[dict[str, int], dict[str, int]]:
    """Training and holdout rows of three labels, the first one rare."""
    sides = ((60, 240, 700), (18, 72, 210))
    fit, held = (dict(zip(labels, side, strict=True)) for side in sides)
    return fit, held


@pytest.mark.parametrize(
    "look",
    [
        lambda: fx.asked("triage", *_uneven("emergency", "soon", "self care")),
        lambda: fx.album("skin", *_uneven("melanoma", "mole", "wart")),
    ],
    ids=["prompt", "photos"],
)
def test_of_three_labels_no_single_one_decides(look: Callable[[], evals.Look]) -> None:
    """Two have enough holdout rows, and the third is the one that must not be missed."""
    assert evals.by_code(look()).main == "f1_macro"


@pytest.mark.parametrize(
    ("task", "labels", "named"),
    [
        ("Was this text written by AI?", ("AI", "human"), "AI"),
        ("Find the P1 tickets", ("P1", "P2", "P3"), "P1"),
        ("Is it a legal question?", ("Legal", "IT", "Sales"), "Legal"),
        ("Answer yes or no", ("yes", "no"), None),
        ("Is it OK?", ("OK", "NO"), None),
        # As the file spells it, where the task writes it as a name.
        ("Was this text written by AI?", ("ai", "human"), "ai"),
        ("Find the P1 tickets", ("p1", "p2", "p3"), "p1"),
        ("say whether it is legal or for the desk", ("it", "no"), None),
        # With a hyphen behind it: both are there, so neither is the one.
        ("Is this text AI-generated or written by a human?", ("AI", "human"), None),
        ("Is it spam-like or ham?", ("spam", "ham"), None),
        ("Is it spam or non-spam?", ("spam", "ham"), "spam"),
    ],
)
def test_a_label_of_two_capitals_is_named_by_a_task(
    task: str, labels: tuple[str, ...], named: str | None
) -> None:
    assert (fx.asked(task, dict.fromkeys(labels, 300)).named or None) == named


def test_the_rest_of_a_routing_prompt_gets_no_bar_by_its_rarity() -> None:
    """A start that sends too much to `other` finds most of it, and a better prompt fewer."""
    many = {"billing": 300, "technical": 300, "sales": 200, "account": 200, "other": 100}
    seen = fx.asked("route this message", many)
    now = evals.by_code(seen)
    assert now.bars == ()
    (why, *_) = _screen(now, seen)["important"]
    assert why.startswith(
        "No bar, because the rarest label, verdict = other, is for what fits no other, so only the"
        " main score decides."
    )


def test_a_label_no_model_was_told_of_is_named_where_none_must_not_be_missed() -> None:
    """The rarest one is often the dangerous one. The model that reads typed words is not told."""
    many = {"melanoma": 40, "mole": 3000, "wart": 1500, "keratosis": 500}
    held = {"melanoma": 8, "mole": 600, "wart": 300, "keratosis": 100}
    seen = fx.album("skin", many, held)
    code = evals.by_code(seen)
    now = evals.by_agent(code, seen, (), Notes("m"), danger=Danger("", "nobody is hurt"))
    assert (
        "I name no one label that must not be missed: nobody is hurt. I was not told of"
        " label = melanoma: too few training photos have it."
    ) in _screen(now, seen)["important"]
    assert "melanoma" not in eval_words.screen(now, seen)


def test_of_many_labels_no_model_was_told_of_five_are_named_and_the_rest_counted() -> None:
    many = {"mole": 3000, "wart": 1500} | {f"rare {n}": 5 for n in range(12)}
    seen = fx.album("skin", many, {"mole": 600, "wart": 300} | {f"rare {n}": 1 for n in range(12)})
    now = evals.by_agent(evals.by_code(seen), seen, (), Notes("m"), danger=Danger("", ""))
    (said,) = (line for line in _screen(now, seen)["important"] if "I was not told of" in line)
    assert said.count("label = rare") == 5
    assert " and 7 more: too few training photos have it." in said


def test_of_two_classes_a_rare_none_is_an_answer_and_no_rest() -> None:
    walls = {"crack": 480, "none": 120}
    seen = fx.album("bridge walls", walls, {label: many // 2 for label, many in walls.items()})
    code = evals.by_code(seen)
    assert (code.main, [bar.label for bar in code.bars]) == ("f1 of none", ["none"])
    both = evals.with_mistake(code, seen, "neither", "both are as bad", "agent")
    assert [bar.label for bar in both.bars] == ["none"]


@pytest.mark.parametrize(
    ("look", "groups"),
    [
        (
            lambda: fx.asked("rate it", {n / 4: 20 for n in range(30)}),
            "None: where a number is predicted the run looks for none.",
        ),
        (
            lambda: fx.asked("is it ironic", dict.fromkeys(_HALVES, 160), dict.fromkeys(_HALVES, 40)),
            "None: this file is too small to measure one. A group needs 30 holdout rows with the"
            " same label.",
        ),
        (
            lambda: fx.asked("is it ironic", dict.fromkeys(_HALVES, 500)),
            "None yet, because no model has answered your rows. Once the starting prompt has, the"
            " run looks for some.",
        ),
    ],
    ids=["a rating", "a small holdout", "enough rows"],
)
def test_the_pause_promises_groups_only_where_the_run_can_find_some(
    look: Callable[[], evals.Look], groups: str
) -> None:
    seen = look()
    assert _screen(evals.by_code(seen), seen)["groups"] == [groups]


def test_a_meaning_typed_while_a_prompt_run_goes_goes_on_to_the_agents() -> None:
    """The prompt can say it. On photos nobody can, so there the person is told that."""
    seen = fx.asked("is it ironic", {"ironic": 500, "not ironic": 500})
    judge = evals.Judge(evals.by_code(seen), seen)
    for line in (
        "ironic means the writer says the opposite",
        "not ironic = serious",
        "we use it to flag posts, so when in doubt say ironic",
    ):
        assert judge.read(line) is None, line
    seen = fx.album("walls", _CRACKS)
    said = evals.Judge(evals.by_code(seen), seen).read("crack means a line of 2 mm")
    assert "changes nothing" in str(said)
