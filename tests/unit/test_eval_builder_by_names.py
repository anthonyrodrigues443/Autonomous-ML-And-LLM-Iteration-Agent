"""The Eval Builder where no model has answered yet: what it asks on a prompt run and on a photo
run, how it reads the reply, and that no path and no rare name reaches its model."""

from __future__ import annotations

import dataclasses
import re
import threading
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import eval_builder, eval_words, evals
from iterate.core.eval_builder import (
    EvalBuilder,
    Stopped,
    bars_told,
    can_ask,
    can_read,
    told_by_names,
)
from iterate.core.evals import Danger, Meaning, Notes
from tests.unit import evals_fixtures as fx
from tests.unit.test_eval_builder import Clock, Model, written

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit

_IRONY = "decide whether this tweet is ironic"
_HALVES = {"ironic": 510, "not ironic": 490}
_CRACKS = {"crack": 120, "sound": 880}
_SKIN = {"melanoma": 160, "mole": 520, "wart": 120, "keratosis": 200}
_STARS = {n / 4: 20 for n in range(30)}
_SYSTEM = (
    "You are the Eval Builder. Before any model is tried on this data, you decide how every model"
    " will be judged. You do not build models."
)
_THE_QUESTION = (
    "WHICH ONE COSTS THE PERSON WHO OWNS THIS DATA MORE? You cannot ask that person, so think of"
    " what they most likely do with the model's answer, and judge by that. Your whole reply is four"
    " lines like these, with your own words in place of the capitals:"
)
_OF_MORE = (
    "A model will sometimes overlook a label. IS A PERSON IN DANGER WHEN THAT HAPPENS? Your whole"
    " reply is a line for each label, and one line at the end, like these, with your own words in"
    " place of the capitals:\n"
    "LABEL: when it is overlooked, WHAT THEN HAPPENS, in at most eight words. Danger: yes OR no\n"
    "most dangerous to overlook: LABEL OR none, because WHY, in one short sentence of everyday"
    " words\n"
    "Danger means that somebody can be hurt, fall sick or die. A wrong list, a bad sale, a lost"
    " customer or a wrong count is no danger. Where no label says yes, or most of them do, write"
    " none."
)


def _labels(many: int, rows: int = 100) -> dict[str, int]:
    return {f"kind {n:02}": rows for n in range(many)}


_FREE_TEXT = {f"kind {n}": 1 for n in range(100)}


# ─── when it is asked ────────────────────────────────────────────────────────


@pytest.mark.parametrize("make", [fx.asked, fx.album], ids=["prompt", "photos"])
@pytest.mark.parametrize(
    ("rows", "held", "asks", "typed", "reads"),
    [
        (_HALVES, None, True, False, True),
        (_SKIN, None, True, True, True),
        ({**_SKIN, "wart": 20, "mole": 30}, None, True, True, True),
        ({"crack": 40, "sound": 900}, None, False, False, True),
        ({**_labels(3), "kind 00": 900}, {**_labels(3, 10), "kind 00": 90}, False, False, True),
        (_labels(40), None, True, True, True),
        (_labels(41), None, False, False, True),
        (_STARS, None, False, False, True),
        (_FREE_TEXT, _labels(3, 40) | {"kind 1": 40}, False, False, False),
    ],
    ids=[
        *("two labels", "four", "four, two of them judged", "two, one judged"),
        *("three, one judged", "forty", "more than forty", "a number", "free text"),
    ],
)
def test_it_is_asked_wherever_two_labels_can_be_judged(
    make: Callable[..., evals.Look],
    rows: dict[Any, int],
    held: dict[Any, int] | None,
    asks: bool,
    typed: bool,
    reads: bool,
) -> None:
    """A typed score settles which of two mistakes is worse, and not which of more labels must not
    be missed. Its reader is there where it has nothing to decide too."""
    look = make("which kind is this", rows, held)
    assert can_ask(look, evals.by_code(look)) is asks
    metric = "mae" if look.numbers else "accuracy"
    assert can_ask(look, evals.by_code(look, metric)) is typed
    assert can_read(look) is reads


# ─── what it is asked ────────────────────────────────────────────────────────


def test_on_a_prompt_run_the_question_of_tables_has_the_task_in_front_of_it() -> None:
    model = Model(
        question="they use it to: find jokes\nworse mistake: real ironic, said not ironic, because"
        " a joke is taken at its word"
    )
    out = written(model, fx.asked(_IRONY, _HALVES))
    (sent,) = model.sent
    assert (sent.step, sent.tools, sent.temperature, sent.most) == ("question", [], 0.0, 360)
    system, user = (message.content for message in sent.messages)
    assert system == _SYSTEM
    assert user == (
        "WHAT THE MODEL IS ASKED FOR EACH ROW\n"
        "decide whether this tweet is ironic\n\n"
        "THE DATA\n"
        "49 of 100 rows have verdict = not ironic. No column tells much about it by itself.\n\n"
        "THE COLUMNS (target: verdict)\n"
        "tweet: 1000 different texts, none of them common\n\n"
        "THE TWO MISTAKES A MODEL CAN MAKE\n"
        "- real not ironic, said ironic: really verdict = not ironic, and the model says verdict ="
        " ironic\n"
        "- real ironic, said not ironic: really verdict = ironic, and the model says verdict = not"
        " ironic\n\n"
        f"{_THE_QUESTION}\n"
        "they use it to: WHAT THEY MOST LIKELY DO WITH THE ANSWER, in a few everyday words\n"
        "real not ironic, said ironic: WHAT THEN HAPPENS, AND WHO PAYS, in a few everyday words\n"
        "real ironic, said not ironic: WHAT THEN HAPPENS, AND WHO PAYS, in a few everyday words\n"
        "worse mistake: real not ironic, said ironic OR real ironic, said not ironic OR neither,"
        " because WHY, in one short sentence of everyday words"
    )
    assert (out.main, out.mistake, out.by, out.main_by) == ("f1_macro", "missed", "agent", "agent")
    assert out.notes == Notes("gemma4:12b", "find jokes")
    assert out.why == "a joke is taken at its word"


def test_a_whole_prompt_typed_as_the_task_leaves_room_for_the_question() -> None:
    model = Model(question="worse mistake: neither, because both cost the same")
    written(model, fx.asked(f"{_IRONY}. {'Think of the tone. ' * 900}", _HALVES))
    text = model.sent[0].messages[1].content or ""
    head = f"WHAT THE MODEL IS ASKED FOR EACH ROW\n{_IRONY}. Think of the tone. "
    assert text.startswith(head)
    task, _, rest = text.partition("...\n\nTHE DATA\n")
    assert 2990 < len(task.partition("\n")[2]) <= 2997
    assert "THE TWO MISTAKES A MODEL CAN MAKE" in rest


def test_on_a_photo_run_it_has_the_folder_and_the_share_of_each_class_in_front_of_it() -> None:
    model = Model(question="they use it to: check walls\nworse mistake: real crack, said sound")
    out = written(model, fx.album("bridge walls", _CRACKS))
    (sent,) = model.sent
    assert (sent.messages[1].content or "").startswith(
        "THE PHOTOS\n"
        "1,000 training photos in the folder `bridge walls`, sorted into classes:\n"
        "crack: 12 of 100\n"
        "sound: 88 of 100\n\n"
        "THE TWO MISTAKES A MODEL CAN MAKE\n"
        "- real sound, said crack: really label = sound, and the model says label = crack\n"
    )
    assert (out.main, out.mistake) == ("f1 of crack", "missed")


@pytest.mark.parametrize(
    ("look", "front"),
    [
        (
            lambda: fx.asked("sort this note on a spot", _SKIN),
            "WHAT THE MODEL IS ASKED FOR EACH ROW\nsort this note on a spot\n\nTHE DATA\n"
            "verdict has 4 labels, from mole (52 of 100 rows) to wart (12 of 100). No column tells"
            " much about it by itself.\n\nTHE COLUMNS (target: verdict)\n"
            "tweet: 1000 different texts, none of them common",
        ),
        (
            lambda: fx.album("skin", _SKIN),
            "THE PHOTOS\n1,000 training photos in the folder `skin`, sorted into classes:\n"
            "wart: 12 of 100\nmelanoma: 16 of 100\nkeratosis: 20 of 100\nmole: 52 of 100",
        ),
    ],
    ids=["prompt", "photos"],
)
def test_of_more_labels_it_is_asked_which_one_is_dangerous_to_overlook(
    look: Callable[[], evals.Look], front: str
) -> None:
    model = Model(
        danger="wart: it stays. Danger: no\nmelanoma: a cancer grows. Danger: yes\n"
        "keratosis: it itches. Danger: no\nmole: nothing. Danger: no\n"
        "most dangerous to overlook: melanoma, because it is a cancer that kills"
    )
    said: list[str] = []
    out = written(model, look(), say=said.append)
    (sent,) = model.sent
    assert (sent.step, sent.tools, sent.temperature, sent.most) == ("danger", [], 0.0, 400)
    system, user = (message.content for message in sent.messages)
    assert system == _SYSTEM
    assert user == f"{front}\n\nTHE LABELS\nwart\nmelanoma\nkeratosis\nmole\n\n{_OF_MORE}"
    assert said == ["weighed what happens when a label is overlooked"]
    assert out.danger == Danger("melanoma", "it is a cancer that kills")
    assert [(bar.label, bar.by) for bar in out.bars] == [("melanoma", "agent")]
    assert (out.main, out.main_by, out.by, out.mistake) == ("f1_macro", "code", "agent", "")
    assert out.notes is not None
    assert out.notes.seen == (
        *("wart: it stays. Danger: no", "melanoma: a cancer grows. Danger: yes"),
        *("keratosis: it itches. Danger: no", "mole: nothing. Danger: no"),
    )


def test_a_typed_score_stays_while_it_is_asked_about_more_labels() -> None:
    look = fx.album("skin", _SKIN)
    model = Model(danger="most dangerous to overlook: melanoma, because it kills")
    out = EvalBuilder(model).write(look, evals.by_code(look, "accuracy"))
    assert (out.main, out.main_by, out.why) == ("accuracy", "command", "as you asked")
    assert [bar.label for bar in out.bars] == ["melanoma"]


# ─── labels that are codes ───────────────────────────────────────────────────

_CODES = {"1": 510, "0": 490}


def test_what_a_code_stands_for_is_read_from_the_task_before_the_question() -> None:
    task = "answer 1 if the tweet is ironic and 0 if it means what it says"
    model = Model(
        means="A: the tweet means what it says\nB: the tweet is ironic",
        question="they use it to: find jokes\nworse mistake: real 1, said 0, because it is lost",
    )
    look = fx.asked(task, _CODES)
    out = written(model, look)
    assert [sent.step for sent in model.sent] == ["means", "question"]
    asked, question = model.sent
    assert asked.last.startswith(f"WHAT THE MODEL IS ASKED FOR EACH ROW\n{task}\n\nTHE DATA\n")
    values = "THE VALUES OF verdict\nA. verdict = 0 (49 of 100 rows)\nB. verdict = 1 (51 of 100"
    assert values in asked.last
    zero, one = "the tweet means what it says", "the tweet is ironic"
    assert f"- real 0, said 1: really {zero}, and the model says {one}" in question.last
    assert out.notes is not None
    assert out.notes.means == (Meaning("0", zero), Meaning("1", one))
    # The fewer rows are 0, so a 1 that is lost is a false alarm of a 0.
    assert (look.pair, out.mistake) == (("0", "1"), "false alarm")
    assert [bar.label for bar in out.bars] == ["1"]
    shown = dict(evals.lines(out, look))["your data"][-1]
    assert shown == f"I read verdict = 0 as: {zero}; 1 as: {one}. Wrong? Type: 0 means ..."


def test_a_code_that_no_task_explains_is_asked_twice_and_left_open() -> None:
    model = Model(means="A: verdict 0\nB: verdict 1", question="worse mistake: neither")
    look = fx.asked("label this tweet", _CODES)
    out = written(model, look)
    assert [sent.step for sent in model.sent] == ["means", "means", "question", "question"]
    assert out.notes is not None
    assert [meaning.words for meaning in out.notes.means] == ["", ""]
    (first, second) = dict(evals.lines(out, look))["your data"][-2:]
    assert first == "I can't tell what verdict = 0 stands for. Type: 0 means ..."
    assert second == "I can't tell what verdict = 1 stands for. Type: 1 means ..."


def test_codes_are_not_asked_about_where_nothing_hangs_on_them() -> None:
    model = Model(danger="most dangerous to overlook: none, because nobody is hurt")
    written(model, fx.album("stars", {"1": 200, "2": 300, "3": 500}))
    assert [sent.step for sent in model.sent] == ["danger"]


# ─── the reply on more labels ────────────────────────────────────────────────

_LINES = "wart: it stays. Danger: no\nmelanoma: it grows. Danger: yes\nmole: nothing. Danger: no\n"
_KILLS, _HARMLESS = ("melanoma", "it kills"), ("", "nobody is hurt")


@pytest.mark.parametrize(
    ("each", "last", "danger"),
    [
        (_LINES, "most dangerous to overlook: melanoma, because it kills", _KILLS),
        (_LINES, "most dangerous to overlook: melanoma because it kills", _KILLS),
        (_LINES, "**Most dangerous to overlook:** `melanoma`: it kills.", _KILLS),
        (_LINES, "most dangerous to overlook:\nMELANOMA, because it kills", _KILLS),
        (_LINES, "most dangerous to overlook: melanoma", ("melanoma", "")),
        (
            "LABEL: melanoma - it grows. Danger: yes\n",
            *("most dangerous to overlook: LABEL: melanoma", ("melanoma", "")),
        ),
        # Its own line calls it no danger.
        (_LINES, "most dangerous to overlook: mole, because it can grow", ("", "")),
        (
            "LABEL: mole - when it is overlooked, nothing. Danger: no \n",
            *("most dangerous to overlook: mole", ("", "")),
        ),
        ("MOLE: No danger.\n", "most dangerous to overlook: mole, because it can grow", ("", "")),
        # It is no label.
        (_LINES, "most dangerous to overlook: a burn, because it hurts", ("", "")),
        (_LINES, "most dangerous to overlook: melanomas, because they kill", ("", "")),
        (_LINES, "most dangerous to overlook: none, because nobody is hurt", _HARMLESS),
        (_LINES, "most dangerous to overlook: None of them, because nobody is hurt.", _HARMLESS),
        (_LINES, "most dangerous to overlook: none", ("", "")),
        (f"<think>melanoma?</think>{_LINES}", "most dangerous to overlook: none", ("", "")),
    ],
)
def test_a_reply_names_one_dangerous_label_or_none(
    each: str, last: str, danger: tuple[str, str]
) -> None:
    model = Model(danger=f"{each}{last}")
    out = written(model, fx.album("skin", _SKIN))
    assert (out.danger, len(model.sent)) == (Danger(*danger), 1)


_ODD = {
    **{"clay pipe (old)": 200, "clay pipe": 300, "Ольха, серая": 100, "鮭の切り身": 100},
    **{"no smoke": 100, "None": 100, "a: b": 100},
}


@pytest.mark.parametrize("label", [x for x in _ODD if x != "None"])
def test_a_label_with_spaces_brackets_or_other_letters_is_read_whole(label: str) -> None:
    last = f"most dangerous to overlook: {label}, because it bursts"
    model = Model(danger=f"{label}: it bursts. Danger: yes\n{last}")
    look = fx.album("my finds", _ODD)
    out = written(model, look)
    assert out.danger == Danger(label, "it bursts")
    assert [bar.label for bar in out.bars] == [label]
    shown = dict(evals.lines(out, look))["important"][0]
    assert shown.startswith(f"label = {label} must not be missed: it bursts. A try that finds")
    assert f"\n{label}\n" in model.sent[0].last


def test_a_label_that_is_called_none_is_never_the_dangerous_one() -> None:
    last = "most dangerous to overlook: None, because I say so"
    model = Model(danger=f"None: nothing. Danger: yes\n{last}")
    assert written(model, fx.album("my finds", _ODD)).danger == Danger("", "I say so")


@pytest.mark.parametrize(
    "first",
    ["I think it is melanoma.", "most dangerous to overlook: LABEL OR none, because WHY", ""],
    ids=["no line", "the form given back", "nothing"],
)
def test_a_reply_with_no_answer_is_asked_for_once_more(first: str) -> None:
    model = Model(danger=[first, "most dangerous to overlook: melanoma, because it kills"])
    out = written(model, fx.album("skin", _SKIN))
    assert out.danger == Danger("melanoma", "it kills")
    assert model.sent[1].last == (
        "Not taken: the reply needs a line for each label, and at the end one that starts with"
        " `most dangerous to overlook:`. Write all the lines again."
    )


def test_a_model_that_never_answers_leaves_the_evals_to_code() -> None:
    model = Model(danger="I think it is melanoma.")
    look = fx.album("skin", _SKIN)
    with pytest.raises(Stopped) as stopped:
        written(model, look)
    assert str(stopped.value) == "gemma4:12b did not say which label is dangerous to miss"
    assert len(model.sent) == 2


def test_the_last_line_of_a_long_reply_is_read() -> None:
    look = fx.album("parts", _labels(40))
    then = f"when it is overlooked, {'a wheel comes off ' * 5}. Danger: no"
    each = "\n".join(f"{label}: {then}" for label in look.labels)
    last = "most dangerous to overlook: none, because nobody is hurt"
    model = Model(danger=f"{each}\nkind 41: x\n{last}")
    assert len(each) > eval_builder.ANSWER
    out = written(model, look)
    assert out.danger == Danger("", "nobody is hurt")
    assert model.sent[0].most == 1700
    assert out.notes is not None
    assert len(out.notes.seen) == 40


@pytest.mark.parametrize(
    ("look", "step"),
    [
        (lambda: fx.asked("say whether it is ironic", _HALVES), "question"),
        (lambda: fx.album("skin", _SKIN), "danger"),
    ],
    ids=["prompt", "photos"],
)
def test_a_call_that_hangs_is_given_up_as_on_a_table(
    look: Callable[[], evals.Look], step: str
) -> None:
    clock, over = Clock(), threading.Event()

    def hangs(_: Any) -> str:
        clock.now += 150
        over.wait(3)
        return ""

    with pytest.raises(Stopped, match=r"^gemma4:12b did not answer in 150 s$"):
        written(Model(**{step: hangs}), look(), clock=clock)
    over.set()


# ─── what never reaches its model ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("look", "line", "told"),
    [
        (
            lambda: fx.asked(_IRONY, _HALVES),
            "",
            "finds clearly fewer of the rows that really have verdict = ironic than BASE (the prompt "
            "this run starts from).",
        ),
        (
            lambda: fx.asked(_IRONY, _HALVES),
            "find at least 80% of verdict = ironic",
            "finds under 80 of 100 rows that really have verdict = ironic. If BASE (the prompt this "
            "run starts from) misses a number named here, the first try that nothing here throws out "
            "takes the lead, even with a lower score.",
        ),
        (
            lambda: fx.album("skin", _SKIN),
            "label = melanoma must not get worse",
            "finds clearly fewer of the photos that really have label = melanoma than the small "
            "first network",
        ),
    ],
    ids=["a prompt run", "a number on a prompt run", "a photo run"],
)
def test_the_coder_is_told_what_a_try_is_held_against(look: Any, line: str, told: str) -> None:
    """No run by names has a "plain first model"."""
    seen = look()
    now: Any = evals.by_code(seen)
    if line:
        now = evals.read_reply(line, now, seen)

    said = bars_told(now, seen)

    assert said.startswith("Thrown out, whatever its score: a try that ")
    assert told in said
    assert "plain first model" not in said


def test_no_path_of_a_photo_reaches_its_model() -> None:
    use = "I use it to pick the walls I tear down"
    for rows, reply in (
        (_CRACKS, {"question": "they use it to: check\nworse mistake: real crack, said sound"}),
        (_SKIN, {"danger": "most dangerous to overlook: melanoma, because it kills"}),
    ):
        look = fx.album("walls", rows)
        lines = ["watch image is empty", "group 1 must not get worse", "say: no"]
        model = Model(**reply, look=lines)
        agent = EvalBuilder(model)
        now = agent.write(look, evals.by_code(look))
        agent.read("the first group must stay as good as it is", now, look)
        if look.pair is not None:
            agent.decide(now, look, use)
        assert len(model.sent) > 3
        for sent in model.sent:
            assert not re.search(r"private|\.png|/fit|/held", sent.text), sent.text


def test_the_name_of_a_class_that_few_photos_have_is_not_told() -> None:
    """It can be a person's."""
    held = {**_SKIN, "Ann Lee": 4, "Bo Ek": 9}
    look = fx.album("faces", {**_SKIN, "Ann Lee": 9, "Bo Ek": 60}, held)
    model = Model(danger="most dangerous to overlook: Ann Lee, because she is lost")
    out = written(model, look)
    told = model.sent[0].last
    assert "\na rare one: 1 of 100\nBo Ek: 6 of 100\n" in told
    assert "Ann Lee" not in told
    assert out.danger == Danger("", "")
    model = Model(look="say: no")
    EvalBuilder(model).read("why is there a bar", out, look)
    assert "Bo Ek" in model.sent[-1].text
    assert "Ann Lee" not in model.sent[-1].text


@pytest.mark.parametrize("make", [fx.asked, fx.album], ids=["prompt", "photos"])
def test_a_label_only_the_holdout_has_is_in_no_message(make: Callable[..., evals.Look]) -> None:
    look = make("which spot is this", _SKIN, {**_SKIN, "zebra": 60})
    assert "zebra" in look.labels
    model = Model(look="say: no")
    agent = EvalBuilder(model)
    now = agent.write(look, evals.by_code(look))
    agent.read("why is there a bar", now, look)
    said = "".join(sent.text for sent in model.sent)
    assert "melanoma" in said
    assert "zebra" not in said
    assert "a rare one" not in said


# ─── words typed at the pause ────────────────────────────────────────────────


def test_what_the_answers_are_used_for_is_weighed_on_a_prompt_run() -> None:
    look = fx.asked(_IRONY, _HALVES)
    alarm = "worse mistake: real not ironic, said ironic, because you block a real post"
    model, use = Model(question=alarm), "I use it to block posts"
    out = EvalBuilder(model).decide(evals.by_code(look), look, use)
    assert f"\n\nTHE PERSON WHO OWNS THIS DATA SAYS: {use}\n\n" in model.sent[0].last
    assert model.sent[0].last.startswith(f"WHAT THE MODEL IS ASKED FOR EACH ROW\n{_IRONY}\n")
    assert (out.main, out.mistake) == ("f1_macro", "false alarm")
    bars = [(bar.label, bar.lenient) for bar in out.bars]
    assert bars == [("ironic", True), ("not ironic", False)]


def test_words_that_ask_for_a_strict_bar_in_the_place_of_a_lenient_one_are_a_change() -> None:
    look = fx.asked(_IRONY, _HALVES)
    alarm = "worse mistake: real not ironic, said ironic, because you block a real post"
    model = Model(question=alarm, look="verdict = ironic must not get worse")
    agent = EvalBuilder(model)
    now = agent.write(look, evals.by_code(look))
    read = agent.read("the ironic ones have to stay as good", now, look).evals
    assert read is not None
    bars = [(bar.label, bar.by, bar.lenient) for bar in read.bars]
    assert bars == [("not ironic", "code", False), ("ironic", "you", False)]


def test_its_reader_is_told_the_classes_in_the_place_of_the_columns() -> None:
    look = fx.album("skin", _SKIN)
    model = Model(look="label = mole must not get worse")
    out = EvalBuilder(model).read("the moles have to stay as good", evals.by_code(look), look)
    (sent,) = (one for one in model.sent if one.step == "look")
    assert (
        "\n\nTHE COLUMNS\na photo, no columns to make a rule of. A line can only name a label. The"
        " labels of label: wart, melanoma, keratosis, mole\n\nTHE PERSON TYPED\n"
    ) in sent.last
    assert out.evals is not None
    assert [(bar.label, bar.by) for bar in out.evals.bars] == [("wart", "code"), ("mole", "you")]


def test_its_reader_is_told_why_a_photo_run_takes_no_rule_and_no_group() -> None:
    look = fx.album("skin", _SKIN)
    model = Model(look=["group 2 must not get worse", "watch image is empty", "say: there is none"])
    said = EvalBuilder(model).read("the second group must stay as it is", evals.by_code(look), look)
    group, rule = (sent.last for sent in model.sent[-2:])
    assert group == (
        "Not taken: There is no group on the screen, and a photo has no columns to make a rule of."
        " If they mean a label, write label = LABEL. If not, answer with say: and tell them that."
        " Write the lines again, all of them."
    )
    assert rule == (
        "Not taken: A photo run has no columns, so a bar can stand on a class only, such as: label"
        " = melanoma must not get worse. Write the lines again, all of them."
    )
    assert (said.said, said.read) == ("there is none.", True)


def test_a_person_is_told_the_true_reason_where_its_reader_fails_on_a_photo_run() -> None:
    look = fx.album("skin", _SKIN)
    now, typed = evals.by_code(look), "the dark ones have to stay as good"
    said = EvalBuilder(Model(look="watch the dark ones")).read(typed, now, look)
    says = (
        "A photo run has no columns, so a bar can stand on a class only, such as: label ="
        " melanoma must not get worse."
    )
    assert (said.said, said.read) == (says, False)
    shown = evals.can_read(now, look, typed, why=said.said)
    assert shown.startswith(f"I could not read that. {says} I can read: yes, no, ")


def test_what_the_owner_said_of_a_label_is_in_the_question_on_three() -> None:
    look = fx.asked("rate the note", {"0": 500, "1": 300, "2": 200})
    model = Model(danger="most dangerous to overlook: none, because nobody is hurt")
    said = Notes(means=(Meaning("2", "the patient is in danger of life", "you"),))

    EvalBuilder(model).write(look, evals.by_code(look), said)

    (sent,) = (one for one in model.sent if one.step == "danger")
    assert (
        "THE PERSON WHO OWNS THIS DATA SAYS: verdict = 2 means: the patient is in danger of life"
        "\n\nTHE LABELS\n"
    ) in sent.last


def test_the_reader_of_a_prompt_run_is_offered_no_score_of_probabilities() -> None:
    offered = eval_words._system(fx.asked(_IRONY, _HALVES), "ironic", {})
    assert "accuracy" in offered
    assert "roc_auc" not in offered
    assert "roc_auc" in eval_words._system(fx.look(), "yes", {})


def test_a_line_that_names_no_label_goes_to_the_one_that_must_not_be_missed() -> None:
    look = fx.album("skin", _SKIN)
    code = evals.by_code(look)
    now = evals.by_agent(code, look, (), Notes("m"), danger=Danger("melanoma", "it kills"))
    assert eval_words._label(now, look) == "melanoma"
    # Else to the one the task names, and with neither to the most common one.
    many = {"billing": 300, "refund": 200, "sales": 500}
    assert eval_words._label(code, fx.asked("find the refund mails", many)) == "refund"
    assert eval_words._label(code, look) == "mole"


def test_the_exception_of_a_bar_stands_behind_what_a_try_is_held_against() -> None:
    """Where a false alarm is worse, a try may find fewer if it saves as many of those."""
    seen = fx.asked(_IRONY, _HALVES)
    now = evals.with_mistake(evals.by_code(seen), seen, "false alarm", "", "agent")
    assert (
        "ironic than BASE (the prompt this run starts from) without saving as many false alarms"
    ) in bars_told(now, seen)


@pytest.mark.parametrize(
    ("look", "held"),
    [
        (lambda: fx.asked(_IRONY, _HALVES), "rows that really have verdict = ironic than BASE ("),
        (lambda: fx.album("skin", _SKIN), "photos that really have label = wart than the small "),
    ],
    ids=["prompt", "photos"],
)
def test_the_supervisor_of_a_run_by_names_reads_the_bars_and_the_owners_words(
    look: Any, held: str
) -> None:
    """None of its rows is answered when the run begins, so there is no more to tell."""
    seen = look()
    label = seen.judged[-1]
    said = Notes(means=(Meaning(label, "what the owner says", "you"), Meaning("x", "a guess")))
    now = dataclasses.replace(evals.by_code(seen), notes=said)

    bars, meant = told_by_names(now, seen).splitlines()

    assert bars.startswith("Thrown out, whatever its score: a try that finds clearly fewer of the ")
    assert held in bars
    assert meant == f"The owner says what {seen.target} = {label} means: what the owner says"
