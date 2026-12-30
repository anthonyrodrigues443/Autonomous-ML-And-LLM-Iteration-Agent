"""The question a prompt run and a photo run ask before they start: with a yes, a no, a typed
line and words of the user's own, with --yes and with no terminal, where the agent fails, and
through `iterate run` itself."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import pandas as pd
import pytest
import typer
from PIL import Image
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.core import evals, memory, operating
from iterate.core.orchestrator import RunResult
from iterate.schemas.experiment import ExperimentResult
from iterate.schemas.llm import ChatResponse
from tests.unit import evals_fixtures as fx
from tests.unit.test_cli_run import _asks
from tests.unit.test_cli_run_evals import (
    _at_each_question,
    _everything,
    _no_paper_is_fetched,
    _Roles,
    _run,
    _screens,
    _terminal,
)
from tests.unit.test_cli_run_evals_end import _Person
from tests.unit.test_eval_builder import Model

if TYPE_CHECKING:
    from collections.abc import Callable

    from iterate.adapters.data.tabular import TabularDataset

__all__ = ["_no_paper_is_fetched"]

pytestmark = [pytest.mark.unit, pytest.mark.eval_builder]

_IRONY = "decide whether this tweet is ironic"
_HALVES = {"ironic": 510, "not ironic": 490}
_CRACKS = {"crack": 120, "sound": 880}
_SKIN = {"melanoma": 160, "mole": 520, "wart": 120, "keratosis": 200}
_JOKE = (
    "they use it to: find jokes\nworse mistake: real ironic, said not ironic, because a joke is"
    " taken at its word"
)
_KILLS = "melanoma: it grows. Danger: yes\nmost dangerous to overlook: melanoma, because it kills"
_ASKED = (
    "asking the Eval Builder (gemma4:12b) how every try should be judged. This can take 3 minutes."
)
_BY = "by the Eval Builder (gemma4:12b) in 1 s, {}, no API fees"
_THROWN = "A try that finds clearly fewer than the base is thrown out."
_NO_EVALS = (
    "the evals could not be worked out (MemoryError: too many records), so only the main score"
    " decides in this run"
)


def _halves(rows: dict[Any, int]) -> dict[Any, int]:
    return {label: many // 2 for label, many in rows.items()}


class _Paused(NamedTuple):
    # What the run goes on with, None where it does not start.
    judge: evals.Judge | None
    output: str
    exit_code: int

    @property
    def heads(self) -> list[str]:
        title = "How every try will be judged      "
        lines = self.output.splitlines()
        return [line.removeprefix(title) for line in lines if line.startswith(title)]

    @property
    def said(self) -> list[str]:
        """What stands outside the screens."""
        question = "yes to start, no to stop, or type a change (--yes skips this): "
        out, shown = list[str](), False
        for line in self.output.splitlines():
            shown = line.startswith("How every try") or (shown and not line.startswith(question))
            if line.strip() and not shown:
                out.append(line.removeprefix(question).strip())
        return out


def _builder(model: Any) -> cli_module._Builder:
    price, _ = operating.harness_price("ollama", model.model, None)
    tally = operating.OperatingTally(operating.Harness.of("ollama", model.model, None, price=price))
    client = operating.RoleClient(model, operating.EVAL_BUILDER, tally)
    return cli_module._Builder(client, tally, None)


def _pause(
    data: TabularDataset,
    *typed: str,
    model: Any = None,
    terminal: bool = True,
    yes: bool = False,
    db: Path | None = None,
    metric: str | None = None,
    **run: str,
) -> _Paused:
    """The question as a run asks it, with these lines typed there. ``run``: the task of a prompt
    run or the folder of a photo run."""
    started: list[evals.Judge | None] = []
    asks = typer.Typer()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli_module, "_stdin_owns_tty", lambda: terminal)

        @asks.command()
        def begin() -> None:
            patch.setattr(sys.stdout, "isatty", lambda: terminal)
            how: dict[str, Any] = {"metric": metric, "average": None, "yes": yes, "memory": db}
            builder = None if model is None else _builder(model)
            started.append(cli_module._settle_evals(data, **how, builder=builder, **run))

        lines = "".join(f"{line}\n" for line in typed)
        result = CliRunner(env={"COLUMNS": "1000"}).invoke(asks, [], input=lines)
    return _Paused(started[0] if started else None, result.output, result.exit_code)


class _Kind(NamedTuple):
    """A prompt run or a photo run, with what its model says and what comes of it."""

    data: Callable[[], TabularDataset]
    run: dict[str, str]
    says: dict[str, Any]
    main: str
    bars: list[tuple[str, str]]
    # A line that adds a bar, words that ask for the same, and the line a model makes of them.
    line: str
    words: str
    looking: str
    by_code: str


_KINDS = {
    "a prompt of two labels": _Kind(
        lambda: fx.texts_of(_HALVES, _halves(_HALVES)),
        {"task": _IRONY},
        {"question": _JOKE},
        "f1_macro",
        [("ironic", "code")],
        "verdict = not ironic must not get worse",
        "the serious ones have to stay as good",
        "looking at your 1,000 training rows",
        "worked out by code in 1 s from your task and 1,000 training rows",
    ),
    "a prompt of four labels": _Kind(
        lambda: fx.texts_of(_SKIN, _halves(_SKIN)),
        {"task": "say what this note on a spot is about"},
        {"danger": _KILLS},
        "f1_macro",
        [("melanoma", "agent")],
        "verdict = mole must not get worse",
        "the moles have to stay as good",
        "looking at your 1,000 training rows",
        "worked out by code in 1 s from your task and 1,000 training rows",
    ),
    "photos of two classes": _Kind(
        lambda: fx.photos_of(_CRACKS, _halves(_CRACKS)),
        {"photos": "bridge walls"},
        {"question": "they use it to: check walls\nworse mistake: real crack, said sound"},
        "f1 of crack",
        [("crack", "code")],
        "label = sound must not get worse",
        "the sound ones have to stay as good",
        "looking at the labels of your 1,000 training photos",
        "worked out by code in 1 s from the labels of 1,000 training photos",
    ),
    "photos of four classes": _Kind(
        lambda: fx.photos_of(_SKIN, _halves(_SKIN)),
        {"photos": "skin"},
        {"danger": _KILLS},
        "f1_macro",
        [("melanoma", "agent")],
        "label = mole must not get worse",
        "the moles have to stay as good",
        "looking at the labels of your 1,000 training photos",
        "worked out by code in 1 s from the labels of 1,000 training photos",
    ),
}


def _of(judge: evals.Judge | None) -> tuple[str, list[tuple[str, str]]]:
    assert judge is not None
    return judge.evals.main, [(bar.label, bar.by) for bar in judge.evals.bars]


@pytest.mark.parametrize("kind", _KINDS.values(), ids=_KINDS)
def test_it_asks_shows_and_starts_on_a_yes(kind: _Kind) -> None:
    model = Model(**kind.says)
    paused = _pause(kind.data(), "yes", model=model, **kind.run)
    assert paused.exit_code == 0, paused.output
    assert _of(paused.judge) == (kind.main, kind.bars)
    assert paused.heads == [_BY.format("1 call")]
    did = "weighed what happens when a label is overlooked"
    did = "weighed the two mistakes" if "question" in kind.says else did
    looking = f"{kind.looking} to work out how every try will be judged"
    assert paused.said == [looking, _ASKED, did, "yes"]


@pytest.mark.parametrize("kind", _KINDS.values(), ids=_KINDS)
def test_a_no_starts_nothing(kind: _Kind) -> None:
    paused = _pause(kind.data(), "no", model=Model(**kind.says), **kind.run)
    assert (paused.judge, paused.exit_code) == (None, 1)


@pytest.mark.parametrize("kind", _KINDS.values(), ids=_KINDS)
def test_a_line_and_own_words_change_the_evals(kind: _Kind) -> None:
    label = kind.line.partition(" = ")[2].partition(" must")[0]
    typed = _pause(kind.data(), kind.line, "yes", model=Model(**kind.says), **kind.run)
    assert _of(typed.judge) == (kind.main, [*kind.bars, (label, "you")])
    assert typed.heads[-1] == f"{_BY.format('1 call')}, with your changes"
    assert typed.said[-2:] == [kind.line, "yes"]

    model = Model(**kind.says, about="wish", look=kind.line)
    read = _pause(kind.data(), kind.words, "yes", model=model, **kind.run)
    assert _of(read.judge) == _of(typed.judge)
    assert read.said[-4:] == [
        kind.words,
        "the Eval Builder (gemma4:12b) reads that",
        f"I read that as: {kind.line}.   (undo takes it back)",
        "yes",
    ]
    last = model.sent[-1]
    assert last.last.endswith(f"THE PERSON TYPED\n{kind.words}")
    columns = last.last.partition("\nTHE COLUMNS\n")[2].partition("\n\nTHE PERSON TYPED\n")[0]
    assert (label in columns) == ("photos" in kind.run)


@pytest.mark.parametrize("terminal", [True, False], ids=["--yes", "no terminal"])
@pytest.mark.parametrize("kind", _KINDS.values(), ids=_KINDS)
def test_where_nobody_is_asked_the_screen_names_nothing_to_type(
    kind: _Kind, terminal: bool
) -> None:
    paused = _pause(
        kind.data(), model=Model(**kind.says), terminal=terminal, yes=terminal, **kind.run
    )
    assert paused.exit_code == 0, paused.output
    assert _of(paused.judge) == (kind.main, kind.bars)
    says = "Nobody can be asked here, so the run starts. At a terminal it waits for your yes."
    if terminal:
        says = "--yes starts the run as it stands. At a terminal, leave it out to change that."
    assert paused.output.splitlines()[-1] == says
    assert "Type: " not in paused.output


@pytest.mark.parametrize(
    ("answers", "calls", "why"),
    [
        (ConnectionError("refused"), "2 calls", "ConnectionError: refused"),
        (
            "I would rather not say.",
            *("2 calls", "gemma4:12b did not say which label is dangerous to miss"),
        ),
    ],
    ids=["no server", "no answer"],
)
def test_where_the_default_model_fails_code_s_evals_stand_and_the_run_goes_on(
    answers: Any, calls: str, why: str
) -> None:
    kind = _KINDS["photos of four classes"]
    paused = _pause(kind.data(), "yes", model=Model(danger=answers), **kind.run)
    assert _of(paused.judge) == ("f1_macro", [("wart", "code")])
    assert paused.heads == [kind.by_code]
    assert paused.said[-2:] == [
        f"the Eval Builder stopped after 0 s, {calls}, no API fees ({why}): these evals are code's",
        "yes",
    ]


def test_a_failed_question_on_two_labels_leaves_the_named_label_its_bar() -> None:
    kind = _KINDS["a prompt of two labels"]
    for model in (None, Model(question=TimeoutError("slow"))):
        paused = _pause(kind.data(), "yes", model=model, **kind.run)
        assert _of(paused.judge) == ("f1_macro", [("ironic", "code")])
        assert paused.heads == [kind.by_code]


@pytest.mark.parametrize("make", [fx.texts_of, fx.photos_of], ids=["prompt", "photos"])
def test_with_more_than_forty_labels_code_s_evals_stand_and_a_line_says_why(
    tmp_path: Path, make: Callable[..., TabularDataset]
) -> None:
    rows = {f"kind {n}": 100 for n in range(41)}
    run = {"task": "which kind is this"} if make is fx.texts_of else {"photos": "parts"}
    target = "verdict" if make is fx.texts_of else "label"
    line = f"{target} = kind 7 must not get worse"
    model = Model(about="wish", look=line)
    words, data = "number seven has to stay as good", make(rows, _halves(rows))
    typed, db = (words, "start over", words, "yes"), tmp_path / "m.db"
    paused = _pause(data, *typed, model=model, db=db, **run)
    says = (
        "there are 41 labels, and the Eval Builder (gemma4:12b) is asked about 40 at most: these"
        " evals are code's"
    )
    assert paused.said[1] == says
    assert paused.heads[0].startswith("worked out by code in 1 s from ")
    # Its reader is there all the same, and a start over asks nothing.
    assert _of(paused.judge) == ("f1_macro", [("kind 7", "you")])
    assert [sent.step for sent in model.sent] == ["about", "look"] * 2
    # It would not be true of those an earlier run left.
    _keeps(db, paused)
    again = _pause(data, "yes", model=model, db=db, **run)
    assert again.heads[0].startswith("as in your run of ")
    assert says not in again.said


@pytest.mark.parametrize("name", ["a prompt of two labels", "photos of two classes"])
def test_a_typed_metric_on_two_labels_asks_nothing_and_leaves_the_reader(name: str) -> None:
    kind = _KINDS[name]
    model = Model(about="wish", look=kind.line)
    paused = _pause(kind.data(), kind.words, "yes", model=model, metric="accuracy", **kind.run)
    main, bars = _of(paused.judge)
    assert (main, bars[-1][1]) == ("accuracy", "you")
    assert paused.heads[0] == kind.by_code
    assert [sent.step for sent in model.sent] == ["about", "look"]


@pytest.mark.parametrize("name", ["a prompt of four labels", "photos of four classes"])
def test_a_typed_metric_on_more_labels_leaves_the_question_on_the_dangerous_one(name: str) -> None:
    kind = _KINDS[name]
    paused = _pause(kind.data(), "yes", model=Model(**kind.says), metric="accuracy", **kind.run)
    assert _of(paused.judge) == ("accuracy", [("melanoma", "agent")])


@pytest.mark.parametrize("label", ["[pos]", "[/id]", ":joy:", "Ann & Bo's"])
def test_a_label_stands_on_the_screen_as_the_file_has_it(label: str) -> None:
    rows = {label: 100, "plain": 900}
    for data, run, target in (
        (fx.texts_of(rows, rows), {"task": f"is this {label}"}, "verdict"),
        (fx.photos_of(rows, rows), {"photos": "marks"}, "label"),
    ):
        said = _pause(data, "yes", **run).output
        assert f"main        f1 of {target} = {label}, because that label is rare" in said
        assert f"important   Code put a bar on {target} = {label}, because " in said


def test_what_the_answers_are_used_for_moves_the_bars_of_a_prompt_run() -> None:
    kind = _KINDS["a prompt of two labels"]
    alarm = "worse mistake: real not ironic, said ironic, because you block a real post"
    model = Model(question=[_JOKE, alarm])
    paused = _pause(kind.data(), "I use it to block posts", "yes", model=model, **kind.run)
    assert _of(paused.judge) == ("f1_macro", [("ironic", "code"), ("not ironic", "code")])
    assert paused.said[-2] == (
        "I read that as: main is f1_macro. The worse mistake is then to say ironic where verdict ="
        " not ironic: you block a real post.   (undo takes it back)"
    )
    assert paused.judge is not None
    assert [bar.lenient for bar in paused.judge.evals.bars] == [True, False]


_CODES = {"0": 300, "1": 420, "2": 280}
_ONLY_CODES = "2: a code. Danger: no\nmost dangerous to overlook: none, because these are only codes"
_DIES = "2: he can die. Danger: yes\nmost dangerous to overlook: 2, because the patient can die"
_MEANS = "2 means the patient is in danger of life"


@pytest.mark.parametrize("metric", [None, "accuracy"])
def test_what_a_label_of_three_means_has_the_agent_ask_again_which_one_is_dangerous(
    metric: str | None,
) -> None:
    model = Model(danger=[_ONLY_CODES, _DIES])
    data, note = fx.texts_of(_CODES, _halves(_CODES)), {"task": "say what this note is about"}
    here = _pause(data, _MEANS, "yes", model=model, metric=metric, **note)
    first, second = here.output.split("How every try will be judged")[1:]
    assert "I name no one label that must not be missed: these are only codes." in first
    assert "verdict = 2 must not be missed: the patient can die." in second
    assert here.judge is not None
    assert [(bar.label, bar.by) for bar in here.judge.evals.bars] == [("2", "agent")]
    assert (here.judge.evals.main, here.judge.evals.main_by) == (
        metric or "f1_macro",
        "command" if metric else "code",
    )
    asked, again = model.asked("danger")
    assert "danger of life" not in str(asked.messages)
    assert "SAYS: verdict = 2 means: the patient is in danger of life" in str(again.messages)


def test_a_meaning_stands_where_the_agent_cannot_be_asked_again() -> None:
    model = Model(danger=[_ONLY_CODES, ConnectionError("gone")])
    data, note = fx.texts_of(_CODES, _halves(_CODES)), {"task": "say what this note is about"}
    here = _pause(data, _MEANS, "yes", model=model, **note)
    assert "The Eval Builder stopped (ConnectionError: gone). The bars stay." in here.said
    assert here.judge is not None
    assert here.judge.evals.notes is not None
    assert [m.words for m in here.judge.evals.notes.means] == ["the patient is in danger of life"]
    assert here.judge.evals.danger == evals.Danger("", "these are only codes")


def test_meanings_typed_while_the_agent_weighs_the_first_one_all_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits = [["1 means asleep", "yes", _MEANS]]

    def typed_ahead(counts: Callable[[str], bool] = lambda _: False) -> list[str]:
        return [x for x in (waits.pop() if waits else []) if counts(x)]

    model = Model(danger=[_ONLY_CODES, _ONLY_CODES, _DIES])
    data, note = fx.texts_of(_CODES, _halves(_CODES)), {"task": "say what this note is about"}
    monkeypatch.setattr(cli_module, "_forget_typed_ahead", lambda *_: [])
    real = cli_module._Pause._weighed

    def weighed(self: Any, *given: Any) -> Any:
        monkeypatch.setattr(cli_module, "_forget_typed_ahead", typed_ahead)
        return real(self, *given)

    monkeypatch.setattr(cli_module._Pause, "_weighed", weighed)
    here = _pause(data, "0 means healthy", "yes", model=model, **note)
    assert here.judge is not None
    assert here.judge.evals.notes is not None
    assert [m.label for m in here.judge.evals.notes.means] == ["0", "1", "2"]
    assert [(bar.label, bar.by) for bar in here.judge.evals.bars] == [("2", "agent")]
    # Once as the run began, once for the first one, and once for the two that waited.
    assert len(model.asked("danger")) == 3
    assert all(words in str(model.asked("danger")[-1]) for words in ("asleep", "danger of life"))


def test_what_a_label_means_that_no_model_may_read_asks_nothing_again() -> None:
    model = Model(danger="most dangerous to overlook: none, because nobody is hurt")
    rows = {"billing": 500, "tech": 380, "other": 112, "bomb": 8}
    data = fx.texts_of(rows, _halves(rows))
    here = _pause(data, "bomb means a threat", "yes", model=model, task="sort this message")
    assert len(model.asked("danger")) == 1
    assert not any("weighs that" in line for line in here.said)


def test_a_main_score_kept_for_a_later_run_outlives_a_meaning(tmp_path: Path) -> None:
    db, says = tmp_path / "m.db", {"task": "say what this note is about"}
    whole, none_of_2 = _halves(_CODES), {"0": 150, "1": 210}
    model = Model(danger=_ONLY_CODES)
    first = fx.texts_of(_CODES, whole)
    _keeps(db, _pause(first, "main is f1 of 2", "yes", model=model, db=db, **says))
    small = fx.texts_of(_CODES, none_of_2)
    _keeps(db, _pause(small, "1 means the patient sleeps", "yes", model=model, db=db, **says))
    here = _pause(fx.texts_of(_CODES, whole), "yes", model=model, db=db, **says)
    assert here.judge is not None
    assert here.judge.evals.main == "f1 of 2"


def test_with_more_than_forty_labels_a_meaning_asks_nothing() -> None:
    model, rows = Model(), {f"team {n}": 40 for n in range(41)}
    data, note = fx.texts_of(rows, _halves(rows)), {"task": "say which team handles this"}
    here = _pause(data, "team 3 means the ambulance", "yes", model=model, **note)
    assert here.judge is not None
    assert model.asked("danger") == []


def test_a_start_over_asks_again_what_an_earlier_run_kept(tmp_path: Path) -> None:
    kind, db = _KINDS["photos of four classes"], tmp_path / "m.db"
    _keeps(db, _pause(kind.data(), "yes", model=Model(**kind.says), db=db, **kind.run))
    model = Model(danger="most dangerous to overlook: none, because nobody is hurt")
    paused = _pause(kind.data(), "start over", "yes", model=model, db=db, **kind.run)
    assert [head.split(", ")[0] for head in paused.heads] == [
        "by the Eval Builder (gemma4:12b)",
        "by the Eval Builder (gemma4:12b) in 1 s",
    ]
    assert "as in your run of" in paused.heads[0]
    assert _of(paused.judge) == ("f1_macro", [("wart", "code")])


def test_a_start_over_asks_nothing_where_the_holdout_leaves_nothing_to_decide(
    tmp_path: Path,
) -> None:
    """The run before had enough holdout photos of both classes, and this one of one of them."""
    db, once = tmp_path / "m.db", Model(question="worse mistake: real crack, said sound")
    enough = fx.photos_of(_CRACKS, _halves(_CRACKS))
    _keeps(db, _pause(enough, "yes", model=once, db=db, photos="walls"))
    model, fewer = Model(), fx.photos_of(_CRACKS, {"crack": 12, "sound": 400})
    paused = _pause(fewer, "start over", "yes", model=model, db=db, photos="walls")
    assert "as in your run of" in paused.heads[0]
    assert paused.heads[1].startswith("worked out by code in 1 s from ")
    assert model.sent == []


# ─── what an earlier run kept ────────────────────────────────────────────────


def _keeps(db: Path, paused: _Paused) -> None:
    """The run goes on up to where it has kept its evals."""
    assert paused.judge is not None
    kept = memory.SqliteMemory(db)
    not_run = ExperimentResult(experiment_id="baseline", error="not run here")
    evals.begin(paused.judge, not_run, kept, f"run {paused.judge.kept_for}")
    kept.close()


def test_a_table_a_prompt_run_and_a_photo_run_on_the_same_rows_keep_evals_of_their_own(
    tmp_path: Path,
) -> None:
    """And so does each task: another task can name another label."""
    data, db = fx.texts_of(_HALVES, _halves(_HALVES)), tmp_path / "memory.db"
    runs: list[dict[str, str]] = [
        {},
        {"task": _IRONY},
        {"task": "find the tweets that are not ironic"},
        {"photos": "tweets"},
    ]
    for run in runs:
        first = _pause(data, "main is accuracy", "yes", db=db, **run)
        assert not first.heads[0].startswith("as in your run"), run
        _keeps(db, first)
    kept = []
    for run in runs:
        again = _pause(data, "yes", db=db, **run)
        assert again.heads[0].startswith("as in your run"), run
        assert again.judge is not None
        assert (again.judge.evals.main, again.judge.evals.main_by) == ("accuracy", "you")
        kept.append(again.judge.kept_for)
    assert len({*kept}) == 4
    # The task is the same with other blanks in it. A table is found as it always was.
    spaced = _pause(data, "yes", db=db, task="  decide whether this\ttweet is ironic")
    assert spaced.judge is not None
    assert spaced.judge.kept_for == kept[1]
    assert kept[0].count(" | ") == 4


# ─── through the command itself ──────────────────────────────────────────────


class _Weighs(_Roles):
    """The models of a run, the one of the Eval Builder among them, which reads no tool."""

    def __init__(self, *sessions: Any, says: str = _JOKE) -> None:
        super().__init__(*sessions)
        self._says = says

    def chat(self, messages: Any, *, tools: Any = None, **more: Any) -> ChatResponse:
        if tools:
            return super().chat(messages, tools=tools, **more)
        self.asked.append(("the Eval Builder", str(messages[-1].content)))
        return ChatResponse(model=self.model, content=self._says)


def _tweets(folder: Path, rows: dict[str, int] | None = None) -> list[str]:
    """The user's own two files: 200 rows to train on and 100 held out. ``trap`` is always wrong,
    ``good`` always right, ``few`` finds half of the ironic ones and every other one."""
    for name, many in (("fit", 100), ("held", 50)):
        said = ["ironic", "not ironic"] * many
        table = pd.DataFrame(
            {
                "trap": ["not ironic", "ironic"] * many,
                "few": (["ironic", "not ironic"] + ["not ironic"] * 2) * (many // 2),
                "good": said,
                "n": range(2 * many),
                "y": said,
            }
        )
        table.to_csv(folder / f"{name}.csv", index=False)
    return ["--train", "fit.csv", "--holdout", "held.csv", "--target-model", "fake"]


_TASK = ("--task", _IRONY)


def test_a_prompt_run_asks_after_the_free_checks_and_before_anything_is_paid_or_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch)
    files = _tweets(tmp_path)
    before = _everything(tmp_path)
    models = _Weighs([_asks("good")])
    at = _at_each_question(monkeypatch, lambda: (_everything(tmp_path), models.tools))

    result = _run(tmp_path, monkeypatch, models, *files, *_TASK, typed="no\n")

    assert result.exit_code == 1, result.output
    assert at == [(before, ["the Eval Builder"])]
    assert (_everything(tmp_path), models.tools) == (before, ["the Eval Builder"])
    lines = result.output.splitlines()
    (sample,) = (n for n, line in enumerate(lines) if line.startswith("sample check: "))
    (screen,) = (n for n, line in enumerate(lines) if line.startswith("How every try will be"))
    assert sample < screen
    assert "no run started. The Eval Builder made 1 call, no API fees" in lines


def test_a_prompt_run_goes_on_by_what_was_settled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Researcher is asked for no metric. The table at the end counts each label."""
    _terminal(monkeypatch)
    models = _Weighs([_asks("good")])
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK, typed="yes\n")

    assert result.exit_code == 0, result.output
    assert "choose_setup" not in models.tools
    assert models.tools[:2] == ["the Eval Builder", "answer"]
    lines = result.output.splitlines()
    assert "Run summary, 100 holdout rows. main: f1_macro, higher is better" in lines
    assert any(line.startswith("rows each try got right") for line in lines)
    assert any(line.startswith("y = ironic  (bar)") for line in lines)
    (folder,) = (tmp_path / ".iterate" / "runs").iterdir()
    kept = json.loads((folder / "evals.json").read_text())
    assert (kept["main"], [bar["label"] for bar in kept["bars"]]) == ("f1_macro", ["ironic"])
    assert kept["eval_builder"]["use"] == "find jokes"
    # Its call counts among those made before the first try.
    db = sqlite3.connect(tmp_path / ".iterate" / "memory.db")
    asked = "SELECT iteration, calls FROM operating_usage WHERE role = 'eval builder'"
    assert db.execute(asked).fetchall() == [(0, 1)]
    db.close()


def test_a_prompt_that_loses_the_label_its_task_names_is_thrown_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The starting prompt gets every row wrong but the ironic ones, and the try finds half of
    those and all the others, which scores far higher."""
    _terminal(monkeypatch)
    files = _tweets(tmp_path)
    for name in ("fit", "held"):
        table = pd.read_csv(tmp_path / f"{name}.csv")
        table.assign(trap="ironic").to_csv(tmp_path / f"{name}.csv", index=False)
    result = _run(
        tmp_path, monkeypatch, _Weighs([_asks("few")]), *files, *_TASK, typed="yes\n"
    )
    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    beat = "no try was kept. Try 1 beat the base on f1_macro (0.7333) and broke a bar: it finds"
    assert beat in said
    assert "it finds clearly fewer with y = ironic than the base. Its notebook: " in said
    assert "To let it win, at your next run type: drop the bar on y = ironic" in said


@pytest.mark.parametrize(
    ("flags", "main"),
    [
        (("--metric", "f1"), "f1 of ironic"),
        (("--metric", "f1 of not ironic"), "f1 of not ironic"),
        (("--metric", "accuracy"), "accuracy"),
    ],
    ids=["a plain f1", "f1 of the other", "accuracy"],
)
def test_a_metric_typed_with_the_command_is_the_main_score_of_a_prompt_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...], main: str
) -> None:
    models = _Weighs([_asks("good")])
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK, *flags)
    assert result.exit_code == 0, result.output
    assert f"Run summary, 100 holdout rows. main: {main}, higher is better" in result.output
    assert "the Eval Builder" not in models.tools
    ((head, lines),) = _screens(result.output)
    assert head == "worked out by code in N s from your task and 200 training rows"
    bar = "Code put a bar on y = ironic, because your task names it."
    assert sum(bar in line for line in lines) == 1


def test_the_label_the_task_names_is_checked_before_a_model_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain f1 is about that label, so it is that one the loop's rows need."""
    files = _tweets(tmp_path)
    held = pd.read_csv(tmp_path / "held.csv")
    held[held["y"] == "not ironic"].to_csv(tmp_path / "held.csv", index=False)
    models = _Weighs([])
    result = _run(tmp_path, monkeypatch, models, *files, *_TASK, "--metric", "f1")
    assert result.exit_code == 2, result.output
    said = " ".join(re.sub(r"[│╭╮╰╯─]", " ", result.output).split())
    assert "--metric: the holdout holds no 'ironic', so it cannot be scored" in said
    assert models.tools == []


def test_the_evals_of_a_prompt_run_are_made_on_the_rows_the_loop_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run(
        tmp_path,
        monkeypatch,
        _Weighs([_asks("good")]),
        *_tweets(tmp_path),
        *_TASK,
        *("--loop-holdout", "40"),
    )
    assert result.exit_code == 0, result.output
    ((_, lines),) = _screens(result.output)
    few = [line.strip() for line in lines if "Too few holdout rows" in line]
    held = pd.read_csv(tmp_path / "held.csv")
    assert len(held) == 100
    (counts,) = (re.findall(r"\((\d+)\)", line) for line in few)
    assert sum(map(int, counts)) == 40
    assert "No bar, because y = ironic has too few holdout rows" in " ".join(lines)


def test_where_the_evals_cannot_be_worked_out_a_prompt_run_goes_on_as_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Researcher picks the score then, and the run says so."""
    _terminal(monkeypatch)
    fx.with_no_evals(monkeypatch)
    asked = _at_each_question(monkeypatch)
    models = _Weighs([_asks("good")])
    result = _run(tmp_path, monkeypatch, models, *_tweets(tmp_path), *_TASK)
    assert result.exit_code == 0, result.output
    assert asked == []
    assert _NO_EVALS in result.output
    assert models.tools[:2] == ["plan_queries", "choose_setup"]
    assert "Run summary, 100 holdout rows. main: accuracy, higher is better" in result.output


def test_a_bar_typed_while_a_prompt_run_goes_judges_its_tries_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base calls no tweet ironic, and the try calls half of the others so."""
    files = _tweets(tmp_path)
    for name in ("fit", "held"):
        table = pd.read_csv(tmp_path / f"{name}.csv")
        table["trap"] = "not ironic"
        table["few"] = ["ironic", "ironic", "ironic", "not ironic"] * (len(table) // 4)
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    line = "y = not ironic must not get worse"
    person = _Person("yes", asks=line)
    person.sit_down(monkeypatch)
    result = _run(tmp_path, monkeypatch, _Weighs([_asks("few")]), *files, *_TASK)
    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    assert (
        f"Done: {line}. Every try was judged again. Try 1 is thrown out, and the base is the best"
        " again."
    ) in said
    assert "it finds clearly fewer with y = not ironic than the base" in said


# ─── a photo run through the command ─────────────────────────────────────────


def _photo(path: Path, n: int, kind: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 8), (n % 256, n // 256, 60 * kind)).save(path)


def _album(folder: Path, rows: dict[str, int]) -> list[str]:
    """Two folders of the user's own, a folder in each for a class, no two photos alike."""
    first = 0
    for side, part in (("train", 1.0), ("test", 0.5)):
        for kind, (label, many) in enumerate(rows.items()):
            for n in range(int(many * part)):
                _photo(folder / side / label / f"{side}-{n}.png", first + n, kind)
        first += 300
    return ["--train", str(folder / "train"), "--holdout", str(folder / "test")]


_PETS = {"a wasp (small)": 60, "bee [honey]": 80, "Ольха": 70, "蜂の巣": 60}
_WASP = (
    "a wasp (small): it stings. Danger: yes\nbee [honey]: it stings. Danger: no\n"
    "most dangerous to overlook: a wasp (small), because it stings again and again"
)


def _photo_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    models: Any,
    *flags: str,
    rows: dict[str, int] | None = None,
    typed: str | None = None,
    loop: Callable[..., RunResult] | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """`iterate run` on a folder of photos up to its loop, and what reached that. ``loop``: one
    in its place that hands back tries."""
    from iterate.config import get_settings
    from iterate.core import agent_loop
    from iterate.llm import factory
    from tests.unit.image_fixtures import stub_image_run
    from tests.unit.test_cli_run import app, runner

    calls = stub_image_run(monkeypatch, tmp_path)
    if loop is not None:
        monkeypatch.setattr(agent_loop, "run_supervised", loop)
    monkeypatch.setattr(factory, "build_client", lambda *args, **more: models)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "dot" / "runs"))
    monkeypatch.setenv("COLUMNS", "1000")
    data = _album(tmp_path / "my garden", rows or _PETS)
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            ["run", *data, "--memory", str(tmp_path / "m.db"), "--plain", *flags],
            input=typed,
        )
    finally:
        get_settings.cache_clear()
    return result, calls


def test_a_photo_run_asks_once_the_photos_are_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch)
    models = _Weighs([], says=_WASP)
    result, calls = _photo_run(tmp_path, monkeypatch, models, typed="yes\n")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    (copied,) = (n for n, line in enumerate(lines) if line.startswith("images: 270 train"))
    (screen,) = (n for n, line in enumerate(lines) if line.startswith("How every try will be"))
    assert copied < screen
    assert models.asked[0][1].startswith(
        "THE PHOTOS\n270 training photos in the folder `my garden`, sorted into classes:\n"
    )
    assert models.tools == ["the Eval Builder"]
    (call,) = calls
    assert (call["target"]._metric, call["judge"].evals.main) == ("f1_macro", "f1_macro")
    assert _of(call["judge"]) == ("f1_macro", [("a wasp (small)", "agent")])
    assert "metric: " not in result.output
    # The kernel's own line on what cells may open stands once.
    assert sum("cells are " in line for line in lines) == 1
    ((_, shown),) = _screens(result.output)
    must = f"label = a wasp (small) must not be missed: it stings again and again. {_THROWN}"
    assert must in " ".join(" ".join(shown).split())


def test_no_path_of_a_photo_stands_on_the_screen_or_in_what_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch)
    models = _Weighs([], says=_WASP)
    typed = [
        *("watch image is empty", "label = Ольха where size > 3 must not get worse"),
        *("find at least 8 in 10 of label = 蜂の巣", "the bees have to stay as good", "yes"),
    ]
    result, (call,) = _photo_run(tmp_path, monkeypatch, models, typed="\n".join(typed) + "\n")
    assert result.exit_code == 0, result.output
    after = result.output.partition("looking at the labels of your")[2].partition("\nRunning on")[0]
    kept = json.dumps(call["judge"].evals.kept(), ensure_ascii=False)
    for text in (after, kept, *(sent for _, sent in models.asked)):
        assert not re.search(r"\.png|/cache|/train|/test|iterate/images", text), text
    assert after.count("A photo run has no columns, so a bar can stand on a class only") == 2


@pytest.mark.parametrize(
    ("given", "name"),
    [
        (["pets"], "pets"),
        (["pets/"], "pets"),
        (["pets/train", "pets/test"], "pets"),
        (["pets/Train"], "pets"),
        (["pets/cats"], "cats"),
        (["pets/data.csv"], "pets"),
        (["pets/../pets/data.csv"], "pets"),
        (["."], "here"),
        (["data.csv"], "here"),
    ],
)
def test_the_folder_of_a_photo_run_is_told_by_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, given: list[str], name: str
) -> None:
    here = tmp_path / "here"
    for folder in ("pets/train", "pets/test", "pets/cats", "pets/Train"):
        (here / folder).mkdir(parents=True, exist_ok=True)
    for file in ("data.csv", "pets/data.csv"):
        (here / file).touch()
    monkeypatch.chdir(here)
    assert cli_module._photos_folder([*map(Path, given)]) == name


def test_the_home_folder_is_not_told_by_the_name_of_its_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "ann"
    (home / "train").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for given in (home, home / "train", home / "data.csv"):
        assert cli_module._photos_folder([given]) == "photos"
    (home / "pets").mkdir()
    assert cli_module._photos_folder([home / "pets"]) == "pets"


def test_a_class_whose_folder_a_mac_named_is_named_as_a_keyboard_types_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Mac's disk can hold the accent of a letter as a sign of its own."""
    _terminal(monkeypatch)
    typed = "label = mélèze must not get worse"
    stored = unicodedata.normalize("NFD", "mélèze")
    assert stored not in typed
    says = "most dangerous to overlook: mélèze, because it falls"
    rows = {stored: 70, "oak": 200, "ash": 70}
    models = _Weighs([], says=says)
    result, (call,) = _photo_run(tmp_path, monkeypatch, models, typed=f"{typed}\nyes\n", rows=rows)
    assert result.exit_code == 0, result.output
    first, second = (" ".join(lines) for _, lines in _screens(result.output))
    assert "label = mélèze must not be missed: it falls." in first
    assert "label = mélèze has a bar, as you asked." in second
    assert models.tools == ["the Eval Builder"]
    assert [(bar.label, bar.by) for bar in call["judge"].evals.bars] == [("mélèze", "you")]


@pytest.mark.parametrize("metric", [None, "accuracy", "f1"])
def test_photos_of_two_classes_keep_a_metric_typed_with_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str | None
) -> None:
    falls = "they use it to: x\nworse mistake: real ash, said oak, because it falls"
    models = _Weighs([], says=falls)
    flags = () if metric is None else ("--metric", metric)
    result, (call,) = _photo_run(
        tmp_path, monkeypatch, models, "--yes", *flags, rows={"ash": 70, "oak": 200}
    )
    assert result.exit_code == 0, result.output
    main = {None: "f1 of ash", "accuracy": "accuracy", "f1": "f1 of oak"}[metric]
    assert (call["target"]._metric, call["judge"].evals.main) == (main, main)
    assert models.tools == (["the Eval Builder"] if metric is None else [])
    assert [bar.label for bar in call["judge"].evals.bars] == ["ash"]


def test_where_the_evals_cannot_be_worked_out_a_photo_run_goes_on_as_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx.with_no_evals(monkeypatch)
    result, (call,) = _photo_run(tmp_path, monkeypatch, _Weighs([]), "--yes")
    assert result.exit_code == 0, result.output
    assert _NO_EVALS in result.output
    assert (call["judge"], call["target"]._metric) == (None, "f1_macro")
    assert "f1_macro: the macro average over the 4 labels" in result.output


def test_a_photo_run_whose_only_better_try_broke_a_bar_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base calls every photo a wasp, and the try names all the others and no wasp."""
    wasp, other = [*_PETS][:2]

    def loop(*, dataset: Any, judge: evals.Judge, **_: Any) -> RunResult:
        truth = [*map(str, dataset.test_target)]
        base = fx.passed([wasp] * len(truth), 0.1).result
        better = fx.passed([other if label == wasp else label for label in truth], 0.7)
        assert base is not None
        judge.start(base)
        judge.stamp(better)
        (tmp_path / "dot" / "runs" / "r1").mkdir(parents=True)
        end = {"best": None, "stopped_because": "max_iterations", "run_id": "r1"}
        return RunResult(baseline=base, history=[better], **end)

    models = _Weighs([], says=_WASP)
    result, _ = _photo_run(tmp_path, monkeypatch, models, "--yes", loop=loop)
    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    assert "no network was saved: no try won" in said
    assert f"1 thrown out: finds 0 of the 30 with label = {wasp}, the base 30" in said
    lost = f"it finds clearly fewer with label = {wasp} than the base."
    assert f"Try 1 beat the base on f1_macro (0.7000) and broke a bar: {lost}" in said
    assert said.endswith(f"at your next run type: drop the bar on label = {wasp}")


def test_the_evals_a_person_changed_come_back_with_the_same_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch)
    models = _Weighs([], says=_WASP)
    typed = "label = Ольха must not get worse\nyes\n"
    _, (call,) = _photo_run(tmp_path, monkeypatch, models, typed=typed)
    kept = memory.SqliteMemory(tmp_path / "m.db")
    evals.begin(call["judge"], ExperimentResult(experiment_id="b", error="x"), kept, "r1")
    kept.close()
    with sqlite3.connect(tmp_path / "m.db") as db:
        assert db.execute("SELECT count(*) FROM run_evals").fetchone() == (1,)
    db.close()
    models = _Weighs([], says=_WASP)
    result, (again,) = _photo_run(tmp_path, monkeypatch, models, typed="yes\n")
    assert result.exit_code == 0, result.output
    assert again["judge"].evals == call["judge"].evals
    assert models.tools == []
