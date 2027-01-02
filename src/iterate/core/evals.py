"""How every try of a run is judged: the main score that picks the winner, the bars a try
must not break, the groups that are watched. Code writes them from the training rows, the
Eval Builder on top of that where a model can be asked, and code holds every try to them by
its kept answers. No model is asked here."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import shlex
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import pandas as pd

from iterate.core import codegen, columns, groups, profile, weak_spots
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE
from iterate.core.scoring import (
    PANEL,
    PROBA_METRICS,
    REGISTRY,
    direction,
    full_name,
    named,
    score,
    split_name,
    task_for_metric,
)
from iterate.core.setup import (
    check_label,
    is_free_text,
    no_label_to_pick,
    no_probabilities,
    refuse_labels,
    to_pick,
    to_type,
    validate,
    with_label,
)
from iterate.core.weak_spots import FEWEST

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.groups import Rule
    from iterate.core.weak_spots import First, Paid, Spot, Wrong
    from iterate.schemas.experiment import Experiment, ExperimentResult

log = logging.getLogger(__name__)

EVALS_JSON = "evals.json"
# On a try that broke a bar: it is never the best.
STAMP = "failed_eval"
# On a try that finds as many as the user typed, where the base does not.
REACHED = "reached_eval"
# A label is rare when it holds less than this part of an even share.
RARE = 0.85
# Under this share of the rows the rare label's own f1 is the main score.
A_THIRD = 1 / 3
# A bar breaks past this many standard errors of the difference on the same records.
SURE = 2.0
MOST_GROUPS = 4
# Of fewer training rows a share says nothing, and it can be about one person.
FEW = 10
# Where the 1 row in 100 furthest from the middle holds this part of the squared distance,
# a few rows decide rmse.
FAR_OUT = 0.15
# A main score that one answer for every row gets more than this on is easy to win. Read on
# this many rows at most, with the same share of each label: the screen is drawn again after
# every change.
EASY, EASY_ROWS = 0.5, 10_000
# The base has to beat one answer for every row by this much, or the score is not used.
AS_GOOD = 0.05
AS_ASKED = "as you asked"
AS_SAID = "as you said"
# How the line begins that tells what every holdout record is, which no model may read.
ONE_LABEL_HELD = "Careful: every holdout"
# A label that does not speak for itself, unlike `clay` or `malignant`.
A_CODE = re.compile(r"-?\d+(\.\d+)?|yes|no|true|false|.{1,2}", re.I)
# A label for what fits no other. No task is about it, but `like any other` can stand in one.
_THE_REST = re.compile(r"others?|none|neither|nothing|unknown|rest", re.I)
# A label of two signs that is a name, such as AI, HR or P1, where it is written so.
_SHORT = re.compile(r"(?!NO|OK)[A-Z][A-Z0-9]")
# Scripts that write no space between two words, or join a small one to the word before.
_UNSPACED = re.compile(
    r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
)

By = Literal["code", "agent", "you"]
# Of two labels, the mistake that costs the owner more: a row of the first of ``Look.pair`` is
# missed, or another row is called by its name. "" where nobody named one.
Mistake = Literal["missed", "false alarm", "neither", ""]
# A rule and a label. The rule is empty for every row of the label, the label where a
# number is predicted.
On = tuple[str, str]


# ─── The evals ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Bar:
    """The share of a label's records a try must find, on all rows or in one group: not
    clearly smaller than the base's, or at least ``floor``. Of a number, whose ``label`` is
    empty: how far off a group is, not clearly further than the base."""

    label: str
    group: str = ""
    floor: float | None = None
    by: By = "code"
    # The group as a person reads it.
    words: str = ""
    # Whether a try that finds clearly fewer stays in where it saves at least as many false
    # alarms, so that it makes no more mistakes in all than the base.
    lenient: bool = False

    @property
    def on(self) -> On:
        return self.group, self.label

    def who(self, target: str) -> str:
        return _who(target, self.on, self.words)


@dataclass(frozen=True)
class Group:
    """The rows a rule picks that have one true label."""

    rule: str
    label: str
    words: str = ""
    # Who or what the rows are, as their owner would say it.
    name: str = ""
    by: By = "code"

    @property
    def on(self) -> On:
        return self.rule, self.label

    @property
    def shown(self) -> str:
        """The name with the rule beside it: a name can leave a part of the rule out."""
        words = self.words or self.rule
        if words.lower() in self.name.lower():
            return self.name
        return f"{self.name} ({words})" if self.name else words

    def who(self, target: str) -> str:
        return _who(target, self.on, self.words)


def _who(target: str, on: On, words: str) -> str:
    """The records a bar or a group is about, as a person reads them."""
    rule, label = on
    where = f"where {words or rule}"
    if not label:
        return f"the rows {where}"
    return f"{target} = {label}{f' {where}' if rule else ''}"


@dataclass(frozen=True)
class Meaning:
    """What a label stands for. No words: the Eval Builder could not tell."""

    label: str
    words: str
    by: By = "agent"


class Danger(NamedTuple):
    """The label of three or more that must not be missed, for somebody is in danger then, and
    why. No label: the Eval Builder sees none."""

    label: str
    why: str


@dataclass(frozen=True)
class Notes:
    """What the Eval Builder goes by: what it takes the data for, what the user told it and
    what its look showed. Asked again it starts here, not at the data."""

    # The model that wrote the evals; empty where only the user said something.
    model: str = ""
    # What the answers are used for: the agent's guess, or the line the user typed.
    use: str = ""
    use_by: By = "agent"
    means: tuple[Meaning, ...] = ()
    # In numbers of the training rows, never one of the holdout. On a run by names: what happens
    # when a label is overlooked.
    seen: tuple[str, ...] = ()
    # The user's words on the two mistakes, beside that line.
    said: str = ""

    @property
    def typed(self) -> str:
        """All that the user said of what the answers are for."""
        use = self.use if self.use_by == "you" else ""
        return f"{_ended(use)} {self.said}" if use and self.said else use or self.said

    def kept(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "use": self.use,
            "use_by": self.use_by,
            "labels": [{"label": m.label, "means": m.words, "by": m.by} for m in self.means],
            "seen": list(self.seen),
            "said": self.said,
        }

    @classmethod
    def read(cls, kept: dict[str, Any]) -> Notes:
        means = tuple(Meaning(m["label"], m["means"], m["by"]) for m in kept["labels"])
        seen = tuple(kept["seen"])
        return cls(kept["model"], kept["use"], kept["use_by"], means, seen, kept.get("said", ""))


@dataclass(frozen=True)
class Evals:
    main: str
    bars: tuple[Bar, ...] = ()
    groups: tuple[Group, ...] = ()
    by: By = "code"
    # Why this main score.
    why: str = ""
    # What an earlier run kept and this holdout cannot measure: held to nothing now, and
    # kept for the next run. Its ``main`` is empty where the main score is not part of it.
    aside: Evals | None = None
    # Who picked the main score: "you" is a line typed at a pause. Code and the command pick
    # it anew in every run.
    main_by: By | Literal["command"] = "code"
    # What the user took off of what code writes, so that no later run puts it back: a group,
    # the bar on a label, or every bar, which is ("", "").
    off: tuple[On, ...] = ()
    # The worse mistake, where the main score was made from it.
    mistake: Mistake = ""
    notes: Notes | None = None
    # None where nobody was asked.
    danger: Danger | None = None

    @property
    def writer(self) -> str:
        """The model that wrote them, "" where code did."""
        return "" if self.notes is None else self.notes.model

    def number(self, on: On) -> int:
        """The group's number on every screen, 0 for one that is not watched."""
        return next((n for n, group in enumerate(self.groups, 1) if group.on == on), 0)

    def named(self, bar: Bar, target: str) -> str:
        number = self.number(bar.on) if bar.group else 0
        return f"group {number}" if number else bar.who(target)

    def kept(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "main": self.main,
            "why": self.why,
            "bars": [
                {
                    "label": bar.label,
                    "group": bar.group,
                    "at_least": bar.floor,
                    "by": bar.by,
                    "words": bar.words,
                    "lenient": bar.lenient,
                }
                for bar in self.bars
            ],
            "groups": [
                {"rule": g.rule, "label": g.label, "words": g.words, "name": g.name, "by": g.by}
                for g in self.groups
            ],
            "by": self.by,
            "main_by": self.main_by,
            "worse_mistake": self.mistake,
            "taken_off": [{"group": rule, "label": label} for rule, label in self.off],
        }
        if self.notes is not None:
            out["eval_builder"] = self.notes.kept()
        if self.danger is not None:
            out["must_not_be_missed"] = self.danger._asdict()
        if self.aside is not None:
            left = self.aside.kept()
            parts = ("main", "why", "main_by", "worse_mistake", "bars", "groups")
            out["left_out"] = {part: left[part] for part in parts}
        return out

    @classmethod
    def read(cls, kept: dict[str, Any]) -> Evals:
        """As an earlier run kept them, with what it left out in its place again. A run of
        before the Eval Builder kept no name, no mistake and no notes."""
        left = kept.get("left_out") or {"main": "", "bars": [], "groups": []}
        scored = left if left["main"] else kept
        notes, danger = kept.get("eval_builder"), kept.get("must_not_be_missed")

        def weighs(bar: dict[str, Any]) -> bool:
            worse = scored.get("worse_mistake") or ""
            return _weighs_alarms(scored["main"], worse, bar["label"])

        return cls(
            scored["main"],
            tuple(
                Bar(
                    *(b["label"], b["group"], b["at_least"], b["by"], b["words"]),
                    # An earlier run kept its evals without this mark.
                    lenient=b.get("lenient", b["by"] == "code" and not b["group"] and weighs(b)),
                )
                for b in (*kept["bars"], *left["bars"])
            ),
            tuple(
                Group(g["rule"], g["label"], g["words"], g.get("name", ""), g.get("by", "code"))
                for g in (*kept["groups"], *left["groups"])
            ),
            kept["by"],
            scored["why"],
            main_by=scored.get("main_by", "you"),
            off=tuple((each["group"], each["label"]) for each in kept["taken_off"]),
            mistake=scored.get("worse_mistake", ""),
            notes=None if notes is None else Notes.read(notes),
            danger=None if danger is None else Danger(**danger),
        )

    def write(self, folder: Path) -> Path:
        path = folder / EVALS_JSON
        text = json.dumps(self.kept(), indent=2, ensure_ascii=False) + "\n"
        # Typed words can hold a sign that no file takes.
        path.write_text(text, "utf-8", errors="replace")
        return path


# ─── What code sees before the first try ───────────────────────────────────


@dataclass(frozen=True, eq=False)
class Look:
    """What code saw of the data: for the evals it writes, the lines of the pause and the
    words typed there. The holdout is only counted here."""

    dataset: TabularDataset
    # --average, where it was typed.
    average: str | None = None
    # What a prompt run asks for each row, as the user typed it. None on any other run.
    asked: str | None = None
    # The name of a photo run's folder, never the path to it. None on any other run.
    photos: str | None = None
    study: profile.Study | None = None
    first: First | None = None
    spots: tuple[Spot, ...] = ()
    # Why there is no study, and why no group was looked for: the base could not be asked,
    # or with its answers in ``first`` the search itself failed.
    unstudied: str = ""
    trouble: str = ""
    # Of fewer training rows no share is shown.
    least: int = FEW

    @property
    def target(self) -> str:
        return str(self.dataset.target)

    @property
    def by_names(self) -> bool:
        """Whether the evals go by the task or the folder and by the names of the labels, for a
        prompt run and a photo run have no first model to ask."""
        return self.asked is not None or self.photos is not None

    @property
    def rows(self) -> str:
        """What the user calls the records."""
        return "rows" if self.photos is None else "photos"

    @property
    def row(self) -> str:
        """One of them."""
        return self.rows.removesuffix("s")

    @property
    def numbers(self) -> bool:
        return self.dataset.task != "classification"

    @cached_property
    def free_text(self) -> bool:
        """Whether a label is an answer of the sealed holdout, so that no line may name one."""
        return not self.numbers and is_free_text(self.dataset)

    @property
    def nameless(self) -> bool:
        return self.numbers or self.free_text

    @cached_property
    def truth(self) -> np.ndarray:
        """The training labels as text."""
        return np.asarray(self.dataset.train_target.astype(str), dtype=object)

    @cached_property
    def shares(self) -> pd.Series:
        """The training share of each label, the most common first."""
        return pd.Series(self.truth).value_counts(normalize=True)

    @cached_property
    def held(self) -> dict[str, int]:
        """How many holdout rows have each label that a training row has too. No try can learn
        another one."""
        if self.nameless:
            return {}
        counts = self.dataset.test_target.astype(str).value_counts()
        return {str(x): int(many) for x, many in counts.items() if x in self.shares.index}

    @cached_property
    def few(self) -> tuple[str, ...]:
        """The labels with too few holdout rows to judge a try by, the rarest last."""
        if self.nameless:
            return ()
        return tuple(str(x) for x in self.shares.index if self.held.get(str(x), 0) < FEWEST)

    @cached_property
    def untold(self) -> tuple[str, ...]:
        """The labels no model is told of: too few training rows have one, and it is not judged."""
        least = max(FEW, len(self.truth) / 100)
        return tuple(x for x in self.few if self.shares[x] * len(self.truth) < least)

    @cached_property
    def rare(self) -> str | None:
        """The least common label a bar can count, where it holds well under an even share of
        the labels that are no rarer."""
        enough = [] if self.nameless else [x for x in self.shares.index if x not in self.few]
        if not enough:
            return None
        least = self.shares[enough].idxmin()
        no_rarer = self.shares[self.shares >= self.shares[least]]
        return None if _rare(no_rarer) is None else str(least)

    @cached_property
    def judged(self) -> tuple[str, ...]:
        """The labels with enough holdout rows for a bar or a group."""
        return tuple(x for x in self.labels if self.held.get(x, 0) >= FEWEST)

    @cached_property
    def pair(self) -> tuple[str, str] | None:
        """The two labels of a column that has no more, the one the task names first, else the
        rarer one, where a try can be judged on both. Only then does a mistake have a side."""
        two = [x for x in reversed(self.judged) if x in self.shares.index]
        if len(two) != 2 or len(self.shares) != 2:
            return None
        if self.named in two:
            return self.named, next(x for x in two if x != self.named)
        # As common as each other: the one that sorts last, as plain f1 takes it.
        rarer = min(two, key=self.shares.__getitem__)
        return rarer, next(x for x in two if x != rarer)

    @cached_property
    def named(self) -> str:
        """The one label that the task of a prompt run names, "" where it names none or two of
        them. Of `ironic or not ironic` it is the plain one. Whole words count, in any capitals,
        and `not ironic` is no `ironic`. A mere code and `other` are never the one, but they
        count beside it, as in `yes, no or maybe`."""
        left, found = self.asked or "", list[str]()
        for label in sorted(self.labels, key=len, reverse=True):
            flags = re.NOFLAG if _SHORT.fullmatch(label) else re.I
            left, many = re.subn(_in_a_task(label, len(self.labels)), "|", left, flags=flags)
            found += [label] if many else []
        if len(found) == 2 and _is_the_no_of(*found):
            del found[0]
        if len(found) != 1:
            return ""
        # A file's `ai` is the one where the task writes it as a name, AI.
        name = found[0].upper()
        written = _SHORT.fullmatch(name) and re.search(_in_a_task(name, 2), self.asked or "")
        return found[0] if written or _can_be_asked_for(found[0]) else ""

    @cached_property
    def labels(self) -> tuple[str, ...]:
        """The labels as every list of them stands: the rarest first where one is rare, else
        in their own order. None where no line may name one."""
        if self.nameless:
            return ()
        own: dict[str, Any] = {}
        for side in (self.dataset.train_target, self.dataset.test_target):
            each = side.dropna().drop_duplicates()
            own.update(zip(each.astype(str), each, strict=True))
        names = sorted(own, key=own.__getitem__)
        if _rare(self.shares) is not None:
            names.sort(key=lambda label: self.shares.get(label, 0.0))
        return tuple(names)

    @cached_property
    def _known(self) -> dict[On, Spot | None]:
        return {_on(spot): spot for spot in self.spots}

    def spot(self, on: On) -> Spot | None:
        """A group with its numbers, measured now where the search did not name it. None where
        the base could not be asked, or where it holds none of the label's rows or all."""
        if on not in self._known and on[0] and self.first is not None:
            rule, words = self.rule(on[0]), self.words(on[0])
            self._known[on] = weak_spots.measure(self.dataset, self.first, rule, on[1], words)
        return self._known.get(on)

    def words(self, text: str) -> str:
        """The rule a bar or a group is kept as, as every screen has it."""
        return weak_spots.said(self.rule(text), self.dataset.train_features)

    def rule(self, text: str) -> Rule:
        """The rule a bar or a group is kept as."""
        for (rule, _), spot in self._known.items():
            if rule == text and spot is not None:
                return spot.rule
        return groups.read(text, self.dataset.train_features, saved=True)

    def columns(self, text: str) -> set[str]:
        """The columns a rule stands on."""
        return {test.column for way in self.rule(text).ways for test in way} if text else set()

    def finds(self, on: On) -> float | None:
        """The share of a label's training records the base finds, all of them or a group's.
        None where there are too few to say."""
        rule, label = on
        if rule:
            spot = self.spot(on)
            return None if spot is None or spot.records < self.least else 1 - spot.here
        if self.first is None:
            return None
        its = self.first.truth == label
        return float((self.first.said[its] == label).mean()) if its.sum() >= self.least else None

    def records(self, on: On) -> int:
        """How many holdout records a bar there would count."""
        rule, label = on
        if rule and self.by_names:
            # Counted before the base has answered, and of its answers there are few.
            inside, its = self.rule(rule).mask(self.dataset.test_features), self.dataset.test_target
            return int((inside & (its.astype(str).eq(label) if label else True)).sum())
        if rule:
            spot = self.spot(on)
            return 0 if spot is None else spot.holdout
        return self.held.get(label, 0)

    def at_the_floor(self, on: On) -> bool:
        """Whether the base finds so few of the holdout's records that a loss cannot be seen."""
        found = self.finds(on)
        return bool(on[1]) and found is not None and found * self.records(on) <= SURE**2


def look_at(dataset: TabularDataset, average: str | None = None) -> Look:
    """Study the training rows and ask the base about each of them. A part that fails is left
    out, and the rest still stands."""
    look = _studied(Look(dataset, average))
    if look.free_text:
        return look
    try:
        first = weak_spots.first_answers(dataset)
        look = replace(look, first=first)
        return replace(look, spots=tuple(weak_spots.find(dataset, first)))
    except Exception as exc:
        log.debug("evals: no group was looked for", exc_info=True)
        return replace(look, trouble=f"{type(exc).__name__}: {exc}")


def look_by_names(
    dataset: TabularDataset,
    average: str | None = None,
    *,
    asked: str | None = None,
    photos: str | None = None,
) -> Look:
    """What code sees before any model has answered: the task of a prompt run and its training
    rows, or the folder of a photo run and its labels."""
    known = dataset.train_target.notna().to_numpy()
    if not known.all():
        # An example with no answer has no label.
        x, y = dataset.train_features[known], dataset.train_target[known]
        dataset = replace(dataset, train_features=x, train_target=y)
    if photos is None:
        return _studied(Look(dataset, average, asked=" ".join((asked or "").split())))
    # Its one column holds paths, which no line, message or file may show.
    x, held = dataset.train_features[[]], dataset.test_features[[]]
    dataset = replace(dataset, train_features=x, test_features=held, features=[])
    return Look(dataset, average, photos=photos)


def _studied(look: Look) -> Look:
    try:
        return replace(look, study=profile.study(look.dataset))
    except Exception as exc:
        log.debug("evals: the training rows were not studied", exc_info=True)
        return replace(look, unstudied=f"{type(exc).__name__}: {exc}")


def _on(spot: Spot) -> On:
    return str(spot.rule), spot.label


def _in_a_task(label: str, of: int) -> str:
    """The pattern of a label in the words of a task. ``of``: how many labels there are. Among
    three or more, `how soon` asks for any of them and names none."""
    its = r"[\s_-]+".join(re.escape(word) for word in re.split(r"[\s_-]+", label) if word)
    if _UNSPACED.search(its):
        return its
    how = r"(?<!\bhow )" if of > 2 else ""
    return rf"{how}(?<![\w-]){its}(?!\w)" if its else r"(?!)"


# What a label begins with that says it is not the other one.
_A_NO = re.compile(r"(?:(?:not|non|no|nicht|kein|keine|\u043d\u0435)[\s_-]+|\u4e0d|\u975e|\u65e0)", re.I)


def _is_the_no_of(longer: str, plain: str) -> bool:
    """Whether the longer of two labels is the plain one behind a word such as "not"."""
    no = _A_NO.match(longer)
    return no is not None and longer[no.end() :].casefold() == plain.casefold()


def _can_be_asked_for(label: str) -> bool:
    """Whether a task can be about a label with this name."""
    if _UNSPACED.search(label):
        return len(label) > 1
    return not (A_CODE.fullmatch(label) or _THE_REST.fullmatch(label))


def _rare(shares: pd.Series) -> str | None:
    """The least common of these labels, where it holds well under an even share."""
    if len(shares) < 2 or shares.min() * len(shares) >= RARE * shares.sum():
        return None
    return str(shares.idxmin())


# ─── The evals code writes ─────────────────────────────────────────────────


def by_code(look: Look, metric: str | None = None) -> Evals:
    """The evals of a run no model helped with. ``metric``: the main score as typed."""
    by: Literal["code", "command"] = "command"
    if metric is not None:
        main, why = main_score(metric, look)
    elif look.average is not None and not look.numbers:
        main, why = main_score("f1", look, typed=f"--average {look.average}")
    else:
        (main, why), by = _pick(look), "code"
    watched = _to_watch(look, look.spots)
    return Evals(main, _own_bars(main, look), watched, why=why, main_by=by)


def main_score(metric: str, look: Look, *, typed: str = "") -> tuple[str, str]:
    """The full name of a main score the user typed, and why it reads so. A ValueError says
    why this file cannot be scored on it. ``typed``: what they typed, where it was no name."""
    name, picked = split_name(metric)
    if look.asked is not None and not look.numbers and name in PROBA_METRICS:
        raise ValueError(no_probabilities(metric))
    if (no := validate(name, look.dataset)) is not None:
        raise ValueError(no)
    if picked is not None and look.free_text:
        raise ValueError(no_label_to_pick(look.dataset))
    metric = with_label(metric, look.dataset)
    of_the_named = "" if picked is not None else about_the_named(metric, look)
    _refuse_a_score(of_the_named or metric, look)
    if picked is not None:
        return metric, AS_ASKED
    main = of_the_named or full_name(
        metric, look.dataset.test_target, look.average, free_text=look.free_text
    )
    taken = split_name(main)[1]
    if taken is None:
        return main, AS_ASKED
    whose = "your task names" if of_the_named else "that sorts last"
    why = f"the label {whose}, because you typed {typed or metric} and no label"
    if other := next((label for label in to_pick(look.dataset) if label != taken), ""):
        one = f"{name} of {other}"
        why += f". For the other, type: main is {one} (in a script: {to_type(one)})"
    return main, why


def about_the_named(metric: str, look: Look) -> str:
    """A plain score that takes one label, with the label that the task of a prompt run names.
    "" where the task names none, or where the score is about no one label."""
    if not look.named:
        return ""
    takes = split_name(full_name(metric, look.dataset.test_target, look.average))[1]
    return "" if takes is None else f"{metric} of {look.named}"


def _refuse_a_score(metric: str, look: Look) -> None:
    """A ValueError where this kind of run cannot be scored on it."""
    data, average = look.dataset, look.average
    if look.photos is None:
        table = look.asked is None
        check_label(metric, data, average=average, table=table, prompt=not table)
        return
    if (no := refuse_labels(data, metric=metric, average=average)) is not None:
        raise ValueError(no.removeprefix("--metric "))
    check_label(metric, data, average=average)


def _pick(look: Look) -> tuple[str, str]:
    if look.numbers:
        return "mae", _why_mae(look.dataset.train_target)
    if look.free_text:
        return "f1_macro", "so every answer counts the same"
    shares, few = look.shares, look.few
    counted = shares.drop(list(few))
    rare = _rare(counted)
    others_count = look.by_names and len(shares) > 2
    if len(counted) == 2 and rare is not None and shares[rare] < A_THIRD and not others_count:
        if one_answer_wins(f"f1 of {rare}", look):
            return "f1_macro", f"because on f1 of {rare} {_as_good(rare)}"
        why = "because that label is rare: a try that finds none of them is still right"
        return f"f1 of {rare}", f"{why} {profile.of_100(shares.iloc[0])} times"
    if len(shares) == 2 and few:
        # No count: the reason is kept, and no agent may read one of the holdout.
        so = f"has too few holdout {look.rows} for an f1 of its own"
        return "f1_macro", f"because {look.target} = {few[-1]} {so}"
    if few or (rare is not None and len(shares) > 2):
        return "f1_macro", "so a rare label counts as much as a common one"
    if rare is not None:
        return "f1_macro", "so both labels count the same"
    return "f1_macro", "because no label is rare and each counts the same"


def main_for(mistake: Mistake, look: Look) -> str:
    """The main score that counts the worse of two mistakes: a miss counts in f1 of the first
    of the two labels, the rarer or the named one, a false alarm in its precision, and both
    labels count where neither is worse or where that score is won too easily. A ValueError where
    there are no two labels."""
    if look.pair is None:
        raise ValueError(f"{look.target} has no two labels a try can be judged on")
    main = _alone(mistake, look)
    return "f1_macro" if one_answer_wins(main, look) else main


def _alone(mistake: Mistake, look: Look) -> str:
    assert look.pair is not None
    of = {"missed": "f1", "false alarm": "precision"}.get(mistake)
    return f"{of} of {look.pair[0]}" if of else "f1_macro"


def one_answer_wins(main: str, look: Look) -> bool:
    """Whether a try that gives every row one label would do about as well as the base on this
    score, f1 or precision of that label. Precision of a label the base hardly ever says is
    such a score too: a try that says it three times could win. Where no model has answered,
    each is won too easily on a label that a third of the rows have."""
    return bool(_won_easily(main, look))


def _won_easily(main: str, look: Look) -> str:
    name, label = split_name(main)
    if label is not None and look.by_names:
        share = float(look.shares.get(label, 0.0))
        if share < A_THIRD or name not in ("f1", "precision"):
            return ""
        if name == "precision":
            return f"a try could win by saying {label} on a few sure {look.rows} only"
        gets = f"{2 * share / (1 + share):.2f}"
        return f"a try that says {label} for every {look.row} gets {gets}"
    if look.first is None or label is None:
        return ""
    its, said = look.first.truth == label, look.first.said == label
    if not its.any():
        return _as_good(label)
    right, share = int((its & said).sum()), float(its.mean())
    if name == "precision":
        if said.mean() * look.dataset.n_test < FEWEST:
            return f"the base says {label} so seldom that a try could win with a few rows"
        base, one_answer = right / int(said.sum()), share
    else:
        base, one_answer = 2 * right / int(its.sum() + said.sum()), 2 * share / (1 + share)
    return _as_good(label) if base - one_answer < AS_GOOD else ""


def _as_good(label: str) -> str:
    return f"a try that says {label} for every row would do about as well as the base"


def _why_mae(target: Any) -> str:
    numbers = np.asarray(target, dtype=float)
    away = np.sort((numbers - numbers.mean()) ** 2)
    if away[-math.ceil(len(away) / 100) :].sum() > FAR_OUT * away.sum():
        return "because in rmse a few very large misses would decide"
    return "because it reads in the unit of your column"


def _own_bars(
    main: str,
    look: Look,
    off: Iterable[On] = (),
    mistake: Mistake = "",
    danger: Danger | None = None,
) -> tuple[Bar, ...]:
    """Code's bar on the rare label and on one whose precision decides, unless the user took
    it off. A main score that is this very share already picks by it, and one that reads
    probabilities has no cut between yes and no for a bar to count at."""
    name, about = split_name(main)
    off = {*off}
    if ("", "") in off:
        return ()
    # On precision alone a try that says the label three times, all of them right, wins.
    precise = about if name == "precision" else None
    held = (label for label in (look.rare, precise) if label is not None)
    bars = [Bar(label, lenient=_weighs_alarms(main, mistake, label)) for label in held]
    if look.by_names:
        bars = _bars_by_names(look, precise, mistake)
    if name in PROBA_METRICS:
        bars = []
    if danger is not None and danger.label in look.judged:
        # Never beside the one on the rare label, which code only guesses to matter.
        asked_for = [bar for bar in bars if bar.label in (look.named, precise)]
        bars = [Bar(danger.label, by="agent"), *asked_for]
    first = {bar.label: bar for bar in reversed(bars)}
    return tuple(
        first[label]
        for label in dict.fromkeys(bar.label for bar in bars)
        if label in look.judged and main != f"recall of {label}" and ("", label) not in off
    )


def _weighs_alarms(main: str, mistake: str, label: str) -> bool:
    """Whether code's own bar on a label lets a try find clearly fewer that saves at least as many
    false alarms: where the label's precision is the main score, or would be if it were not won
    too easily."""
    return split_name(main) == ("precision", label) or (
        main == "f1_macro" and mistake == "false alarm"
    )


def _bars_by_names(look: Look, precise: str | None, mistake: Mistake) -> list[Bar]:
    """The bars of a run whose base is not known yet: on the label the task names and on the one
    that the worse of two mistakes loses, else on the rare one. ``precise``: the label whose
    precision decides. Where a false alarm of a label is worse, the bar on it is lenient."""
    lost = lost_by(mistake, look)
    alarm = look.pair[0] if look.pair is not None and mistake == "false alarm" else None
    bars = [Bar(x, lenient=x in (precise, alarm)) for x in (look.named, precise) if x]
    bars += [Bar(lost)] if lost else []
    # Of two labels `none` is an answer like the other one, and no rest.
    rest = look.pair is None and look.rare is not None and _THE_REST.fullmatch(look.rare)
    guessed = look.rare is not None and not rest
    if guessed and not (look.pair is not None and (look.named or lost)):
        bars.append(Bar(str(look.rare)))
    return bars


def lost_by(mistake: Mistake, look: Look) -> str:
    """The label whose rows the worse of two mistakes loses, "" where neither is worse."""
    if look.pair is None or mistake not in ("missed", "false alarm"):
        return ""
    return look.pair[0 if mistake == "missed" else 1]


def _to_watch(look: Look, spots: Sequence[Spot]) -> tuple[Group, ...]:
    """The groups with the most mistakes, one of each label before a second of any: a win on
    one label is often paid for by the other. They stand by label, the most mistakes first."""
    spots = sorted(spots, key=lambda spot: -too_many(spot))
    seen: Counter[str] = Counter()
    turn = []
    for at, spot in enumerate(spots):
        seen[spot.label] += 1
        turn.append((seen[spot.label], at))
    picked = [spots[at] for at in sorted(at for _, at in sorted(turn)[:MOST_GROUPS])]
    if look.labels:
        picked.sort(key=lambda spot: look.labels.index(spot.label))
    return tuple(Group(str(spot.rule), spot.label, spot.words) for spot in picked)


def too_many(spot: Spot) -> float:
    """The mistakes the base makes in a group over those it makes on as many rows elsewhere."""
    return spot.records * (spot.here - spot.elsewhere)


def by_agent(
    code: Evals,
    look: Look,
    watched: Iterable[Group],
    notes: Notes,
    *,
    mistake: Mistake = "",
    why: str = "",
    danger: Danger | None = None,
) -> Evals:
    """The evals of the Eval Builder: its groups, and the main score its worse mistake gives.
    With no ``mistake`` the score stays as ``code`` has it. ``danger``: of three labels or more
    on a prompt run or a photo run."""
    main, main_by = code.main, code.main_by
    if mistake:
        main, main_by = main_for(mistake, look), "agent"
    else:
        why = code.why
    bars = _own_bars(main, look, mistake=mistake, danger=danger)
    return Evals(main, bars, (*watched,), "agent", why, None, main_by, (), mistake, notes, danger)


def again(saved: Evals, fresh: Evals, look: Look) -> Evals:
    """What an earlier run on these training rows was judged by, for this run. The Eval
    Builder's evals come back whole. Of code's own, what the user typed is laid over what code
    writes now. What this holdout cannot measure is left out and kept for the next run."""
    if saved.by == "code":
        return fresh
    main, why, main_by = fresh.main, fresh.why, fresh.main_by
    mistake, cannot = fresh.mistake, ""
    if saved.main_by in ("agent", "you"):
        try:
            if saved.mistake:
                main = main_for(saved.mistake, look)
            else:
                main_score(saved.main, look)
                main = saved.main
            why, main_by, mistake = saved.why, saved.main_by, saved.mistake
        except ValueError:
            cannot = saved.main
        if main_by == "you" and fresh.main_by == "command" and main != fresh.main:
            why = f"as you asked in that run, in place of {fresh.main}"

    def fits(on: On) -> bool:
        return look.records(on) >= FEWEST

    yours = tuple(bar for bar in saved.bars if bar.by == "you" and fits(bar.on))
    barred = {bar.on for bar in yours}
    watched = tuple(group for group in saved.groups if fits(group.on))
    if not saved.writer:
        # As at that pause: code's own stand first, whatever the user added behind them.
        typed = {group.on: group for group in watched if group.by == "you"}
        now = {group.on: group for group in fresh.groups if group.on not in saved.off}
        added = {group.on: group for group in watched if group.on in barred} | typed
        each = (now | added | now | typed).values()
        watched = tuple(g for g in each if look.by_names or look.spot(g.on) is not None)
    elif look.labels:
        # One that was left out goes back to the others of its label, the typed ones stay last.
        typed_last = len(look.labels)
        watched = tuple(
            sorted(
                watched,
                key=lambda g: typed_last if g.by == "you" else look.labels.index(g.label),
            )
        )
    aside = Evals(
        cannot,
        tuple(bar for bar in saved.bars if not fits(bar.on)),
        tuple(group for group in saved.groups if not fits(group.on)),
        why=saved.why if cannot else "",
        main_by=saved.main_by if cannot else "code",
        mistake=saved.mistake if cannot else "",
    )
    notes = _with_what_you_said(fresh.notes, saved.notes)
    danger = fresh.danger if saved.danger is None else saved.danger
    own = _own_bars(main, look, saved.off, mistake, danger)
    return Evals(
        main,
        (*(b for b in own if b.on not in barred), *yours),
        watched,
        saved.by,
        why,
        _some(aside),
        main_by,
        saved.off,
        mistake,
        _without_the_guess(notes) if mistake and main_by == "you" else notes,
        danger,
    )


def without_kinds(saved: Evals, look: Look) -> Evals:
    """The evals an earlier prompt run kept, without the groups code found in the answers of its
    starting prompt: they are of the model that was asked then, and each run looks for its own.
    One that the user gave a bar stays."""
    if look.asked is None:
        return saved
    held = {bar.on for bar in saved.bars if bar.by == "you"}
    return replace(saved, groups=tuple(g for g in saved.groups if g.by != "code" or g.on in held))


def without_columns(evals: Evals, look: Look, gone: Collection[str]) -> Evals:
    """The evals for a run that leaves these columns out. Agents read them, so nothing stays that
    the Eval Builder saw or said of such a column. ``look``: the one that still has them."""

    def stays(on: On) -> bool:
        return look.columns(on[0]).isdisjoint(gone)

    def said(words: str, by: str = "agent") -> str:
        return "" if by == "agent" and columns.mentioned(words, [*gone]) else words

    notes, danger, aside = evals.notes, evals.danger, evals.aside
    if notes is not None:
        means = tuple(replace(m, words=said(m.words, m.by)) for m in notes.means)
        notes = replace(notes, use=said(notes.use, notes.use_by), means=means, seen=())
    return replace(
        evals,
        bars=tuple(bar for bar in evals.bars if stays(bar.on)),
        groups=tuple(
            replace(group, name=said(group.name, group.by))
            for group in evals.groups
            if stays(group.on)
        ),
        why=said(evals.why, evals.main_by),
        aside=None if aside is None else _some(without_columns(aside, look, gone)),
        off=tuple(on for on in evals.off if stays(on)),
        notes=notes,
        danger=None if danger is None else danger._replace(why=said(danger.why)),
    )


def _with_what_you_said(fresh: Notes | None, saved: Notes | None) -> Notes | None:
    """The notes of an earlier run, or those of now with what the user said before in them."""
    if fresh is None or saved is None or saved.model:
        return saved or fresh
    told = {m.label: m for m in saved.means}
    means = (*(m for m in fresh.means if m.label not in told), *told.values())
    return replace(fresh, means=means)


def _without_the_guess(notes: Notes | None) -> Notes | None:
    """The notes without what the Eval Builder took the answers to be used for. It goes with
    the mistake the agent named, and with no other."""
    return notes if notes is None or notes.use_by == "you" else replace(notes, use="")


def _some(aside: Evals | None) -> Evals | None:
    """None where nothing is left in it."""
    if aside is None or not (aside.main or aside.bars or aside.groups):
        return None
    return aside


# ─── Judging a try ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Verdict:
    """How a try did on one bar: records found, of how many, and what it was held against."""

    bar: Bar
    found: float
    records: int
    against: float
    target: str
    # Whose count ``against`` is.
    whose: str
    # The false alarms it saves, too few for what it no longer finds. None: they do not count.
    saved: int | None = None

    @property
    def why(self) -> str:
        """With the counts, for the user. They come from the holdout, so no agent reads them."""
        who = self.bar.who(self.target)
        if not self.bar.label:
            return (
                f"is off by {_near(self.found)} on {who} ({self.records:,} of them),"
                f" {self.whose} by {_near(self.against)}"
            )
        found = f"finds {self.found:,} of the {self.records:,} with {who}"
        if self.bar.floor is not None:
            return f"{found}, under the {_in_100(self.bar.floor)} you asked for"
        found = f"{found}, {self.whose} {self.against:,}"
        if self.saved is None:
            return found
        many = f"only {self.saved:,}" if self.saved > 0 else "no"
        return f"{found}, and saves {many} false alarm{'s' * (self.saved > 1)}"

    @property
    def told(self) -> str:
        """What the agents read: which bar, never how far off."""
        who = self.bar.who(self.target)
        if not self.bar.label:
            return f"is clearly further off on {who} than {self.whose}"
        if self.bar.floor is not None:
            return f"finds under {_in_100(self.bar.floor)} with {who}"
        found = f"finds clearly fewer with {who} than {self.whose}"
        return found if self.saved is None else f"{found} without saving as many false alarms"


def _near(size: float) -> str:
    return f"{size:,.0f}" if abs(size) >= 100 else f"{size:.3g}"


def _in_100(share: float) -> str:
    return f"{100 * share:.3g} of 100"


def answers_of(result: ExperimentResult) -> np.ndarray | None:
    kept = result.artifacts.get(codegen.ANSWERS_JSON)
    if not kept:
        return None
    return np.array([str(a) for a in json.loads(kept)], dtype=object)


def called_of(result: ExperimentResult) -> dict[str, dict[str, int]] | None:
    """For each class, how many of its validation photos a photo network called which class, as
    its session counted them. None where it left no counts."""
    recipe = json.loads(result.artifacts.get(codegen.RECIPE_JSON) or "{}")
    return recipe.get(codegen.VAL_CALLED) or None


def answered(*passes: np.ndarray) -> np.ndarray:
    """The records with an answer in each of these passes. A provider can leave some out, and
    those count for no side."""
    out = np.ones(len(passes[0]), dtype=bool)
    for one in passes:
        out &= one != NO_REPLY
    return out


def numbers_of(answers: np.ndarray, dataset: TabularDataset) -> np.ndarray:
    """Kept answers of a run that predicts a number, one that names none as the training
    median, as the score has it."""
    from iterate.targets.prompt import median_answer

    unusable = answers == UNPARSEABLE
    if not unusable.any():
        return answers.astype(float)
    return np.where(unusable, median_answer(dataset), answers).astype(float)


@dataclass
class Judge:
    """Holds each try's kept answers against the base's, on the same holdout records."""

    evals: Evals
    look: Look
    kept_for: str = ""
    # Whether the run starts from another model than the one the pause asked.
    other_start: bool = False
    broken: dict[str, tuple[Verdict, ...]] = field(default_factory=dict)
    # The evals before each change made while the run goes, the last one at the end, and after
    # which try each change came.
    before: list[Evals] = field(default_factory=list)
    changed: list[int] = field(default_factory=list)
    # What the first network of a photo run gets wrong, and the try it is of.
    wrong: Wrong | None = None
    wrong_in: int = 0
    _base: np.ndarray | None = None
    _plain: np.ndarray | None = None
    _held: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def dataset(self) -> TabularDataset:
        return self.look.dataset

    @property
    def base(self) -> str:
        return "the start" if self.other_start else "the base"

    @property
    def holds(self) -> bool:
        """Whether the answers of the base were kept, which every bar is held against."""
        return self._base is not None

    @cached_property
    def _truth(self) -> np.ndarray:
        return np.asarray(self.dataset.test_target.astype(str), dtype=object)

    def _rows(self, rule: str) -> np.ndarray:
        """The holdout rows a bar with this rule is about."""
        if rule not in self._held:
            features = self.dataset.test_features
            everyone = np.ones(len(features), dtype=bool)
            self._held[rule] = self.look.rule(rule).mask(features) if rule else everyone
        return self._held[rule]

    def start(self, baseline: ExperimentResult) -> list[str]:
        """Take the answers the bars are held against. Where the run starts from another model
        than the pause asked, the lines name each typed bar that model is under already."""
        said = answers_of(baseline)
        self._base = said if said is not None and len(said) == len(self._truth) else None
        if not self.evals.bars:
            return []
        if self._base is None:
            return [f"the answers of {self.base} were not kept, so no bar holds a try"]
        self._ask_the_first_model()
        if self._plain is None:
            return []
        out = []
        for bar in self.evals.bars:
            under = self._broken(bar, self._base)
            if bar.by != "you" or bar.floor is not None or under is None:
                continue
            near = f"{under.against:,}" if bar.label else _near(under.against)
            gets = f"gets {under.found:,} of the {under.records:,} there, the first model {near}"
            if not bar.label:
                gets = f"is off by {_near(under.found)} there, the first model by {near}"
            on = self.evals.named(bar, under.target)
            out.append(f"your bar on {on}: the start {gets}. A try has to get near {near} to win.")
        return out

    def _ask_the_first_model(self) -> None:
        """The answers a typed bar is held against where the run starts from another model."""
        if not self.other_start or self._plain is not None:
            return
        from iterate.targets.model import ModelTarget

        metric = "rmse" if self.look.numbers else "accuracy"
        plain = np.array(
            [str(a) for a in ModelTarget(self.dataset, metric=metric).answer({})[0]], dtype=object
        )
        if self._base is not None and np.array_equal(plain, self._base):
            self.other_start = False
        else:
            self._plain = plain

    def stamp(self, experiment: Experiment) -> str | None:
        """Why the try can never be the best, stamped on it, or None. A try that finds as many
        as the user typed, where the base does not, is marked too."""
        result = experiment.result
        said = answers_of(result) if result is not None and result.succeeded else None
        if said is None or self._base is None or len(said) != len(self._truth):
            return None
        changes = experiment.candidate.changes
        broken = tuple(v for bar in self.evals.bars if (v := self._broken(bar, said)) is not None)
        if broken:
            self.broken[experiment.id] = broken
            changes[STAMP] = told = " and ".join(verdict.told for verdict in broken)
            return told
        if asked := self.missed_by_the_base():
            changes[REACHED] = f"finds {self.asked_for(asked)}, which {self.base} does not"
        return None

    def breaks(self, copy: Sequence[Any], fp32: Sequence[Any]) -> str:
        """Which bars the answers of a network's int8 copy break, held against the network's own
        in the place of the base's, "" where they break none. For the user alone."""
        said, full = (np.array([str(a) for a in each], dtype=object) for each in (copy, fp32))
        held = replace(self, _base=full)
        broken = (held._broken(bar, said) for bar in self.evals.bars)
        return " and ".join(replace(v, whose="fp32").why for v in broken if v is not None)

    def missed_by_the_base(self) -> list[Bar]:
        """The bars with a number of the user's own that the base does not reach."""
        if self._base is None:
            return []
        asked = [bar for bar in self.evals.bars if bar.floor is not None]
        return [bar for bar in asked if self._broken(bar, self._base) is not None]

    def asked_for(self, bars: Iterable[Bar]) -> str:
        who = self.look.target
        return " and ".join(f"at least {_in_100(b.floor or 0)} with {b.who(who)}" for b in bars)

    def who_paid(self, before: Experiment | None, after: Experiment) -> list[str]:
        """What a new best gives up beside the best it takes the place of, empty where that is
        nothing clear. The counts come from the holdout, so no agent reads them."""
        old = self._base if before is None or before.result is None else answers_of(before.result)
        new = answers_of(after.result) if after.result is not None else None
        if old is None or new is None or self.look.nameless:
            return []
        paid = self.paid(old, new)
        if not any(p.fell for p in paid):
            return []
        than = f" than {self.base if before is None else f'try {before.iteration}'}"
        return weak_spots.paid_lines(paid, self.look.target, than, spelled=True)

    def offer(self, before: Experiment | None, after: Experiment) -> str | None:
        """The line that keeps a win like this one from being one, None where none does."""
        old = self._base if before is None or before.result is None else answers_of(before.result)
        new = answers_of(after.result) if after.result is not None else None
        if old is None or new is None:
            return None
        line = self.to_stop(self.paid(old, new), new, now=True)
        return line if line is not None and self.stops(line, after) else None

    def paid(self, old: np.ndarray, new: np.ndarray) -> list[Paid]:
        watched = [
            weak_spots.Watched(number, self.look.rule(g.rule), g.label, g.name or g.words or g.rule)
            for number, g in enumerate(self.evals.groups, 1)
        ]
        held, whole = self.dataset.test_features, self.dataset.train_features
        rows = answered(old, new)
        held, truth, old, new = held[rows], self._truth[rows], old[rows], new[rows]
        owners = self.dataset.owners_of(held)
        return weak_spots.who_paid(held, truth, list(old), list(new), watched, whole, owners)

    def what_it_gets_wrong(self, tried: Experiment) -> list[str]:
        """Which classes the network of a photo run's try gets wrong, by its session's counts.
        Only the first one with counts is looked at, whether it won or not, and what it gets
        wrong is kept for the table at the end. A try with a leak may have learned from the very
        photos it is counted on."""
        result = tried.result
        if self.wrong is not None or self.look.nameless or result is None or not result.succeeded:
            return []
        if "critic_rejected" in tried.candidate.changes or not (called := called_of(result)):
            return []
        self.wrong, self.wrong_in = weak_spots.gets_wrong(called), tried.iteration
        own = "model" in json.loads(result.artifacts[codegen.RECIPE_JSON])
        return weak_spots.wrong_lines(self.wrong, self.look.target, own=own)

    def to_drop(self, experiment_id: str, *, now: bool = False) -> str:
        """What to type at the next pause so that a try like this one can win. ``now``: while
        the run goes, where a group still has its number."""
        evals, target = self.evals, self.look.target
        bars = [verdict.bar for verdict in self.broken[experiment_id]]
        each = [evals.named(bar, target) if now else bar.who(target) for bar in bars]
        line = ", then ".join(f"drop the bar on {who}" for who in each)
        return line if _works(line, evals, self.look) else "drop all bars"

    def to_stop(
        self, paid: list[Paid], said: np.ndarray | None = None, *, now: bool = False
    ) -> str | None:
        """What to type at the next pause so that a win like this one is none, for the label
        that lost most: its group where a bar there throws ``said``, the winner's answers, out,
        else the whole label. None where a bar that never weighs false alarms is on it already.
        ``now``: while the run goes, where a group still has its number."""
        lost = [p for p in paid if p.fell]
        if not lost:
            return None
        most = max(lost, key=lambda p: p.before - p.after)
        whole = Group("", most.label)
        group = self.evals.groups[most.number - 1] if most.number else whole
        if said is not None and self._broken(Bar(most.label, group.rule), said) is None:
            group = whole
        if any(bar.on == group.on and not bar.lenient for bar in self.evals.bars):
            return None
        who = f"group {most.number}" if now and group.rule else group.who(self.look.target)
        return _ask_for(who) if self.look.at_the_floor(group.on) else f"{who} must not get worse"

    def stops(self, line: str, winner: Experiment) -> bool:
        """Whether this line, typed now, would have kept the winner from winning."""
        evals = read_line(line, self.evals, self.look)
        return isinstance(evals, Evals) and winner.id in self.again(evals, [winner])[0].broken

    def read(self, typed: str) -> Evals | str | None:
        """What a line typed while the run goes makes of the evals: other bars or one more
        group, a line back, or None where it is not about them."""
        from iterate.core import columns

        evals, look, data = self.evals, self.look, self.look.dataset
        names = [*map(str, data.features), *filter(None, [data.owner])]
        for text in _readings(typed):
            if not look.by_names and columns.asks_for_a_split(text, names):
                return _SPLIT_STAYS if data.user_split else f"{_SPLIT_STAYS} {_LATER}"
            if text.lower() == "undo":
                return self.before[-1] if self.before else "There is nothing to undo."
            named = split_name(_main_named(text, look) or "")[0] in REGISTRY
            use = look.pair is not None and _USE.fullmatch(text) is not None
            use = use and look.asked is None
            worse = _mistake_named(text, evals, look)
            if isinstance(worse, str) and _NO_MISTAKE in worse:
                return worse.partition(" Type: ")[0]
            if worse is not None and look.pair is None:
                return _only_two(look)
            if named or use or worse is not None or text.lower() == "start over":
                return _MAIN_STAYS
            now: Evals | str | None = None
            with contextlib.suppress(groups.RuleError):
                now = _change(text, evals, look, evals)
            if now is None and _with_meaning(text, evals, look) is not None:
                return self._of_a_meaning()
            if now is not None:
                return self.stays(now) if isinstance(now, Evals) else now
        return None

    def stays(self, now: Evals) -> Evals | str | None:
        """These evals, or why they cannot be the ones of a run that has begun."""
        old = self.evals
        if (now.main, now.mistake) != (old.main, old.mistake):
            return _MAIN_STAYS
        if now.groups[: len(old.groups)] != old.groups:
            return _NUMBERS_STAY + (_FOUND_ANEW if self.look.by_names else _TAKEN_OFF_LATER)
        if {*now.bars} == {*old.bars} and now.groups == old.groups:
            told, known = (() if one.notes is None else one.notes.means for one in (now, old))
            return CHANGES_NOTHING if told == known else self._of_a_meaning()
        return now

    def _of_a_meaning(self) -> str | None:
        """What is said to somebody who types what a label means while the run goes. None on a
        prompt run, where the prompt can say it: the line goes on as a hint."""
        if self.look.asked is not None:
            return None
        if self.look.pair is None or self.evals.main_by != "agent":
            return f"What a label means changes nothing while a run goes. {_LATER}"
        return f"What a label means helps to pick the main score. {_MAIN_STAYS}"

    def again(self, evals: Evals, tries: Sequence[Experiment]) -> tuple[Judge, list[Experiment]]:
        """The same answers held to other evals: a judge of its own, and copies of the tries
        with its marks on them. The run's own are left as they are until ``take``."""
        new = replace(self, evals=evals, broken={})
        if evals.bars:
            new._ask_the_first_model()
        out = []
        for one in tries:
            marks = {k: v for k, v in one.candidate.changes.items() if k not in (STAMP, REACHED)}
            candidate = one.candidate.model_copy(update={"changes": marks})
            out.append(one.model_copy(update={"candidate": candidate}))
            new.stamp(out[-1])
        return new, out

    def take(
        self, new: Judge, tries: Sequence[Experiment], judged: Sequence[Experiment]
    ) -> list[Experiment]:
        """Judge the run by what ``again`` worked out. The tries whose marks moved."""
        if self.before and new.evals is self.before[-1]:
            self.before.pop()
            self.changed.pop()
        else:
            self.before.append(self.evals)
            self.changed.append(max((one.iteration for one in tries), default=0))
        self.evals, self.broken = new.evals, new.broken
        self.other_start, self._plain = new.other_start, new._plain
        moved = []
        for one, other in zip(tries, judged, strict=True):
            if one.candidate.changes != other.candidate.changes:
                one.candidate.changes.clear()
                one.candidate.changes.update(other.candidate.changes)
                moved.append(one)
        return moved

    @property
    def said_of_changes(self) -> str:
        """For the table at the end, where the evals changed while the run went."""
        sets = [{*one.bars} for one in (*self.before, self.evals)]
        at = [n for i, n in enumerate(self.changed) if sets[i] != sets[i + 1]]
        if not at:
            return ""
        after = [f"after try {n}" if n else "before the first try" for n in at]
        when = " and ".join(dict.fromkeys(after))
        again = " Every try here is judged by the new ones." if any(at) else ""
        return f"You changed the bars {when}.{again}"

    def _broken(self, bar: Bar, said: np.ndarray) -> Verdict | None:
        assert self._base is not None
        if not bar.label:
            return self._further_off(bar, said)
        both = answered(self._base, said)
        rows = self._rows(bar.group) & (self._truth == bar.label) & both
        records = int(rows.sum())
        if not records:
            return None
        new, old, whose = said[rows] == bar.label, self._base[rows] == bar.label, self.base
        start = self._base
        if self._plain is not None:
            plain = self._plain[rows] == bar.label
            # A bar someone typed holds a try to the number they read, the first model's. One
            # code put on takes the lower, so a start that over-calls sets it out of nobody's
            # reach.
            if bar.by == "you" or plain.sum() < old.sum():
                start, old, whose = self._plain, plain, "the first model"
        target = self.look.target
        verdict = Verdict(bar, int(new.sum()), records, int(old.sum()), target, whose)
        if bar.floor is not None:
            # 7 in 100 of 100 records is 7.000000000000001 of them.
            return verdict if verdict.found < bar.floor * records - 1e-9 else None
        lost = int(old.sum() - new.sum())
        if lost / weak_spots.spread_by_luck(old.astype(float) - new, self._owners(rows)) <= SURE:
            return None
        if not bar.lenient:
            return verdict
        others = (self._truth != bar.label) & both
        saved = int((start[others] == bar.label).sum() - (said[others] == bar.label).sum())
        # As many as it loses: its misses and false alarms are then no more than the base's.
        return None if saved >= lost else replace(verdict, saved=saved)

    def _owners(self, rows: np.ndarray) -> np.ndarray | None:
        owners = self.dataset.owners_of(self.dataset.test_features)
        return None if owners is None else owners[rows]

    def _further_off(self, bar: Bar, said: np.ndarray) -> Verdict | None:
        assert self._base is not None
        rows = self._rows(bar.group) & answered(self._base, said)
        records = int(rows.sum())
        if records < 2:
            return None
        truth = self._truth[rows].astype(float)

        def off(answers: np.ndarray) -> np.ndarray:
            size: np.ndarray = np.abs(numbers_of(answers[rows], self.dataset) - truth)
            return size

        against, whose = self._base, self.base
        if self._plain is not None:
            against, whose = self._plain, "the first model"
        assert against is not None
        new, old = off(said), off(against)
        more = new - old
        if (owners := self._owners(rows)) is not None:
            more = np.bincount(pd.factorize(owners)[0], more)
        if len(more) < 2 or more.mean() <= SURE * more.std(ddof=1) / math.sqrt(len(more)):
            return None
        target = self.look.target
        return Verdict(bar, float(new.mean()), records, float(old.mean()), target, whose)


# ─── The steps both loops take, none of which may cost a run ───────────────


CHANGES_NOTHING = "That changes nothing."
_LATER = "At your next run, type that before you say yes."
_MAIN_STAYS = f"The main score stays while a run goes, for every try was picked by it. {_LATER}"
_SPLIT_STAYS = "The rows were split before the first try, and that stays while a run goes."
_NUMBERS_STAY = "The groups keep their numbers while a run goes. "
_TAKEN_OFF_LATER = (
    "Take them off at your next run, before you say yes, by the numbers they have there."
)
# A prompt run looks for its own once it has begun, so none of them is there before a yes.
_FOUND_ANEW = "One with no bar decides nothing."


def begin(judge: Judge | None, baseline: ExperimentResult, memory: Any, run_id: str) -> None:
    """Take the base's answers, and leave the evals in memory for the next run."""
    if judge is None:
        return
    try:
        for line in judge.start(baseline):
            log.info("evals: %s", line)
    except Exception as exc:
        judge._base = None
        _went_on(exc, "no bar holds a try in this run")
    keep_for_later(judge, memory, run_id)


def keep_for_later(judge: Judge, memory: Any, run_id: str) -> None:
    keep = getattr(memory, "keep_evals", None)
    if keep is None:
        return
    try:
        keep(run_id, judge.kept_for, judge.evals.kept())
    except Exception as exc:
        _went_on(exc, "they are not kept for your next run")


def write_again(memory: Any, run_id: str, tries: Iterable[Experiment]) -> None:
    """Tries whose marks moved, in the memory the agents and later runs read."""
    try:
        for one in tries:
            memory.rewrite(run_id, one)
    except Exception as exc:
        _went_on(exc, "the agents go on reading the old marks of the tries")


def hold(judge: Judge | None, experiment: Experiment) -> None:
    """Hold a finished try to the bars. One that breaks a bar carries the stamp that keeps it
    from ever being the best."""
    if judge is None:
        return
    try:
        why = judge.stamp(experiment)
    except Exception as exc:
        _went_on(exc, f"iteration {experiment.iteration} is held to no bar")
        return
    if why is not None:
        log.info("evals: iteration %d is thrown out: it %s", experiment.iteration, why)


def say_who_paid(judge: Judge | None, before: Experiment | None, after: Experiment) -> None:
    """For the user, at a new best: what it clearly gives up beside the one before it."""
    if judge is None:
        return
    try:
        for line in judge.who_paid(before, after):
            log.info("evals: %s", line)
    except Exception as exc:
        _went_on(exc, f"what iteration {after.iteration} gives up is not known")


def say_what_it_gets_wrong(judge: Judge | None, tried: Experiment) -> None:
    """For the user, once in a photo run: which classes its first network gets wrong. No agent
    reads it."""
    if judge is None:
        return
    try:
        for line in judge.what_it_gets_wrong(tried):
            log.info("evals: %s", line)
    except Exception as exc:
        _went_on(exc, f"which classes iteration {tried.iteration} gets wrong is not known")


def say_how_to_refuse(judge: Judge | None, before: Experiment | None, after: Experiment) -> None:
    """For the user, at a new best that gives something up: the line that takes the win back."""
    if judge is None:
        return
    try:
        if (line := judge.offer(before, after)) is not None:
            log.info("evals: Not fine with you? Type: %s", line)
    except Exception as exc:
        _went_on(exc, f"how to take back the win of iteration {after.iteration} is not known")


def say_how_to_let_in(
    judge: Judge | None, thrown_out: Experiment, winner: Callable[[str], Experiment | None]
) -> None:
    """For the user, at a try that would be the best but for a bar: the line that lets it.
    ``winner``: the try that is the best by a line, which another one can be."""
    if judge is None or thrown_out.id not in judge.broken:
        return
    try:
        line = judge.to_drop(thrown_out.id, now=True)
        best = winner(line)
        if best is not None and best.id in judge.broken:
            who = "it" if best.id == thrown_out.id else f"try {best.iteration}"
            log.info("evals: To let %s win, type: %s", who, line)
    except Exception as exc:
        _went_on(exc, f"how to let iteration {thrown_out.iteration} win is not known")


def what_moves(
    tries: Sequence[Experiment],
    judged: Sequence[Experiment],
    best: tuple[Experiment | None, Experiment | None],
    base: str,
    *,
    would: bool = False,
) -> str:
    """Which tries other evals throw out or let in again, and which one is the best then.
    ``best``: before and after. ``would``: before the yes that makes it so."""
    if not tries:
        return "No try has finished yet, so nothing moves."
    out: list[int] = []
    back: list[int] = []
    for one, other in zip(tries, judged, strict=True):
        was, now = one.candidate.changes, other.candidate.changes
        if "critic_rejected" in was or "over_budget" in was or (STAMP in was) == (STAMP in now):
            continue
        if STAMP in now:
            out.append(one.iteration)
        elif (was.get("switch") or {}).get("outcome") != "stayed":
            # A switch the run did not make can never win.
            back.append(one.iteration)
    said = []
    if out:
        are = "would be" if would else "is" if len(out) == 1 else "are"
        said.append(f"{_tries(out)} {are} thrown out")
    if back:
        count = "would count" if would else "counts" if len(back) == 1 else "count"
        said.append(f"{_tries(back)} {count} again")
    old, new = (base if one is None else f"try {one.iteration}" for one in best)
    if old == new:
        said.append(f"{new} {'would stay' if would else 'stays'} the best")
    else:
        again = " again" if best[1] is None else ""
        said.append(f"{new} {'would be' if would else 'is'} the best{again or ' now'}")
    line = f"{', '.join(said[:-1])}, and {said[-1]}" if len(said) > 1 else said[0]
    return f"{line[0].upper()}{line[1:]}."


def _tries(numbers: Sequence[int]) -> str:
    if len(numbers) == 1:
        return f"try {numbers[0]}"
    return f"tries {', '.join(map(str, numbers[:-1]))} and {numbers[-1]}"


def _went_on(exc: Exception, so: str) -> None:
    log.warning("evals: %s (%s: %s)", so, type(exc).__name__, exc)
    log.debug("evals", exc_info=True)


# ─── In words ──────────────────────────────────────────────────────────────


class Row(NamedTuple):
    """A watched group on the screen. Its words can wrap beside what stands before and after
    them."""

    number: str
    words: str
    counts: str


def lines(evals: Evals, look: Look) -> list[tuple[str, Sequence[str | Row]]]:
    """What the pause shows, a head and its lines. Every number is from the training rows but
    the count of a label with too few holdout rows."""
    main = [*_main(evals, look), *_careful(evals, look)]
    if look.few:
        some = ", ".join(f"{look.target} = {x} ({look.held.get(x, 0):,})" for x in look.few[-5:])
        more = f" and {len(look.few) - 5} more" if len(look.few) > 5 else ""
        what = "a bar or a group" if look.photos is None else "a bar"
        main.append(f"Too few holdout {look.rows} for {what}: {some}{more}. {FEWEST} are needed.")
    important = [_bar(bar, evals, look) for bar in evals.bars] or [_no_bar(evals, look)]
    if look.by_names:
        important += _beside_the_bars(evals, look)
    data = [] if look.study is None else profile.lines(look.study)
    if look.unstudied:
        data = [f"No summary of it could be made: {look.unstudied}"]
    data += _means(evals, look)
    measured = [f"{_measured(evals.main, look)}. They decide nothing.", *_by_odds(evals, look)]
    left = [] if evals.aside is None else _left_out(evals.aside, evals.main, look)
    return [
        *([("your data", data)] if data else []),
        ("main", main),
        ("important", important),
        ("measured", measured),
        *([("groups", _groups(evals, look))] if look.photos is None else _classes(look)),
        *([("left out", left)] if left else []),
    ]


# What a line says to type at the pause, and what can be typed while a run goes too.
_TO_TYPE = re.compile(
    r"(?:^| )(?:(?:Wrong|Something else|Read you wrong|Is one of them worse)\? )?Type: .*"
)
_TYPE_LATER = re.compile(
    r" (?:To (?:add one|stop that), type|You can ask for a number, such as): .*"
)


def lines_unasked(
    evals: Evals, look: Look, *, typing: bool
) -> list[tuple[str, Sequence[str | Row]]]:
    """What a run shows that asks nobody, without the lines to type that nobody can type there.
    ``typing``: a line can still be typed while the run goes."""
    out: list[tuple[str, Sequence[str | Row]]] = []
    for head, rows in lines(evals, look):
        cut = [
            row
            if isinstance(row, Row)
            else _TO_TYPE.sub("", row if typing else _TYPE_LATER.sub("", row))
            for row in rows
        ]
        out.append((head, [row for row in cut if row]))
    return out


def _means(evals: Evals, look: Look) -> list[str]:
    """What each label is taken to stand for, and what to type where that is wrong."""
    each = [] if evals.notes is None else [m for m in evals.notes.means if m.label in look.labels]

    def right(label: str, asks: str) -> str:
        # Nobody can type a label of one space.
        named = label.strip() and _label_named(f"{look.target} = {label}", look) is not None
        return f"{asks} Type: {label} means ..." if named else ""

    yours = [m for m in each if m.by == "you"]
    out = [f"You said {look.target} = {m.label} means: {_ended(m.words)}" for m in yours]
    if read := [m for m in each if m.by != "you" and m.words]:
        said = "; ".join(f"{m.label} as: {m.words}" for m in read)
        out.append(f"I read {look.target} = {said}.{right(read[0].label, ' Wrong?')}")
    unread = [m.label for m in each if not m.words]
    out += [f"I can't tell what {look.target} = {x} stands for.{right(x, '')}" for x in unread]
    return out


def _main(evals: Evals, look: Look) -> list[str]:
    name, label = split_name(evals.main)
    what = evals.main
    if label is not None:
        what = f"{name} of {look.target} = {label}"
    elif name == "f1_macro":
        # The holdout can hold one more. A table's line has always gone by the training rows.
        each = look.labels if look.by_names else look.shares
        both = "both labels" if len(each) == 2 else "the labels"
        what = f"f1_macro, the average of f1 over {both}"
    elif name == "mae":
        what = f"mae, how far off a prediction of {look.target} is on average"
    if evals.mistake and look.pair is not None:
        if name == "precision":
            what += f": of 100 {look.rows} a try calls {label}, how many are"
        return [what, *_worse(evals, look)]
    ends = " The lowest wins." if direction(evals.main) == "minimize" else ""
    return [f"{what}, {evals.why}.{ends}"]


def _ended(words: str) -> str:
    """Words that somebody typed, as a sentence."""
    return words if words.endswith((".", "!", "?")) else f"{words}."


def to_say(mistake: Mistake, look: Look) -> str:
    """One of the two mistakes, as the screen writes it and a typed line names it."""
    assert look.pair is not None
    rarer, other = look.pair
    said, true = (other, rarer) if mistake == "missed" else (rarer, other)
    return f"to say {said} where {look.target} = {true}"


def _worse(evals: Evals, look: Look) -> list[str]:
    """The mistake the main score was made from, in the words of who named it, and the lines
    that make it another one."""
    notes, mistake, yours = evals.notes or Notes(), evals.mistake, evals.main_by == "you"
    out = []
    if notes.typed:
        out.append(f"You said: {_ended(notes.typed)}")
    elif notes.use:
        out.append(f"I assume you use this to {notes.use}.")
    because = f": {evals.why}." if evals.why else "."
    if mistake == "neither" and yours:
        out.append(f"Either mistake is as bad, {evals.why}.")
    elif mistake == "neither" and not evals.why:
        out.append("I could not tell which mistake is worse, so both labels count the same.")
    elif mistake == "neither":
        out.append(f"Either mistake is then as bad{because}")
    elif yours:
        out.append(f"The worse mistake is {to_say(mistake, look)}, {evals.why}.")
    else:
        out.append(f"The worse mistake is then {to_say(mistake, look)}{because}")
    alone = _alone(mistake, look)
    if evals.main != alone:
        name, label = split_name(alone)
        out.append(
            f"{name} of {look.target} = {label} would be won too easily, because"
            f" {_won_easily(alone, look)}, so both labels count."
        )
    if yours:
        return out
    asks, how = "Something else?", [_OTHER_IS_WORSE, "I use it to ..."]
    if mistake == "neither":
        asks, how = "Is one of them worse?", [*_both_mistakes(look)]
    elif notes.typed:
        asks, how = "Read you wrong?", [_OTHER_IS_WORSE]
    return [*out, f"{asks} Type: {_OR_TYPE.join(how)}"]


def _both_mistakes(look: Look) -> tuple[str, str]:
    """The two lines that name the worse mistake."""
    return f"{to_say('missed', look)} is worse", f"{to_say('false alarm', look)} is worse"


def _careful(evals: Evals, look: Look) -> list[str]:
    """A line for each way to do well on the main score with an answer nobody wants."""
    main = evals.main
    name, about = split_name(main)
    if look.nameless:
        return []
    out, held = list[str](), look.dataset.test_target.astype(str).unique()
    if look.by_names and len(held) == 1 and held[0] in look.shares.index:
        # A table with such a holdout is refused.
        so = "so no score can tell a good try from one that always says it"
        its = f"{look.target} = {held[0]}"
        out.append(f"{ONE_LABEL_HELD} {look.row} a try is scored on has {its}, {so}.")
    if name in PROBA_METRICS:
        return out
    if name == "precision" and about and _few_rows_win(about, evals, look):
        sure = f"on a few sure {look.rows} only"
        out.append(f"Careful: a try that says {about} {sure} can win on it.")
    barred = next((bar for bar in evals.bars if bar.on == ("", about)), None)
    if name == "precision" and look.by_names and look.first is None and barred and barred.lenient:
        # What the base does is not known yet.
        out.append(
            f"Careful: where the base calls about as many {look.rows} {about} by mistake as it"
            f" finds, a try that says {about} on a few sure {look.rows} only can win on it."
        )
    # No other label can do better: a score about one label is won by saying it, any other by
    # saying the most common one.
    every = {str(look.shares.index[0]), split_name(main)[1]} & set(look.shares.index)
    many = np.round(look.shares * min(len(look.truth), EASY_ROWS)).clip(lower=1).astype(int)
    truth = np.repeat(look.shares.index.to_numpy(dtype=object), many)
    best = 0.0
    for label in every:
        same = np.full(len(truth), label, dtype=object)
        got = score("classification", truth, same, include=[main])
        best = max(best, named(got, main, truth).get(main, 0.0))
    if best > EASY:
        gets = "over 0.99" if 0.995 <= best < 1 else f"{best:.2f}"
        alike = f"gives every {look.row} the same answer"
        out.append(f"Careful: a model that {alike} gets {gets} on it.")
    elif not out and (why := _won_easily(main, look)):
        out.append(f"Careful: {why}.")
    return out


def _few_rows_win(label: str, evals: Evals, look: Look) -> bool:
    """Whether a try that says this label on a few sure rows only can win on its precision: no
    bar is on it, or the base makes about as many false alarms as it finds, and saving them
    makes up for finding nearly nobody."""
    bar = next((bar for bar in evals.bars if bar.on == ("", label)), None)
    if bar is None or look.first is None or not bar.lenient:
        return bar is None
    said = look.first.said == label
    # Nine false alarms for ten finds: a tenth of the finds is then enough.
    return bool(1.9 * (look.first.truth[said] == label).sum() <= said.sum())


def _measured(main: str, look: Look) -> str:
    if look.numbers:
        every = [name for name, spec in PANEL.items() if spec.task == "regression"]
        return ", ".join(name for name in every if name != main)
    if look.free_text:
        return "accuracy, and the averages of f1, precision and recall"
    every_label = "f1, precision and recall of every label"
    return every_label if main == "accuracy" else f"accuracy, and {every_label}"


def _by_odds(evals: Evals, look: Look) -> list[str]:
    """The scores that read probabilities, where the tries can have them. A prompt answers in
    words and has none."""
    prompt = look.by_names and look.photos is None
    if look.nameless or prompt or not look.dataset.same_labels:
        return []
    main = split_name(evals.main)[0]
    two_only = ("brier",) if len(look.shares) == 2 else ()
    others = ("roc_auc", "average_precision", "log_loss", *two_only)
    *some, last = (name for name in others if name != main)
    where = "" if main in PROBA_METRICS else ", where a try's model gives them"
    return [f"{', '.join(some)} and {last} too{where}."]


def _bar(bar: Bar, evals: Evals, look: Look) -> str:
    who = evals.named(bar, look.target)
    there = " there" if bar.group else ""
    head = f"{who[0].upper() + who[1:] if bar.group else who} has a bar"
    if not bar.label:
        return (
            f"{head}, {AS_ASKED}. A try that is clearly further off there than the base is"
            " thrown out."
        )
    found = look.finds(bar.on)
    finds = "" if found is None else profile.of_100(found)
    if bar.floor is not None:
        base = f" The base finds {finds}." if finds else ""
        if found is None or found < bar.floor:
            base += " If the base misses it, a try that reaches it wins, even with a lower main"
            base += " score."
        else:
            base += " A try may then find fewer than the base, as long as it finds that many."
        least = f"at least {_in_100(bar.floor)}{there}"
        return f"{head}, {AS_ASKED}: a try must find {least}.{base}"
    line = f"{head}, {AS_ASKED}."
    if bar.by == "agent" and evals.danger is not None:
        line = _dangerous(evals.danger, look)
    if bar.by == "code":
        name, about = split_name(evals.main)
        why = f"because a better {name} can hide a loss there"
        if name == "precision" and about == bar.label:
            why = f"because a try could win by saying {about} on a few sure {look.rows} only"
        if look.by_names and bar.label == look.named:
            why = "because your task names it"
        elif look.by_names and bar.label == lost_by(evals.mistake, look):
            why = "because that is what the worse mistake loses"
        line = f"Code put a bar on {who}, {why}."
    unless = ", unless it saves at least as many false alarms" if bar.lenient else ""
    line += f" A try that finds clearly fewer{there} than the base is thrown out{unless}."
    if look.at_the_floor(bar.on):
        line += (
            f" But the base finds {finds}, so this can hardly stop a try. You can ask for a"
            f" number, such as: {_ask_for(who)}"
        )
    return line


def _dangerous(danger: Danger, look: Look) -> str:
    because = f": {danger.why}" if danger.why else ""
    if not danger.label:
        said = _ended(f"I name no one label that must not be missed{because}")
        if look.untold:
            each = ", ".join(f"{look.target} = {x}" for x in look.untold[-5:])
            each += f" and {len(look.untold) - 5} more" if len(look.untold) > 5 else ""
            said += f" I was not told of {each}: too few training {look.rows} have it."
        return said
    return _ended(f"{look.target} = {danger.label} must not be missed{because}")


def _beside_the_bars(evals: Evals, look: Look) -> list[str]:
    """On a run by names: what the Eval Builder says of the labels where no bar comes of it, and
    what the base is that the others hold a try against."""
    out, danger = list[str](), evals.danger
    if danger is not None:
        why = dict.fromkeys(look.few, f" It has too few holdout {look.rows} for a bar.") | {"": ""}
        if evals.main == f"recall of {danger.label}":
            why[danger.label] = " The main score counts how many of them are found."
        if danger.label in why:
            # With no bar at all the line before says why.
            out.append(f"{_dangerous(danger, look)}{why[danger.label] if evals.bars else ''}")
    if evals.bars:
        starts = "the prompt this run starts from"
        if look.photos is not None:
            starts = "the small network this run starts with"
        out.append(f"The base is {starts}.")
    return out


def _ask_for(who: str) -> str:
    return f"find at least 1 in 10 of {who}"


def _no_bar(evals: Evals, look: Look) -> str:
    """Why no bar holds a try, and the line that adds one."""
    if look.free_text:
        return (
            f"No bar and no group, because {look.target} reads as free text: a label is then an"
            " answer of the sealed holdout, so none is named."
        )
    line = example(evals, look)
    end = ", so only the main score decides." + (f" To add one, type: {line}" if line else "")
    if look.numbers:
        return f"No bar, because a number has no rare label to lose{end}"
    whom = look.rare
    if look.by_names:
        must = "" if evals.danger is None else evals.danger.label
        whom = look.named or must or lost_by(evals.mistake, look) or look.rare
        rest = look.pair is None and whom and _THE_REST.fullmatch(whom)
        if rest and not {("", ""), ("", whom)} & {*evals.off}:
            its = f"{look.target} = {whom}"
            return f"No bar, because the rarest label, {its}, is for what fits no other{end}"
    if whom is None:
        if (least := _rare(look.shares)) is not None:
            return f"No bar, because {look.target} = {least} has too few holdout {look.rows}{end}"
        why = "no label is rare"
        if look.by_names and not look.judged:
            why = f"no label has {FEWEST} holdout {look.rows}"
        elif look.asked is not None:
            why = "your task names no single label and none is rare"
        return f"No bar, because {why}{end}"
    if whom in look.few:
        return f"No bar, because {look.target} = {whom} has too few holdout {look.rows}{end}"
    if whom not in look.shares.index:
        return f"No bar, because no training {look.row} has {look.target} = {whom}{end}"
    name = split_name(evals.main)[0]
    if name in PROBA_METRICS:
        ranks = name.startswith(("roc_auc", "average_precision"))
        does = f"ranks the {look.rows}" if ranks else "scores the probabilities"
        rare = f"{look.target} = {whom}"
        low = look.at_the_floor(("", whom))
        return (
            f"No bar, because {name} {does} and does not count who is found: a try that finds no"
            f" {rare} at all can win. To stop that, type:"
            f" {_ask_for(rare) if low else f'{rare} must not get worse'}"
        )
    if evals.main == f"recall of {whom}":
        return f"No bar, because the main score already counts how many of them are found{end}"
    return f"No bar, {AS_ASKED}{end}"


def _groups(evals: Evals, look: Look) -> list[str | Row]:
    """The watched groups under the label they are about, numbered as the table at the end
    numbers them."""
    if look.free_text:
        return ["None, for the same reason."]
    if look.by_names and look.numbers and not evals.groups:
        return ["None: where a number is predicted the run looks for none."]
    most = look.dataset.n_test if look.numbers else max(look.held.values(), default=0)
    same = "" if look.numbers else " with the same label"
    needs = f"A group needs {FEWEST} holdout rows{same}."
    too_small = f"None: this file is too small to measure one. {needs}"
    if look.by_names and look.first is None and not evals.groups:
        if most < 2 * FEWEST:
            return [too_small]
        looks = "Once the starting prompt has, the run looks for some."
        return [f"None yet, because no model has answered your rows. {looks}"]
    if not evals.groups:
        if look.trouble and look.first is None:
            so = "the base could not be asked"
            return [f"None could be looked for, because {so}: {look.trouble}"]
        if look.trouble:
            return [f"None could be found, because the search failed: {look.trouble}"]
        if any(rule and look.records((rule, x)) >= FEWEST for rule, x in evals.off):
            return [f"None, {AS_ASKED}."]
        if evals.aside is not None and evals.aside.groups:
            return ["None: this holdout has too few rows for those of your earlier run."]
        if most < 2 * FEWEST:
            return [too_small]
        return ["None: the base is not clearly worse on any kind of row it could check."]
    one = len(evals.groups) == 1
    barred = {bar.on for bar in evals.bars if bar.group}
    so = "They decide nothing until you give one a bar."
    if barred:
        so = "Only one with a bar can throw a try out."
    elif one:
        so = "It decides nothing until you give it a bar."
    # On a prompt run a group can stand there before any answer, and then it has no number.
    unasked = look.by_names and look.first is None
    spots = [look.spot(group.on) for group in evals.groups]
    few = [spot is None or spot.records < look.least for spot in spots]
    these = "this one" if one else "these"
    head = f"The base gets {these} wrong more often than the rest."
    if look.numbers:
        head = f"The base is further off on {these} than on the rest."
    if any(few) or any(spot.here <= spot.elsewhere for spot in spots if spot is not None):
        head = f"Every try is counted on {these}."
    out: list[str | Row] = [f"{head} {so}"]
    said = [
        ("", "")
        if spot is None
        else (_near(spot.here), _near(spot.elsewhere))
        if look.numbers
        else (f"{100 * spot.here:.0f}", f"{100 * spot.elsewhere:.0f}")
        for spot in spots
    ]
    far = max((len(here) for here, _ in said), default=0)
    under = None
    each = zip(evals.groups, few, said, strict=True)
    for number, (group, too_few, (here, elsewhere)) in enumerate(each, 1):
        if group.label != under:
            under = group.label
            if unasked:
                out += [f"with {look.target} = {under}"] if under else []
            else:
                out.append(
                    "off by, on average, beside other rows with about the same prediction"
                    if look.numbers
                    else f"of 100 with {look.target} = {under} it gets wrong"
                )
        counts = f"  {here:>{far}} (elsewhere {elsewhere})"
        if too_few:
            counts = "  (too few training rows to say)"
        if unasked:
            counts = "  (no number yet)"
        bar = "  has a bar" if group.on in barred else ""
        out.append(Row(f"  {number}  ", group.shown, f"{counts}{bar}"))
    return out


def _classes(look: Look) -> list[tuple[str, list[str]]]:
    """What stands in the place of the groups on a photo run, nothing where it has no classes. A
    model reads it while the run goes too, so it is true before the first try and after it."""
    if look.nameless:
        return []
    when = "After the first try you see which ones its network gets wrong or mixes up most."
    return [("classes", [when])]


def _left_out(aside: Evals, main: str, look: Look) -> list[str]:
    out = []
    if aside.main not in ("", main):
        why = "this file cannot be scored on it"
        if aside.mistake:
            why = f"a mistake sets it only where each label has {FEWEST} holdout {look.rows}"
        out.append(f"{aside.main} as the main score: {why}.")
    what = {group.on: f"The group {group.who(look.target)}" for group in aside.groups}
    what |= {bar.on: f"The bar on {bar.who(look.target)}" for bar in aside.bars}
    for on, words in what.items():
        many = look.records(on)
        such = look.row if many == 1 else look.rows
        why = f"this holdout has {many:,} such {such} and {FEWEST} are needed"
        if on[0] and look.trouble and look.first is None:
            why = f"the base could not be asked about them ({look.trouble})"
        out.append(f"{words}: {why}.")
    return [*out, f"Kept for your next run on these training {look.rows}."] if out else []


# ─── What a person types at the pause ──────────────────────────────────────


@dataclass(frozen=True)
class Ask:
    """A typed line that only the Eval Builder can act on: what the answers are used for, or
    its evals anew."""

    kind: Literal["use", "afresh"]
    words: str = ""


_YES = {"yes", "y", "start"}
_NO = {"no", "n", "stop", "/stop", "quit", "exit"}
# Said of the screen as often as of the run, so it starts nothing.
_NEARLY = {"ok", "okay", "go", "good", "fine", "sure", "looks good", "looks fine", "yes please"}
_NEARLY |= {"--yes"}
_HELP = {"", "help", "/help"}
_OTHER_IS_WORSE = "the other mistake is worse"
_BOTH_AS_BAD = "both are as bad"
_NEITHER = {_BOTH_AS_BAD, "both mistakes are as bad", "neither is worse"}
# The screen offers the line, so people type it with a word more or less, or with a reason
# behind it. Words that could ask for something else are not taken for one.
_THE_OTHER = re.compile(
    r"(?:no\b\W*)?(?:(?:it\s+is|it['\u2019]?s)\s+)?(?:the\s+)?other\s+(?:mistake|one)"
    r"(?:(?:\s+is|['\u2019]s)\s+(?:(?:far|much|the)\s+)?worse(?:\s+(?:one|mistake))?"
    r"|\s+(?:costs?|hurts?)\s+(?:us\s+|me\s+)?(?:(?:far|much)\s+)?more)"
    r"(?:\s+(?:for|to)\s+(?:us|me))?"
    r"(?:(?:\s*[,.;:(-]+\s*|\s+(?:because|since|as)\s+)"
    r"(?:(?!\b(?:worse|groups?|bars?|watch|drop|least|main|score)\b|%).)*)?",
    re.I,
)
_OR_TYPE = "   or: "
# Where a line of the screen that is too wide is broken first: before what it says to type.
SEAMS = (
    *(" Wrong? Type: ", _OR_TYPE, " To add one, type: ", " To stop that, type: "),
    *(" You can ask for a number, such as: ", " Will you ask about "),
    *(" To judge the tries by it, type: ", " For that, type: "),
)
_USE = re.compile(r"(?:i|we)\s+use\s+(?:it|this)\s+(?:to|for)\b(?P<use>.*)", re.I)
_MEANS = re.compile(r"\s+(?:means|stands\s+for)\b\s*|\s*=+\s*", re.I)
# Where a second wish can begin on the same line.
_JOINT = re.compile(
    r"(?:\s*[,;&+]\s*|\s*\.\s+|\s+(?=(?:and|but|then|also)\s))(?:(?:and|but|then|also)\s+)*", re.I
)
_WATCH = re.compile(r"(?:also\s+)?(?P<only>only\s+)?watch\s+(?P<who>.+)", re.I)
_WHERE = re.compile(r"\s+where\s+", re.I)
_ROWS_WHERE = re.compile(r"(?:(?:the\s+)?rows\s+)?where\s+", re.I)
_GROUP = re.compile(r"group\s+(\d+)", re.I)
_HOLD = re.compile(r"(?P<who>.+?)\s+must\s+not\s+(?:get|be)\s+worse", re.I)
_LEAST = re.compile(
    r"find\s+at\s+least\s+(?P<part>\d+(?:\.\d+)?)\s*(?:%|(?:in|of|out\s+of)\s+(?P<whole>\d+))"
    r"\s+(?:of|in|with)\s+(?P<who>.+)",
    re.I,
)
_DROP = re.compile(r"drop\s+(?P<who>group\s+\d+)", re.I)
_DROP_BAR = re.compile(r"drop\s+the\s+bar\s+on\s+(?P<who>.+)", re.I)
_THEN = re.compile(r",\s*then\s+(?=drop\s+the\s+bar\s+on\s)", re.I)
_DROP_BARS = {"drop all bars", "drop the bars", "drop bars", "drop the bar"}
_DROP_GROUPS = {"drop all groups", "drop the groups", "drop groups"}
_SCORE = re.compile(
    r"(?:(?P<use>use)\s+|(?:the\s+)?main(?:\s+score)?(?:\s+is\s+|\s*[:=]\s*)"
    r"|(?:score|judge)\s+by\s+)(?P<score>.+)",
    re.I,
)
_FLAG = re.compile(r"--metric(?:\s*=\s*|\s+)(?P<score>.+)")


def _readings(said: str) -> Iterator[str]:
    """The words as they were typed, with single spaces, and without the full stop at their
    end, in this order: a label can hold any of it. A flag reads as the line it stands for."""
    one_line = " ".join(said.split())
    forms = [said.strip(), one_line]
    # One sign at a time, for "a.." is "a." with a full stop, not "a".
    while len(forms) < 6 and forms[-1].endswith((".", "!")):
        forms.append(forms[-1][:-1].rstrip())
    for text in dict.fromkeys((*forms, one_line.strip(" .!"))):
        if (flag := _FLAG.fullmatch(text)) is not None:
            with contextlib.suppress(ValueError):
                yield f"main is {' '.join(shlex.split(flag['score']))}"
        else:
            yield text


def nearly_yes(said: str) -> bool:
    """Whether a line that is no yes comes near one: it is said of many things as often as to a
    question, or it asks back."""
    return any(text.lower() in _NEARLY | _YES for text in _readings(said.strip(" ?")))


def read_reply(
    said: str,
    evals: Evals,
    look: Look,
    *,
    fresh: Evals | None = None,
    before: Evals | None = None,
    undo: bool = False,
) -> Evals | Ask | bool | str | None:
    """True to start, False to stop, the evals as changed, a line to say back, what only the
    Eval Builder can act on, or None for words code cannot read. ``fresh``: the first ones of
    this pause, for a start over; None where they are to be asked for anew. ``before``: the
    evals the last change was made to, for an undo. ``undo``: whether there is another one."""
    if said.strip(" \t.!?").lower() in _HELP:
        undo = undo or before is not None
        return can_read(evals, look, undo=undo).removeprefix(f"{_NOT_READ}. ")
    for typed in _readings(said):
        text = typed.lower()
        if text in _YES:
            return True
        if text in _NO:
            return False
        if text == "undo":
            return "There is nothing to undo." if before is None else before
        if text == "start over":
            return Ask("afresh") if fresh is None else fresh
    return "To start, type: yes" if nearly_yes(said) else read_line(said, evals, look)


def read_line(
    said: str, evals: Evals, look: Look, screen: Evals | None = None
) -> Evals | Ask | str | None:
    """The evals as one line changes them, a line to say back, what only the Eval Builder can
    act on, or None for words code cannot read. ``screen``: the evals whose numbers the line
    goes by, where other lines have changed ``evals`` since."""
    # Words that name a label or a group which is there get their answer. Read on, they could
    # name another one: "a." without its full stop is "a".
    refused = asked = ""
    for typed in _readings(said):
        if (use := _USE.fullmatch(typed)) is not None:
            if look.pair is None:
                return _no_mistakes(evals, look)
            if not use["use"].strip(" .\u2026"):
                return f"Finish the line, such as: {_A_USE}"
            for joint in _JOINT.finditer(typed, use.start("use")):
                if _behind(rest := typed[joint.end() :], evals, look) is not None:
                    return _one_at_a_time(typed[: joint.start()], rest)
            return Ask("use", typed)
        with contextlib.suppress(groups.RuleError):
            if (answer := _change(typed, evals, look, screen or evals)) is not None:
                return answer
        metric = _main_named(typed, look)
        scored = metric is not None and split_name(metric)[0] in REGISTRY
        if not scored and (answer := _with_meaning(typed, evals, look)) is not None:
            return answer
        if metric is not None:
            try:
                return _with_main(evals, *main_score(metric, look), look)
            except ValueError as exc:
                refused, asked = f"That cannot be the main score: {exc}", metric
                if split_name(metric)[1] in look.labels:
                    return refused
    return f"{refused}{_that_can(asked, look)}" if refused else None


_A_USE = "I use it to decide who gets a call"


def _behind(said: str, evals: Evals, look: Look) -> Evals | Ask | str | None:
    """What a line comes to that stands behind another one on the same line, None where its
    words are no line of their own."""
    answer = read_line(said, evals, look)
    # "score by risk" can be what the answers are used for.
    of_a_score = isinstance(answer, str) and _main_named(said, look) is not None
    return None if of_a_score else answer


def _one_at_a_time(first: str, then: str) -> str:
    return f"Type them one at a time: {first}   then: {then}"


def unasked(look: Look, why: str = "No model can weigh that here.") -> str:
    """The line back for what the answers are used for, where no model could weigh it."""
    return f"{why} Type one of these: {', '.join((*_both_mistakes(look), _BOTH_AS_BAD))}"


def of_the_mistakes(evals: Evals, look: Look) -> str:
    """What to type about the two mistakes, for words on them that came to nothing."""
    if look.pair is None:
        return _no_mistakes(evals, look)
    return unasked(look, "I could not tell which mistake that calls worse.")


def why_not(said: str, evals: Evals, look: Look) -> str:
    """What keeps words that ask for a bar or a group from being read, "" where they ask for
    none."""
    for typed in _readings(said):
        try:
            _change(typed, evals, look, evals)
        except groups.RuleError as exc:
            return str(exc)
    return ""


def read_as(old: Evals, new: Evals, look: Look, *, spelled: bool = False) -> str:
    """What new evals change, in the lines a person types, for words that a model turned into
    them. "" where nothing changed. A group has its number on the screen of ``old``.
    ``spelled``: with its words too, where that screen is out of sight."""

    def by_number(group: Group) -> str:
        number = f"group {old.number(group.on)}"
        return f"{number} ({group.who(look.target)})" if spelled else number

    said = _changes(old, new, look, by_number)
    # The name of a column stays as it is written.
    own = [line if line.startswith(look.target) else line[0].upper() + line[1:] for line in said]
    return ". ".join([*said[:1], *own[1:]])


def for_later(old: Evals, new: Evals, look: Look) -> list[str]:
    """What new evals change, in lines that a later run reads one at a time. A number can be
    another group's there."""
    return _changes(old, new, look, lambda group: group.who(look.target))


def _changes(old: Evals, new: Evals, look: Look, named: Callable[[Group], str]) -> list[str]:
    """A line for each change. ``named``: how it names a group of ``old``."""

    def who(on: On, words: str) -> str:
        number = old.number(on) if on[0] else 0
        return named(old.groups[number - 1]) if number else _who(look.target, on, words)

    means = () if new.notes is None else new.notes.means
    known = () if old.notes is None else old.notes.means
    said = [f"{look.target} = {m.label} means {m.words}" for m in means if m not in known]
    judged_as_before = (old.main, old.mistake) == (new.main, new.mistake)
    if not judged_as_before:
        name, label = split_name(new.main)
        main = f"main is {name if label is None else f'{name} of {look.target} = {label}'}"
        why = "" if new.why in ("", AS_SAID) else f": {new.why}"
        if new.mistake in ("missed", "false alarm"):
            main += f". The worse mistake is then {to_say(new.mistake, look)}{why}"
        elif new.mistake:
            main += f". Either mistake is then as bad{why}"
        said.append(main)
    gone = {group.on for group in old.groups} - {group.on for group in new.groups}
    said += [f"drop {who(on, '')}" for on in (g.on for g in old.groups) if on in gone]
    left, still = (one.aside or Evals("") for one in (old, new))
    parted = {group.on for group in left.groups} - {*_every_group(new)}
    said += [f"drop {g.who(look.target)}" for g in left.groups if g.on in parted]
    barred = {bar.on for bar in new.bars}
    said += [
        f"watch {who(group.on, group.words)}"
        for group in new.groups
        if not old.number(group.on) and group.on not in barred
    ]
    for bar in new.bars:
        # The bar of code comes and goes with the main score and the worse mistake.
        if bar in old.bars or (bar.by == "code" and not judged_as_before):
            continue
        held = f"{who(bar.on, bar.words)} must not get worse"
        if bar.floor is not None:
            held = f"find at least {100 * bar.floor:.3g} in 100 of {who(bar.on, bar.words)}"
        elif bar.lenient:
            held = f"code's own bar on {who(bar.on, bar.words)} is back, and a try may find fewer"
            held += " there if it saves at least as many false alarms"
        said.append(held)
    # That one is told only where it was asked to go.
    asked = {*new.off} - {*old.off}
    said += [
        f"drop the bar on {who(bar.on, bar.words)}"
        for bar in old.bars
        if bar.on not in barred | gone
        and (bar.by == "you" or judged_as_before or {bar.on, ("", "")} & asked)
    ]
    said += [
        f"drop the bar on {who(bar.on, bar.words)}"
        for bar in left.bars
        if bar not in still.bars and bar.on not in barred | parted
    ]
    return said


def read_back(old: Evals, new: Evals, look: Look) -> str:
    """The line that shows how a model read what the user typed at the pause."""
    what = read_as(old, new, look)
    if not what and new.mistake:
        what = "either mistake is still as bad"
        if new.mistake != "neither":
            what = f"the worse mistake is still {to_say(new.mistake, look)}"
        what += f": {new.why}" if new.why else ""
    said = f"I read that as: {_ended(what.rstrip('.'))}" if what else "Done."
    return f"{said}   (undo takes it back)"


def meaning_typed(old: Evals, new: Evals, look: Look) -> bool:
    """Whether the user has now said what a label stands for, so that the agent is to weigh
    again: the worse of two mistakes, where a main score they picked themselves stays, or, on a
    run by names with more labels, which one must not be missed."""
    if new.notes is None or (look.pair is None and not look.by_names):
        return False
    if look.pair is not None and new.main_by in ("you", "command"):
        return False
    known = () if old.notes is None else old.notes.means
    new_ones = (m for m in new.notes.means if m.by == "you" and m not in known)
    # No question names a label that no model may read, so nothing would be weighed.
    asked = look.pair or {*look.labels} - {*look.untold}
    return any(m.label in asked for m in new_ones)


def _that_can(metric: str, look: Look) -> str:
    """The usual scores this file can be scored on, after a name that is none of its kind."""
    name = split_name(metric)[0]
    if name in REGISTRY and task_for_metric(name) == look.dataset.task:
        return ""
    usual = ("accuracy", "f1", "f1_macro", "precision", "recall", "roc_auc", "log_loss")
    can = []
    for one in ("mae", "rmse", "r2") if look.numbers else usual:
        with contextlib.suppress(ValueError):
            main_score(one, look)
            can.append(one)
    return f". Some that can: {', '.join(can)}"


def _works(line: str, evals: Evals, look: Look) -> bool:
    """Whether the pause takes this line as a change. It takes none with a label that another
    label differs from in its spaces alone, and no bar on one that no training row has."""
    return isinstance(read_line(line, evals, look), Evals)


_NOT_READ = "I could not read that"


def can_read(evals: Evals, look: Look, said: str = "", *, undo: bool = False, why: str = "") -> str:
    """The line back for words nobody could read, with this run's own names in it. Each of them
    works as it stands. ``why``: what stood in the way of the Eval Builder, a whole sentence."""
    number = len(evals.groups)
    big = [label for label in look.labels if look.records(("", label)) >= FEWEST]
    barred = {bar.on for bar in evals.bars}
    whole = [(f"{look.target} = {label}", ("", label)) for label in big]
    if number:
        whole = [(f"group {number}", evals.groups[-1].on)]
    named = {group.on for group in evals.groups}
    found = [f"{_who(look.target, _on(s), s.words)}" for s in look.spots if _on(s) not in named]
    mistakes: Sequence[str] = () if look.pair is None else _both_mistakes(look)
    if evals.mistake in ("missed", "false alarm"):
        mistakes = (_OTHER_IS_WORSE,)
    kinds: tuple[Sequence[str | None], ...] = (
        [example(evals, look, only="group")],
        [example(evals, look, only="label")],
        [_ask_for(who) for who, on in whole if on not in barred],
        [f"drop group {number}"],
        [f"drop the bar on {evals.named(bar, look.target)}" for bar in evals.bars],
        [f"watch {who}" for who in found[:MOST_GROUPS]],
        [_another_main(evals, look)],
        mistakes,
    )
    one_of_each = (
        next((line for line in kind if line and _works(line, evals, look)), None) for kind in kinds
    )
    say = ", ".join(filter(None, ("yes", "no", *one_of_each, "undo" if undo else "")))
    because = "" if why else why_not(said, evals, look)
    not_read = _ended(f"{_NOT_READ}{f': {because}' if because else ''}")
    return f"{f'{not_read} {why}'.rstrip()} I can read: {say}, start over."


def example(
    evals: Evals, look: Look, *, only: Literal["group", "label"] | None = None
) -> str | None:
    """A line that adds a bar and works as it stands: on the watched group with the most
    records the base finds, else on a label."""
    barred = {bar.on for bar in evals.bars}

    def found(numbered: tuple[int, Group]) -> tuple[float, int]:
        number, group = numbered
        finds = (look.finds(group.on) or 0) if group.label else 1
        return look.records(group.on) * finds, number

    watched = sorted(enumerate(evals.groups, 1), key=found, reverse=True)
    whom = [(f"group {number}", group.on) for number, group in watched if only != "label"]
    if only != "group":
        # Counted first: a line is read against every label, and there can be thousands.
        big = (("", label) for label in look.labels if look.records(("", label)) >= FEWEST)
        whom += [(f"{look.target} = {on[1]}", on) for on in big]
    lines = (f"{who} must not get worse" for who, on in whom if on not in barred)
    return next((line for line in lines if _works(line, evals, look)), None)


def _change(typed: str, evals: Evals, look: Look, screen: Evals) -> Evals | str | None:
    """The evals with one bar, group or worse mistake changed, or a line that says why not. A
    RuleError where the line asks for that and names no rows."""
    if len(each := _THEN.split(typed)) > 1 and all(map(_DROP_BAR.fullmatch, each)):
        now: Evals | str | None = evals
        for part in each:
            now = _change(part, now, look, screen) if isinstance(now, Evals) else now
        return now
    if (mistake := _mistake_named(typed, evals, look)) is not None:
        return mistake if isinstance(mistake, str) else mistake_as_said(mistake[0], evals, look)
    if typed.lower() in _DROP_BARS:
        if typed.lower() == "drop the bar" and len(evals.bars) > 1:
            on_each = (f"drop the bar on {screen.named(b, look.target)}" for b in evals.bars)
            say = ", ".join((*(x for x in on_each if _works(x, screen, look)), "drop all bars"))
            return f"There are {len(evals.bars)} bars. Type one of these: {say}"
        return _without(evals, lambda bar: True, ("", ""))
    if (off := _DROP_BAR.fullmatch(typed)) is not None:
        whom = _whom(off["who"], screen, look)
        if isinstance(whom, str):
            return whom
        aside = () if evals.aside is None else evals.aside.bars
        if all(bar.on not in whom for bar in (*evals.bars, *aside)):
            return "There is no bar on it."
        return _without(evals, lambda bar: bar.on in whom, None if whom[0][0] else whom[0])
    if (gone := _DROP.fullmatch(typed)) is not None:
        whom = _whom(gone["who"], screen, look)
        return whom if isinstance(whom, str) else _unwatched(evals, whom)
    if typed.lower() in _DROP_GROUPS:
        if not (every := _every_group(evals)):
            return "There is no group."
        return _unwatched(evals, every)
    if (seen := _WATCH.fullmatch(typed)) is not None:
        whom, only = _whom(seen["who"], screen, look), bool(seen["only"])
        if isinstance(whom, str):
            return whom.replace("example: watch ", "example: only watch ") if only else whom
        return _watching(whom, only, evals, look)
    floor, form = None, "{} must not get worse"
    if (asked := _LEAST.fullmatch(typed)) is not None:
        part, whole = float(asked["part"]), float(asked["whole"] or 100)
        if not 0 < part <= whole:
            return None
        floor = part / whole
        form = f"find at least {asked['part']} in {asked['whole'] or 100} of {{}}"
    elif (asked := _HOLD.fullmatch(typed)) is None:
        return None
    whom = _whom(asked["who"], screen, look, form)
    return whom if isinstance(whom, str) else _with_bar(whom[0], floor, evals, look, screen)


def _without(evals: Evals, gone: Callable[[Bar], bool], off: On | None) -> Evals:
    """The evals without these bars, those kept for the next run among them. ``off``: what
    code does not put back."""

    def left(bars: tuple[Bar, ...]) -> tuple[Bar, ...]:
        return tuple(bar for bar in bars if not gone(bar))

    aside = evals.aside and _some(replace(evals.aside, bars=left(evals.aside.bars)))
    taken = evals.off if off is None or off in evals.off else (*evals.off, off)
    return replace(evals, bars=left(evals.bars), by="you", aside=aside, off=taken)


def _every_group(evals: Evals) -> list[On]:
    """The watched groups, those kept for the next run among them."""
    left = () if evals.aside is None else evals.aside.groups
    return [group.on for group in (*evals.groups, *left)]


def _unwatched(evals: Evals, gone: Collection[On]) -> Evals:
    """The evals without these groups and the bars on them."""

    def left(watched: tuple[Group, ...]) -> tuple[Group, ...]:
        return tuple(group for group in watched if group.on not in gone)

    for on in gone:
        evals = _without(evals, lambda bar, on=on: bar.on == on, on)  # type: ignore[misc]
    aside = evals.aside and _some(replace(evals.aside, groups=left(evals.aside.groups)))
    return replace(evals, groups=left(evals.groups), aside=aside)


def _watching(whom: Sequence[On], only: bool, evals: Evals, look: Look) -> Evals | str:
    """The evals with these rows watched too, or with no other. A new group stands after the
    others, so that none of them gets another number."""
    if not whom[0][0]:
        who = f"{look.target} = {whom[0][1]}"
        if only:
            return _unwatched(evals, [on for on in _every_group(evals) if on[1] != whom[0][1]])
        held = f"{who} must not get worse"
        can = whom[0] not in {bar.on for bar in evals.bars} and _works(held, evals, look)
        ask = f" For a bar, type: {held}" if can else ""
        return f"Every try is measured on {who} already.{ask}"
    new = [on for on in whom if not evals.number(on)]
    for on in new:
        if (why := _too_small(on, look, "a group")) is not None:
            return why
    if not new and not only:
        return f"It is on already: group {evals.number(whom[0])}."
    if only:
        # The same rows with another label may only be left out for this holdout.
        rules = {rule for rule, _ in whom}
        gone = [g.on for g in evals.groups if g.on not in whom]
        gone += [on for on in _every_group(evals)[len(evals.groups) :] if on[0] not in rules]
        evals = _unwatched(evals, gone)
    return replace(_watched_too(evals, new, look), by="you")


def _watched_too(evals: Evals, new: Iterable[On], look: Look) -> Evals:
    new = list(new)
    known = (on for on in new if look.by_names or look.spot(on) is not None)
    more = (Group(*on, _words(on, look), by="you") for on in known)
    off = tuple(on for on in evals.off if on not in new)
    return replace(evals, groups=(*evals.groups, *more), off=off)


def _words(on: On, look: Look) -> str:
    """The words of a group's rule, also where no answer of the base is there to measure it."""
    spot = look.spot(on)
    return groups.on_one_line(look.words(on[0])) if spot is None else spot.words


def _too_small(on: On, look: Look, what: str) -> str | None:
    """Why no try can be judged on these rows, None where one can."""
    rule, label = on
    spot = look.spot(on) if rule else None
    words = weak_spots.said(look.rule(rule), look.dataset.train_features) if rule else ""
    who = _who(look.target, on, words)
    if label and label not in look.shares.index:
        return f"No training {look.row} has {who}, so no try can learn it."
    if rule and spot is None and not look.by_names:
        if look.first is None:
            return f"The base could not be asked, so {what} on some of the rows has no number."
        return (
            f"Of the rows the base was asked about, all or none are {who.removeprefix('the ')},"
            f" so {what} there"
            " tells nothing."
        )
    if (records := look.records(on)) < FEWEST:
        rows = look.row if records == 1 else look.rows
        those = f"with {who}" if label else who.removeprefix("the rows ")
        return f"The holdout has {records:,} {rows} {those}, and {what} needs {FEWEST}."
    return None


def without_counts(said: str) -> str:
    """A line back with no count of the holdout in it, for a model to read."""
    said = re.sub(r" Then a try needs [\d,]+ of the [\d,]+\.", "", said)
    # A label, a value or the head of a column can hold a line break.
    few = r"(?s)The holdout has [\d,]+ (row|photo)s? ((?:with|where) .+?), and (a \w+) needs \d+\."
    return re.sub(few, r"There are too few \1s \2 for \3.", said)


def _with_bar(on: On, floor: float | None, evals: Evals, look: Look, screen: Evals) -> Evals | str:
    rule, label = on
    if (why := _too_small(on, look, "a bar")) is not None:
        return why
    number, words = screen.number(on), _words(on, look) if rule else ""
    if number:
        words = screen.groups[number - 1].words
    who = f"group {number}" if number else _who(look.target, on, words)
    if floor is not None and not label:
        held = f"For a number, type: {who} must not get worse"
        if any(bar.on == on for bar in evals.bars):
            held = f"A number has the other bar, and {who} has it already."
        return f"That is for labels. {held}"
    records = look.records(on)
    if floor is None and look.at_the_floor(on):
        finds = profile.of_100(look.finds(on) or 0)
        return (
            f"The base finds {finds} there, so it can hardly get worse. You can ask for a number,"
            f" such as: {_ask_for(who)}. Then a try needs {math.ceil(records / 10)} of the"
            f" {records:,}."
        )
    bar = Bar(label, rule, floor, by="you", words=words)
    bars = (*(b for b in evals.bars if b.on != on), bar)
    if rule and not evals.number(on):
        evals = _watched_too(evals, [on], look)
    return replace(evals, bars=bars, by="you", off=tuple(x for x in evals.off if x != on))


def with_mistake(evals: Evals, look: Look, mistake: Mistake, why: str, by: By) -> Evals:
    """The evals with another worse mistake, and with the main score that counts it."""
    now = _with_main(evals, main_for(mistake, look), why, look, mistake)
    return replace(now, main_by=by)


def with_danger(evals: Evals, look: Look, danger: Danger) -> Evals:
    """The evals with another label that must not be missed, and with its bar. The main score
    stays."""
    now = _with_main(replace(evals, danger=danger), evals.main, evals.why, look, evals.mistake)
    return replace(now, main_by=evals.main_by, aside=evals.aside)


def mistake_as_said(mistake: Mistake, evals: Evals, look: Look) -> Evals:
    """The worse mistake as the user names it."""
    now = with_mistake(evals, look, mistake, AS_SAID, "you")
    return replace(now, notes=_without_the_guess(now.notes))


_NO_MISTAKE = "is right, so it is no mistake."


def _mistake_named(typed: str, evals: Evals, look: Look) -> tuple[Mistake] | str | None:
    """The mistake a line calls the worse one, or a line back where it is not clear which."""
    if typed.lower() in _NEITHER:
        return ("neither",) if look.pair is not None else _no_mistakes(evals, look)
    other = _THE_OTHER.fullmatch(typed) is not None
    if look.pair is None:
        return _no_mistakes(evals, look) if other else None
    if other and evals.mistake in ("missed", "false alarm"):
        return ("false alarm" if evals.mistake == "missed" else "missed",)
    both = _both_mistakes(look)
    if other:
        return f"The screen names no worse mistake. Type: {_OR_TYPE.join(both)}"
    said = re.sub(r"^\s*say\b", "to say", typed, flags=re.I)
    right = [f"to say {label} where {look.target} = {label} is worse" for label in look.pair]
    which = _nearest(said, [*both, *right])
    if which is None or which < len(both):
        return None if which is None else (("missed", "false alarm")[which],)
    label = look.pair[which - len(both)]
    return f"To say {label} where {look.target} = {label} {_NO_MISTAKE} Type: {_OR_TYPE.join(both)}"


def _only_two(look: Look) -> str:
    """With no label in it: a model gets to read this too."""
    return (
        "The worse mistake can set the main score only where there are two labels, each with"
        f" {FEWEST} holdout {look.rows} or more."
    )


def _no_mistakes(evals: Evals, look: Look) -> str:
    return f"{_only_two(look)} To set it, type: {_another_main(evals, look)}"


def _another_main(evals: Evals, look: Look) -> str:
    """A line for a main score that is not the one it has."""
    first, second = ("rmse", "mae") if look.numbers else ("f1_macro", "accuracy")
    return f"main is {second if evals.main == first else first}"


def _with_meaning(typed: str, evals: Evals, look: Look) -> Evals | str | None:
    """The evals with what a typed line says a label stands for."""
    if typed.endswith("?"):
        return None
    for cut in _MEANS.finditer(typed):
        head, words = typed[: cut.start()].strip(), typed[cut.end() :].strip(" .\u2026")
        # "Churn 1 = left", beside "Churn = 1 means left" and "1 means left".
        bare = re.sub(rf"{re.escape(look.target)}\s+", "", head, count=1, flags=re.I)
        named = (_label_named(form, look) for form in (head, f"{look.target} = {head}"))
        label = next(filter(None, (*named, _label_named(f"{look.target} = {bare}", look))), None)
        if label is None:
            continue
        if not words:
            return f"Finish the line, such as: {label} means they came back"
        for joint in _JOINT.finditer(words):
            first = _told(evals, label, words[: joint.start()])
            more = _behind(rest := words[joint.end() :], first, look)
            if isinstance(more, Ask):
                return _one_at_a_time(f"{label} means {words[: joint.start()]}", rest)
            if more is not None:
                return more
        return _told(evals, label, words)
    return None


def _told(evals: Evals, label: str, words: str) -> Evals:
    """The evals with what the user says a label stands for."""
    notes = evals.notes or Notes()
    means = tuple(m for m in notes.means if m.label != label)
    notes = replace(notes, means=(*means, Meaning(label, words, "you")))
    return replace(evals, notes=notes, by="you")


def _with_main(evals: Evals, main: str, why: str, look: Look, mistake: Mistake = "") -> Evals:
    """Another main score, with the bar code sets beside that one. ``mistake``: the worse one it
    was made from."""

    def typed(bars: tuple[Bar, ...]) -> tuple[Bar, ...]:
        return tuple(bar for bar in bars if bar.by == "you")

    yours = typed(evals.bars)
    theirs = {bar.on for bar in yours}
    own = _own_bars(main, look, evals.off, mistake, evals.danger)
    code = (bar for bar in own if bar.on not in theirs)
    aside = evals.aside and _some(
        replace(evals.aside, main="", why="", mistake="", bars=typed(evals.aside.bars))
    )
    bars = (*code, *yours)
    return replace(
        evals, main=main, bars=bars, by="you", why=why, aside=aside, main_by="you", mistake=mistake
    )


def _main_named(typed: str, look: Look) -> str | None:
    """The main score a line asks for, None where it asks for none."""
    new = _SCORE.fullmatch(typed)
    # A column can be called main, and "main = no must not get worse" asks for a bar.
    if new is None or _HOLD.fullmatch(typed) is not None:
        return None
    metric = _score_named(new["score"], look)
    return metric if not new["use"] or split_name(metric)[0] in REGISTRY else None


def _score_named(said: str, look: Look) -> str:
    """The score these words name, as its name is written. A person can type F1, or f1 of
    Churn = 1 as the screen has it, or put the name or the label in quote marks."""
    bare = said.strip("\"' ")
    for words in (said.strip(), bare):
        name, *about = re.split(r"\s+of\s+", words, maxsplit=1, flags=re.I)
        if (name := name.lower()) not in REGISTRY:
            continue
        for label in (form for typed in about for form in (typed, typed.strip("\"' "))):
            known = _label_named(f"{look.target} = {label}", look) or _label_named(label, look)
            if known is not None:
                return f"{name} of {known}"
        return " of ".join((name, *about))
    return bare


def _whom(said: str, screen: Evals, look: Look, form: str = "") -> tuple[On, ...] | str:
    """The watched group of that number, every record of a label, or those of them a rule
    holds: of each label where the words name none. A line back for a group that is not there,
    and for a bar with no label, whose line is ``form``. A RuleError for any other words."""
    if (group := _GROUP.fullmatch(said.strip())) is not None:
        number, many = int(group[1]), len(screen.groups)
        if 1 <= number <= many:
            return (screen.groups[number - 1].on,)
        there = f", only {'1' if many == 1 else f'1 to {many}'}" if many else ""
        return f"There is no group {number} on this screen{there}."
    if (label := _label_named(said, look)) is not None:
        return (("", label),)
    if look.free_text:
        raise groups.RuleError(f"{look.target} reads as free text, so no rows of it are named")
    if look.photos is not None:
        why = _no_columns(screen, look)
        if _A_RULE.search(said) is not None:
            return f"{why[0].upper()}{why[1:]}"
        raise groups.RuleError(why)
    frame = look.dataset.train_features

    def on(rule: Rule, label: str) -> On:
        """As the screen has it, where a watched group holds the same rows."""
        rows = rule.mask(frame)
        for group in screen.groups:
            if group.label == label and np.array_equal(look.rule(group.rule).mask(frame), rows):
                return group.on
        return str(rule), label

    for cut in _WHERE.finditer(said):
        if (label := _label_named(said[: cut.start()], look)) is not None:
            return (on(groups.read(said[cut.end() :], frame), label),)
    rule = groups.read(_ROWS_WHERE.sub("", said, count=1), frame)
    if look.numbers:
        return (on(rule, ""),)
    each = [on(rule, label) for label in look.judged]
    big = [one for one in each if look.records(one) >= FEWEST]
    if not big:
        return (_too_small(each[0], look, "a group") if each else None) or "No label can be judged."
    if not form and len(big) <= MOST_GROUPS:
        return tuple(big)
    words = weak_spots.said(rule, frame)
    whole = form or "watch {}"
    ways = (whole.format(_who(look.target, one, words)) for one in big)
    way = next((line for line in ways if _works(line, screen, look)), None)
    return "Of which label?" + (f" Type, for example: {way}" if way else "")


# Signs and words of a condition on a column.
_A_RULE = re.compile(
    r"[<>]|[=!]=|\b(?:where|contains|has\s+(?:the\s+)?word|is\s+(?:not\s+)?empty)\b", re.I
)


def _no_columns(evals: Evals, look: Look) -> str:
    """Why a photo run takes no rule, with a line it does take."""
    if look.numbers:
        return "a photo run has no columns, so no line can name some of the photos"
    line = example(evals, look, only="label")
    such = f", such as: {line}" if line else ""
    return f"a photo run has no columns, so a bar can stand on a class only{such}"


def _label_named(said: str, look: Look) -> str | None:
    """The label these words name as the screen writes it, "Churn = 1"."""
    which = _nearest(said, [f"{look.target} = {label}" for label in look.labels])
    return None if which is None else look.labels[which]


def _nearest(said: str, each: Sequence[str]) -> int | None:
    """Which of these lines the words are. Other spaces, then other capitals, then "==", "is"
    and quote marks are read too, where only one line comes that near."""

    def one_line(words: str) -> str:
        return " ".join(words.split())

    def loose(words: str) -> str:
        return re.sub(r"\s*=\s*", "=", one_line(words)).lower()

    def looser(words: str) -> str:
        bare = re.sub(r"(?<!\w)[\"']|[\"'](?!\w)", "", one_line(words))
        return re.sub(r"\s*(?:==|=|\bis\b)\s*", "=", bare).lower()

    for form in (str.strip, one_line, loose, looser):
        same = [n for n, line in enumerate(each) if form(line) == form(said)]
        if same:
            return same[0] if len(same) == 1 else None
    return None
