"""How every try of a run is judged: the main score that picks the winner, the bars a try
must not break, the groups that are watched. Code writes them from the training rows and
holds every try to them by its kept answers; no model is asked."""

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

from iterate.core import codegen, groups, profile, weak_spots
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
    from iterate.core.weak_spots import First, Paid, Spot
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

By = Literal["code", "you"]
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

    @property
    def on(self) -> On:
        return self.rule, self.label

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
                }
                for bar in self.bars
            ],
            "groups": [{"rule": g.rule, "label": g.label, "words": g.words} for g in self.groups],
            "by": self.by,
            "main_by": self.main_by,
            "taken_off": [{"group": rule, "label": label} for rule, label in self.off],
        }
        if self.aside is not None:
            left = self.aside.kept()
            out["left_out"] = {part: left[part] for part in ("main", "why", "bars", "groups")}
        return out

    @classmethod
    def read(cls, kept: dict[str, Any]) -> Evals:
        """As an earlier run kept them, with what it left out in its place again."""
        left = kept.get("left_out") or {"main": "", "bars": [], "groups": []}
        scored = left if left["main"] else kept
        main_by: By = "you" if left["main"] else kept["main_by"]
        return cls(
            scored["main"],
            tuple(
                Bar(b["label"], b["group"], b["at_least"], b["by"], b["words"])
                for b in (*kept["bars"], *left["bars"])
            ),
            tuple(
                Group(g["rule"], g["label"], g["words"]) for g in (*kept["groups"], *left["groups"])
            ),
            kept["by"],
            scored["why"],
            main_by=main_by,
            off=tuple((each["group"], each["label"]) for each in kept["taken_off"]),
        )

    def write(self, folder: Path) -> Path:
        path = folder / EVALS_JSON
        path.write_text(json.dumps(self.kept(), indent=2, ensure_ascii=False) + "\n", "utf-8")
        return path


# ─── What code sees before the first try ───────────────────────────────────


@dataclass(frozen=True, eq=False)
class Look:
    """What code saw of the data: for the evals it writes, the lines of the pause and the
    words typed there. The holdout is only counted here."""

    dataset: TabularDataset
    # --average, where it was typed.
    average: str | None = None
    study: profile.Study | None = None
    first: First | None = None
    spots: tuple[Spot, ...] = ()
    # Why there is no study, and why no group was looked for: the base could not be asked,
    # or with its answers in ``first`` the search itself failed.
    unstudied: str = ""
    trouble: str = ""

    @property
    def target(self) -> str:
        return str(self.dataset.target)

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
    def labels(self) -> tuple[str, ...]:
        """The labels as every list of them stands: the rarest first where one is rare, else
        in their own order. None where no line may name one."""
        if self.nameless:
            return ()
        own: dict[str, Any] = {}
        for side in (self.dataset.train_target, self.dataset.test_target):
            each = side.drop_duplicates()
            own.update(zip(each.astype(str), each, strict=True))
        names = sorted(own, key=own.__getitem__)
        if _rare(self.shares) is not None:
            names.sort(key=lambda label: self.shares.get(label, 0.0))
        return tuple(names)

    @cached_property
    def _found(self) -> dict[On, Spot]:
        return {_on(spot): spot for spot in self.spots}

    def spot(self, on: On) -> Spot | None:
        return self._found.get(on)

    def rule(self, text: str) -> Rule:
        """The rule a bar or a group is kept as."""
        for (rule, _), spot in self._found.items():
            if rule == text:
                return spot.rule
        return groups.read(text, self.dataset.train_features, saved=True)

    def finds(self, on: On) -> float | None:
        """The share of a label's training records the base finds, all of them or a group's."""
        rule, label = on
        if rule:
            spot = self.spot(on)
            return None if spot is None else 1 - spot.here
        if self.first is None:
            return None
        its = self.first.truth == label
        return float((self.first.said[its] == label).mean()) if its.any() else None

    def records(self, on: On) -> int:
        """How many holdout records a bar there would count."""
        rule, label = on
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
    look = Look(dataset, average)
    try:
        look = replace(look, study=profile.study(dataset))
    except Exception as exc:
        log.debug("evals: the training rows were not studied", exc_info=True)
        look = replace(look, unstudied=f"{type(exc).__name__}: {exc}")
    if look.free_text:
        return look
    try:
        first = weak_spots.first_answers(dataset)
        look = replace(look, first=first)
        return replace(look, spots=tuple(weak_spots.find(dataset, first)))
    except Exception as exc:
        log.debug("evals: no group was looked for", exc_info=True)
        return replace(look, trouble=f"{type(exc).__name__}: {exc}")


def _on(spot: Spot) -> On:
    return str(spot.rule), spot.label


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
    if (no := validate(name, look.dataset)) is not None:
        raise ValueError(no)
    if picked is not None and look.free_text:
        raise ValueError(no_label_to_pick(look.dataset))
    metric = with_label(metric, look.dataset)
    check_label(metric, look.dataset, average=look.average, table=True)
    if picked is not None:
        return metric, AS_ASKED
    main = full_name(metric, look.dataset.test_target, look.average, free_text=look.free_text)
    taken = split_name(main)[1]
    if taken is None:
        return main, AS_ASKED
    why = f"the label that sorts last, because you typed {typed or metric} and no label"
    if other := next((label for label in to_pick(look.dataset) if label != taken), ""):
        one = f"{name} of {other}"
        why += f". For the other, type: main is {one} (in a script: {to_type(one)})"
    return main, why


def _pick(look: Look) -> tuple[str, str]:
    if look.numbers:
        return "mae", _why_mae(look.dataset.train_target)
    if look.free_text:
        return "f1_macro", "so every answer counts the same"
    shares, few = look.shares, look.few
    counted = shares.drop(list(few))
    rare = _rare(counted)
    if len(counted) == 2 and rare is not None and shares[rare] < A_THIRD:
        if one_answer_wins(f"f1 of {rare}", look):
            return "f1_macro", f"because on f1 of {rare} {_as_good(rare)}"
        why = "because that label is rare: a try that finds none of them is still right"
        return f"f1 of {rare}", f"{why} {profile.of_100(shares.iloc[0])} times"
    if len(shares) == 2 and few:
        # No count: the reason is kept, and no agent may read one of the holdout.
        so = "has too few holdout rows for an f1 of its own"
        return "f1_macro", f"because {look.target} = {few[-1]} {so}"
    if few or (rare is not None and len(shares) > 2):
        return "f1_macro", "so a rare label counts as much as a common one"
    if rare is not None:
        return "f1_macro", "so both labels count the same"
    return "f1_macro", "because no label is rare and each counts the same"


def one_answer_wins(main: str, look: Look) -> bool:
    """Whether a try that gives every row one label would do about as well as the base on this
    score, f1 or precision of that label. Precision of a label the base hardly ever says is
    such a score too: a try that says it three times could win."""
    name, label = split_name(main)
    if look.first is None or label is None:
        return False
    its, said = look.first.truth == label, look.first.said == label
    if not its.any():
        return True
    right, share = int((its & said).sum()), float(its.mean())
    if name == "precision":
        if said.mean() * look.dataset.n_test < FEWEST:
            return True
        base, one_answer = right / int(said.sum()), share
    else:
        base, one_answer = 2 * right / int(its.sum() + said.sum()), 2 * share / (1 + share)
    return base - one_answer < AS_GOOD


def _as_good(label: str) -> str:
    return f"a try that says {label} for every row would do about as well as the base"


def _why_mae(target: Any) -> str:
    numbers = np.asarray(target, dtype=float)
    away = np.sort((numbers - numbers.mean()) ** 2)
    if away[-math.ceil(len(away) / 100) :].sum() > FAR_OUT * away.sum():
        return "because in rmse a few very large misses would decide"
    return "because it reads in the unit of your column"


def _own_bars(main: str, look: Look, off: Iterable[On] = ()) -> tuple[Bar, ...]:
    """Code's bar on the rare label, unless the user took it off. A main score that is this
    very share already picks by it, and one that reads probabilities has no cut between yes
    and no for a bar to count at."""
    if look.rare is None or main == f"recall of {look.rare}":
        return ()
    if split_name(main)[0] in PROBA_METRICS or {("", ""), ("", look.rare)} & {*off}:
        return ()
    return (Bar(look.rare),)


def _to_watch(look: Look, spots: Sequence[Spot], barred: Collection[On] = ()) -> tuple[Group, ...]:
    """The groups with the most mistakes, one of each label before a second of any: a win on
    one label is often paid for by the other. One in ``barred`` comes before all. They stand by
    label, the most mistakes first."""
    spots = sorted(spots, key=lambda spot: -_too_many(spot))
    seen: Counter[str] = Counter()
    turn = []
    for own, at in sorted((_on(spot) not in barred, at) for at, spot in enumerate(spots)):
        seen[spots[at].label] += 1
        turn.append((own, seen[spots[at].label], at))
    many = max(MOST_GROUPS, len(barred))
    picked = [spots[at] for at in sorted(at for *_, at in sorted(turn)[:many])]
    if look.labels:
        picked.sort(key=lambda spot: look.labels.index(spot.label))
    return tuple(Group(str(spot.rule), spot.label, spot.words) for spot in picked)


def _too_many(spot: Spot) -> float:
    """The mistakes the base makes in a group over those it makes on as many rows elsewhere."""
    return spot.records * (spot.here - spot.elsewhere)


def again(saved: Evals, fresh: Evals, look: Look) -> tuple[Evals, Look]:
    """What code writes for this run, with what the user typed at the pause of an earlier one.
    What this holdout cannot measure is left out now and kept for the next run."""
    if saved.by == "code":
        return fresh, look
    main, why, main_by, cannot = fresh.main, fresh.why, fresh.main_by, ""
    if saved.main_by == "you":
        try:
            main_score(saved.main, look)
            main, why, main_by = saved.main, saved.why, "you"
        except ValueError:
            cannot = saved.main
        if fresh.main_by == "command" and main != fresh.main:
            why = f"as you asked at the pause of that run, in place of {fresh.main}"
    more = []
    if look.first is not None:
        more = [
            weak_spots.measure(look.dataset, look.first, look.rule(g.rule), g.label, g.words)
            for g in saved.groups
            if look.spot(g.on) is None
        ]
    look = replace(look, spots=(*look.spots, *filter(None, more)))

    def fits(on: On) -> bool:
        return look.records(on) >= FEWEST

    yours = tuple(bar for bar in saved.bars if bar.by == "you" and fits(bar.on))
    barred = {bar.on for bar in yours}
    shown = barred | {group.on for group in fresh.groups}.difference(saved.off)
    aside = Evals(
        cannot,
        tuple(bar for bar in saved.bars if not fits(bar.on)),
        tuple(group for group in saved.groups if not fits(group.on)),
        why=saved.why if cannot else "",
    )
    evals = Evals(
        main,
        (*(b for b in _own_bars(main, look, saved.off) if b.on not in barred), *yours),
        _to_watch(look, [spot for spot in look.spots if _on(spot) in shown], barred),
        "you",
        why,
        _some(aside),
        main_by,
        saved.off,
    )
    return evals, look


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
        return f"{found}, {self.whose} {self.against:,}"

    @property
    def told(self) -> str:
        """What the agents read: which bar, never how far off."""
        who = self.bar.who(self.target)
        if not self.bar.label:
            return f"is clearly further off on {who} than {self.whose}"
        if self.bar.floor is not None:
            return f"finds under {_in_100(self.bar.floor)} with {who}"
        return f"finds clearly fewer with {who} than {self.whose}"


def _near(size: float) -> str:
    return f"{size:,.0f}" if abs(size) >= 100 else f"{size:.3g}"


def _in_100(share: float) -> str:
    return f"{100 * share:.3g} of 100"


def answers_of(result: ExperimentResult) -> np.ndarray | None:
    kept = result.artifacts.get(codegen.ANSWERS_JSON)
    if not kept:
        return None
    return np.array([str(a) for a in json.loads(kept)], dtype=object)


@dataclass
class Judge:
    """Holds each try's kept answers against the base's, on the same holdout records."""

    evals: Evals
    look: Look
    kept_for: str = ""
    # Whether the run starts from another model than the one the pause asked.
    other_start: bool = False
    broken: dict[str, tuple[Verdict, ...]] = field(default_factory=dict)
    _base: np.ndarray | None = None
    _plain: np.ndarray | None = None
    _held: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def dataset(self) -> TabularDataset:
        return self.look.dataset

    @property
    def base(self) -> str:
        return "the start" if self.other_start else "the base"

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
        if not self.other_start:
            return []
        from iterate.targets.model import ModelTarget

        metric = "rmse" if self.look.numbers else "accuracy"
        plain = np.array(
            [str(a) for a in ModelTarget(self.dataset, metric=metric).answer({})[0]], dtype=object
        )
        if np.array_equal(plain, self._base):
            self.other_start = False
            return []
        self._plain = plain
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

    def paid(self, old: np.ndarray, new: np.ndarray) -> list[Paid]:
        watched = [
            weak_spots.Watched(number, self.look.rule(g.rule), g.label, g.words or g.rule)
            for number, g in enumerate(self.evals.groups, 1)
        ]
        held, whole = self.dataset.test_features, self.dataset.train_features
        return weak_spots.who_paid(held, self._truth, list(old), list(new), watched, whole)

    def to_drop(self, experiment_id: str) -> str:
        """What to type at the next pause so that a try like this one can win."""
        bars = [self.evals.named(v.bar, self.look.target) for v in self.broken[experiment_id]]
        line = ", then ".join(f"drop the bar on {bar}" for bar in bars)
        return line if _works(line, self.evals, self.look) else "drop all bars"

    def to_stop(self, paid: list[Paid], said: np.ndarray | None = None) -> str | None:
        """What to type at the next pause so that a win like this one is none, for the label
        that lost most: its group where a bar there throws ``said``, the winner's answers, out,
        else the whole label. None where a bar is on it already."""
        lost = [p for p in paid if p.fell]
        if not lost:
            return None
        most = max(lost, key=lambda p: p.before - p.after)
        rule = self.evals.groups[most.number - 1].rule if most.number else ""
        if rule and said is not None and self._broken(Bar(most.label, rule), said) is None:
            rule = ""
        on = (rule, most.label)
        if any(bar.on == on for bar in self.evals.bars):
            return None
        who = f"group {most.number}" if rule else f"{self.look.target} = {most.label}"
        return _ask_for(who) if self.look.at_the_floor(on) else f"{who} must not get worse"

    def for_the_pause(self, typed: str) -> bool:
        """Whether a line typed while the run goes is one that only the pause takes."""
        for text in _readings(typed):
            if text.lower() == "start over" or _change(text, self.evals, self.look) is not None:
                return True
            if split_name(_main_named(text, self.look) or "")[0] in REGISTRY:
                return True
        return False

    def _broken(self, bar: Bar, said: np.ndarray) -> Verdict | None:
        assert self._base is not None
        if not bar.label:
            return self._further_off(bar, said)
        rows = self._rows(bar.group) & (self._truth == bar.label)
        records = int(rows.sum())
        if not records:
            return None
        new, old, whose = said[rows] == bar.label, self._base[rows] == bar.label, self.base
        if self._plain is not None:
            plain = self._plain[rows] == bar.label
            # A bar someone typed holds a try to the number they read, the first model's. One
            # code put on takes the lower, so a start that over-calls sets it out of nobody's
            # reach.
            if bar.by == "you" or plain.sum() < old.sum():
                old, whose = plain, "the first model"
        target = self.look.target
        verdict = Verdict(bar, int(new.sum()), records, int(old.sum()), target, whose)
        if bar.floor is not None:
            # 7 in 100 of 100 records is 7.000000000000001 of them.
            return verdict if verdict.found < bar.floor * records - 1e-9 else None
        won, lost = int((new & ~old).sum()), int((old & ~new).sum())
        spread = math.sqrt(max(1.0, won + lost - (won - lost) ** 2 / records))
        return verdict if (lost - won) / spread > SURE else None

    def _further_off(self, bar: Bar, said: np.ndarray) -> Verdict | None:
        rows = self._rows(bar.group)
        records = int(rows.sum())
        if records < 2:
            return None
        truth = self._truth[rows].astype(float)

        def off(answers: np.ndarray) -> np.ndarray:
            size: np.ndarray = np.abs(answers[rows].astype(float) - truth)
            return size

        against, whose = self._base, self.base
        if self._plain is not None:
            against, whose = self._plain, "the first model"
        assert against is not None
        new, old = off(said), off(against)
        more = new - old
        if float(more.mean()) <= SURE * float(more.std(ddof=1)) / math.sqrt(records):
            return None
        target = self.look.target
        return Verdict(bar, float(new.mean()), records, float(old.mean()), target, whose)


# ─── The steps both loops take, none of which may cost a run ───────────────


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
    keep = getattr(memory, "keep_evals", None)
    if keep is None:
        return
    try:
        keep(run_id, judge.kept_for, judge.evals.kept())
    except Exception as exc:
        _went_on(exc, "they are not kept for your next run")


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
    main = [_main(evals, look)]
    if (easy := _careful(evals.main, look)) is not None:
        main.append(easy)
    if look.few:
        some = ", ".join(f"{look.target} = {x} ({look.held.get(x, 0):,})" for x in look.few[-5:])
        more = f" and {len(look.few) - 5} more" if len(look.few) > 5 else ""
        main.append(
            f"Too few holdout rows for a bar or a group: {some}{more}. {FEWEST} are needed."
        )
    important = [_bar(bar, evals, look) for bar in evals.bars] or [_no_bar(evals, look)]
    data = [] if look.study is None else profile.lines(look.study)
    if look.unstudied:
        data = [f"No summary of it could be made: {look.unstudied}"]
    return [
        *([("your data", data)] if data else []),
        ("main", main),
        ("important", important),
        ("measured", [f"{_measured(evals.main, look)}. They decide nothing."]),
        ("groups", _groups(evals, look)),
        *([("left out", _left_out(evals.aside, look))] if evals.aside is not None else []),
    ]


def _main(evals: Evals, look: Look) -> str:
    name, label = split_name(evals.main)
    what = evals.main
    if label is not None:
        what = f"{name} of {look.target} = {label}"
    elif name == "f1_macro":
        both = "both labels" if len(look.shares) == 2 else "the labels"
        what = f"f1_macro, the average of f1 over {both}"
    elif name == "mae":
        what = f"mae, how far off a prediction of {look.target} is on average"
    ends = " The lowest wins." if direction(evals.main) == "minimize" else ""
    return f"{what}, {evals.why}.{ends}"


def _careful(main: str, look: Look) -> str | None:
    """A line when a model that gives every row the same answer does well on the main score."""
    if look.nameless or split_name(main)[0] in PROBA_METRICS:
        return None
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
    if best <= EASY:
        return None
    gets = "over 0.99" if 0.995 <= best < 1 else f"{best:.2f}"
    return f"Careful: a model that gives every row the same answer gets {gets} on it."


def _measured(main: str, look: Look) -> str:
    if look.numbers:
        every = [name for name, spec in PANEL.items() if spec.task == "regression"]
        return ", ".join(name for name in every if name != main)
    if look.free_text:
        return "accuracy, and the averages of f1, precision and recall"
    every_label = "f1, precision and recall of every label"
    return every_label if main == "accuracy" else f"accuracy, and {every_label}"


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
        least = f"at least {_in_100(bar.floor)}{there}"
        return f"{head}, {AS_ASKED}: a try must find {least}.{base}"
    why = AS_ASKED
    if bar.by == "code":
        why = f"because a better {split_name(evals.main)[0]} can hide a loss there"
    line = f"{head}, {why}. A try that finds clearly fewer{there} than the base is thrown out."
    if look.at_the_floor(bar.on):
        line += (
            f" But the base finds {finds}, so this can hardly stop a try. You can ask for a"
            f" number, such as: {_ask_for(who)}"
        )
    return line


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
    if look.rare is None:
        if (least := _rare(look.shares)) is not None:
            return f"No bar, because {look.target} = {least} has too few holdout rows{end}"
        return f"No bar, because no label is rare{end}"
    name = split_name(evals.main)[0]
    if name in PROBA_METRICS:
        ranks = name.startswith(("roc_auc", "average_precision"))
        does = "ranks the rows" if ranks else "scores the probabilities"
        rare = f"{look.target} = {look.rare}"
        low = look.at_the_floor(("", look.rare))
        return (
            f"No bar, because {name} {does} and does not count who is found: a try that finds no"
            f" {rare} at all can win. To stop that, type:"
            f" {_ask_for(rare) if low else f'{rare} must not get worse'}"
        )
    if evals.main == f"recall of {look.rare}":
        return f"No bar, because the main score already counts how many of them are found{end}"
    return f"No bar, {AS_ASKED}{end}"


def _groups(evals: Evals, look: Look) -> list[str | Row]:
    """The watched groups under the label they are about, numbered as the table at the end
    numbers them."""
    if look.free_text:
        return ["None, for the same reason."]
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
        most = look.dataset.n_test if look.numbers else max(look.held.values(), default=0)
        if most < 2 * FEWEST:
            same = "" if look.numbers else " with the same label"
            return [
                f"None: this file is too small to measure one. A group needs {FEWEST} holdout"
                f" rows{same}."
            ]
        return ["None: the base is not clearly worse on any kind of row it could check."]
    one = len(evals.groups) == 1
    barred = {bar.on for bar in evals.bars if bar.group}
    so = "They decide nothing until you give one a bar."
    if barred:
        so = "Only one with a bar can throw a try out."
    elif one:
        so = "It decides nothing until you give it a bar."
    out: list[str | Row] = [f"The base does worst on {'this one' if one else 'these'}. {so}"]
    spots = [spot for group in evals.groups if (spot := look.spot(group.on)) is not None]
    said = [
        (_near(spot.here), _near(spot.elsewhere))
        if look.numbers
        else (f"{100 * spot.here:.0f}", f"{100 * spot.elsewhere:.0f}")
        for spot in spots
    ]
    far = max((len(here) for here, _ in said), default=0)
    under = None
    for number, (group, (here, elsewhere)) in enumerate(zip(evals.groups, said, strict=True), 1):
        if group.label != under:
            under = group.label
            out.append(
                "off by, on average, beside other rows with about the same prediction"
                if look.numbers
                else f"of 100 with {look.target} = {under} it gets wrong"
            )
        counts = f"  {here:>{far}} (elsewhere {elsewhere})"
        bar = "  has a bar" if group.on in barred else ""
        out.append(Row(f"  {number}  ", group.words, f"{counts}{bar}"))
    return out


def _left_out(aside: Evals, look: Look) -> list[str]:
    out = []
    if aside.main:
        out.append(f"{aside.main} as the main score: this file cannot be scored on it.")
    what = {group.on: f"The group {group.who(look.target)}" for group in aside.groups}
    what |= {bar.on: f"The bar on {bar.who(look.target)}" for bar in aside.bars}
    for on, words in what.items():
        why = f"this holdout has {look.records(on):,} such rows and {FEWEST} are needed"
        if on[0] and look.trouble and look.first is None:
            why = f"the base could not be asked about them ({look.trouble})"
        out.append(f"{words}: {why}.")
    return [*out, "Kept for your next run on these training rows."]


# ─── What a person types at the pause ──────────────────────────────────────

_YES = {"yes", "y", "ok", "okay", "start", "go", "looks good", "yes please"}
_NO = {"no", "n", "stop", "quit", "exit"}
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


def read_reply(
    said: str, evals: Evals, look: Look, *, fresh: Evals | None = None
) -> Evals | bool | str | None:
    """True to start, False to stop, the evals as changed, a line to say back, or None for
    words code cannot read. The numbers are those of the screen the person saw. ``fresh``:
    what code wrote, for a start over."""
    # Words that name a label or a group which is there get their answer. Read on, they could
    # name another one: "a." without its full stop is "a".
    refused = asked = ""
    for typed in _readings(said):
        text = typed.lower()
        if text in _YES:
            return True
        if text in _NO:
            return False
        if text == "start over" and fresh is not None:
            return fresh
        if (answer := _change(typed, evals, look)) is not None:
            return answer
        if (metric := _main_named(typed, look)) is not None:
            try:
                return _with_main(evals, *main_score(metric, look), look)
            except ValueError as exc:
                refused, asked = f"That cannot be the main score: {exc}", metric
                if split_name(metric)[1] in look.labels:
                    return refused
    return f"{refused}{_that_can(asked, look)}" if refused else None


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
    return isinstance(read_reply(line, evals, look), Evals)


def can_read(evals: Evals, look: Look) -> str:
    """The line back for words code cannot read, with this run's own names in it. Each of them
    works as it stands."""
    number = len(evals.groups)
    big = [label for label in look.labels if look.records(("", label)) >= FEWEST]
    whole = [f"group {number}"] if number else [f"{look.target} = {label}" for label in big]
    first, second = ("rmse", "mae") if look.numbers else ("f1_macro", "accuracy")
    kinds: tuple[Sequence[str | None], ...] = (
        [example(evals, look, only="group")],
        [example(evals, look, only="label")],
        [_ask_for(who) for who in whole],
        [f"drop group {number}"],
        [f"drop the bar on {evals.named(bar, look.target)}" for bar in evals.bars],
        [f"main is {second if evals.main == first else first}"],
    )
    one_of_each = (
        next((line for line in kind if line and _works(line, evals, look)), None) for kind in kinds
    )
    say = ", ".join(filter(None, ("yes", "no", *one_of_each)))
    return f"I could not read that. I can read: {say}, start over."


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


def _change(typed: str, evals: Evals, look: Look) -> Evals | str | None:
    """The evals with one bar or group changed, or a line that says why not."""
    if len(each := _THEN.split(typed)) > 1 and all(map(_DROP_BAR.fullmatch, each)):
        now: Evals | str | None = evals
        for part in each:
            now = _change(part, now, look) if isinstance(now, Evals) else now
        return now
    if typed.lower() in _DROP_BARS:
        if typed.lower() == "drop the bar" and len(evals.bars) > 1:
            on_each = (f"drop the bar on {evals.named(b, look.target)}" for b in evals.bars)
            say = ", ".join((*(x for x in on_each if _works(x, evals, look)), "drop all bars"))
            return f"There are {len(evals.bars)} bars. Type one of these: {say}"
        return _without(evals, lambda bar: True, ("", ""))
    if (off := _DROP_BAR.fullmatch(typed)) is not None:
        on = _whom(off["who"], evals, look)
        if not isinstance(on, tuple):
            return on
        aside = () if evals.aside is None else evals.aside.bars
        if all(bar.on != on for bar in (*evals.bars, *aside)):
            return "There is no bar on it."
        return _without(evals, lambda bar: bar.on == on, None if on[0] else on)
    if (gone := _DROP.fullmatch(typed)) is not None:
        on = _whom(gone["who"], evals, look)
        if not isinstance(on, tuple):
            return on
        watched = tuple(group for group in evals.groups if group.on != on)
        return replace(_without(evals, lambda bar: bar.on == on, on), groups=watched)
    floor = None
    if (asked := _LEAST.fullmatch(typed)) is not None:
        part, whole = float(asked["part"]), float(asked["whole"] or 100)
        if not 0 < part <= whole:
            return None
        floor = part / whole
    elif (asked := _HOLD.fullmatch(typed)) is None:
        return None
    on = _whom(asked["who"], evals, look)
    return _with_bar(on, floor, evals, look) if isinstance(on, tuple) else on


def _without(evals: Evals, gone: Callable[[Bar], bool], off: On | None) -> Evals:
    """The evals without these bars, those kept for the next run among them. ``off``: what
    code does not put back."""

    def left(bars: tuple[Bar, ...]) -> tuple[Bar, ...]:
        return tuple(bar for bar in bars if not gone(bar))

    aside = evals.aside and _some(replace(evals.aside, bars=left(evals.aside.bars)))
    taken = evals.off if off is None or off in evals.off else (*evals.off, off)
    return replace(evals, bars=left(evals.bars), by="you", aside=aside, off=taken)


def _with_bar(on: On, floor: float | None, evals: Evals, look: Look) -> Evals | str:
    rule, label = on
    who = f"group {evals.number(on)}" if rule else f"{look.target} = {label}"
    if label and label not in look.shares.index:
        return f"No training row has {who}, so no try can learn it."
    if floor is not None and not label:
        return f"That is for labels. For a number, type: {who} must not get worse"
    records = look.records(on)
    if records < FEWEST:
        return f"The holdout has {records:,} rows with {who}, and a bar needs {FEWEST}."
    if floor is None and look.at_the_floor(on):
        finds = profile.of_100(look.finds(on) or 0)
        return (
            f"The base finds {finds} there, so it can hardly get worse. You can ask for a number,"
            f" such as: {_ask_for(who)}. Then a try needs {math.ceil(records / 10)} of the"
            f" {records:,}."
        )
    words = next((group.words for group in evals.groups if group.on == on), "")
    bar = Bar(label, rule, floor, by="you", words=words)
    bars = (*(b for b in evals.bars if b.on != on), bar)
    return replace(evals, bars=bars, by="you", off=tuple(x for x in evals.off if x != on))


def _with_main(evals: Evals, main: str, why: str, look: Look) -> Evals:
    """Another main score, with the bar code sets beside that one."""

    def typed(bars: tuple[Bar, ...]) -> tuple[Bar, ...]:
        return tuple(bar for bar in bars if bar.by == "you")

    yours = typed(evals.bars)
    theirs = {bar.on for bar in yours}
    code = (bar for bar in _own_bars(main, look, evals.off) if bar.on not in theirs)
    aside = evals.aside and _some(
        replace(evals.aside, main="", why="", bars=typed(evals.aside.bars))
    )
    return replace(
        evals, main=main, bars=(*code, *yours), by="you", why=why, aside=aside, main_by="you"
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


def _whom(said: str, evals: Evals, look: Look) -> On | str | None:
    """The watched group of that number, or every record of a label. A line back for a group
    that is not there."""
    if (group := _GROUP.fullmatch(said.strip())) is not None:
        number, many = int(group[1]), len(evals.groups)
        if 1 <= number <= many:
            return evals.groups[number - 1].on
        there = f", only {'1' if many == 1 else f'1 to {many}'}" if many else ""
        return f"There is no group {number} on this screen{there}."
    label = _label_named(said, look)
    return None if label is None else ("", label)


def _label_named(said: str, look: Look) -> str | None:
    """The label these words name as the screen writes it, "Churn = 1". Other spaces and then
    other capitals are read too, where only one label comes that near."""

    def one_line(words: str) -> str:
        return " ".join(words.split())

    def loose(words: str) -> str:
        return re.sub(r"\s*=\s*", "=", one_line(words)).lower()

    for form in (str.strip, one_line, loose):
        same = [x for x in look.labels if form(f"{look.target} = {x}") == form(said)]
        if same:
            return same[0] if len(same) == 1 else None
    return None
