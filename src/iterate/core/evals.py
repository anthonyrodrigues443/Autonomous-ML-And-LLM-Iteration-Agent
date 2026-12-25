"""How every try of a run is judged: the main score that picks the winner, the bars a try
must not break, the groups that are watched. Code writes them from the training rows and
holds every try to them by its kept answers; no model is asked."""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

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
)
from iterate.core.setup import check_label, is_free_text, to_pick, to_type, validate, with_label
from iterate.core.weak_spots import FEWEST

if TYPE_CHECKING:
    from collections.abc import Iterable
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
    # Why the base could not be asked, where it could not.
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
        """How many holdout rows have each label."""
        if self.nameless:
            return {}
        counts = self.dataset.test_target.astype(str).value_counts()
        return {str(label): int(many) for label, many in counts.items()}

    @cached_property
    def few(self) -> tuple[str, ...]:
        """The labels with too few holdout rows to judge a try by, the rarest last."""
        if self.nameless:
            return ()
        return tuple(str(x) for x in self.shares.index if self.held.get(str(x), 0) < FEWEST)

    @cached_property
    def rare(self) -> str | None:
        """The least common label a bar can count, where it holds well under an even share."""
        return None if self.nameless else _rare(self.shares.drop(list(self.few)))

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
        return {(str(spot.rule), spot.label): spot for spot in self.spots}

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
    except Exception:
        log.debug("evals: the training rows were not studied", exc_info=True)
    if look.free_text:
        return look
    try:
        first = weak_spots.first_answers(dataset)
        return replace(look, first=first, spots=tuple(weak_spots.find(dataset, first)))
    except Exception as exc:
        log.debug("evals: no group was looked for", exc_info=True)
        return replace(look, trouble=f"{type(exc).__name__}: {exc}")


def _rare(shares: pd.Series) -> str | None:
    """The least common of these labels, where it holds well under an even share."""
    if len(shares) < 2 or shares.min() * len(shares) >= RARE * shares.sum():
        return None
    return str(shares.idxmin())


# ─── The evals code writes ─────────────────────────────────────────────────


def by_code(look: Look, metric: str | None = None) -> Evals:
    """The evals of a run no model helped with. ``metric``: the main score as typed."""
    if metric is not None:
        main, why = main_score(metric, look)
    elif look.average is not None and not look.numbers:
        main, why = main_score("f1", look, typed=f"--average {look.average}")
    else:
        main, why = _pick(look)
    return Evals(main, _own_bars(main, look), _to_watch(look), why=why)


def main_score(metric: str, look: Look, *, typed: str = "") -> tuple[str, str]:
    """The full name of a main score the user typed, and why it reads so. A ValueError says
    why this file cannot be scored on it. ``typed``: what they typed, where it was no name."""
    name, picked = split_name(metric)
    if (no := validate(name, look.dataset)) is not None:
        raise ValueError(no)
    if picked is not None and look.free_text:
        raise ValueError(
            f"almost every row of {look.target} has an answer of its own, so there is no label"
            " to pick"
        )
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
    shares, few, rare = look.shares, look.few, look.rare
    if len(shares) - len(few) == 2 and rare is not None and shares[rare] < A_THIRD:
        why = "because that label is rare: a try that finds none of them is still right"
        return f"f1 of {rare}", f"{why} {100 * shares.iloc[0]:.0f} of 100 times"
    if len(shares) == 2 and few:
        so = "has no holdout row, so it has no f1 of its own"
        if many := look.held.get(few[-1], 0):
            so = f"has only {many} holdout rows, so its own f1 would move by luck"
        return "f1_macro", f"because {look.target} = {few[-1]} {so}"
    if few or (rare is not None and len(shares) > 2):
        return "f1_macro", "so a rare label counts as much as a common one"
    if rare is not None:
        return "f1_macro", "so both labels count the same"
    return "f1_macro", "because no label is rare and each counts the same"


def _why_mae(target: Any) -> str:
    numbers = np.asarray(target, dtype=float)
    away = np.sort((numbers - numbers.mean()) ** 2)
    if away[-math.ceil(len(away) / 100) :].sum() > FAR_OUT * away.sum():
        return "because in rmse a few very large misses would decide"
    return "because it reads in the unit of your column"


def _own_bars(main: str, look: Look) -> tuple[Bar, ...]:
    """Code's bar on the rare label. A main score that is this very share already picks by it,
    and one that reads probabilities has no cut between yes and no for a bar to count at."""
    if look.rare is None or main == f"recall of {look.rare}":
        return ()
    return () if split_name(main)[0] in PROBA_METRICS else (Bar(look.rare),)


def _to_watch(look: Look) -> tuple[Group, ...]:
    """The surest groups, one of each label before a second of any: a win on one label is
    often paid for by the other. They stand by label."""
    seen: Counter[str] = Counter()
    turn = []
    for at, spot in enumerate(look.spots):
        seen[spot.label] += 1
        turn.append((seen[spot.label], at))
    picked = [look.spots[at] for at in sorted(at for _, at in sorted(turn)[:MOST_GROUPS])]
    if look.labels:
        picked.sort(key=lambda spot: look.labels.index(spot.label))
    return tuple(Group(str(spot.rule), spot.label, spot.words) for spot in picked)


def again(saved: Evals, fresh: Evals, look: Look, *, typed: bool) -> tuple[Evals, Look]:
    """An earlier run's evals on this run's holdout. What it cannot measure is left out now
    and kept for the next run. ``typed``: this command names the main score, which stands."""
    if saved.by == "code":
        return fresh, look
    cannot = ""
    if not typed:
        try:
            main_score(saved.main, look)
        except ValueError:
            cannot = saved.main
    aside = Evals(cannot, why=saved.why if cannot else "")
    if (typed or cannot) and saved.main != fresh.main:
        saved = _with_main(saved, fresh.main, fresh.why, look)
    more = []
    if look.first is not None:
        for group in saved.groups:
            if look.spot(group.on) is None:
                rule = groups.read(group.rule, look.dataset.train_features)
                more.append(
                    weak_spots.measure(look.dataset, look.first, rule, group.label, group.words)
                )
    look = replace(look, spots=(*look.spots, *filter(None, more)))

    def fits(on: On) -> bool:
        return look.records(on) >= FEWEST

    aside = replace(
        aside,
        bars=tuple(bar for bar in saved.bars if not fits(bar.on)),
        groups=tuple(group for group in saved.groups if not fits(group.on)),
    )
    evals = replace(
        saved,
        bars=tuple(bar for bar in saved.bars if fits(bar.on)),
        groups=tuple(group for group in saved.groups if fits(group.on)),
        aside=aside if cannot or aside.bars or aside.groups else None,
    )
    return evals, look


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
        held = self.dataset.test_features
        return weak_spots.who_paid(held, self._truth, list(old), list(new), watched)

    def to_drop(self, experiment_id: str) -> str:
        """What to type at the next pause so that a try like this one can win."""
        bars = [self.evals.named(v.bar, self.look.target) for v in self.broken[experiment_id]]
        return ", then ".join(f"drop the bar on {bar}" for bar in bars)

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
        text = _one_line(typed).strip(" .!")
        if (main := _SCORE.fullmatch(text)) is not None:
            return split_name(main["score"].strip("\"' "))[0] in REGISTRY
        return text.lower() == "start over" or _change(text, self.evals, self.look) is not None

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


def lines(evals: Evals, look: Look) -> list[tuple[str, list[str]]]:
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
    return [
        *([("your data", profile.lines(look.study))] if look.study is not None else []),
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
    return f"Careful: a model that gives every row the same answer gets {best:.2f} on it."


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
    finds = "" if found is None else _in_100(round(found, 2))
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
            f" But the base finds only {finds}, so this can hardly stop a try. You can ask for a"
            f" number, such as: {_ask_for(who)}"
        )
    return line


def _ask_for(who: str) -> str:
    return f"find at least 1 in 10 of {who}"


def _no_bar(evals: Evals, look: Look) -> str:
    """Why no bar holds a try, and the line that adds one."""
    if look.free_text:
        return (
            f"No bar and no group, because almost every row of {look.target} has an answer of its"
            " own: a label is then an answer of the sealed holdout, so none is named."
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
        does = "scores the probabilities" if direction(name) == "minimize" else "ranks the rows"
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


def _groups(evals: Evals, look: Look) -> list[str]:
    """The watched groups under the label they are about, numbered as the table at the end
    numbers them."""
    if look.free_text:
        return ["None, for the same reason."]
    if look.trouble:
        return [f"None could be looked for, because the base could not be asked: {look.trouble}"]
    if not evals.groups:
        if look.spots:
            return [f"None, {AS_ASKED}."]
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
    out = [f"The base does worst on {'this one' if one else 'these'}. {so}"]
    wide = max(len(group.words) for group in evals.groups)
    under = None
    for number, group in enumerate(evals.groups, 1):
        spot = look.spot(group.on)
        assert spot is not None
        if group.label != under:
            under = group.label
            out.append(
                "off by, on average, beside other rows with about the same prediction"
                if look.numbers
                else f"of 100 with {look.target} = {under} it gets wrong"
            )
        here, elsewhere = f"{100 * spot.here:.0f}", f"{100 * spot.elsewhere:.0f}"
        if look.numbers:
            here, elsewhere = _near(spot.here), _near(spot.elsewhere)
        bar = "  has a bar" if group.on in barred else ""
        out.append(f"  {number}  {group.words:{wide}}  {here:>3}  (elsewhere {elsewhere}){bar}")
    return out


def _left_out(aside: Evals, look: Look) -> list[str]:
    out = []
    if aside.main:
        out.append(f"{aside.main} as the main score: this file cannot be scored on it.")
    what = {group.on: f"The group {group.who(look.target)}" for group in aside.groups}
    what |= {bar.on: f"The bar on {bar.who(look.target)}" for bar in aside.bars}
    for on, words in what.items():
        few = f"this holdout has {look.records(on):,} such rows and {FEWEST} are needed"
        out.append(f"{words}: {look.trouble or few}.")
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
_DROP_BARS = {"drop all bars", "drop the bars", "drop bars", "drop the bar"}
_SCORE = re.compile(
    r"(?:(?P<use>use)\s+|(?:the\s+)?main(?:\s+score)?(?:\s+is\s+|\s*[:=]\s*)"
    r"|(?:score|judge)\s+by\s+)(?P<score>.+)",
    re.I,
)


def _one_line(said: str) -> str:
    """The words with single spaces. A flag a refusal offers reads as the line it stands for."""
    text = " ".join(said.split())
    if text.startswith("--metric"):
        try:
            _, metric = shlex.split(text)
        except ValueError:
            return text
        return f"main is {metric}"
    return text


def read_reply(
    said: str, evals: Evals, look: Look, *, fresh: Evals | None = None
) -> Evals | bool | str | None:
    """True to start, False to stop, the evals as changed, a line to say back, or None for
    words code cannot read. The numbers are those of the screen the person saw. ``fresh``:
    what code wrote, for a start over."""
    raw = _one_line(said)
    # A label can end in a full stop, so the words are read as they are first.
    for typed in dict.fromkeys((raw, raw.strip(" .!"))):
        text = typed.lower()
        if text in _YES:
            return True
        if text in _NO:
            return False
        if text == "start over" and fresh is not None:
            return fresh
        if (new := _SCORE.fullmatch(typed)) is not None:
            metric = new["score"].strip("\"' ")
            if not new["use"] or split_name(metric)[0] in REGISTRY:
                try:
                    return _with_main(evals, *main_score(metric, look), look)
                except ValueError as exc:
                    return f"That cannot be the main score: {exc}"
        if (answer := _change(typed, evals, look)) is not None:
            return answer
    return None


def can_read(evals: Evals, look: Look) -> str:
    """The line back for words code cannot read, with this run's own names in it. Each of them
    works as it stands."""
    number = len(evals.groups)
    say = ["yes", "no", example(evals, look, only="group"), example(evals, look, only="label")]
    big = [label for label in look.labels if look.records(("", label)) >= FEWEST]
    if number and not look.numbers:
        say.append(_ask_for(f"group {number}"))
    elif big:
        say.append(_ask_for(f"{look.target} = {big[0]}"))
    if number:
        say.append(f"drop group {number}")
    if evals.bars:
        say.append(f"drop the bar on {evals.named(evals.bars[0], look.target)}")
    first, second = ("rmse", "mae") if look.numbers else ("f1_macro", "accuracy")
    say.append(f"main is {second if evals.main == first else first}")
    return f"I could not read that. I can read: {', '.join(filter(None, say))}, start over."


def example(
    evals: Evals, look: Look, *, only: Literal["group", "label"] | None = None
) -> str | None:
    """A line that adds a bar and works as it stands: on the watched group with the most
    records the base finds, else on a label."""
    barred = {bar.on for bar in evals.bars}

    def free(on: On) -> bool:
        return on not in barred and look.records(on) >= FEWEST and not look.at_the_floor(on)

    found = [
        (look.records(g.on) * ((look.finds(g.on) or 0) if g.label else 1), number)
        for number, g in enumerate(evals.groups, 1)
        if free(g.on)
    ]
    if found and only != "label":
        return f"group {max(found)[1]} must not get worse"
    whole = [label for label in look.labels if free(("", label))]
    if whole and only != "group":
        return f"{look.target} = {whole[0]} must not get worse"
    return None


def _change(typed: str, evals: Evals, look: Look) -> Evals | str | None:
    """The evals with one bar or group changed, or a line that says why not."""
    if typed.lower() in _DROP_BARS:
        if typed.lower() == "drop the bar" and len(evals.bars) > 1:
            each = ", ".join(f"drop the bar on {evals.named(b, look.target)}" for b in evals.bars)
            return f"There are {len(evals.bars)} bars. Type one of these: {each}, drop all bars"
        aside = None if evals.aside is None else replace(evals.aside, bars=())
        return replace(evals, bars=(), by="you", aside=aside)
    if (off := _DROP_BAR.fullmatch(typed)) is not None:
        on = _whom(off["who"], evals, look)
        if not isinstance(on, tuple):
            return on
        left = tuple(bar for bar in evals.bars if bar.on != on)
        if left == evals.bars:
            return "There is no bar on it."
        return replace(evals, bars=left, by="you")
    if (gone := _DROP.fullmatch(typed)) is not None:
        on = _whom(gone["who"], evals, look)
        if not isinstance(on, tuple):
            return on
        return replace(
            evals,
            groups=tuple(group for group in evals.groups if group.on != on),
            bars=tuple(bar for bar in evals.bars if bar.on != on),
            by="you",
        )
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


def _with_bar(on: On, floor: float | None, evals: Evals, look: Look) -> Evals | str:
    rule, label = on
    who = f"group {evals.number(on)}" if rule else f"{look.target} = {label}"
    if floor is not None and not label:
        return f"That is for labels. For a number, type: {who} must not get worse"
    records = look.records(on)
    if records < FEWEST:
        return f"The holdout has {records:,} rows with {who}, and a bar needs {FEWEST}."
    if floor is None and look.at_the_floor(on):
        finds = _in_100(round(look.finds(on) or 0, 2))
        return (
            f"The base finds {finds} there, so it can hardly get worse. You can ask for a number,"
            f" such as: {_ask_for(who)}. Then a try needs {math.ceil(records / 10)} of the"
            f" {records:,}."
        )
    words = next((group.words for group in evals.groups if group.on == on), "")
    bar = Bar(label, rule, floor, by="you", words=words)
    return replace(evals, bars=(*(b for b in evals.bars if b.on != on), bar), by="you")


def _with_main(evals: Evals, main: str, why: str, look: Look) -> Evals:
    """Another main score, with the bar code sets beside that one, unless the person took
    code's own bar off before."""
    yours = tuple(bar for bar in evals.bars if bar.by == "you")
    dropped = bool(_own_bars(evals.main, look)) and len(yours) == len(evals.bars)
    theirs = {bar.on for bar in yours}
    code = () if dropped else tuple(b for b in _own_bars(main, look) if b.on not in theirs)
    aside = None if evals.aside is None else replace(evals.aside, main="")
    return replace(evals, main=main, bars=(*code, *yours), by="you", why=why, aside=aside)


def _whom(said: str, evals: Evals, look: Look) -> On | str | None:
    """The watched group of that number, or every record of a label written as the screen
    writes it. A line back for a group that is not there."""
    if (group := _GROUP.fullmatch(said.strip())) is not None:
        number, many = int(group[1]), len(evals.groups)
        if 1 <= number <= many:
            return evals.groups[number - 1].on
        there = f", only {'1' if many == 1 else f'1 to {many}'}" if many else ""
        return f"There is no group {number} on this screen{there}."

    def loose(words: str) -> str:
        return re.sub(r"\s*=\s*", "=", " ".join(words.split())).lower()

    screen = {label: " ".join(f"{look.target} = {label}".split()) for label in look.labels}
    exact = [label for label, words in screen.items() if words == said.strip()]
    near = exact or [label for label, words in screen.items() if loose(words) == loose(said)]
    return ("", near[0]) if len(near) == 1 else None
