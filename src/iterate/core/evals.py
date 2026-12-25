"""How every try of a run is judged: the main score that picks the winner, the bars a try
must not break, the groups that are watched. Code writes them from the training rows, scores
every try with them from its kept answers, and no model is asked."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from iterate.core import codegen, groups
from iterate.core.scoring import PROBA_METRICS, direction, split_name

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import pandas as pd

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.weak_spots import First, Paid, Spot
    from iterate.schemas.experiment import Experiment, ExperimentResult

STAMP = "failed_eval"
# Fewer records of a label than this in the holdout tell nothing, so no bar rests on them.
FEWEST = 30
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

By = Literal["code", "you"]


@dataclass(frozen=True)
class Bar:
    """The share of a label's records a try must find, on all rows or on one group: no
    clearly smaller than the start's, or at least ``floor``. Of a number, whose ``label`` is
    empty: how far off a group is, no clearly further than the start."""

    label: str
    group: str = ""
    floor: float | None = None
    by: By = "code"
    # The group as a person reads it.
    words: str = ""

    def who(self, target: str) -> str:
        words = self.words or self.group
        if not self.label:
            return f"the rows where {words}"
        return f"{target} = {self.label}{f' where {words}' if self.group else ''}"


@dataclass(frozen=True)
class Evals:
    main: str
    bars: tuple[Bar, ...] = ()
    # Each watched group: its rule, and the label it is about, empty for a number.
    groups: tuple[tuple[str, str], ...] = ()
    # Labels with too few holdout records to judge a try by.
    few: tuple[str, ...] = ()
    by: By = "code"
    # Why this main score.
    why: str = ""

    def kept(self) -> dict[str, Any]:
        return {
            "main": self.main,
            "why": self.why,
            "bars": [
                {
                    "label": b.label,
                    "group": b.group,
                    "at_least": b.floor,
                    "by": b.by,
                    "words": b.words,
                }
                for b in self.bars
            ],
            "groups": [{"rule": rule, "label": label} for rule, label in self.groups],
            "by": self.by,
        }

    @classmethod
    def read(cls, kept: dict[str, Any]) -> Evals:
        return cls(
            kept["main"],
            tuple(
                Bar(b["label"], b["group"], b["at_least"], b["by"], b.get("words", ""))
                for b in kept["bars"]
            ),
            tuple((g["rule"], g["label"]) for g in kept["groups"]),
            by=kept["by"],
            why=kept.get("why", ""),
        )

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.kept(), indent=2, ensure_ascii=False) + "\n", "utf-8")


AS_ASKED = "as you asked"


def by_code(
    dataset: TabularDataset, spots: Sequence[Spot] = (), metric: str | None = None
) -> Evals:
    """The evals of a run no model helped with. ``metric``: the main score, when it is set."""
    order = label_order(dataset)
    watched = tuple(
        (str(s.rule), s.label)
        for s in sorted(_to_watch(spots), key=lambda s: order.index(s.label) if s.label else 0)
    )
    if dataset.task != "classification":
        why = AS_ASKED if metric else _why_mae(dataset.train_target)
        return Evals(metric or "mae", groups=watched, why=why)
    held = dataset.test_target.astype(str).value_counts()
    shares = dataset.train_target.astype(str).value_counts(normalize=True)
    labels = [str(label) for label in shares.index]
    few = tuple(label for label in labels if held.get(label, 0) < FEWEST)
    big = [label for label in labels if label not in few]
    rare = _rare(shares[big])
    main, why = metric, AS_ASKED
    if main is None and len(big) == 2 and rare is not None and shares[rare] < A_THIRD:
        main = f"f1 of {rare}"
        common = 100 * shares[labels[0]]
        why = (
            f"because that label is rare: a try that finds none of them is still right"
            f" {common:.0f} of 100 times"
        )
    elif main is None:
        main, why = "f1_macro", _why_an_average(labels, few, rare, held)
    # A main score that is this very share already picks by it, and one that ranks has no cut
    # between yes and no for a bar to count at.
    if rare is not None and (
        split_name(main) == ("recall", rare) or split_name(main)[0] in PROBA_METRICS
    ):
        rare = None
    return Evals(main, (Bar(rare),) if rare is not None else (), watched, few, why=why)


def _why_mae(target: Any) -> str:
    numbers = np.asarray(target, dtype=float)
    away = np.sort((numbers - numbers.mean()) ** 2)
    if away[-math.ceil(len(away) / 100) :].sum() > FAR_OUT * away.sum():
        return "because in rmse a few very large misses would decide"
    return "because it reads in the unit of your column"


def _rare(shares: pd.Series) -> str | None:
    """The least common of these labels, where it holds well under an even share."""
    if len(shares) < 2 or shares.min() * len(shares) >= RARE * shares.sum():
        return None
    return str(shares.idxmin())


def label_order(dataset: TabularDataset) -> list[str]:
    """The labels as every list of them stands: the rarest first where one is rare, else in
    their own order."""
    if dataset.task != "classification":
        return []
    shares = dataset.train_target.astype(str).value_counts(normalize=True)
    own = [str(label) for label in sorted(set(dataset.train_target) | set(dataset.test_target))]
    return own if _rare(shares) is None else sorted(own, key=lambda x: shares.get(x, 0.0))


def _why_an_average(labels: list[str], few: tuple[str, ...], rare: str | None, held: Any) -> str:
    if len(labels) == 2 and few:
        return (
            f"because {few[-1]} has only {held.get(few[-1], 0):,} holdout rows, so its own f1"
            " would move by luck"
        )
    if few or (rare is not None and len(labels) > 2):
        return "so a rare label counts as much as a common one"
    if rare is not None:
        return "so both labels count the same"
    return "because no label is rare and each counts the same"


def _to_watch(spots: Sequence[Spot]) -> list[Spot]:
    """The surest groups, one of each label before a second of any: a win on one label is
    often paid for by the other."""
    seen: dict[str, int] = {}
    turn = []
    for at, spot in enumerate(spots):
        seen[spot.label] = seen.get(spot.label, 0) + 1
        turn.append((seen[spot.label], at))
    return [spots[at] for at in sorted(at for _, at in sorted(turn)[:MOST_GROUPS])]


# ─── Judging a try ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Verdict:
    """How a try did on one bar: records found, of how many, and what it was held against."""

    bar: Bar
    found: float
    records: int
    against: float
    target: str = ""
    # Whose count ``against`` is.
    whose: str = "the start"

    @property
    def why(self) -> str:
        """With the counts, for the user. They come from the holdout, so no agent reads them."""
        who = self.bar.who(self.target)
        if not self.bar.label:
            return (
                f"is off by {_near(self.found)} on {who} ({self.records:,}),"
                f" {self.whose} by {_near(self.against)}"
            )
        if self.bar.floor is not None:
            return (
                f"finds {self.found:,} of the {self.records:,} with {who}, under the"
                f" {100 * self.bar.floor:.0f} in 100 you asked for"
            )
        return (
            f"finds {self.found:,} of the {self.records:,} with {who},"
            f" {self.whose} found {self.against:,}"
        )

    @property
    def told(self) -> str:
        """What the agents read: which bar, never how far off."""
        if not self.bar.label:
            return f"is clearly further off on {self.bar.who(self.target)} than {self.whose}"
        if self.bar.floor is not None:
            return f"finds under {100 * self.bar.floor:.0f} in 100 with {self.bar.who(self.target)}"
        return f"finds clearly fewer with {self.bar.who(self.target)} than {self.whose}"


def _near(size: float) -> str:
    return f"{size:,.0f}" if abs(size) >= 100 else f"{size:.3g}"


def answers_of(result: ExperimentResult) -> np.ndarray | None:
    kept = result.artifacts.get(codegen.ANSWERS_JSON)
    if not kept:
        return None
    return np.array([str(a) for a in json.loads(kept)], dtype=object)


@dataclass
class Judge:
    """Holds each try's kept answers against the start's, on the same holdout records."""

    evals: Evals
    dataset: TabularDataset
    broken: dict[str, tuple[Verdict, ...]] = field(default_factory=dict)
    words: dict[tuple[str, str], str] = field(default_factory=dict)
    kept_for: str = ""
    # Whether the run starts from another model than the plain first one.
    other_start: bool = False
    _start: np.ndarray | None = None
    _plain: np.ndarray | None = None

    def __post_init__(self) -> None:
        self._truth = self.dataset.test_target.astype(str).to_numpy()
        train, held = self.dataset.train_features, self.dataset.test_features
        everyone = np.ones(len(held), dtype=bool)
        self._rows = {
            rule: groups.read(rule, train).mask(held) if rule else everyone
            for rule in {bar.group for bar in self.evals.bars}
        }

    def start(self, baseline: ExperimentResult) -> None:
        """What the bars are held against: the start, which is the plain first model unless a
        run starts from another one."""
        from iterate.targets.model import ModelTarget

        self._start = answers_of(baseline)
        if not self.other_start or not self.evals.bars or self._start is None:
            return
        plain = ModelTarget(self.dataset, metric="accuracy").answer({})[0]
        self._plain = np.array([str(a) for a in plain], dtype=object)

    def stamp(self, experiment: Experiment) -> str | None:
        """Why the try can never be the best, stamped on it, or None."""
        result = experiment.result
        said = answers_of(result) if result is not None and result.succeeded else None
        if said is None or self._start is None or len(said) != len(self._truth):
            return None
        broken = tuple(v for bar in self.evals.bars if (v := self._broken(bar, said)) is not None)
        if not broken:
            return None
        self.broken[experiment.id] = broken
        experiment.candidate.changes[STAMP] = told = "; ".join(v.told for v in broken)
        return told

    def who_paid(self, before: Experiment | None, after: Experiment) -> list[str]:
        """What a new best cost, beside the best it takes the place of. For the user: the
        counts come from the holdout, so no agent reads them."""
        from iterate.core.weak_spots import paid_lines

        old = self._start if before is None or before.result is None else answers_of(before.result)
        new = answers_of(after.result) if after.result is not None else None
        if old is None or new is None or self.dataset.task != "classification":
            return []
        whose = "the start" if before is None else f"try {before.iteration}"
        paid = self.paid(old, new)
        return paid_lines(paid, str(self.dataset.target), f"Try {after.iteration}", whose)

    def to_drop(self, experiment_id: str) -> str:
        """What to type at the next pause so that a try like this one can win."""
        target = str(self.dataset.target)
        bars = [_named(v.bar, self.evals, target) for v in self.broken[experiment_id]]
        return ", then ".join(f"drop the bar on {bar}" for bar in bars)

    def paid(self, old: np.ndarray, new: np.ndarray) -> list[Paid]:
        from iterate.core.weak_spots import Watched, who_paid

        train = self.dataset.train_features
        watched = [
            Watched(number, groups.read(rule, train), label, self.words.get((rule, label), rule))
            for number, (rule, label) in enumerate(self.evals.groups, 1)
        ]
        held = self.dataset.test_features
        return who_paid(held, self._truth, list(old), list(new), watched)

    def _broken(self, bar: Bar, said: np.ndarray) -> Verdict | None:
        assert self._start is not None
        if not bar.label:
            return self._further_off(bar, said)
        rows = self._rows[bar.group] & (self._truth == bar.label)
        records = int(rows.sum())
        if not records:
            return None
        new, old, whose = said[rows] == bar.label, self._start[rows] == bar.label, "the start"
        if self._plain is not None:
            plain = self._plain[rows] == bar.label
            # A bar someone typed holds a try to the number they read, the first model's. One
            # code put on takes the lower, so a start that over-calls sets it out of nobody's reach.
            if bar.by == "you" or plain.sum() < old.sum():
                old, whose = plain, "the first model"
        verdict = Verdict(
            bar, int(new.sum()), records, int(old.sum()), str(self.dataset.target), whose
        )
        if bar.floor is not None:
            return verdict if verdict.found < bar.floor * records else None
        won, lost = int((new & ~old).sum()), int((old & ~new).sum())
        spread = math.sqrt(max(1.0, won + lost - (won - lost) ** 2 / records))
        return verdict if (lost - won) / spread > SURE else None

    def _further_off(self, bar: Bar, said: np.ndarray) -> Verdict | None:
        assert self._start is not None
        rows = self._rows[bar.group]
        records = int(rows.sum())
        if records < 2:
            return None
        truth = self._truth[rows].astype(float)

        def off(answers: np.ndarray) -> np.ndarray:
            size: np.ndarray = np.abs(answers[rows].astype(float) - truth)
            return size

        new, old, whose = off(said), off(self._start), "the start"
        if self._plain is not None:
            old, whose = off(self._plain), "the first model"
        more = new - old
        spread = float(more.std(ddof=1)) / math.sqrt(records)
        if not spread or float(more.mean()) / spread <= SURE:
            return None
        target = str(self.dataset.target)
        return Verdict(bar, float(new.mean()), records, float(old.mean()), target, whose)


# ─── In words ──────────────────────────────────────────────────────────────


def lines(
    evals: Evals, spots: Sequence[Spot], first: First, target: str, held: dict[str, int]
) -> list[tuple[str, list[str]]]:
    """What the pause shows: a head and its lines, every number from the training rows but
    the count of holdout records a bar rests on, ``held``."""
    main = [_main(evals, first, target, held)]
    if (easy := _careful(evals.main, first)) is not None:
        main.append(easy)
    if evals.few:
        some = ", ".join(f"{label} ({held.get(label, 0):,})" for label in evals.few[-5:])
        more = f" and {len(evals.few) - 5} more" if len(evals.few) > 5 else ""
        main.append(
            f"Too few holdout rows for a bar or a group: {target} = {some}{more}. {FEWEST} are needed."
        )
    bars = [_bar(bar, spots, first, target, held) for bar in evals.bars]
    out = [("main", main), ("important", [*bars, *_cannot_see(evals, first, target)])]
    if not bars:
        out[-1] = ("important", [_no_bar(evals, spots, first, target)])
    if first.odds is None:
        measured = ", ".join(m for m in ("mae", "rmse", "r2", "mse") if m != evals.main)
    else:
        measured = "accuracy, and f1, precision and recall of every label"
    out.append(("measured", [f"{measured}. Worked out for every try, they decide nothing."]))
    if evals.groups:
        out.append(("groups", _groups(evals, spots, first, target)))
    elif (max if first.odds is not None else sum)(held.values()) < 2 * FEWEST:
        same = " with the same label" if first.odds is not None else ""
        small = f"None: this file is too small to measure one. A group needs {FEWEST} holdout rows"
        out.append(("groups", [f"{small}{same}."]))
    else:
        out.append(
            (
                "groups",
                ["None: the first model is not clearly worse on any kind of row it could check."],
            )
        )
    return out


def _main(evals: Evals, first: First, target: str, held: dict[str, int]) -> str:
    name, label = split_name(evals.main)
    why = f", {evals.why}" if evals.why else ""
    ends = "The highest wins." if direction(evals.main) == "maximize" else "The lowest wins."
    if label is not None:
        rows = f"{held.get(label, 0):,} of the {sum(held.values()):,} holdout rows"
        what = f"{name} of {target} = {label} ({rows}){why}."
        if name != "f1" or first.odds is None:
            return f"{what} {ends}"
        others = [str(c) for c in first.odds.columns if str(c) != label]
        are = f"are {others[0]}" if len(others) == 1 else "are not"
        return (
            f"{what} It goes up when a try finds more of them, and down when it says {label} for"
            f" rows that {are}. {ends}"
        )
    if name == "f1_macro":
        both = "both" if first.odds is not None and len(first.odds.columns) == 2 else "the"
        return f"f1_macro, the average of f1 over {both} labels{why}. {ends}"
    if name == "mae":
        return f"mae, how far off a prediction of {target} is on average{why}. {ends}"
    return f"{evals.main}{why}. {ends}"


def _no_bar(evals: Evals, spots: Sequence[Spot], first: First, target: str) -> str:
    """Why no bar holds a try, what decides then, and the line that adds one."""
    import pandas as pd

    line = example(evals, spots)
    end = "so only the main score decides." + (f" To add one, type: {line}" if line else "")
    if first.odds is None:
        return f"No bar, because a number has no rare label to lose, {end}"
    shares = pd.Series(first.truth).astype(str).value_counts(normalize=True)
    rare = _rare(shares[[label for label in shares.index if label not in evals.few]])
    name, label = split_name(evals.main)
    if rare is None:
        return f"No bar, because no label is rare, {end}"
    if name in PROBA_METRICS:
        return (
            f"No bar, because {name} ranks the rows and does not count who is found: a try that"
            f" finds no {target} = {rare} at all can win. To stop that, type: {target} = {rare} must"
            " not get worse"
        )
    if (name, label) == ("recall", rare):
        return f"No bar, because the main score already counts who is found, {end}"
    return f"No bar, as you asked, {end}"


def _cannot_see(evals: Evals, first: First, target: str) -> list[str]:
    """What the rare label's bar lets through: more of it found, paid for with the other."""
    if len(evals.bars) != 1 or evals.bars[0].group or first.odds is None:
        return []
    # Accuracy and the like fall when a label is said too often.
    if split_name(evals.main)[0].partition("_")[0] not in ("f1", "recall"):
        return []
    others = [str(c) for c in first.odds.columns if str(c) != evals.bars[0].label]
    if len(others) != 1:
        return []
    return [
        f"A try can still win by saying {target} = {evals.bars[0].label} more often and getting"
        f" more of {target} = {others[0]} wrong. To stop that, type: {target} = {others[0]} must"
        " not get worse"
    ]


# A main score the same answer for every row gets more than this on is easy to win.
EASY = 0.5


def _careful(metric: str, first: First) -> str | None:
    """A line when a model that gives one answer to every row does well on the main score."""
    from iterate.core.scoring import PROBA_METRICS, named, score

    if first.odds is None or split_name(metric)[0] in PROBA_METRICS:
        return None
    best = 0.0
    for label in sorted(set(first.truth)):
        same = np.full(len(first.truth), label, dtype=object)
        got = named(
            score("classification", first.truth, same, include=[metric]), metric, first.truth
        )
        best = max(best, got.get(metric, 0.0))
    if best <= EASY:
        return None
    return f"Careful: a model that gives every row the same answer gets {best:.2f} on it."


def _notices(records: int) -> int:
    """The drop, in points, a bar on this many records throws a try out for 8 times in 10,
    when 1 record in 8 changes its answer between two tries."""
    return max(1, round(100 * (SURE + 0.84) * math.sqrt(1 / 8 / records)))


def _bar(bar: Bar, spots: Sequence[Spot], first: First, target: str, held: dict[str, int]) -> str:
    if not bar.label:
        spot = next(s for s in spots if str(s.rule) == bar.group)
        return (
            f"{spot.words}: the first model is off by {_near(spot.here)}. A try that is clearly"
            " further off is thrown out."
        )
    inside = first.truth == bar.label
    found = float((first.said[inside] == bar.label).mean())
    records = held.get(bar.label, 0)
    where = ""
    if bar.group:
        spot = next(s for s in spots if (str(s.rule), s.label) == (bar.group, bar.label))
        where, found, records = f" where {spot.words}", 1 - spot.here, spot.holdout
    elif bar.floor is None and records and found * records <= SURE**2:
        return (
            f"{target} = {bar.label}: the first model finds {100 * found:.0f} of 100, so this bar"
            " can hardly stop a try. You can ask for a number, such as: find at least 1 in 10 of"
            f" {target} = {bar.label}"
        )
    fewer = "clearly fewer" if bar.floor is None else f"under {100 * bar.floor:.0f} of 100"
    because = ""
    if bar.by == "code":
        because = ", because it is rare and a better main score can hide a loss there"
    return (
        f"{target} = {bar.label}{where}{because}: the first model finds {100 * found:.0f} of 100. A try"
        f" that finds {fewer} is thrown out."
        + (
            f" On {records:,} records it notices a drop of about {_notices(records)} points."
            if bar.floor is None and records
            else ""
        )
    )


def _groups(evals: Evals, spots: Sequence[Spot], first: First, target: str) -> list[str]:
    """The watched groups under the label they are about, numbered as the table at the end
    numbers them."""
    held = {(bar.group, bar.label) for bar in evals.bars}
    many = len(evals.groups)
    those = f"these {many}. You see them" if many > 1 else "this one. You see it"
    if any(bar.group for bar in evals.bars):
        nothing = "Only one with a bar can throw a try out:"
    else:
        nothing = f"{'They stop' if many > 1 else 'It stops'} nothing yet:"
    out = [f"The first model does worst on {those} for every try. {nothing}"]
    by_rule = {(str(s.rule), s.label): s for s in spots}
    shown = [by_rule[group] for group in evals.groups]
    wide = max(len(s.words) for s in shown)
    under = None
    for number, spot in enumerate(shown, 1):
        if spot.label != under:
            under = spot.label
            out.append(
                f"of 100 with {target} = {under} it gets wrong"
                if first.odds is not None
                else "off by, on average, beside other rows with about the same prediction"
            )
        here, elsewhere = (
            (f"{100 * spot.here:.0f}", f"{100 * spot.elsewhere:.0f}")
            if first.odds is not None
            else (_near(spot.here), _near(spot.elsewhere))
        )
        bar = "  has a bar" if (str(spot.rule), spot.label) in held else ""
        out.append(f"  {number}  {spot.words:{wide}}  {here:>3}  (elsewhere {elsewhere}){bar}")
    return out


# ─── What a person types at the pause ──────────────────────────────────────

_YES = {"yes", "y", "ok", "okay", "start", "go", "looks good", "yes please"}
_NO = {"no", "n", "stop", "quit", "exit"}
_HOLD = re.compile(r"(?:group\s+)?(.+?)\s+must\s+not\s+(?:get|be)\s+worse", re.I)
_LEAST = re.compile(
    r"find\s+at\s+least\s+(\d+(?:\.\d+)?)\s*(?:%|(?:in|of|out of)\s+(\d+))\s+(?:of|in)\s+(?:group\s+)?(.+)",
    re.I,
)
_DROP = re.compile(r"drop\s+(?:group\s+)?(\d+)", re.I)
_DROP_BAR = re.compile(r"drop\s+the\s+bar\s+on\s+(?:group\s+)?(.+)", re.I)
_SCORE = re.compile(
    r"(?:use|(?:the\s+)?main(?:\s+score)?\s+is|main\s*[:=]|(?:score|judge)\s+by)\s+(.+)", re.I
)


def can_read(evals: Evals, spots: Sequence[Spot], target: str, labels: Sequence[str]) -> str:
    """The line back for words code cannot read, with this run's own names in it."""
    say = ["yes", "no"]
    some = f"group {len(evals.groups)}" if evals.groups else ""
    if some:
        say.append(f"{some} must not get worse")
    if labels:
        say.append(f"{target} = {labels[0]} must not get worse")
        say.append(f"find at least 1 in 10 of {some or f'{target} = {labels[0]}'}")
    if some:
        say.append(f"drop {some}")
    if evals.bars:
        say.append(f"drop the bar on {_named(evals.bars[0], evals, target)}")
    score = "f1_macro" if labels else "rmse"
    if score == evals.main:
        score = "accuracy" if labels else "mae"
    return f"I could not read that. I can read: {', '.join(say)}, main is {score}, start over."


def _named(bar: Bar, evals: Evals, target: str) -> str:
    if bar.group and (bar.group, bar.label) in evals.groups:
        return f"group {evals.groups.index((bar.group, bar.label)) + 1}"
    return bar.who(target)


def read_reply(
    said: str,
    evals: Evals,
    spots: Sequence[Spot],
    target: str = "",
    labels: Sequence[str] = (),
    *,
    fresh: Evals | None = None,
    score: Callable[[str], str] | None = None,
    own: Callable[[str], tuple[Bar, ...]] | None = None,
) -> Evals | bool | str | None:
    """True to start, False to stop, the evals as changed, a line to say back, or None for
    words code cannot read. The numbers are those of the screen the person saw. ``fresh``:
    what code wrote, for a start over. ``score``: the full name of a main score, or a
    ValueError that says why it cannot be one. ``own``: the bars code sets beside that
    main score."""
    typed = " ".join(said.split()).strip(" .!")
    text = typed.lower()
    if text in _YES:
        return True
    if text in _NO:
        return False
    if text == "start over" and fresh is not None:
        return fresh
    if (new := _SCORE.fullmatch(typed)) is not None and score is not None:
        return _with_score(new[1], evals, score, own or (lambda _: ()))
    if text in ("drop all bars", "drop the bar", "drop the bars", "drop bars"):
        if len(evals.bars) > 1 and text == "drop the bar":
            each = " or ".join(f"drop the bar on {_named(b, evals, target)}" for b in evals.bars)
            return f"There are {len(evals.bars)} bars. Type: {each}, or drop all bars"
        return replace(evals, bars=(), by="you")
    if (off := _DROP_BAR.fullmatch(typed)) is not None:
        who = _whom(off[1], evals, target, labels)
        left = tuple(b for b in evals.bars if (b.group, b.label) != who)
        if who is None:
            return _no_group(off[1]) if off[1].isdigit() else None
        return (
            replace(evals, bars=left, by="you") if left != evals.bars else "There is no bar on it."
        )
    if (gone := _DROP.fullmatch(text)) is not None:
        if not 1 <= int(gone[1]) <= len(evals.groups):
            return _no_group(gone[1])
        dropped = evals.groups[int(gone[1]) - 1]
        kept = tuple(g for g in evals.groups if g != dropped)
        bars = tuple(b for b in evals.bars if (b.group, b.label) != dropped)
        return replace(evals, groups=kept, bars=bars, by="you")
    floor = None
    if (least := _LEAST.fullmatch(typed)) is not None:
        part, whole, whom = float(least[1]), float(least[2] or 100), least[3]
        if not 0 < part <= whole:
            return None
        floor = part / whole
    elif (hold := _HOLD.fullmatch(typed)) is not None:
        whom = hold[1]
    else:
        return None
    who = _whom(whom, evals, target, labels)
    if who is None:
        return _no_group(whom) if whom.isdigit() else None
    rule, label = who
    if floor is not None and not label:
        number = evals.groups.index(who) + 1
        return f"That is for labels. Of a number, say: group {number} must not get worse"
    spot = next((s for s in spots if (str(s.rule), s.label) == who), None)
    words = spot.words if spot is not None else ""
    if floor is None and spot is not None and at_the_floor(spot):
        number = evals.groups.index(who) + 1
        return (
            f"The first model finds {100 * (1 - spot.here):.0f} of 100 there, so it can hardly"
            f" get worse. You can ask for a number, such as: find at least 1 in 10 of group {number}."
            f" Then a try needs {math.ceil(spot.holdout / 10)} of the {spot.holdout:,}."
        )
    bar = Bar(label, rule, floor, by="you", words=words)
    return replace(
        evals, bars=(*(b for b in evals.bars if (b.group, b.label) != who), bar), by="you"
    )


def _no_group(number: str) -> str:
    return f"There is no group {number} on this screen."


def _with_score(
    typed: str,
    evals: Evals,
    score: Callable[[str], str],
    own: Callable[[str], tuple[Bar, ...]],
) -> Evals | str:
    try:
        main = score(typed.strip().strip("\"'"))
    except ValueError as exc:
        return f"That cannot be the main score: {exc}"
    yours = tuple(b for b in evals.bars if b.by == "you")
    # Code's own bar comes with the main score, unless the person took it off before.
    dropped = bool(own(evals.main)) and len(yours) == len(evals.bars)
    theirs = {(b.group, b.label) for b in yours}
    code = () if dropped else tuple(b for b in own(main) if (b.group, b.label) not in theirs)
    return replace(evals, main=main, bars=(*code, *yours), by="you", why=AS_ASKED)


def at_the_floor(spot: Spot) -> bool:
    """Whether so few of the group's holdout records are found that a loss cannot be seen."""
    return bool(spot.label) and (1 - spot.here) * spot.holdout <= SURE**2


def example(evals: Evals, spots: Sequence[Spot]) -> str | None:
    """The line the pause offers: the watched group with the most records left to lose."""
    by_rule = {(str(s.rule), s.label): s for s in spots}
    shown = [by_rule[group] for group in evals.groups]
    free = [
        (s.holdout * (1 - s.here) if s.label else s.holdout, number)
        for number, s in enumerate(shown, 1)
        if not at_the_floor(s)
    ]
    return f"group {max(free)[1]} must not get worse" if free else None


def _whom(said: str, evals: Evals, target: str, labels: Sequence[str]) -> tuple[str, str] | None:
    """The group of that number on the screen, or every record of a label written as the
    screen writes it."""
    said = said.strip()
    if said.isdigit() and 1 <= int(said) <= len(evals.groups):
        return evals.groups[int(said) - 1]
    screen = {" ".join(f"{target} = {label}".split()): label for label in labels}
    if said in screen:
        return "", screen[said]
    lower = [label for words, label in screen.items() if words.lower() == said.lower()]
    return ("", lower[0]) if len(lower) == 1 else None
