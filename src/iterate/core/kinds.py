"""What the starting prompt of a prompt run gets wrong on some training records: how many of
each label it gets right, the two labels it mixes up most, and up to three kinds of text it fails
on. These records are few, so a kind is looked for only by how long a text is, and by a value or
a quarter of another column, always inside one label. No model is asked here."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from iterate.core import weak_spots
from iterate.core.evals import AS_ASKED, Evals, Group, Row, numbers_of, read_line
from iterate.core.groups import Rule, Test, in_words, on_one_line
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE
from iterate.core.weak_spots import FEWEST, GAP, LARGEST, LUCK, SEED, SHUFFLES, First, Spot

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from iterate.core.evals import Look

# A kind is all of this: so many of the asked records in it, and as many of its label outside it;
# wrong ten points more often than those, by so many standard errors, and more clearly than the
# best one luck gives. At most three are named.
FEW, CLEAR, MOST = 5, 2.6, 3
# Of two kinds that share this part of the smaller one's records only the surer one is named.
ALIKE = 0.5
# Fewer answers than this show nothing.
LEAST = 10
# Texts that are longer than this in the middle are told apart by their length alone, however
# often one of them comes back. No value longer than this is named either.
LONG = 60
# With more labels than the first, only the weakest of those it gets wrong have a line of their
# own, no more than the second.
ALL_LABELS, LABELS_SHOWN = 12, 10


def answered(look: Look, places: Sequence[int], said: Sequence[str]) -> Look:
    """The look with what the starting prompt says of the training rows at these ``places``, and
    the kinds it gets wrong. A record that got no reply is left out, and so is one with no label,
    whose place is under 0. A ValueError where too few are left to say anything."""
    kept = [(at, x) for at, x in zip(places, said, strict=True) if at >= 0 and x != NO_REPLY]
    if len(kept) < LEAST:
        raise ValueError(f"{len(kept)} of {len(places)} training records got an answer")
    rows = np.array([at for at, _ in kept])
    says = np.array([str(x) for _, x in kept], dtype=object)
    if look.numbers:
        truth = look.dataset.train_target.to_numpy(dtype=float)[rows]
        none = int((says == UNPARSEABLE).sum())
        return replace(look, first=First(numbers_of(says, look.dataset), truth, None, rows, none))
    # A prompt gives no odds, only the labels they would be of.
    labels = pd.DataFrame(index=range(len(rows)), columns=[str(x) for x in look.shares.index])
    look = replace(look, first=First(says, look.truth[rows], labels, rows))
    return replace(look, spots=tuple(find(look)))


# ─── Every kind a record can be of ─────────────────────────────────────────


def _texts(cells: pd.Series) -> pd.Series:
    """The filled cells of a column of texts, as a rule reads them. None of any other column."""
    if is_numeric_dtype(cells):
        return cells[:0]
    texts = cells.dropna().astype(str).str.strip()
    return texts[texts != ""]


def _by_length(whole: pd.DataFrame) -> dict[str, pd.Series]:
    """The texts of each column that is told apart by how long they are: no two rows, or few,
    share one, or they are long."""
    out = {}
    for column in weak_spots._columns(whole):
        texts = _texts(whole[column.name])
        if len(texts) and not (column.values and _middle(texts.drop_duplicates()) <= LONG):
            out[str(column.name)] = texts
    return out


def _middle(texts: pd.Series) -> float:
    return float(texts.str.len().median())


def _quarters(column: str, texts: pd.Series) -> Iterator[Rule]:
    """Each quarter of the lengths and both sides of each cut, in whole characters."""
    size = texts.str.len()
    cuts = {math.floor(cut) for cut in np.quantile(size, [0.25, 0.5, 0.75])} - {int(size.max())}

    def over(cut: int) -> Test:
        return Test(column, ">", (float(cut),), "length")

    def under(cut: int) -> Test:
        return Test(column, "<", (float(cut + 1),), "length")

    at = sorted(cuts)
    for cut in at:
        yield Rule(((under(cut),),))
        yield Rule(((over(cut),),))
    for low, high in pairwise(at):
        yield Rule(((over(low), under(high)),))


def _every_kind(whole: pd.DataFrame) -> Iterator[tuple[Rule, str]]:
    """The parts of each column of the training rows, its lengths, its common values or its
    quarters: the rule and how a person reads it."""
    by_length = _by_length(whole)
    for column, texts in by_length.items():
        for rule in _quarters(column, texts):
            yield rule, in_words(rule)
        if len(texts) < len(whole):
            rule = Rule(((Test(column, "is empty"),),))
            yield rule, in_words(rule)
    others = [one for one in weak_spots._columns(whole) if str(one.name) not in by_length]
    for rule, words in weak_spots._groups_in(whole, others):
        values = [value for way in rule.ways for test in way for value in test.values]
        if all(len(str(value)) <= LONG for value in values):
            yield rule, words


# ─── Which of them the starting prompt gets wrong ──────────────────────────


@dataclass
class _Label:
    """The asked records of one label, and every kind that holds enough of them and of its
    holdout rows. ``inside``: a row for each kind, a column for each record."""

    label: str
    kinds: list[tuple[Rule, str]]
    measured: np.ndarray
    inside: np.ndarray
    missed: np.ndarray

    def _marks(self, missed: np.ndarray) -> weak_spots._Marks:
        return weak_spots._Marks(missed, np.zeros(len(missed), dtype=int), number=False)

    def weigh(self, missed: np.ndarray) -> tuple[weak_spots._Weighed, np.ndarray]:
        """Each kind against the rest of the label, and how clearly worse it is where it is worse
        by enough, else 0."""
        got = self._marks(missed).weigh(self.inside)
        return got, np.where(got.gap >= GAP, got.clear, 0.0)

    def spot(self, at: int, got: weak_spots._Weighed) -> Spot:
        rule, words = self.kinds[at]
        return Spot(
            rule,
            self.label,
            on_one_line(words),
            int(got.records[at]),
            int(self.measured[at]),
            float(got.here[at]),
            self._marks(self.missed).elsewhere(self.inside[at]),
            float(got.clear[at]),
        )


def _labels(look: Look, held_out: int = FEWEST) -> list[_Label]:
    """The labels a kind can be named in, each with the kinds that can. ``held_out``: how many
    holdout rows of its label a kind needs."""
    first, data = look.first, look.dataset
    assert first is not None
    kinds = [*_every_kind(data.train_features)] if look.judged else []
    if not kinds:
        return []
    asked, held = data.train_features.iloc[first.rows], data.test_target.astype(str).to_numpy()
    inside = np.array([rule.mask(asked) for rule, _ in kinds])
    there = np.array([rule.mask(data.test_features) for rule, _ in kinds])
    out = []
    for label in look.judged:
        its, measured = first.truth == label, there[:, held == label].sum(1)
        many, records = int(its.sum()), inside[:, its].sum(1)
        # Of an odd number of records the larger half is a half too.
        sized = (records >= FEW) & (many - records >= FEW) & (records <= LARGEST * many + 1)
        if len(at := np.flatnonzero(sized & (measured >= held_out))):
            parts, missed = inside[at][:, its], first.missed()[its]
            out.append(_Label(label, [kinds[n] for n in at], measured[at], parts, missed))
    return out


def _luck(labels: Sequence[_Label]) -> float:
    """How clear a kind has to be: past the best one of all labels in 95 of 100 shuffles of what
    the prompt got wrong."""
    rng, best = np.random.default_rng(SEED), []
    for _ in range(SHUFFLES):
        best.append(max(one.weigh(rng.permutation(one.missed))[1].max() for one in labels))
    return max(CLEAR, float(np.quantile(best, 1 - LUCK)))


def find(look: Look, held_out: int = FEWEST) -> list[Spot]:
    """The kinds it is clearly worse on than on the other records of their label, the most
    mistakes first."""
    labels = _labels(look, held_out)
    bar = _luck(labels) if labels else CLEAR
    found: list[tuple[float, Spot, np.ndarray]] = []
    for one in labels:
        got, clear = one.weigh(one.missed)
        for at in np.flatnonzero(clear >= bar):
            # The gap that is left after two standard errors, so the surest goes first.
            sure = float(got.gap[at] * (1 - 2 / got.clear[at]))
            found.append((sure, one.spot(int(at), got), one.inside[at]))
    kept: list[tuple[Spot, np.ndarray]] = []
    for _, spot, inside in sorted(found, key=lambda each: -each[0]):
        same = [other for known, other in kept if known.label == spot.label]
        if all((inside & x).sum() < ALIKE * min(inside.sum(), x.sum()) for x in same):
            kept.append((spot, inside))
    return sorted((spot for spot, _ in kept), key=_mistakes, reverse=True)[:MOST]


def _mistakes(spot: Spot) -> int:
    return round(spot.here * spot.records)


# ─── The groups of the run ─────────────────────────────────────────────────


def watched(evals: Evals, look: Look) -> Evals:
    """The evals with these kinds among the groups, but for one the user took off. They stand
    behind the ones the user has seen already, which keep their numbers."""
    frame = look.dataset.train_features
    there = [(group.label, look.rule(group.rule).mask(frame)) for group in evals.groups]
    several = len(_by_length(frame)) > 1
    new = [
        Group(str(spot.rule), spot.label, spot.words, _called(spot.rule, several))
        for spot in look.spots
        if (str(spot.rule), spot.label) not in evals.off
        and not any(
            label == spot.label and np.array_equal(rows, spot.rule.mask(frame))
            for label, rows in there
        )
    ]
    return replace(evals, groups=(*evals.groups, *new))


def _sizes(rule: Rule) -> tuple[str, float | None, float | None]:
    """The column of a rule on nothing but how long one text is, and over and under how many
    characters. No column: the rule is another one."""
    tests = [test for way in rule.ways for test in way]
    ends = {test.op: float(test.values[0]) for test in tests if test.of == "length"}
    if len(rule.ways) > 1 or len(ends) < len(tests) or not {*ends} <= {"<", ">"}:
        return "", None, None
    return tests[0].column, ends.get(">"), ends.get("<")


def _called(rule: Rule, several: bool) -> str:
    """What texts of this length are called, "" for any other rule. ``several``: more than one
    column is told apart by its lengths."""
    column, over, under = _sizes(rule)
    if not column:
        return ""
    name = "short texts" if over is None else "long texts"
    if over is not None and under is not None:
        name = "texts of middle length"
    return f"{name} in {on_one_line(column)}" if several else name


def _plainly(group: Group, rule: Rule) -> str:
    """A group in everyday words: the lengths of a kind in characters, any other as every screen
    has it."""
    column, over, under = _sizes(rule)
    if not (group.name and column):
        return group.shown
    if over is None:
        return f"{group.name}, under {under:,.0f} characters"
    if under is None:
        return f"{group.name}, over {over:,.0f} characters"
    return f"{group.name}, {over + 1:,.0f} to {under - 1:,.0f} characters"


# ─── In words ──────────────────────────────────────────────────────────────


def lines(evals: Evals, look: Look, *, typing: bool) -> list[tuple[str, Sequence[str | Row]]]:
    """What the screen before the first try shows, a head and its lines, in numbers of these
    training records alone. ``typing``: a line can be typed while the run goes."""
    first = look.first
    assert first is not None
    if look.numbers:
        far = float(first.missed().mean())
        size = f"{far:,.0f}" if far >= 100 else f"{far:.3g}"
        told = [f"It is off by {size} on average."]
        if first.unusable:
            counted = "counted as the middle training value"
            told.append(f"{_no_answer(first.unusable)}, {'each ' * (first.unusable > 1)}{counted}.")
        return [("answers", told)]
    return [("labels", _right(look, first)), ("groups", _groups(evals, look, first, typing))]


def _right(look: Look, first: First) -> list[str]:
    """How many records of each label it gets right, and what it mixes up most."""
    right = first.said == first.truth
    each = [
        (label, int((right & its).sum()), int(its.sum()))
        for label in look.labels
        if (its := first.truth == label).any()
    ]
    shown = each
    if len(each) > ALL_LABELS:
        wrong = [one for one in each if one[1] < one[2]]
        weakest = sorted(wrong, key=lambda one: one[1] / one[2])[:LABELS_SHOWN]
        shown = [one for one in each if one in weakest]
    out = [f"{look.target} = {label}: {good:,} of {many:,} right" for label, good, many in shown]
    if rest := [one for one in each if one not in shown]:
        good, many = sum(one[1] for one in rest), sum(one[2] for one in rest)
        who = "the other" if shown else "all"
        out.append(f"{who} {len(rest):,} labels: {good:,} of {many:,} right")
    known = np.isin(first.said, look.labels)
    mixed = Counter(zip(first.truth[~right & known], first.said[~right & known], strict=True))
    if mixed and (most := mixed.most_common(1)[0])[1] > 1:
        (true, said), times = most
        out.append(f"Most often: real {true}, said {said}, {times:,} times.")
    if none := int((~known).sum()):
        out.append(f"{_no_answer(none)}.")
    return out


def _no_answer(times: int) -> str:
    return f"No usable answer: {'once' if times == 1 else f'{times:,} times'}"


def _groups(evals: Evals, look: Look, first: First, typing: bool) -> list[str | Row]:
    """The groups the run watches, each with what the prompt gets wrong there and elsewhere."""
    if not evals.groups:
        return [_why_none(look, first)]
    one, barred = len(evals.groups) == 1, {bar.on for bar in evals.bars}
    rules = [look.rule(group.rule) for group in evals.groups]
    spots = [look.spot(group.on) for group in evals.groups]
    kinds = "this kind" if one else "these kinds"
    head = f"It gets {kinds} wrong more often than other records with the same label:"
    if not all(spot in look.spots for spot in spots):
        # One that the user named is only counted.
        head = f"Every try is counted on {'this one' if one else 'these'}:"
    out: list[str | Row] = [head]
    for number, (group, rule, spot) in enumerate(
        zip(evals.groups, rules, spots, strict=True), 1
    ):
        who = f"{look.target} = {group.label}, {_plainly(group, rule)}"
        bar = " It has a bar." if group.on in barred else ""
        # A group of the user's own can hold none of the records asked, or every one of its label.
        said = "no such records to compare" if spot is None else _counted(spot, first)
        out.append(Row(f"  {number}  ", f"{who}: {said}.{bar}", ""))
    if any(test.of == "length" for rule in rules for way in rule.ways for test in way):
        out += _of_the_count(look, first)
    free = [n for n, group in enumerate(evals.groups, 1) if group.on not in barred]
    if not free:
        return out
    so = "It decides nothing until you give it a bar."
    if not one:
        so = "They decide nothing until you give one a bar."
    if not typing:
        so = "It decides nothing" if one else "They decide nothing"
        so += f". The table at the end counts {'it' if one else 'them'} for every try."
    if len(free) < len(evals.groups):
        so = "Only one with a bar can throw a try out."
    line = _to_type(free, evals, look) if typing else None
    return [*out, f"{so} To add one, type: {line}" if line else so]


def _why_none(look: Look, first: First) -> str:
    """Why the screen names no group."""
    if look.spots:
        return f"None, {AS_ASKED}."
    records = f"these {len(first.rows):,} records"
    if unmeasured := find(look, held_out=0):
        spot, several = unmeasured[0], len(_by_length(look.dataset.train_features)) > 1
        group = Group(str(spot.rule), spot.label, spot.words, _called(spot.rule, several))
        who = f"{look.target} = {spot.label}, {_plainly(group, spot.rule)}"
        return (
            f"None: {who}, stands out ({_counted(spot, first)}), but a group needs {FEWEST}"
            " holdout rows with the same label."
        )
    if _labels(look):
        return f"Nothing stands out in {records}."
    if _labels(look, held_out=0):
        return (
            f"None: {look.dataset.n_test:,} holdout rows are too few to measure one. A group needs"
            f" {FEWEST} with the same label."
        )
    return f"None: {records} are too few or too alike to tell kinds of them apart."


def _to_type(free: Sequence[int], evals: Evals, look: Look) -> str | None:
    """A line that puts a bar on one of these groups and is taken as it stands. Where the prompt
    finds hardly any record of a group, only a number can hold a try there."""
    lines = [f"group {n} must not get worse" for n in free]
    lines += [f"find at least 1 in 10 of group {n}" for n in free]
    return next((x for x in lines if isinstance(read_line(x, evals, look), Evals)), None)


def _counted(spot: Spot, first: First) -> str:
    """How many records of a group it gets wrong, and how many of the others of their label."""
    rest = int((first.truth == spot.label).sum()) - spot.records
    there = f"{_mistakes(spot):,} of {spot.records:,} wrong"
    return f"{there}, the others {round(spot.elsewhere * rest):,} of {rest:,}"


def _of_the_count(look: Look, first: First) -> list[str]:
    """What is counted, where a person would count fewer characters in these texts."""
    frame = look.dataset.train_features.iloc[first.rows]
    texts = (text for column in frame for text in _texts(frame[column]) if not text.isascii())
    if not any(_joins(sign) for text in texts for sign in text):
        return []
    return ["An emoji, or a letter with a mark on it, can count as two characters or more."]


def _joins(sign: str) -> bool:
    """Whether a sign is written into the one before it: an accent of its own, a vowel sign, a
    part of an emoji."""
    return (
        unicodedata.category(sign) in ("Mn", "Mc", "Me")
        or sign == "\u200d"
        or "\U0001f1e6" <= sign <= "\U0001f1ff"
        or "\U0001f3fb" <= sign <= "\U0001f3ff"
    )
