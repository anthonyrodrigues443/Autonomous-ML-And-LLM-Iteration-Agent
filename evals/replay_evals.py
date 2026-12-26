"""How good the evals are that code writes before a run, measured on real tables with no
model asked.

    python -m evals.replay_evals [TABLE ...] [--examples DIR] [--jobs N] [--json FILE]

Four questions, each with a floor the answer has to keep:

- Are the groups the pause names weak on the holdout too? They are found on the training
  rows. Here the base, fitted on all of them, answers the holdout, and a group counts when
  the base misses more of it than of the label's other records. For a number, when it is
  further off there than on rows of the same predicted level.
- Is a real weakness named? A weakness of 35 points is planted in one column, on top of the
  misses the base really makes, and has to come back as a group that shares at least half of
  its records.
- Is a group named where nothing is weak? The base's misses are dealt out again inside each
  label, or inside each level of a number, so whatever is named is named by luck.
- Does the bar code adds throw out better models? Ordinary models at four cut-offs are held
  against the base; the ones with a better main score are the ones a bar may not cost.

churn is in the repository. The other tables are not: those missing from the examples folder
are named and left out. The seeds are fixed, so the same code gives the same numbers. About
two minutes for all six tables. Exit code 1 when a floor is not kept.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from iterate.adapters.data.tabular import load_csv
from iterate.core import codegen, evals, weak_spots
from iterate.schemas.experiment import ExperimentResult, Metrics
from iterate.targets.model import ModelTarget

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from iterate.adapters.data.tabular import TabularDataset

EXAMPLES = Path(__file__).parents[1] / "examples"
# A weakness is planted, and the misses are dealt out again, this many times a table.
RUNS = 100
PLANTED = 0.35
CUTS = (0.5, 0.4, 0.3, 0.6)
SEED = 11


@dataclass(frozen=True)
class Table:
    path: str
    target: str


TABLES = {
    "churn": Table("churn_tabular/data.clean.csv", "Churn"),
    "heart": Table("heart_disease_risk_2026.csv", "has_heart_disease"),
    "adult": Table("adult_income.csv", "income"),
    "phones": Table("mobile_price.csv", "price_range"),
    "laptops": Table("laptop_price.csv", "Price_euros"),
    "diamonds": Table("diamonds.csv", "price"),
}


@dataclass(frozen=True)
class Count:
    """How many of how many, and what stood out."""

    hits: int
    of: int
    said: tuple[str, ...] = ()

    @property
    def share(self) -> float:
        return self.hits / self.of if self.of else 0.0


# ─── The four questions ────────────────────────────────────────────────────


def weak_on_the_holdout(dataset: TabularDataset) -> Count:
    """The groups found on the training rows that are weaker than the rest on the holdout too."""
    spots = weak_spots.find(dataset, weak_spots.first_answers(dataset))
    labels = dataset.task == "classification"
    said = ModelTarget(dataset, metric="accuracy" if labels else "rmse").answer({})[0]
    truth, frame = dataset.test_target.to_numpy(), dataset.test_features.reset_index(drop=True)
    if labels:
        texts = truth.astype(str)
        missed = np.asarray([str(a) for a in said]) != texts
        level = np.zeros(len(truth), dtype=int)
    else:
        missed = np.abs(np.asarray(said, dtype=float) - truth.astype(float))
        level = _levels(np.asarray(said, dtype=float))
    hits, notes = 0, []
    for spot in spots:
        inside = spot.rule.mask(frame)
        its = texts == spot.label if labels else np.ones(len(truth), dtype=bool)
        here = missed[inside & its].mean()
        elsewhere = _alike(missed, inside, its, level)
        hits += bool(here > elsewhere)
        who = f"{dataset.target} = {spot.label}, " if labels else ""
        notes.append(f"{who}{spot.words}: {here:.3g} against {elsewhere:.3g}")
    return Count(hits, len(spots), tuple(notes))


def _levels(said: np.ndarray) -> np.ndarray:
    cut = pd.qcut(pd.Series(said), weak_spots.LEVELS, labels=False, duplicates="drop")
    return np.asarray(cut)


def _alike(missed: np.ndarray, inside: np.ndarray, its: np.ndarray, level: np.ndarray) -> float:
    """What the rows outside miss, at the group's own mix of levels."""
    total = many = 0.0
    for at in np.unique(level[inside & its]):
        others = missed[its & ~inside & (level == at)]
        if len(others):
            here = int((inside & its & (level == at)).sum())
            total, many = total + here * float(others.mean()), many + here
    return total / many if many else float("nan")


def nothing_weak(dataset: TabularDataset, runs: int) -> Count:
    """How often a group is named when the base's misses fall anywhere."""
    first, rng = weak_spots.first_answers(dataset), np.random.default_rng(SEED)
    hits, notes = 0, []
    for _ in range(runs):
        if found := weak_spots.find(dataset, _dealt_out(first, rng)):
            hits += 1
            notes.append(found[0].words)
    return Count(hits, runs, tuple(notes))


def _dealt_out(first: weak_spots.First, rng: np.random.Generator) -> weak_spots.First:
    """The same misses on other rows of the same label, or of the same predicted level."""
    if first.odds is None:
        said, off = first.said.astype(float), first.truth.astype(float) - first.said.astype(float)
        level = _levels(said)
        for at in np.unique(level):
            rows = np.flatnonzero(level == at)
            off[rows] = off[rng.permutation(rows)]
        return replace(first, truth=said + off)
    said = first.said.copy()
    for label in first.odds.columns:
        rows = np.flatnonzero(first.truth == label)
        said[rows] = said[rng.permutation(rows)]
    return replace(first, said=said)


def planted(dataset: TabularDataset, runs: int) -> Count:
    """How often a weakness of 35 points is named, planted in one column of the commonest
    label's records, away from the groups that are weak already and with enough holdout
    records to be measured there."""
    first, rng = weak_spots.first_answers(dataset), np.random.default_rng(SEED)
    label = max(_labels(first), key=lambda one: int((first.truth == one).sum()))
    other = next(one for one in _labels(first) if one != label)
    its = np.flatnonzero(first.truth == label)
    frame = dataset.train_features.iloc[first.rows].reset_index(drop=True)
    own = frame.iloc[its]
    held = dataset.test_features[(dataset.test_target.astype(str) == label).to_numpy()]
    real = [s.rule.mask(own) for s in weak_spots.find(dataset, first) if s.label == label]
    columns = [c for c in own.columns if own[c].nunique() != len(own)]
    hits, notes, made = 0, [], 0
    # A column of one value, or of a crowded one, gives no group of a fair size.
    for _ in range(100 * runs):
        if made == runs:
            break
        column = str(rng.choice(columns))
        picks = _a_cause(own[column], rng)
        where = picks(own[column])
        fair = max(2 * weak_spots.FEWEST, 0.04 * len(own)) <= where.sum() <= 0.35 * len(own)
        fair &= picks(held[column]).sum() >= weak_spots.FEWEST
        if not fair or any(_overlap(where, group) > 0.5 for group in real):
            continue
        made += 1
        right = where & (first.said[its] == label)
        turned = right & (rng.random(len(its)) < PLANTED * where.sum() / max(1, right.sum()))
        said = first.said.copy()
        said[its[turned]] = other
        found = weak_spots.find(dataset, replace(first, said=said))
        masks = [spot.rule.mask(own) for spot in found if spot.label == label]
        if any((m & where).sum() >= 0.5 * (m | where).sum() for m in masks):
            hits += 1
        else:
            notes.append(column)
    return Count(hits, made, tuple(notes))


def _labels(first: weak_spots.First) -> list[str]:
    assert first.odds is not None
    return list(first.odds.columns)


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, min(a.sum(), b.sum())))


def _a_cause(cells: pd.Series, rng: np.random.Generator) -> Callable[[pd.Series], np.ndarray]:
    """What picks the rows, by one column: one end of a number or a stretch of it, or one to
    three values."""
    if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells.nunique() > 10:
        wide = rng.uniform(0.1, 0.5)
        low = (0.0, 1 - wide, rng.uniform(0.1, 0.9 - wide))[rng.integers(3)]
        above = -np.inf if low == 0 else float(cells.quantile(low))
        top = float(cells.quantile(min(1.0, low + wide)))
        return lambda side: np.asarray((side > above) & (side <= top))
    values = cells.astype(str).str.strip().value_counts().index[: weak_spots.MOST_VALUES]
    many = min(int(rng.integers(1, 4)), max(1, len(values) - 1))
    picked = rng.choice(values, many, replace=False)
    return lambda side: np.asarray(side.astype(str).str.strip().isin(picked))


def thrown_out(dataset: TabularDataset) -> Count:
    """The ordinary models that beat the base on the main score code picks, the f1 of its rare
    label, and how many of them the bar code adds throws out. None are counted where code picks
    another score."""
    from sklearn.metrics import f1_score

    look = evals.look_at(dataset)
    written = evals.by_code(look)
    label = written.main.partition("f1 of ")[2]
    if not label:
        return Count(0, 0, (f"the main score is {written.main}",))
    said, *_ = ModelTarget(dataset, metric="accuracy").answer({})
    judge = evals.Judge(written, look)
    judge.start(_as_result([str(a) for a in said]))
    truth = dataset.test_target.astype(str).tolist()
    to_beat = f1_score(truth, [str(a) for a in said], pos_label=label)
    other = next(one for one in look.labels if one != label)
    better, hits, notes = 0, 0, []
    for name, odds in _ordinary_models(dataset, label):
        for cut in CUTS:
            answers = np.where(odds >= cut, label, other).tolist()
            if f1_score(truth, answers, pos_label=label) <= to_beat:
                continue
            better += 1
            if judge.stamp(tried := _as_try(answers)) is not None:
                hits += 1
                notes.append(f"{name} at {cut}: {judge.broken[tried.id][0].why}")
    return Count(hits, better, tuple(notes))


def _as_result(answers: list[str]) -> ExperimentResult:
    return ExperimentResult(
        experiment_id="replay",
        metrics=Metrics(values={"accuracy": 0.0}, primary="accuracy", direction="maximize"),
        artifacts={codegen.ANSWERS_JSON: json.dumps(answers)},
    )


def _as_try(answers: list[str]) -> Any:
    from iterate.schemas.experiment import Candidate, Experiment

    return Experiment(
        candidate=Candidate(description="replay", changes={"code": "..."}, rationale="replay"),
        target="replay",
        hypothesis="replay",
        status="completed",
        result=_as_result(answers),
    )


def _ordinary_models(dataset: TabularDataset, label: str) -> Sequence[tuple[str, np.ndarray]]:
    """What a person would try first, each with its odds of the label on the holdout."""
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import (
        AdaBoostClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    numbers = make_column_selector(dtype_include=np.number)
    words = make_column_selector(dtype_exclude=np.number)
    middle = SimpleImputer(strategy="median")
    scaled = make_column_transformer(
        (make_pipeline(middle, StandardScaler()), numbers),
        (OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), words),
    )
    coded = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    counted = make_column_transformer((middle, numbers), (coded, words))
    weights: tuple[str | None, ...] = (None, "balanced")
    pool: list[tuple[Any, Any]] = [
        *(
            (scaled, LogisticRegression(C=c, class_weight=w, max_iter=2000))
            for c, w in itertools.product((0.01, 0.1, 1, 10), weights)
        ),
        *(
            (
                counted,
                RandomForestClassifier(
                    200, max_depth=d, class_weight=w, min_samples_leaf=leaf, random_state=1
                ),
            )
            for d, w, leaf in itertools.product((8, 14, None), weights, (1, 5))
        ),
        *(
            (
                counted,
                ExtraTreesClassifier(
                    200, max_depth=d, class_weight=w, min_samples_leaf=3, random_state=1
                ),
            )
            for d, w in itertools.product((10, None), weights)
        ),
        *(
            (
                counted,
                HistGradientBoostingClassifier(
                    learning_rate=rate, max_iter=trees, class_weight=w, random_state=1
                ),
            )
            for rate, trees, w in itertools.product((0.03, 0.05, 0.1), (100, 300), weights)
        ),
        *(
            (
                counted,
                GradientBoostingClassifier(learning_rate=rate, max_depth=d, random_state=1),
            )
            for rate, d in itertools.product((0.05, 0.1), (2, 3, 4))
        ),
        (scaled, GaussianNB()),
        (scaled, LinearDiscriminantAnalysis()),
        (counted, AdaBoostClassifier(random_state=1)),
        *((scaled, KNeighborsClassifier(near)) for near in (5, 15, 35)),
    ]
    train, held = _as_text(dataset.train_features), _as_text(dataset.test_features)
    # As 0 and 1: scikit-learn 1.9 balances no labels that are texts of numbers.
    truth = (dataset.train_target.astype(str) == label).astype(int)

    def odds(before: Any, model: Any) -> np.ndarray:
        return np.asarray(make_pipeline(before, model).fit(train, truth).predict_proba(held)[:, 1])

    return [(type(model).__name__, odds(before, model)) for before, model in pool]


def _as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """The word columns as plain text, an empty cell a value of its own."""
    words = [c for c in frame.columns if not is_numeric_dtype(frame[c])]
    text = {c: frame[c].astype(object).where(frame[c].notna(), "?").astype(str) for c in words}
    return frame.assign(**text)


# ─── The floors and the page ───────────────────────────────────────────────


@dataclass(frozen=True)
class Question:
    asks: str
    ask: Callable[[TabularDataset], Count]
    # The share that has to be reached, or that may not be passed.
    at_least: float | None = None
    at_most: float | None = None
    # Which tables it can be asked of.
    fits: Callable[[TabularDataset], bool] = lambda dataset: True

    def kept(self, share: float) -> bool:
        if self.at_least is not None:
            return share >= self.at_least
        return self.at_most is None or share <= self.at_most

    @property
    def floor(self) -> str:
        if self.at_least is not None:
            return f"at least {100 * self.at_least:.0f} of 100"
        return f"at most {100 * (self.at_most or 0):.0f} of 100"


def _labelled(dataset: TabularDataset) -> bool:
    return dataset.task == "classification"


def _rare_of_two(dataset: TabularDataset) -> bool:
    """Where code's own main score is one label's f1 and its bar stands beside it."""
    return _labelled(dataset) and dataset.train_target.nunique() == 2


QUESTIONS = {
    "holdout": Question(
        "groups named that are weak on the holdout too", weak_on_the_holdout, at_least=0.90
    ),
    "planted": Question(
        "planted weaknesses of 35 points that are named",
        lambda dataset: planted(dataset, RUNS),
        at_least=0.60,
        fits=_labelled,
    ),
    "nothing": Question(
        "tables with nothing weak where a group is named",
        lambda dataset: nothing_weak(dataset, RUNS),
        at_most=0.10,
    ),
    "thrown": Question(
        "better models that code's own bar throws out",
        thrown_out,
        at_most=0.05,
        fits=_rare_of_two,
    ),
}


def ask(table: str, question: str, examples: Path) -> Count | None:
    """One question of one table, None where it cannot be asked of it."""
    warnings.filterwarnings("ignore")
    found = TABLES[table]
    dataset = load_csv(examples / found.path, target=found.target)
    asked = QUESTIONS[question]
    return asked.ask(dataset) if asked.fits(dataset) else None


def page(counts: dict[str, dict[str, Count]]) -> tuple[list[str], bool]:
    """Every question with its tables under it, and whether every floor is kept. A floor holds
    over all tables together: one table names too few groups to be held to a share."""
    out, all_kept = [], True
    for name, question in QUESTIONS.items():
        by_table = counts.get(name, {})
        if not by_table:
            continue
        hits, of = sum(c.hits for c in by_table.values()), sum(c.of for c in by_table.values())
        kept = question.kept(hits / of) if of else question.at_least is None
        all_kept &= kept
        out.append(
            f"{question.asks}: {hits:,} of {of:,} (floor: {question.floor})"
            f" {'kept' if kept else 'NOT KEPT'}"
        )
        for table, count in by_table.items():
            out.append(f"  {table:9} {count.hits:,} of {count.of:,}")
            if name in ("holdout", "thrown"):
                out += [f"            {said}" for said in count.said]
    return out, all_kept


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.replay_evals")
    parser.add_argument("tables", nargs="*", help=", ".join(TABLES))
    parser.add_argument("--examples", type=Path, default=EXAMPLES)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if unknown := [name for name in args.tables if name not in TABLES]:
        parser.error(f"no table is called {', '.join(unknown)}: {', '.join(TABLES)}")
    wanted = args.tables or list(TABLES)
    there = [name for name in wanted if (args.examples / TABLES[name].path).exists()]
    if missing := [name for name in wanted if name not in there]:
        print(f"left out, not in {args.examples}: {', '.join(missing)}")
    if not there:
        print("no table to ask")
        return 1
    # Each process fits on one core, or six of them would ask for all cores each.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    asked = list(itertools.product(QUESTIONS, there))
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        answers = pool.map(
            ask, [t for _, t in asked], [q for q, _ in asked], itertools.repeat(args.examples)
        )
        counts: dict[str, dict[str, Count]] = {}
        for (question, table), count in zip(asked, answers, strict=True):
            if count is not None:
                counts.setdefault(question, {})[table] = count
    said, kept = page(counts)
    print("\n".join(said))
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    q: {
                        t: {"hits": c.hits, "of": c.of, "said": list(c.said)}
                        for t, c in by_table.items()
                    }
                    for q, by_table in counts.items()
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if kept else 1


if __name__ == "__main__":
    sys.exit(main())
