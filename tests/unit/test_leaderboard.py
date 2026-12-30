"""The end-of-run leaderboard: every score of every try, and each label's, on the screen
and in the files. Its boards are built from tries that the loop's own scorer scored and kept."""

from __future__ import annotations

import asyncio
import csv
import dataclasses
import io
import json
import random
import re
import threading
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
import yaml
from rich.cells import cell_len
from rich.console import Console
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from textual.widgets import Static
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.adapters.data.tabular import TabularDataset, load_csv, with_smaller_holdout
from iterate.core import codegen, critic
from iterate.core.evals import Bar, Evals, Group, Look
from iterate.core.interactive import RunController
from iterate.core.orchestrator import Orchestrator, RunResult
from iterate.core.prompt_runtime import NO_REPLY, UNPARSEABLE
from iterate.core.prompting import Prompt
from iterate.core.scoring import REGRESSION_METRICS
from iterate.deliver import leaderboard, prompt_record
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult
from iterate.ui.tui import IterateTUI
from tests.unit.evals_fixtures import churn, judged, moved
from tests.unit.test_cli_run import _stub_run_orchestrator

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from iterate.core.evals import Judge
    from iterate.deliver.leaderboard import Board

pytestmark = pytest.mark.unit

_SKLEARN = {"f1": f1_score, "precision": precision_score, "recall": recall_score}
_MAIN = ("main mse", "vs base")


# ─── a finished run, its board and its screen ────────────────────────────────


def _dataset(
    truth: Sequence[Any], *, train: Sequence[Any] | None = None, target: str = "y"
) -> TabularDataset:
    """A loaded dataset whose holdout answers are ``truth``."""
    train = truth if train is None else train
    return TabularDataset(
        train_features=pd.DataFrame({"x": range(len(train))}),
        train_target=pd.Series(list(train), name=target),
        test_features=pd.DataFrame({"x": range(len(truth))}),
        test_target=pd.Series(list(truth), name=target),
        target=target,
        features=["x"],
        seed=42,
        test_size=0.2,
        data_hash="h",
    )


def _scored(
    dataset: TabularDataset,
    answers: Sequence[Any],
    metric: str,
    *,
    chance: Sequence[float] | None = None,
    prompt: bool = False,
    **kwargs: Any,
) -> ExperimentResult:
    """A try's answers, scored and kept as the loop does it."""
    result = codegen.score_predictions(
        dataset,
        "\n".join(map(str, answers)).encode(),
        metric=metric,
        experiment_id="e",
        probabilities_csv=None if chance is None else "\n".join(map(str, chance)).encode(),
        open_vocabulary=prompt,
        **kwargs,
    )
    assert result.error is None, result.error
    if prompt:
        result.artifacts[codegen.PROMPT_JSON] = '{"system": "Sort it.", "user_template": "{input}"}'
    return result


def _run(
    baseline: ExperimentResult,
    *tries: ExperimentResult | str,
    best: int | None = None,
    titles: Sequence[str] = (),
    over_budget: Sequence[int] = (),
) -> RunResult:
    """A finished run. A try given as text failed with it; ``best`` is the winner's number."""
    history = []
    for i, scored in enumerate(tries, start=1):
        failed = isinstance(scored, str)
        changes = {"code": "...", **({"over_budget": 37.2} if i in over_budget else {})}
        history.append(
            Experiment(
                candidate=Candidate(
                    description=titles[i - 1] if titles else "a try", changes=changes, rationale="r"
                ),
                target="t",
                hypothesis="h",
                iteration=i,
                status="failed" if failed else "completed",
                result=ExperimentResult(experiment_id="e", error=scored) if failed else scored,
            )
        )
    return RunResult(
        baseline=baseline,
        history=history,
        best=history[best - 1] if best else None,
        stopped_because="max_iterations",
        run_id="r",
    )


def _board(
    result: RunResult, dataset: TabularDataset, metric: str, *, prompt: bool = False
) -> Board:
    tried = [cli_module._tried(exp, result.best) for exp in result.history]
    return leaderboard.build(result, dataset, metric, prompt=prompt, tried=tried)


def _prompts_yaml(result: RunResult, board: Board) -> str:
    return prompt_record.build(
        task="Sort it.",
        metric=board.metric,
        direction="maximize",
        model_under_test="m",
        baseline_prompt=Prompt(system="Sort it.", user_template="{input}"),
        baseline_score=board.rows[0].values[board.metric],
        history=result.history,
        loop_best=result.best,
        leaders=board,
    )


def _screen(
    monkeypatch: pytest.MonkeyPatch, result: RunResult, board: Board, width: int = 250
) -> str:
    """The summary as the command prints it on a terminal this wide."""
    out = io.StringIO()
    monkeypatch.setattr(cli_module, "console", Console(file=out, width=width, force_terminal=False))
    cli_module._render_summary(result, board.metric, leaders=board)
    return out.getvalue()


_CELL = re.compile(r"\S+(?: \S+)*")


def _spread(line: str) -> str:
    """The line with a filler after each wide letter, so a place in it is a screen column."""
    if cell_len(line) == len(line):
        return line
    return "".join(letter.ljust(cell_len(letter), "\0") for letter in line)


def _tables(screen: str) -> list[dict[str, dict[str, str]]]:
    """Each table on a screen as {row: {head: cell}}. A cell belongs to the head that ends
    where it ends, so a number that is cut short or moved belongs to none."""
    lines = [_spread(line) for line in screen.splitlines()]
    out = []
    for rule in [i for i, line in enumerate(lines) if line and not line.strip("─")]:
        top = rule
        while lines[top - 1].strip():
            top -= 1
        heads: dict[int, str] = {}
        for line in lines[top:rule]:
            for cell in _CELL.finditer(line):
                head = f"{heads.get(cell.end(), '')} {cell.group()}".strip()
                heads[cell.end()] = head.replace("\0", "")
        table: dict[str, dict[str, str]] = {}
        for line in lines[rule + 1 :]:
            if not line.strip():
                break
            cells = list(_CELL.finditer(line))
            row = {heads[c.end()]: c.group() for c in cells if c.end() in heads}
            # The second line of a folded title has neither.
            if "iter" in row or "records" in row:
                table[cells[0].group().replace("\0", "")] = row
        out.append(table)
    return out


_TITLES = ("what was tried", "what was", "what", "was", "tried")


def _scores(screen: str) -> dict[str, dict[str, str]]:
    """{iter: {score: number}}, from as many tables as the width made of them."""
    out: dict[str, dict[str, str]] = {}
    for table in _tables(screen):
        for name, row in table.items():
            if "iter" in row:
                # On a narrow screen the head of the titles is folded too.
                kept = {k: v for k, v in row.items() if k not in ("iter", *_TITLES)}
                out.setdefault(name, {}).update(kept)
    return out


def _by_label(screen: str) -> dict[str, dict[str, str]]:
    """{label: {head: cell}} of the table of labels, in its order."""
    return {
        name: {k: v for k, v in row.items() if k != "label"}
        for table in _tables(screen)
        for name, row in table.items()
        if "records" in row
    }


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ─── answers, and their scores by sklearn ────────────────────────────────────


def _noisy(truth: Sequence[Any], seed: int) -> list[Any]:
    """The truth with about four answers in ten drawn from another row."""
    draw = random.Random(seed)
    return [draw.choice(truth) if draw.random() < 0.4 else answer for answer in truth]


def _f1(truth: Sequence[Any], answers: Sequence[Any]) -> dict[Any, float]:
    labels = sorted(set(truth))
    each = f1_score(truth, answers, labels=labels, average=None, zero_division=0)
    return dict(zip(labels, map(float, each), strict=True))


def _of_label(truth: Sequence[Any], answers: Sequence[Any], label: Any) -> dict[str, float]:
    given: dict[str, Any] = {"labels": [label], "average": None, "zero_division": 0}
    return {f"{k} of {label}": float(f(truth, answers, **given)[0]) for k, f in _SKLEARN.items()}


def _of_all(truth: Sequence[Any], answers: Sequence[Any]) -> dict[str, float]:
    given: dict[str, Any] = {"labels": sorted(set(truth)), "average": "macro", "zero_division": 0}
    scores = {f"{k}_macro": float(f(truth, answers, **given)) for k, f in _SKLEARN.items()}
    return {"accuracy": float(accuracy_score(truth, answers)), **scores}


def _of_chances(truth: Sequence[Any], chance: Sequence[float], label: Any) -> dict[str, float]:
    yes = [answer == label for answer in truth]
    return {
        "roc_auc": float(roc_auc_score(yes, chance)),
        f"average_precision of {label}": float(average_precision_score(yes, chance)),
        "log_loss": float(log_loss(yes, chance)),
        "brier": float(brier_score_loss(yes, chance)),
    }


def _of_numbers(truth: Sequence[float], answers: Sequence[float]) -> dict[str, float]:
    mse = float(mean_squared_error(truth, answers))
    return {
        "rmse": mse**0.5,
        "mae": float(mean_absolute_error(truth, answers)),
        "r2": float(r2_score(truth, answers)),
        "mse": mse,
    }


# ─── the table of tries ──────────────────────────────────────────────────────


def test_every_try_shows_every_score_it_has(monkeypatch: pytest.MonkeyPatch) -> None:
    truth = ["no"] * 6 + ["yes"] * 4
    dataset, metric = _dataset(truth), "f1 of yes"
    chances = {
        "base": [0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 0.55, 0.4, 0.35],
        "1": [0.1, 0.2, 0.3, 0.4, 0.7, 0.8, 0.9, 0.65, 0.45, 0.35],
        "3": [0.1, 0.2, 0.3, 0.4, 0.45, 0.6, 0.9, 0.8, 0.7, 0.35],
        "4": [0.1, 0.6, 0.3, 0.4, 0.45, 0.2, 0.9, 0.8, 0.7, 0.75],
    }
    answers = {name: ["yes" if p > 0.5 else "no" for p in chances[name]] for name in chances}
    base, one, three, four = (
        _scored(dataset, answers[name], metric, chance=chances[name]) for name in chances
    )
    result = _run(
        *(base, one, "the kernel died", three, four),
        best=3,
        titles=["More trees", "Fewer trees", "Class weights", "A bigger model"],
        over_budget=[4],
    )

    screen = _screen(monkeypatch, result, _board(result, dataset, metric))

    shown = _scores(screen)
    assert list(shown) == ["base", "1", "2", "3", "4"]
    assert shown.pop("2") == {"main f1 of yes": "FAILED"}
    start = f1_score(truth, answers["base"], pos_label="yes")
    for name, row in shown.items():
        yes, no = (_of_label(truth, answers[name], label) for label in ("yes", "no"))
        read = _of_chances(truth, chances[name], "yes")
        measured = {
            "measured f1 of no": no["f1 of no"],
            "precision of yes": yes["precision of yes"],
            "recall of yes": yes["recall of yes"],
            "accuracy": accuracy_score(truth, answers[name]),
            "roc_auc": read["roc_auc"],
            "average precision of yes": read["average_precision of yes"],
            "log_loss": read["log_loss"],
            "brier": read["brier"],
            "precision of no": no["precision of no"],
            "recall of no": no["recall of no"],
        }
        change = [] if name == "base" else [("vs base", f"{yes['f1 of yes'] - start:+.4f}")]
        assert list(row.items()) == [
            ("main f1 of yes", f"{yes['f1 of yes']:.4f}"),
            *change,
            *((head, f"{value:.4f}") for head, value in measured.items()),
        ]
    assert "Class weights  ← best" in screen
    assert "A bigger model  over the serving budget: $37 a month" in screen
    assert "2 failed: the kernel died" in screen.splitlines()

    prices = [100.0 * i for i in range(20)]
    dataset = _dataset(prices)
    guessed = {"base": _noisy(prices, 1), "1": _noisy(prices, 2)}
    result = _run(*(_scored(dataset, given, "mae") for given in guessed.values()), best=1)
    shown = _scores(_screen(monkeypatch, result, _board(result, dataset, "mae")))
    for name, row in shown.items():
        scores = _of_numbers(prices, guessed[name])
        read = {head.split()[-1]: float(cell.replace(",", "")) for head, cell in row.items()}
        change = [] if name == "base" else ["base"]
        assert list(read) == ["mae", *change, "rmse", "r2", "mse"]
        assert {k: read[k] for k in scores} == pytest.approx(scores, abs=0.05)


def test_main_and_measured_stand_on_one_line_over_the_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    truth = ["no"] * 6 + ["yes"] * 4
    dataset, metric = _dataset(truth), "average_precision of yes"
    chance = [0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 0.55, 0.4, 0.35]
    answers = ["yes" if p > 0.5 else "no" for p in chance]
    result = _run(*(_scored(dataset, answers, metric, chance=chance) for _ in range(2)))

    lines = _screen(monkeypatch, result, _board(result, dataset, metric)).splitlines()

    top = next(i for i, line in enumerate(lines) if line.startswith("Run summary")) + 2
    assert [line.split() for line in lines[top : top + 2]] == [["main", "measured"], ["average"]]


@pytest.mark.parametrize(
    "kind", ["two labels", "wide letters", "three labels", "many labels", "numbers"]
)
def test_no_number_is_lost_at_any_width(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metric, truth, tries = {
        "two labels": ("f1 of not ironic", ["ironic"] * 40 + ["not ironic"] * 45, 2),
        "wide letters": ("f1 of 皮肉ではない", ["皮肉です"] * 40 + ["皮肉ではない"] * 45, 2),
        "three labels": ("f1_macro", ["angry"] * 35 + ["calm"] * 40 + ["unsure"] * 31, 5),
        "many labels": ("f1_macro", [f"topic_{x}" for x in "abcdefghijklm" for _ in range(30)], 1),
        "numbers": ("rmse", [10.0 * i for i in range(60)], 2),
    }[kind]
    dataset, labels, best = _dataset(truth), sorted(set(truth)), str(tries)
    results: list[ExperimentResult] = []
    cells: dict[str, list[str]] = {}
    f1: dict[str, dict[str, float]] = {}
    for i in range(tries + 1):
        name, answers, chance = str(i or "base"), _noisy(truth, i), None
        if kind == "numbers":
            scores = _of_numbers(truth, answers)
        elif len(labels) == 2:
            chance = [(0.6 if a == labels[1] else 0.2) + j / 300 for j, a in enumerate(answers)]
            scores = {
                "accuracy": float(accuracy_score(truth, answers)),
                **_of_label(truth, answers, labels[0]),
                **_of_label(truth, answers, labels[1]),
                **_of_chances(truth, chance, labels[1]),
            }
        else:
            scores, f1[name] = _of_all(truth, answers), _f1(truth, answers)
        results.append(_scored(dataset, answers, metric, chance=chance))
        cells[name] = [f"{v:,.1f}" if v >= 1000 else f"{v:.4f}" for v in scores.values()]
        if i == 0:
            start = scores[metric]
        else:
            cells[name].append(f"{scores[metric] - start:+.4f}")
    titles = ["Twenty four letters here", "A deeper forest, the ids left out", "Class weights"]
    if kind == "wide letters":
        titles[1] = "深い森を試した"
    result = _run(*results, best=tries, titles=[titles[i % 3] for i in range(tries)])
    board = _board(result, dataset, metric)
    folder = tmp_path / "my runs" / "1f68d382716f44d294a751c6c63dde9d"
    folder.mkdir(parents=True)
    board.files = leaderboard.write(board, folder)

    for width in range(40, 201, 10 if kind == "wide letters" else 1):
        screen = _screen(monkeypatch, result, board, width)
        shown = _scores(screen)
        assert list(shown) == list(cells), width
        assert all(sorted(shown[name].values()) == sorted(cells[name]) for name in cells), width
        assert "Twenty four letters here" in screen or width < 60, width
        # Its mark stands whole, beside the title or under it.
        assert "← best" in screen, width
        assert f"every score of every try: {board.files[0]}" in screen.splitlines(), width
        beside = "beside it: leaderboard_by_label.csv" in screen.splitlines()
        assert beside == (kind != "numbers"), width
        said = re.search(r"no room here for (?:try|tries) ([\d, ]+);", " ".join(screen.split()))
        out = said[1].split(", ") if said else []
        assert not {"base", best} & set(out), width
        by_label = _by_label(screen)
        assert len(by_label) == {"three labels": 3, "many labels": 10}.get(kind, 0), width
        for named, row in by_label.items():
            # A narrow screen writes topic_d as to…c_d.
            (label,) = (x for x in labels if (x[:2], x[-1]) == (named[:2], named[-1]))
            assert named == label or width < 41, width
            kept = {name: f"{f1[name][label]:.4f}" for name in f1 if name not in out}
            kept[f"best {best}"] = kept.pop(best)
            change = f"{f1[best][label] - f1['base'][label]:+.4f}"
            assert row == {"records": str(truth.count(label)), **kept, "vs base": change}, width


@pytest.mark.parametrize("scale", [1e5, 1e8, 1e14])
def test_a_large_main_score_is_written_short_only_where_it_has_no_room(
    scale: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = [scale * i for i in range(60)]
    dataset, answers = _dataset(truth), [_noisy(truth, seed) for seed in (1, 2)]
    result = _run(*(_scored(dataset, given, "mse") for given in answers), best=1)
    board = _board(result, dataset, "mse")
    was, now = (_of_numbers(truth, given)["mse"] for given in answers)
    whole = {"base": [f"{was:,.1f}"], "1": [f"{now:,.1f}", f"{now - was:+,.1f}"]}
    short = {"base": [f"{was:.4e}"], "1": [f"{now:.4e}", f"{now - was:+.4e}"]}

    for width in (40, 55, 60, 80, 100, 200):
        screen = _screen(monkeypatch, result, board, width)
        assert "  baseline  " in screen, width
        shown = _scores(screen)
        assert list(shown) == ["base", "1"], width
        # "what was tried", the iter column, the gaps, and the two numbers.
        fits = 14 + 6 + sum(len(cell) + 2 for cell in whole["1"]) <= width
        said = {
            name: [row[head] for head in ("main mse", "vs base") if head in row]
            for name, row in shown.items()
        }
        assert said == (whole if fits else short), width
        others = [v for row in shown.values() for k, v in row.items() if k not in _MAIN]
        assert len(others) == 6, width
        assert not any("e+" in cell or "…" in cell for cell in others), width


@pytest.mark.parametrize("metric", sorted(REGRESSION_METRICS))
@pytest.mark.parametrize("scale", [1.0, 1e5, 1e14])
def test_no_name_of_a_score_takes_the_room_of_the_tries_at_40_columns(
    metric: str, scale: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = [scale * (i + 1) for i in range(60)]
    dataset = _dataset(truth)
    answers = [[v * by for v in truth] for by in (1.5, 1.2)]
    result = _run(*(_scored(dataset, given, metric) for given in answers), best=1)
    board = _board(result, dataset, metric)
    was, now = (row.values[metric] for row in board.rows)
    assert was is not None
    assert now is not None
    whole = {f"{now - was:+.4f}", f"{now - was:+,.1f}", f"{now - was:+.4e}"}
    for width in range(40, 60):
        main = _tables(_screen(monkeypatch, result, board, width))[0]
        assert list(main) == ["base", "1"], width
        assert main["1"]["vs base"] in whole, width


def test_a_score_with_no_room_in_a_table_of_its_own_is_written_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mse of numbers this large has 37 digits."""
    truth = [1e18 * i for i in range(60)]
    dataset, answers = _dataset(truth), [_noisy(truth, seed) for seed in (1, 2)]
    result = _run(*(_scored(dataset, given, "r2") for given in answers), "it broke", best=1)
    board = _board(result, dataset, "r2")
    mse = [_of_numbers(truth, given)["mse"] for given in answers]
    needs = len("iter") + 2 + max(len(f"{score:,.1f}") for score in mse)
    for width, form in ((40, ".4e"), (needs - 1, ".4e"), (needs, ",.1f")):
        shown = _scores(_screen(monkeypatch, result, board, width))
        assert "mse" not in shown.pop("2"), width
        assert [row["mse"] for row in shown.values()] == [format(v, form) for v in mse], width


def test_a_pair_with_no_room_in_a_table_of_its_own_stands_in_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = ("ラベル1・とても長い名前", "ラベル2・とても長い名前")
    truth = [*labels] * 10
    result = _run(*(_scored(_dataset(truth), _noisy(truth, i), "accuracy") for i in (0, 1)), best=1)
    board = _board(result, _dataset(truth), "accuracy")
    for width, together in ((40, False), (41, False), (42, True)):
        tables = _tables(_screen(monkeypatch, result, board, width))
        assert all({"base", "1"} == set(table) for table in tables[:-1]), width
        heads = [[head.split()[0] for head in table["base"]] for table in tables]
        pairs = [names for names in heads if {"precision", "recall"} <= set(names)]
        assert bool(pairs) == together, width


@pytest.mark.parametrize(
    ("no", "yes", "average"),
    [("no", "yes", None), ("no", "yes", "macro"), ("fine", "recall", None)],
    ids=["one label", "macro", "a label with a score's name"],
)
def test_precision_and_recall_of_one_label_stand_in_one_table(
    no: str, yes: str, average: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = [no] * 30 + [yes] * 30
    dataset, metric = _dataset(truth), "f1_macro" if average else f"f1 of {yes}"
    tried = [_scored(dataset, _noisy(truth, seed), metric, average=average) for seed in (0, 1)]
    result = _run(*tried, best=1)
    board = _board(result, dataset, metric)

    for width in range(55, 201, 2):
        for table in _tables(_screen(monkeypatch, result, board, width)):
            heads = {head for row in table.values() for head in row}
            for label in (yes, no):
                assert (f"precision of {label}" in heads) == (f"recall of {label}" in heads), width


@pytest.mark.parametrize(
    ("without", "said"),
    [
        ((), None),
        (
            (2,),
            "try 2 has no roc_auc, average_precision of 1, log_loss, brier: there are no"
            " probabilities for its answers",
        ),
        (
            (1, 2, 4),
            "tries 1, 2 and 4 have no roc_auc, average_precision of 1, log_loss, brier: there are"
            " no probabilities for their answers",
        ),
    ],
)
def test_tries_that_have_no_score_where_others_have_one_are_named_with_the_reason(
    without: tuple[int, ...], said: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fifth try failed: it has a line of its own."""
    truth = [0] * 6 + [1] * 4
    chance = [0.1, 0.2, 0.3, 0.6, 0.7, 0.2, 0.9, 0.8, 0.4, 0.35]
    dataset, metric = _dataset(truth), "f1 of 1"
    each = [
        _scored(dataset, truth, metric, chance=None if n in without else chance) for n in range(5)
    ]
    result = _run(each[0], *each[1:], "it broke", best=1)
    screen = _screen(monkeypatch, result, _board(result, dataset, metric)).splitlines()
    assert [line for line in screen if "are no probabilities" in line] == [said] * bool(said)


@pytest.mark.parametrize(
    ("with_chance", "also", "said"),
    [
        (
            True,
            (),
            "roc_auc, average_precision of 1, log_loss, brier: there are no probabilities for any"
            " try's answers",
        ),
        (
            True,
            ("matthews_corrcoef",),
            "roc_auc, average_precision of 1, log_loss, brier, matthews_corrcoef",
        ),
        (False, ("matthews_corrcoef",), "matthews_corrcoef"),
    ],
    ids=["probabilities", "both", "another score"],
)
def test_a_score_only_the_baseline_has_is_named_not_blank(
    with_chance: bool,
    also: tuple[str, ...],
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    truth = [0] * 6 + [1] * 4
    chance = [0.1, 0.2, 0.3, 0.6, 0.7, 0.2, 0.9, 0.8, 0.4, 0.35]
    dataset, metric = _dataset(truth), "f1 of 1"
    baseline = _scored(
        dataset,
        [int(p > 0.5) for p in chance],
        metric,
        chance=chance if with_chance else None,
        also=also,
    )
    result = _run(baseline, _scored(dataset, truth, metric), best=1)
    board = _board(result, dataset, metric)
    alone = said.partition(":")[0].split(", ")

    screen = _screen(monkeypatch, result, board)
    assert f"only the baseline has {said}" in screen.splitlines()
    both = ["main f1 of 1", "measured f1 of 0", "precision of 1", "recall of 1"]
    both += ["accuracy", "precision of 0", "recall of 0"]
    assert list(_scores(screen)["base"]) == both

    leaderboard.write(board, tmp_path)
    base, tried = _csv(tmp_path / "leaderboard.csv")
    assert baseline.metrics is not None
    for name in alone:
        assert float(base[name]) == baseline.metrics.values[name]
        assert tried[name] == ""

    # Where every try failed, the baseline's scores are the only ones there are.
    lost = _run(baseline, "the kernel died")
    screen = _screen(monkeypatch, lost, _board(lost, dataset, metric))
    assert "only the baseline has" not in screen
    assert len(_scores(screen)["base"]) == len(both + alone)


def test_where_the_main_score_is_about_no_label_the_last_labels_pair_stands_first() -> None:
    truth = [0] * 6 + [1] * 4
    dataset = _dataset(truth)
    result = _run(*(_scored(dataset, given, "accuracy") for given in ([0] * 10, truth)), best=1)
    assert leaderboard.measured(_board(result, dataset, "accuracy"))[0] == [
        "f1 of 0",
        "f1 of 1",
        "precision of 1",
        "recall of 1",
        "precision of 0",
        "recall of 0",
    ]


def test_a_run_that_never_began_leaves_no_files(tmp_path: Path) -> None:
    result = _run(ExperimentResult(experiment_id="e", error="the baseline could not be fitted"))
    result = dataclasses.replace(result, run_id="")
    board = cli_module._leaderboard(
        result, _dataset([0, 1] * 5), "f1 of 1", tmp_path / "run", prompt=False
    )
    assert board.files == []
    assert not (tmp_path / "run").exists()


# ─── the table of labels ─────────────────────────────────────────────────────


def test_a_small_label_shows_its_scores_and_no_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = ["rare"] * 29 + ["some"] * 30 + ["usual"] * 60
    dataset = _dataset(truth)
    before, after = _noisy(truth, 1), _noisy(truth, 2)
    result = _run(*(_scored(dataset, given, "f1_macro") for given in (before, after)), best=1)
    board = _board(result, dataset, "f1_macro")
    was, now = _f1(truth, before), _f1(truth, after)

    screen = _screen(monkeypatch, result, board)

    assert {label: list(row.values()) for label, row in _by_label(screen).items()} == {
        label: [str(truth.count(label)), f"{was[label]:.4f}", f"{now[label]:.4f}", change]
        for label, change in (
            ("rare", "too few"),
            ("some", f"{now['some'] - was['some']:+.4f}"),
            ("usual", f"{now['usual'] - was['usual']:+.4f}"),
        )
    }
    assert "too few: under 30 records, so a difference there is mostly luck" in screen.splitlines()
    leaderboard.write(board, tmp_path)
    marked = [(r["label"], r["too_few"]) for r in _csv(tmp_path / "leaderboard_by_label.csv")]
    assert marked == [("rare", "yes"), ("some", ""), ("usual", "")] * 2


@pytest.mark.parametrize("count", [12, 13])
def test_many_labels_show_the_ten_weakest(count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    labels = [f"intent_{i:02}" for i in range(count)]
    truth = [label for label in labels for _ in range(12)]
    dataset = _dataset(truth)

    def without(unusable: Callable[[int], int]) -> ExperimentResult:
        """A try with ``unusable(i)`` unusable answers among the twelve of label i."""
        answers = [
            UNPARSEABLE if record < unusable(i) else label
            for i, label in enumerate(labels)
            for record in range(12)
        ]
        return _scored(dataset, answers, "f1_macro", prompt=True)

    # The winner is weakest on the last label, the baseline on the first.
    result = _run(without(lambda i: count - 1 - i), without(lambda i: i), best=1)
    board = _board(result, dataset, "f1_macro", prompt=True)
    cut = "the 10 weakest of 13 labels; every label is in leaderboard_by_label.csv"
    weakest = labels[::-1][:10] if count == 13 else labels[::-1]

    screen = _screen(monkeypatch, result, board)
    assert list(_by_label(screen)) == weakest
    assert (cut in screen.splitlines()) == (count == 13)

    best_json = board.saved()
    versions = yaml.safe_load(_prompts_yaml(result, board))["versions"]
    assert [version["version"] for version in versions] == ["v0", "v1"]
    for held in (best_json, best_json["baseline"], *versions):
        assert list(held["by_label"]) == (weakest if count == 13 else labels)
        assert held.get("by_label_shows") == (cut if count == 13 else None)


@pytest.mark.parametrize("winner", [True, False])
@pytest.mark.parametrize("records", [20, 400, 12_345_678])
def test_a_try_is_left_out_of_the_table_of_labels_only_where_it_has_no_room(
    records: int, winner: bool
) -> None:
    scores = {"records": records, "f1": 0.5, **({"too_few": True} if records < 30 else {})}
    rows = [
        leaderboard.Row(name, "a try", by_label={label: dict(scores) for label in ("a", "b", "c")})
        for name in ("base", *map(str, range(1, 9)))
    ]
    rows[5].mark = leaderboard.BEST if winner else ""
    left_out = set()
    for width in range(55, 110):
        part = leaderboard.by_label(leaderboard.Board("f1_macro", rows), width)
        assert part is not None
        out = io.StringIO()
        Console(file=out, width=400).print(part[0])
        rule = next(line for line in out.getvalue().splitlines() if "───" in line)
        said = re.search(r"no room here for (?:try|tries) ([\d, ]+);", part[1])
        left_out.add(said is not None)
        assert len(rule.rstrip()) <= width
        # One more try takes two spaces and a score such as 0.5000.
        assert said is None or len(rule.rstrip()) + 8 > width, width
    assert left_out == {True, False}


def test_a_row_that_lacks_some_of_the_weakest_labels_says_so(tmp_path: Path) -> None:
    """The weakest are those of the whole holdout, and the loop scored a part that holds
    three of the fourteen labels."""
    labels = [f"intent_{i:02}" for i in range(14)]
    truth = labels[:3] * 4 + [label for label in labels for _ in range(2)]
    full = _dataset(truth)
    part = with_smaller_holdout(full, 12)
    # Wrong once on each label but the last four.
    answers = truth[:12] + [
        UNPARSEABLE if i % 2 and i // 2 < 10 else label for i, label in enumerate(truth[12:])
    ]
    result = _run(*(_scored(part, truth[:12], "f1_macro", prompt=True) for _ in range(2)), best=1)
    board = _board(result, part, "f1_macro", prompt=True)
    whole = _scored(full, answers, "f1_macro", prompt=True)

    saved = cli_module._whole_holdout_scores(whole, full, board, tmp_path)

    every = "weakest of 14 labels; every label is in leaderboard_by_label.csv"
    assert sorted(saved["by_label"]) == labels[:10]
    assert saved["by_label_shows"] == f"the 10 {every}"
    for held in yaml.safe_load(_prompts_yaml(result, board))["versions"]:
        assert sorted(held["by_label"]) == labels[:3]
        assert held["by_label_shows"] == f"3 of the 10 {every}"


@pytest.mark.parametrize(
    ("long", "in_the_head", "in_the_table"),
    [
        (
            "asks where the refund of a cancelled order is",
            "asks where th…",
            "asks where the refund of a…",
        ),
        # Each of these letters takes two columns.
        ("キャンセルした注文の返金はどこか", "キャンセルし…", "キャンセルした注文の返金は…"),
    ],
    ids=["words", "wide letters"],
)
def test_a_long_label_is_shortened_on_the_screen_and_whole_in_the_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    long: str,
    in_the_head: str,
    in_the_table: str,
) -> None:
    for truth, metric in (
        (["a greeting", long] * 10, f"f1 of {long}"),
        (["a greeting", long, "thanks"] * 10, "f1_macro"),
    ):
        dataset = _dataset(truth)
        result = _run(*(_scored(dataset, _noisy(truth, seed), metric) for seed in (0, 1)), best=1)
        board = _board(result, dataset, metric)
        screen = _screen(monkeypatch, result, board)
        leaderboard.write(board, tmp_path)
        assert {row["label"] for row in _csv(tmp_path / "leaderboard_by_label.csv")} == set(truth)
        if metric == "f1_macro":
            assert in_the_table in _by_label(screen)
        else:
            assert f"main f1 of {in_the_head}" in _scores(screen)["base"]
            assert metric in _csv(tmp_path / "leaderboard.csv")[0]


@pytest.mark.parametrize(
    ("labels", "in_the_heads", "in_the_table"),
    [
        (
            ("requires human review", "requires human call"),
            ("requ…review", "requ…call"),
            ("requires human review", "requires human call"),
        ),
        # Told apart by their first letters, so they keep them.
        (
            ("customer very satisfied", "customer not satisfied"),
            ("customer very…", "customer not…"),
            ("customer very satisfied", "customer not satisfied"),
        ),
        (
            ("Clothing, Shoes & Jewelry > Men", "Clothing, Shoes & Jewelry > Women"),
            ("Clot…Men", "Clot…Women"),
            ("Clothing,…Men", "Clothing,…Women"),
        ),
        (("yes", "yes "), ("'yes'", "'yes·'"), ("'yes'", "'yes·'")),
        (("a  b", "a b"), ("'a··b'", "'a·b'"), ("'a··b'", "'a·b'")),
        ((" ", "yes"), ("'·'", "yes"), ("'·'", "yes")),
    ],
    ids=["same start", "told apart", "shop", "a space at the end", "two spaces", "only a space"],
)
def test_two_labels_never_read_the_same_on_the_screen(
    labels: tuple[str, str],
    in_the_heads: tuple[str, str],
    in_the_table: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metric = f"f1 of {labels[0]}"
    truth = [*labels] * 10
    result = _run(*(_scored(_dataset(truth), _noisy(truth, i), metric) for i in (0, 1)), best=1)
    shown = _scores(_screen(monkeypatch, result, _board(result, _dataset(truth), metric)))
    for name, seed in (("base", 0), ("1", 1)):
        f1 = _f1(truth, _noisy(truth, seed))
        heads = (f"main f1 of {in_the_heads[0]}", f"measured f1 of {in_the_heads[1]}")
        assert [shown[name][head] for head in heads] == [f"{f1[label]:.4f}" for label in labels]

    truth = [*labels, "thanks"] * 10
    result = _run(*(_scored(_dataset(truth), _noisy(truth, i), "f1_macro") for i in (0, 1)))
    board = _board(result, _dataset(truth), "f1_macro")
    narrow = _by_label(_screen(monkeypatch, result, board, 40))
    assert [row["records"] for row in narrow.values()] == ["10"] * 3
    for width in (30, 40):
        found = leaderboard.by_label(board, width)
        assert found is not None
        assert len({str(name) for name in found[0].columns[0].cells}) == 3, width
    rows = _by_label(_screen(monkeypatch, result, board))
    f1 = _f1(truth, _noisy(truth, 0))
    assert {name: row["base"] for name, row in rows.items()} == {
        name: f"{f1[label]:.4f}"
        for name, label in zip((*in_the_table, "thanks"), (*labels, "thanks"), strict=True)
    }


@pytest.mark.parametrize(
    ("unlisted", "label", "in_the_head", "in_the_table"),
    [
        ("Shoes", "Shoes ", "'Shoes·'", "'Shoes·'"),
        # A name cut short still ends in the space.
        ("customer service", "customer service ", "'cus…service·'", "'customer·service·'"),
        # One that only starts the same is no twin, so the first words stay.
        ("customer very unhappy", "customer very happy", "customer very…", "customer very happy"),
    ],
    ids=["short", "cut in the head", "the same start"],
)
def test_a_label_whose_twin_is_not_listed_is_still_told_from_it(
    unlisted: str,
    label: str,
    in_the_head: str,
    in_the_table: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the ten weakest of thirteen are listed: 'Shoes ' is one of them and 'Shoes' is
    not. And a main score about 'Shoes ' has no column about 'Shoes' beside it."""
    truth = [*(f"kind {i:02}" for i in range(11)), unlisted, label] * 4
    said = [v if v == unlisted or i % 3 else "kind 00" for i, v in enumerate(truth)]
    for metric, head in (("f1_macro", None), (f"f1 of {label}", in_the_head)):
        result = _run(*(_scored(_dataset(truth), said, metric) for _ in range(2)))
        screen = _screen(monkeypatch, result, _board(result, _dataset(truth), metric))
        assert [name for name in _by_label(screen) if "kind" not in name] == [in_the_table]
        assert head is None or any(head in name for name in _scores(screen)["base"])


def test_labels_with_twins_off_the_table_still_differ_from_each_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ten weakest all end in a space, and no short name shows that and the middle too."""
    kinds = ("Men", "Women", "Boys", "Girls", "Baby", "Work", "Travel", "Party", "Sports", "Rain")
    paths = [f"Clothing, Shoes & Jewelry > {kind} > Shoes > Sneakers" for kind in (*kinds, "Home")]
    padded = [f"{path} " for path in paths]
    truth = [*paths, *padded] * 4
    turned = dict(zip(padded, [*padded[1:], padded[0]], strict=True))
    said = [turned.get(v, v) if i < len(truth) / 4 else v for i, v in enumerate(truth)]
    result = _run(*(_scored(_dataset(truth), said, "f1_macro") for _ in range(2)))

    screen = _screen(monkeypatch, result, _board(result, _dataset(truth), "f1_macro"))

    assert len(_by_label(screen)) == 10


@pytest.mark.parametrize(
    ("whole", "short"),
    [
        ("Clothing, Shoes & Jewelry > {} > {}", "Clothing,…{} > {}"),
        # What tells two of them apart is what makes one read as a third.
        ("Request for a {} from the web shop: {} parcel", "Request for a {:.3}…{} parc…"),
        # No word stands alone, so a name goes on from any letter.
        ("order/{}/2024-03-11/warehouse-7/{}", "order/{:.3}…1/warehouse-7/{}"),
    ],
    ids=["shop", "request", "path"],
)
def test_labels_made_of_two_parts_each_show_both(
    whole: str, short: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts = [(what, how) for what in ("refund", "return") for how in ("late", "lost")]
    labels = [whole.format(*part) for part in parts]
    truth = labels * 6
    result = _run(*(_scored(_dataset(truth), _noisy(truth, i), "f1_macro") for i in (0, 1)))
    rows = _by_label(_screen(monkeypatch, result, _board(result, _dataset(truth), "f1_macro")))
    f1 = _f1(truth, _noisy(truth, 0))
    assert {name: row["base"] for name, row in rows.items()} == {
        short.format(*part): f"{f1[label]:.4f}" for part, label in zip(parts, labels, strict=True)
    }


def test_a_run_nothing_won_shows_no_change(monkeypatch: pytest.MonkeyPatch) -> None:
    truth = ["calm"] * 30 + ["cross"] * 30 + ["sad"] * 5
    dataset = _dataset(truth)
    tries = (_scored(dataset, _noisy(truth, seed), "f1_macro") for seed in (1, 2))
    result = _run(_scored(dataset, truth, "f1_macro"), *tries)
    board = _board(result, dataset, "f1_macro")

    screen = _screen(monkeypatch, result, board)

    by_label = _by_label(screen)
    assert sorted(by_label) == ["calm", "cross", "sad"]
    assert all(list(row) == ["records", "base", "1", "2"] for row in by_label.values())
    assert "best" not in screen
    assert "no candidate beat the baseline." in screen.splitlines()
    assert board.saved() == {}


# ─── whose answers are counted, and whose may be seen ────────────────────────


@pytest.mark.parametrize("rows", [12, 2], ids=["every row", "a loop of two rows"])
def test_free_text_writes_no_holdout_answer(
    rows: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = [f"the zebra crossed at {i}" for i in range(12)]
    whole = _dataset(truth, train=[f"reply number {i}" for i in range(40)])
    dataset = with_smaller_holdout(whole, rows)
    base = _scored(dataset, ["no idea"] * rows, "f1_macro", prompt=True)
    right_once = _scored(dataset, truth[:1] + ["no idea"] * (rows - 1), "f1_macro", prompt=True)
    result = _run(base, right_once, best=1)
    board = _board(result, dataset, "f1_macro", prompt=True)

    board.files = leaderboard.write(board, tmp_path)
    (tmp_path / "best.json").write_text(json.dumps(board.saved()), encoding="utf-8")
    (tmp_path / "prompts.yaml").write_text(_prompts_yaml(result, board), encoding="utf-8")
    screen = _screen(monkeypatch, result, board)

    line = "y reads as free text, so no label is scored"
    assert line in screen.splitlines()
    files = {file.name: file.read_text(encoding="utf-8") for file in tmp_path.iterdir()}
    assert sorted(files) == ["best.json", "leaderboard.csv", "prompts.yaml"]
    assert [name for name, text in {**files, "screen": screen}.items() if "zebra" in text] == []


@pytest.mark.parametrize("prompt", [False, True])
def test_the_f1s_of_the_labels_average_to_the_main_score(prompt: bool) -> None:
    """Also where a try answers a label that only the training rows hold."""
    truth = ["a", "b", "c"] * 20
    dataset = _dataset(truth, train=[*truth, "legal", "other"])
    one, two = ["legal", *truth[1:]], ["legal", "other", *truth[2:]]
    result = _run(
        *(_scored(dataset, said, "f1_macro", prompt=prompt) for said in (truth, one, two))
    )

    for row in _board(result, dataset, "f1_macro", prompt=prompt).rows:
        f1s = [scores["f1"] for scores in row.by_label.values()]
        assert len(f1s) == 3
        assert row.values["f1_macro"] == pytest.approx(sum(f1s) / 3)


def test_a_record_with_no_reply_counts_in_no_label(monkeypatch: pytest.MonkeyPatch) -> None:
    truth = ["ironic"] * 5 + ["not ironic"] * 5
    answers = ["ironic", "ironic", NO_REPLY, UNPARSEABLE, "not ironic"]
    answers += ["not ironic", "not ironic", "not ironic", "ironic", NO_REPLY]
    dataset, metric = _dataset(truth), "f1 of ironic"
    scored = _scored(dataset, answers, metric, prompt=True)

    board = _board(_run(scored), dataset, metric, prompt=True)
    (row,) = board.rows

    # The holdout has ten rows, whatever a provider left unanswered.
    assert "Run summary, 10 holdout rows." in _screen(monkeypatch, _run(scored), board)
    assert row.records == 8
    ironic, other = row.by_label["ironic"], row.by_label["not ironic"]
    assert [ironic[k] for k in ("records", "said", "found")] == [4, 3, 2]
    assert [other[k] for k in ("records", "said", "found")] == [4, 4, 3]
    # 2 of 3 said and 2 of 4 there; 3 of 4 and 3 of 4.
    assert [ironic[k] for k in ("precision", "recall", "f1")] == pytest.approx(
        [2 / 3, 2 / 4, 4 / 7]
    )
    assert [other[k] for k in ("precision", "recall", "f1")] == pytest.approx([3 / 4, 3 / 4, 3 / 4])
    assert row.values[metric] == pytest.approx(ironic["f1"])


@pytest.mark.parametrize("lost", ["base", "1"])
def test_a_label_one_pass_got_no_reply_for_keeps_its_row_and_every_score_its_name(
    lost: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three labels, and the provider answered none of a label's records in the baseline's
    pass or in the winner's: two labels are left in it."""
    truth = ["angry"] * 6 + ["glad"] * 2 + ["sad"] * 6
    dataset = _dataset(truth)
    answers = {name: _noisy(truth, seed) for seed, name in enumerate(("base", "1", "2"))}
    answers[lost] = [
        NO_REPLY if label == "glad" else answer
        for label, answer in zip(truth, answers[lost], strict=True)
    ]
    result = _run(
        *(_scored(dataset, given, "f1_macro", prompt=True) for given in answers.values()), best=1
    )
    board = _board(result, dataset, "f1_macro", prompt=True)
    screen = _screen(monkeypatch, result, board)

    names = ["f1_macro", "precision_macro", "recall_macro", "accuracy"]
    assert [sorted(row.values) for row in board.rows] == [sorted(names)] * 3
    shown = _scores(screen)
    assert [len(row) for row in shown.values()] == [4, 5, 5]
    assert "only the baseline has" not in screen
    by_label = _by_label(screen)
    assert sorted(by_label) == ["angry", "glad", "sad"]
    heads = {"base": "base", "1": "best 1", "2": "2"}
    assert [name for name, head in heads.items() if head not in by_label["glad"]] == [lost]
    leaderboard.write(board, tmp_path)
    rows = _csv(tmp_path / "leaderboard_by_label.csv")
    assert {r["iter"] for r in rows if r["label"] == "glad"} == {*heads} - {lost}


def test_the_weakest_labels_are_counted_from_every_row_not_the_winners_alone() -> None:
    """The provider left out every record of a fourteenth label in the winner's pass."""
    labels = [f"intent_{i:02}" for i in range(14)]
    truth = labels * 3
    dataset = _dataset(truth)
    base = [UNPARSEABLE if label == labels[0] else label for label in truth]
    winner = [NO_REPLY if label == labels[0] else label for label in truth]
    result = _run(*(_scored(dataset, a, "f1_macro", prompt=True) for a in (base, winner)), best=1)
    board = _board(result, dataset, "f1_macro", prompt=True)

    every = "weakest of 14 labels; every label is in leaderboard_by_label.csv"
    saved = board.saved()
    assert saved["by_label_shows"] == f"9 of the 10 {every}"
    assert saved["baseline"]["by_label_shows"] == f"the 10 {every}"
    assert labels[0] in saved["baseline"]["by_label"]
    assert labels[0] not in saved["by_label"]


@pytest.mark.parametrize(
    "kept",
    [
        None,
        "",
        "null",
        "not json",
        '["yes", "no"',
        '["yes", "no"]',
        json.dumps(dict.fromkeys(map(str, range(10)), "yes")),
    ],
    ids=["none", "empty", "null", "not json", "cut off", "too short", "not a list"],
)
def test_answers_that_cannot_be_read_give_a_row_without_label_scores(
    kept: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = ["no"] * 6 + ["yes"] * 4
    dataset, metric = _dataset(truth), "f1 of yes"
    base, one = (_scored(dataset, _noisy(truth, seed), metric) for seed in (1, 2))
    del one.artifacts[codegen.ANSWERS_JSON]
    if kept is not None:
        one.artifacts[codegen.ANSWERS_JSON] = kept
    assert one.metrics is not None

    result = _run(base, one, best=1)
    board = _board(result, dataset, metric)

    assert board.no_labels == ""
    assert board.rows[1].by_label == {}
    assert board.rows[1].values == one.metrics.values
    assert sorted(board.rows[0].by_label) == ["no", "yes"]
    shown = _scores(_screen(monkeypatch, result, board))["1"]
    assert shown["main f1 of yes"] == f"{one.metrics.values[metric]:.4f}"
    leaderboard.write(board, tmp_path)
    assert [r["iter"] for r in _csv(tmp_path / "leaderboard.csv")] == ["base", "1"]
    assert {r["iter"] for r in _csv(tmp_path / "leaderboard_by_label.csv")} == {"base"}


def test_a_winner_whose_answers_cannot_be_read_leaves_the_other_rows_their_labels() -> None:
    labels = [f"intent_{i:02}" for i in range(13)]
    truth = labels * 3
    dataset = _dataset(truth)
    base, winner, other = (_scored(dataset, _noisy(truth, seed), "f1_macro") for seed in range(3))
    result = _run(base, winner, other, best=1)
    winner.artifacts[codegen.ANSWERS_JSON] = "not json"

    board = _board(result, dataset, "f1_macro")

    def weakest(seed: int) -> list[str]:
        f1 = _f1(truth, _noisy(truth, seed))
        return sorted(f1, key=f1.__getitem__)[:10]

    saved = board.saved()
    assert set(saved) == {"records", "metrics", "baseline"}
    assert list(saved["baseline"]["by_label"]) == weakest(0)

    base.artifacts[codegen.ANSWERS_JSON] = "not json"
    board = _board(result, dataset, "f1_macro")
    assert "by_label" not in board.saved()["baseline"]
    assert list(board.saved_row(board.rows[2])["by_label"]) == weakest(2)


# ─── names as typed, and the files ───────────────────────────────────────────


def _full_screen_title(title: str) -> str:
    release = threading.Event()

    async def shown() -> str:
        app = IterateTUI(release.wait, RunController(), title=title)
        async with app.run_test() as pilot:
            await pilot.pause()
            line = str(app.query_one("#status", Static).render())
            release.set()
        return line

    return asyncio.run(shown())


def test_titles_and_labels_in_brackets_print_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.csv"
    pd.DataFrame({"x": range(60), "tone": ["[/id]", "[pos]"] * 30}).to_csv(data, index=False)
    dataset, metric = load_csv(data, target="tone"), "f1 of [/id]"
    truth = dataset.test_target.tolist()
    result = _run(
        _scored(dataset, ["[pos]"] * 6 + truth[6:], metric),
        _scored(dataset, truth, metric),
        "no column [/such]",
        best=1,
        titles=["[/id]", "[bold]x"],
    )
    _stub_run_orchestrator(monkeypatch)
    monkeypatch.setattr(Orchestrator, "run", lambda self: result)
    monkeypatch.setattr(cli_module.console, "_width", 1000)
    typed = ["run", "--data", str(data), "--target", "tone", "--metric", metric, "--spec"]
    typed += ["--notebooks", "none", "--memory", str(tmp_path / "m.db")]

    ran = CliRunner().invoke(cli_module.app, typed)

    assert ran.exit_code == 0, ran.output
    lines = ran.output.splitlines()
    assert "main        f1 of tone = [/id], as you asked." in lines
    assert {"tone = [/id]", "tone = [pos]"} <= {line.partition("   ")[0] for line in lines}
    assert any("target='tone', metric=f1 of [/id], mode=spec" in line for line in lines)
    assert "Run summary, 12 holdout rows. main: f1 of [/id], higher is better" in lines
    assert "[/id]  ← best" in ran.output
    assert "[bold]x" in ran.output
    assert "2 failed: no column [/such]" in lines
    assert "main f1 of [/id]" in _scores(ran.output)["1"]
    assert "best: [/id] (f1 of [/id] = 1.0000," in ran.output

    truth = ["[/id]", "[bold]", "plain"] * 4
    dataset = _dataset(truth)
    result = _run(*(_scored(dataset, _noisy(truth, seed), "f1_macro") for seed in (1, 2)), best=1)
    screen = _screen(monkeypatch, result, _board(result, dataset, "f1_macro"))
    assert sorted(_by_label(screen)) == ["[/id]", "[bold]", "plain"]

    title = "iterate · target=tone · f1 of [/id] · [bold]x"
    assert _full_screen_title(title) == title


def test_the_csv_files_hold_every_label_of_every_try(tmp_path: Path) -> None:
    labels = [f"intent_{i:02}" for i in range(15)]
    truth = labels * 8
    dataset = _dataset(truth)
    answers = {name: _noisy(truth, seed) for seed, name in enumerate(("base", "1", "3"))}
    base, one, three = (_scored(dataset, given, "f1_macro") for given in answers.values())
    result = _run(base, one, "no column 'id'", three, best=3)

    files = leaderboard.write(_board(result, dataset, "f1_macro"), tmp_path)

    assert files == [tmp_path / "leaderboard.csv", tmp_path / "leaderboard_by_label.csv"]
    scores, by_label = map(_csv, files)
    measured = ["f1_macro", "precision_macro", "recall_macro", "accuracy"]
    assert list(scores[0]) == ["iter", "tried", "mark", "records", *measured, "error"]
    assert [(r["iter"], r["mark"], r["records"], r["error"]) for r in scores] == [
        ("base", "", "120", ""),
        ("1", "", "120", ""),
        ("2", "", "", "no column 'id'"),
        ("3", "best", "120", ""),
    ]
    for row in scores:
        if row["iter"] in answers:
            expected = _of_all(truth, answers[row["iter"]])
            assert {k: float(row[k]) for k in measured} == pytest.approx(expected, abs=1e-12)

    assert [(r["iter"], r["label"]) for r in by_label] == [
        (name, label) for name in answers for label in labels
    ]
    for row in by_label:
        given, label = answers[row["iter"]], row["label"]
        found = sum(a == t == label for a, t in zip(given, truth, strict=True))
        assert [row["records"], row["said"], row["found"], row["too_few"]] == [
            *("8", str(given.count(label)), str(found), "yes")
        ]
        expected = _of_label(truth, given, label)
        assert {f"{k} of {label}": float(row[k]) for k in _SKLEARN} == pytest.approx(expected)


@pytest.mark.parametrize("rows", [8, 10])
def test_the_whole_holdouts_scores_are_the_rows_of_final(rows: int, tmp_path: Path) -> None:
    """Of the three labels, the first eight records hold two and the first ten hold all."""
    truth = ["angry", "calm"] * 4 + ["unsure"] * 4
    answers = {name: _noisy(truth, seed) for seed, name in enumerate(("base", "1"))}
    full = _dataset(truth)
    part = with_smaller_holdout(full, rows)
    result = _run(
        *(_scored(part, given[:rows], "f1_macro", prompt=True) for given in answers.values()),
        best=1,
    )
    board = _board(result, part, "f1_macro", prompt=True)
    whole = _scored(full, answers["1"], "f1_macro", prompt=True)

    saved = cli_module._whole_holdout_scores(whole, full, board, tmp_path)

    expected = _of_all(truth, answers["1"])
    base, tried, final = _csv(tmp_path / "leaderboard.csv")
    assert [r["iter"] for r in (base, tried, final)] == ["base", "1", "final"]
    assert [r["records"] for r in (base, tried, final)] == [str(rows), str(rows), "12"]
    assert {k: float(final[k]) for k in expected} == pytest.approx(expected)
    assert saved["metrics"] == {k: round(v, 4) for k, v in expected.items()}
    if rows == 8:
        assert float(tried["precision of calm"]) == pytest.approx(
            _of_label(truth[:8], answers["1"][:8], "calm")["precision of calm"]
        )
        assert (tried["precision_macro"], final["precision of calm"]) == ("", "")

    f1 = _f1(truth, answers["1"])
    of_final = [r for r in _csv(tmp_path / "leaderboard_by_label.csv") if r["iter"] == "final"]
    assert {r["label"]: float(r["f1"]) for r in of_final} == pytest.approx(f1)
    assert list(saved["by_label"]) == ["angry", "calm", "unsure"]


@pytest.mark.parametrize(
    ("truth", "metric", "said"),
    [
        ([0, 1] * 6, "f1 of 1", "main: f1 of 1 (Churn = 1), higher is better"),
        ([False, True] * 6, "f1 of False", "main: f1 of False (Churn = False), higher is better"),
        (["no", "yes"] * 6, "f1 of yes", "main: f1 of yes, higher is better"),
        ([0.5 * i for i in range(12)], "rmse", "main: rmse, lower is better"),
    ],
    ids=["a number", "true or false", "a word", "no label"],
)
def test_the_first_line_says_what_a_bare_label_is(
    truth: list[Any], metric: str, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(truth, target="Churn")
    result = _run(_scored(dataset, truth, metric))
    screen = _screen(monkeypatch, result, _board(result, dataset, metric))
    assert f"Run summary, 12 holdout rows. {said}" in screen.splitlines()


# ─── how the run judged its tries ────────────────────────────────────────────


def _judged(result: RunResult, dataset: TabularDataset, evals: Evals) -> Judge:
    """The judge of a finished run, each try of it held to the bars as the loop does it."""
    judge = judged(evals, Look(dataset), result.baseline)
    for tried in result.history:
        judge.stamp(tried)
    return judge


@pytest.mark.parametrize(
    ("labels", "metric", "bars", "held"),
    [
        pytest.param(2, "f1 of yes", [Bar("yes")], ["yes"], id="a bar"),
        pytest.param(2, "f1 of yes", [Bar("yes"), Bar("no")], ["yes", "no"], id="two bars"),
        pytest.param(3, "f1_macro", [Bar("no")], ["no"], id="one of three labels"),
        pytest.param(2, "f1 of yes", [], [], id="no bar"),
        pytest.param(2, "recall of yes", [Bar("yes")], [], id="the main score"),
        pytest.param(2, "f1 of yes", [Bar("yes", "x > 9")], [], id="a bar in a group"),
    ],
)
def test_important_stands_between_main_and_measured(
    labels: int,
    metric: str,
    bars: list[Bar],
    held: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    truth = ["no", "yes", "unsure"][:labels] * 40
    dataset = _dataset(truth)
    answers = {name: _noisy(truth, seed) for seed, name in enumerate(("base", "1", "2"))}
    result = _run(*(_scored(dataset, said, metric) for said in answers.values()), best=1)
    judge = _judged(result, dataset, Evals(metric, tuple(bars)))

    board = cli_module._leaderboard(result, dataset, metric, tmp_path, prompt=False, judge=judge)

    shown = _scores(_screen(monkeypatch, result, board))
    written = {row["iter"]: row for row in _csv(tmp_path / "leaderboard.csv")}
    for name, said in answers.items():
        recalls = {f"recall of {x}": _of_label(truth, said, x)[f"recall of {x}"] for x in held}
        cells = [(head, f"{recall:.4f}") for head, recall in recalls.items()]
        if cells:
            cells[0] = (f"important {cells[0][0]}", cells[0][1])
        head, *rest = [cell for cell in shown[name].items() if cell[0] != "vs base"]
        assert head[0] == f"main {metric}"
        assert rest[: len(held)] == cells
        assert rest[len(held)][0].startswith("measured ")
        after = " ".join(head for head, _ in rest[len(held) :])
        assert "important" not in after
        assert not any(recall in after for recall in recalls)
        assert {x: float(written[name][x]) for x in recalls} == pytest.approx(recalls)


@pytest.mark.parametrize(
    ("first", "words"),
    [
        ("leaderboard.csv", "every score of every try"),
        ("leaderboard_by_group.csv", "how each try did on the groups"),
        ("evals.json", "how every try was judged"),
    ],
)
def test_the_files_line_says_what_its_first_file_holds(
    tmp_path: Path, first: str, words: str
) -> None:
    """A file that could not be written is not in the list."""
    dataset = _dataset(["yes", "no"] * 20)
    board = _board(_run(_scored(dataset, ["yes", "no"] * 20, "accuracy")), dataset, "accuracy")
    board.files = [tmp_path / first, tmp_path / "last.csv"]
    assert str(leaderboard.render(board, 100)[-1]) == (
        f"{words}: {tmp_path / first}\nbeside it: last.csv"
    )


def test_a_thrown_out_try_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset, metric = churn(), "f1 of 1"
    truth = dataset.test_target
    monthly = (dataset.test_features["Contract"] == "Month-to-month").to_numpy()
    base = moved(truth, truth, "1", lost=183)
    base = moved(base, truth, "0", lost=106, where=monthly)
    fewer = moved(base, truth, "1", lost=20)
    both = moved(fewer, truth, "0", lost=114, where=monthly)
    result = _run(
        *(_scored(dataset, said, metric) for said in (base, fewer, moved(base, truth, "1", won=9))),
        _scored(dataset, both, metric),
        best=2,
        titles=["Fewer trees, each of them a deep one", "Class weights", "A bigger model"],
    )
    group = 'Contract == "Month-to-month"', "0", "Contract is Month-to-month"
    bars = (Bar("1"), Bar("0", group[0], by="you", words=group[2]))
    judge = _judged(result, dataset, Evals(metric, bars, (Group(*group),)))

    board = cli_module._leaderboard(result, dataset, metric, tmp_path, prompt=False, judge=judge)

    why = "finds 171 of the 374 with Churn = 1, the base 191"
    more = (
        f"{why}; finds 224 of the 444 with Churn = 0 where Contract is Month-to-month, the base 338"
    )
    screen = _screen(monkeypatch, result, board)
    assert [line for line in screen.splitlines() if " thrown out: " in line] == [
        f"1 thrown out: {why}",
        f"3 thrown out: {more}",
    ]
    assert "Fewer trees, each of them a deep one  thrown out " in screen
    assert "A bigger model  thrown out " in screen
    assert "Class weights  ← best " in screen
    narrow = _screen(monkeypatch, result, board, width=80).splitlines()
    second = next(i for i, line in enumerate(narrow) if "Class weights" in line)
    assert narrow[second - 1].strip() == "thrown out"
    files = [
        "leaderboard.csv",
        "leaderboard_by_label.csv",
        "leaderboard_by_group.csv",
        "evals.json",
    ]
    assert board.files == [tmp_path / name for name in files]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(files)
    assert f"beside it: {files[1]}, {files[2]} and {files[3]}" in screen.splitlines()
    scores = _csv(tmp_path / files[0])
    assert [(row["iter"], row["mark"], row["error"]) for row in scores] == [
        ("base", "", ""),
        ("1", f"thrown out: {why}", ""),
        ("2", "best", ""),
        ("3", f"thrown out: {more}", ""),
    ]


def test_a_try_that_handed_in_earlier_answers_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its row has the score of the best, and reads as if its own idea had come as far."""
    truth, metric = ["no", "yes"] * 40, "f1 of yes"
    dataset = _dataset(truth)
    answers = (_noisy(truth, 1), truth, truth)
    result = _run(
        *(_scored(dataset, said, metric) for said in answers),
        best=1,
        titles=["More trees", "A blend"],
    )
    result.history[1].candidate.changes["duplicate_submission"] = True

    board = cli_module._leaderboard(result, dataset, metric, tmp_path, prompt=False)

    assert "A blend  an earlier try's answers again " in _screen(monkeypatch, result, board)
    marks = [row["mark"] for row in _csv(tmp_path / "leaderboard.csv")]
    assert marks == ["", "best", "an earlier try's answers again"]


@pytest.mark.parametrize("kind", ["a table", "a table with no judge", "a prompt"])
def test_a_leak_says_it_was_not_kept(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth, metric, prompt = ["no", "yes"] * 40, "f1 of yes", kind == "a prompt"
    dataset = _dataset(truth)
    answers = (_noisy(truth, 1), truth, _noisy(truth, 2), _noisy(truth, 3))
    result = _run(
        *(_scored(dataset, said, metric, prompt=prompt) for said in answers),
        best=3,
        titles=["More trees", "Fewer trees", "Class weights"],
    )
    critic.stamp(result.history[0], critic.Verdict(leak=True, reason="a column holds the answer"))
    critic.stamp(result.history[1], critic.Verdict(mirage=True, reason="a large gain"))
    judge = _judged(result, dataset, Evals(metric)) if kind == "a table" else None

    board = cli_module._leaderboard(result, dataset, metric, tmp_path, prompt=prompt, judge=judge)

    screen = _screen(monkeypatch, result, board)
    assert "More trees  not kept: the Critic found a leak " in screen
    assert screen.count("not kept") == 1
    assert [row["mark"] for row in _csv(tmp_path / "leaderboard.csv")] == [
        "",
        "not kept: the Critic found a leak",
        "",
        "best",
    ]
