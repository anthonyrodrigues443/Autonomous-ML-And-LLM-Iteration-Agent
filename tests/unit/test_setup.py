"""Tests for resolving a run's metric and starting model.

The property that matters: the agent can only ever UPGRADE the deterministic
default. Every failure path — an unknown name, the wrong task, a dead network, a
model that will not answer — lands on exactly what v0.3 would have run. Removing an
input must not add a way for a run to fail to start.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.adapters.data.tabular import DEFAULT_SEED, dataset_from_frames, load_csv
from iterate.core.researcher import Setup
from iterate.core.scoring import ONE_LABEL
from iterate.core.setup import (
    check_average,
    check_label,
    default_setup,
    refuse_labels,
    resolve,
    target_task,
    validate,
    whose_number,
    with_label,
)
from tests.unit.evals_fixtures import with_no_evals
from tests.unit.image_fixtures import png

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset


def _dataset(values: list[object], tmp_path: Path, name: str = "y"):  # type: ignore[no-untyped-def]
    frame = pd.DataFrame(
        {"a": range(len(values)), "b": [i % 7 for i in range(len(values))], name: values}
    )
    path = tmp_path / f"{name}.csv"
    frame.to_csv(path, index=False)
    return load_csv(path, target=name)


def _binary(tmp_path: Path):  # type: ignore[no-untyped-def]
    return _dataset([0, 1] * 30, tmp_path)


def _regression(tmp_path: Path):  # type: ignore[no-untyped-def]
    return _dataset([i * 1.7 for i in range(60)], tmp_path)


# ─── the deterministic floor ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("values", "task", "metric"),
    [
        ([0, 1] * 30, "classification", "f1"),
        (["yes", "no"] * 30, "classification", "f1"),
        ([0, 1, 2] * 20, "classification", "f1_macro"),
        ([i * 1.7 for i in range(60)], "regression", "rmse"),
    ],
)
def test_the_default_matches_what_v03_would_have_run(
    values: list[object], task: str, metric: str, tmp_path: Path
) -> None:
    ds = _dataset(values, tmp_path)
    assert target_task(ds) == task
    assert default_setup(ds).metric == metric


def test_task_agrees_with_the_split_the_loader_actually_made(tmp_path: Path) -> None:
    """One definition of "is this classification", shared with the loader. Two would
    eventually disagree, and a metric chosen for a task the data was never split for
    is a run that cannot be scored. A float target with few distinct values is the
    case where a second heuristic would most plausibly have diverged."""
    from iterate.adapters.data.tabular import looks_like_classification

    for values in ([0, 1] * 30, ["a", "b"] * 30, [0.0, 1.0] * 30, [i * 1.7 for i in range(60)]):
        ds = _dataset(values, tmp_path)
        expected = "classification" if looks_like_classification(ds.train_target) else "regression"
        assert target_task(ds) == expected


# ─── explicit always wins ────────────────────────────────────────────────────


def test_an_explicit_metric_is_used_as_given(tmp_path: Path) -> None:
    got = resolve(_binary(tmp_path), explicit="roc_auc")
    assert got.metric == "roc_auc"
    assert not got.chosen_by_agent
    assert got.render() == ""  # nothing to announce; the user chose it


def test_an_explicit_metric_beats_a_proposal(tmp_path: Path) -> None:
    got = resolve(
        _binary(tmp_path), explicit="f1", proposed=Setup(metric="average_precision", why="w")
    )
    assert got.metric == "f1"


# ─── the agent path ──────────────────────────────────────────────────────────


def test_a_valid_proposal_is_taken_and_announced(tmp_path: Path) -> None:
    got = resolve(
        _binary(tmp_path),
        proposed=Setup(
            metric="average_precision",
            starting_model="HistGradientBoostingClassifier",
            why="target is 73/27 imbalanced",
        ),
    )
    assert got.metric == "average_precision"
    assert got.chosen_by_agent
    assert "average_precision" in got.render()
    assert "73/27" in got.render()


def test_an_unknown_metric_falls_back(tmp_path: Path) -> None:
    got = resolve(_binary(tmp_path), proposed=Setup(metric="best_metric_ever"))
    assert got.metric == "f1"
    assert not got.chosen_by_agent
    assert "not a known metric" in got.why


def test_a_regression_metric_on_a_label_falls_back(tmp_path: Path) -> None:
    """The failure that would otherwise surface as a crash at scoring time."""
    got = resolve(_binary(tmp_path), proposed=Setup(metric="rmse"))
    assert got.metric == "f1"
    assert "regression metric" in got.why


def test_a_classification_metric_on_a_continuous_target_falls_back(tmp_path: Path) -> None:
    got = resolve(_regression(tmp_path), proposed=Setup(metric="f1"))
    assert got.metric == "rmse"
    assert not got.chosen_by_agent


def test_no_proposal_falls_back_silently(tmp_path: Path) -> None:
    got = resolve(_binary(tmp_path), proposed=None)
    assert got.metric == "f1"
    assert got.why == ""


def test_an_empty_metric_falls_back(tmp_path: Path) -> None:
    assert resolve(_binary(tmp_path), proposed=Setup(metric="   ")).metric == "f1"


# ─── the starting model is a weaker claim than the metric ────────────────────


def test_a_junk_starting_model_falls_back_without_losing_the_metric(tmp_path: Path) -> None:
    """The agent rewrites the model every iteration anyway, so a bad one costs one
    experiment — it must not also cost the metric choice."""
    got = resolve(
        _binary(tmp_path),
        proposed=Setup(metric="average_precision", starting_model="!!! not a class !!!"),
    )
    assert got.metric == "average_precision"
    assert got.starting_model.endswith("HistGradientBoostingClassifier")


def test_a_plausible_starting_model_is_kept(tmp_path: Path) -> None:
    got = resolve(
        _binary(tmp_path), proposed=Setup(metric="f1", starting_model="xgboost.XGBClassifier")
    )
    assert got.starting_model == "xgboost.XGBClassifier"


# ─── validation is the guard the whole dial rests on ─────────────────────────


def test_validate_names_the_reason(tmp_path: Path) -> None:
    ds = _binary(tmp_path)
    assert validate("f1", ds) is None
    assert validate("average_precision", ds) is None
    assert "not a known metric" in (validate("nope", ds) or "")
    assert "regression metric" in (validate("rmse", ds) or "")


def test_every_registry_metric_of_the_right_task_validates(tmp_path: Path) -> None:
    """The vocabulary and the validator must agree, or the agent gets told its
    legal choices are illegal."""
    from iterate.core.scoring import CLASSIFICATION_METRICS

    ds = _binary(tmp_path)
    for name in CLASSIFICATION_METRICS:
        assert validate(name, ds) is None, name


# ─── the label a score is about ──────────────────────────────────────────────

# The exit code of a run that reached its first try, or its first call to a model.
_STARTED = 7


def _sides(train: list[Any], holdout: list[Any]) -> TabularDataset:
    """The user's own two files, with these labels in them."""
    frames = [pd.DataFrame({"a": range(len(y)), "y": y}) for y in (train, holdout)]
    return dataset_from_frames(*frames, "y")


def _in_loop_order(labels: list[Any]) -> list[Any]:
    """The labels as the holdout's file has to list them for a run to read them in this order."""
    rows = pd.Series(labels).sample(frac=1, random_state=DEFAULT_SEED).index
    return pd.Series(labels, index=rows).sort_index().tolist()


def _said(output: str) -> str:
    """What a run printed, out of its error box and on one line."""
    return " ".join("".join(ch for ch in output if ch not in "│╭╰─╮╯").split())


def _main_line(output: str) -> str:
    """The line of a table's evals that names the main score, on one line."""
    ends = r"^(?: {12}(?:Careful|Too few)|important)"
    (line,) = re.findall(rf"^main {{8}}(.+?)(?={ends})", output, re.MULTILINE | re.DOTALL)
    return " ".join(line.split())


@pytest.fixture
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """`iterate run` on the user's own two files, stopped at its first try or its first
    call to a model. ``pictures`` makes the one column a path to an image."""

    def stop(*_: Any, **__: Any) -> None:
        raise typer.Exit(_STARTED)

    def run(
        train: list[Any],
        holdout: list[Any],
        *flags: str,
        target: str = "y",
        columns: int = 1000,
        pictures: bool = False,
    ) -> Any:
        for k, (side, labels) in enumerate((("train", train), ("holdout", holdout))):
            cells = [f"{side} {i}" for i in range(len(labels))]
            if pictures:
                cells = [f"{side}/{i}.png" for i in range(len(labels))]
                for i, path in enumerate(cells):
                    png(tmp_path / path, i, klass=k)
            pd.DataFrame({"a": cells, target: labels}).to_csv(f"{side}.csv", index=False)
        files = ["--train", "train.csv", "--holdout", "holdout.csv", "--target", target]
        return CliRunner(env={"COLUMNS": str(columns)}).invoke(
            cli_module.app,
            ["run", *files, "--no-research", "--plain", "--memory", "memory.db", *flags],
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr("iterate.core.agent_loop.run_supervised", stop)
    monkeypatch.setattr(cli_module, "_probe_target", stop)
    cli_module.get_settings.cache_clear()
    yield run
    cli_module.get_settings.cache_clear()


@pytest.mark.parametrize(
    ("labels", "typed", "name"),
    [
        ([0.0, 1.0], "f1 of 1", "f1 of 1.0"),
        ([0, 1], "f1 of 1.0", "f1 of 1"),
        ([False, True], "f1 of true", "f1 of True"),
        ([False, True], "recall of FALSE", "recall of False"),
        ([False, True], "f1 of true ", "f1 of True"),
        (["ironic", "not ironic"], "F1 OF  not ironic ", "f1 of not ironic"),
        ([" ironic", "not ironic"], "f1 of ironic", "f1 of  ironic"),
        (["toxic", "Toxic", " Toxic"], "f1 of Toxic", "f1 of Toxic"),
        (["in stock", "out of stock"], "Recall Of out of stock", "recall of out of stock"),
        (["a", "b"], "f1_macro", "f1_macro"),
    ],
    ids=[
        "decimal",
        "whole",
        "true",
        "false",
        "true-and-a-space",
        "spaces",
        "the-files-own-space",
        "the-exact-one-first",
        "of-in-it",
        "no-label",
    ],
)
def test_a_typed_label_becomes_the_columns_own(labels: list[Any], typed: str, name: str) -> None:
    metric, _ = cli_module._checked_names(typed, None)
    assert metric is not None
    assert with_label(metric, _sides(labels * 10, labels * 3)) == name


@pytest.mark.parametrize(
    ("train", "holdout", "typed", "said"),
    [
        (
            ["ironic"] * 7 + ["not ironic"] * 5,
            ["ironic"] * 2 + ["not ironic"] * 3,
            "Ironic",
            "no row of 'y' is labelled 'Ironic'; its labels are ironic (9), not ironic (8)",
        ),
        (
            [0, 1] * 9,
            [0, 1, 1],
            "2",
            "no row of 'y' is labelled '2'; its labels are 0 (10), 1 (11)",
        ),
        (
            [False, True] * 9,
            [True],
            "yes",
            "no row of 'y' is labelled 'yes'; its labels are False (9), True (10)",
        ),
        (
            ["1", "x"] * 9,
            ["1"],
            "1.0",
            "no row of 'y' is labelled '1.0'; its labels are 1 (10), x (9)",
        ),
        (
            [f"l{i:02d}" for i in range(12)] * 5,
            ["l03"],
            "l99",
            "no row of 'y' is labelled 'l99'; its labels are l00 (5), l01 (5), l02 (5), l03 (6), "
            "l04 (5), l05 (5), l06 (5), l07 (5), l08 (5), l09 (5) and 2 more",
        ),
    ],
    ids=["capitals", "number", "bool", "text-is-no-number", "twelve"],
)
def test_a_label_nobody_has_is_refused_with_the_labels(
    train: list[Any], holdout: list[Any], typed: str, said: str
) -> None:
    with pytest.raises(ValueError, match="no row of") as refused:
        with_label(f"f1 of {typed}", _sides(train, holdout))
    assert str(refused.value) == said


@pytest.mark.parametrize("metric", [None, *ONE_LABEL])
def test_a_label_missing_on_one_side_is_refused(
    start: Callable[..., Any], metric: str | None
) -> None:
    name = metric or "f1"
    train, held = ["bad", "good"] * 9, ["bad", "unknown"] * 3
    never_seen = _sides(train, held)
    never_scored = _sides(["a", "b", "c"] * 9, ["a", "b"] * 3)
    for asked, data, said in (
        (
            f"{name} of unknown",
            never_seen,
            "no training rows hold 'unknown', so it cannot be learned",
        ),
        (
            metric,
            never_seen,
            f"no training rows hold 'unknown', the label {name} scores when none is picked, so it "
            f'cannot be learned. Pick one: --metric "{name} of bad"',
        ),
        (f"{name} of c", never_scored, "the holdout holds no 'c', so it cannot be scored"),
    ):
        with pytest.raises(ValueError, match="cannot be") as refused:
            check_label(asked, data)
        assert str(refused.value) == said
    check_label(f"{name} of bad", never_seen)
    check_label(f"{name} of b", never_scored)
    # An average, or a score about no label, does not need the one that sorts last.
    for flags in (["--metric", "f1", "--average", "macro"], ["--metric", "accuracy"]):
        assert start(train, held, *flags).exit_code == _STARTED
    with pytest.raises(ValueError, match="cannot be learned") as refused:
        check_label(metric, _sides(["a", "b"] * 9, ["c", "d"] * 3))
    assert "Pick one" not in str(refused.value)


@pytest.mark.parametrize(
    "label", ["$0 to $50", '13" screen', "a `echo ran` b", "it's $5", "C:\\new", "wow!", "it's"]
)
def test_a_command_in_a_message_picks_its_label_when_pasted(label: str) -> None:
    two, three = [label, f"{label} 2"], [label, f"{label} 2", f"{label} 3"]
    whole = _sides(three * 6, three * 2)
    said = [
        whose_number(f"f1 of {label} 2", _sides(two * 9, two * 3), picked=False),
        whose_number("f1_macro", whole, picked=False),
    ]
    for ask in (
        lambda: check_average("binary", whole),
        lambda: check_label("f1", _sides(three * 6, two * 3), table=True),
        lambda: check_label(None, _sides(two * 9, [label, "~"] * 3)),
    ):
        with pytest.raises(ValueError, match="--metric") as refused:
            ask()
        said.append(str(refused.value))
    for line in said:
        command = "--metric" + line.partition("--metric")[2]
        read = subprocess.run(
            ["sh", "-c", f"printf '%s\\n' {command}"], capture_output=True, text=True, check=True
        )
        flag, metric = read.stdout.splitlines()
        assert flag == "--metric"
        assert metric in {f"f1 of {name}" for name in three}
        assert ("--metric 'f1" in line) == (label != "it's")


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--metric", "f1 of a"],
        ["--metric", "accuracy"],
        ["--metric", "f1", "--average", "macro"],
    ],
    ids=["nothing", "the-label-it-holds", "accuracy", "macro"],
)
@pytest.mark.parametrize(
    "train", [["a"] * 18, ["a", "b"] * 9, ["a", "b", "c"] * 6], ids=["one", "two", "three"]
)
def test_a_table_whose_holdout_holds_one_label_is_refused(
    start: Callable[..., Any], train: list[str], flags: list[str]
) -> None:
    refused = start(train, ["a"] * 6, *flags)
    assert refused.exit_code == 2, refused.output
    assert (
        "--metric: every holdout row is 'a', so no score can tell a good model from one that "
        "always says it; the holdout needs rows of another label too" in _said(refused.output)
    )
    assert start(train, ["a"] * 6, "--task", "read it").exit_code == _STARTED


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--metric", "accuracy"],
        ["--metric", "roc_auc"],
        ["--metric", "f1 of no"],
        ["--metric", "f1 of yes"],
        ["--average", "macro"],
    ],
    ids=["nothing", "accuracy", "roc_auc", "the-label-it-has", "the-other", "macro"],
)
def test_a_table_with_one_label_to_learn_from_is_refused(
    start: Callable[..., Any], flags: list[str]
) -> None:
    refused = start(["no"] * 18, ["no", "yes"] * 6, *flags)
    assert refused.exit_code == 2, refused.output
    assert (
        "--metric: every training row is 'no', so there is nothing to learn; the training rows "
        "need another label too" in _said(refused.output)
    )
    prompt = ["--task", "read it", "--metric", "accuracy"]
    assert start(["no"] * 18, ["no", "yes"] * 6, *prompt).exit_code == _STARTED


@pytest.mark.parametrize(
    "flags",
    [[], ["--metric", "accuracy"], ["--metric", "f1 of maybe"]],
    ids=["f1", "accuracy", "picked"],
)
def test_a_table_whose_holdout_holds_one_new_label_is_refused_for_what_it_is(
    start: Callable[..., Any], flags: list[str]
) -> None:
    refused = start(["yes", "no"] * 9, ["maybe"] * 6, *flags)
    assert refused.exit_code == 2, refused.output
    said = _said(refused.output)
    assert (
        "every holdout row is 'maybe', which no training row has, so it cannot be learned" in said
    )


@pytest.mark.parametrize(
    "flags",
    [[], ["--metric", "accuracy"], ["--metric", "f1"], ["--average", "macro"]],
    ids=["nothing", "accuracy", "f1", "macro"],
)
@pytest.mark.parametrize(
    ("train", "held"),
    [
        (["Oslo", "Bergen", "Molde"] * 9, ["Bodo", "Narvik"] * 6),
        ([f"home {i}" for i in range(40)], [f"flat {i}" for i in range(12)]),
    ],
    ids=["shops", "names"],
)
def test_a_table_whose_sides_share_no_label_is_refused(
    start: Callable[..., Any], train: list[str], held: list[str], flags: list[str]
) -> None:
    """Every try would score 0, also on a score or an average that was typed."""
    refused = start(train, held, *flags)
    assert refused.exit_code == 2, refused.output
    said = _said(refused.output)
    assert (
        "--metric: no training row has a label the holdout has, so nothing learned from them can "
        "be scored" in said
    )
    assert not {name for name in held if name in said}
    assert start(train, [*held, train[0]], *flags).exit_code == _STARTED


def test_a_picked_label_only_the_holdout_has_is_the_reason(start: Callable[..., Any]) -> None:
    refused = start(["Oslo", "Molde"] * 9, ["Bodo", "Narvik"] * 6, "--metric", "f1 of Bodo")
    assert refused.exit_code == 2, refused.output
    assert "--metric: no training rows hold 'Bodo', so it cannot be learned" in _said(
        refused.output
    )


def test_a_column_named_like_a_style_is_printed_as_it_is(start: Callable[..., Any]) -> None:
    paid = [0] * 10 + [*range(500, 510)]
    begun = start(paid, [0, *range(700, 709)], "--metric", "accuracy", target="paid [/b] :fire:")
    assert begun.exit_code == _STARTED, begun.output
    assert "9 of the 10 holdout rows have a 'paid [/b] :fire:' no training row has" in begun.output


def test_true_and_false_are_the_labels_1_and_0(start: Callable[..., Any]) -> None:
    """They are to every score, so one side's labels are written as the other side's."""
    assert start([True, False] * 9, [0, 1, 2] * 4, "--average", "macro").exit_code == _STARTED
    assert start([True, False] * 9, [0, 1, 2] * 4, "--metric", "accuracy").exit_code == _STARTED
    assert start([True, False] * 9, [0, 1, 2] * 4, "--metric", "f1 of 1").exit_code == _STARTED


def test_a_picked_label_the_one_label_holdout_lacks_is_the_reason(
    start: Callable[..., Any],
) -> None:
    """On that score a model that always says the other label gets 0, so it would not win."""
    refused = start(["ok"] * 16 + ["fault"] * 2, ["ok"] * 6, "--metric", "f1 of fault")
    assert refused.exit_code == 2, refused.output
    assert "--metric: the holdout holds no 'fault', so it cannot be scored" in _said(refused.output)


def test_a_label_written_as_an_emoji_code_is_printed_as_it_is(start: Callable[..., Any]) -> None:
    labels = [":heart:", ":joy:"]
    for flags in ([*_PROMPT, "--metric", "f1"], ["--metric", "f1"]):
        said = _said(start(labels * 9, labels * 3, *flags).output)
        assert "main f1 of y = :joy:, the label that sorts last" in said
        assert '--metric "f1 of :heart:"' in said


def test_the_one_answer_a_free_text_holdout_holds_is_never_printed(
    start: Callable[..., Any],
) -> None:
    refused = start([f"reply number {i}" for i in range(18)], ["zebra crossing"])
    assert refused.exit_code == 2, refused.output
    said = _said(refused.output)
    assert "every holdout row is of one label, which no training row has" in said
    assert "zebra" not in said


@pytest.mark.parametrize(
    ("common", "rare", "flags", "whose"),
    [
        ("clean", "abusive", ["--metric", "f1 of abusive"], "'abusive'"),
        ("clean", "toxic", [], "'toxic', the label f1 scores when none is picked"),
        (0, 1, ["--metric", "recall"], "'1', the label recall scores when none is picked"),
        # A prompt run compares text, where 5 sorts after 10, so its f1 is about the 5s.
        (10, 5, [], "'5', the label f1 scores when none is picked"),
    ],
    ids=["picked", "not-picked", "number", "five-and-ten"],
)
def test_a_label_the_loops_rows_lack_is_refused(
    start: Callable[..., Any], common: Any, rare: Any, flags: list[str], whose: str
) -> None:
    train = [common, rare] * 20
    held = _in_loop_order([common] * 23 + [rare] + [common] * 6)
    prompt = ["--task", "read it", *flags]
    refused = start(train, held, *prompt, "--loop-holdout", "23")
    assert refused.exit_code == 2, refused.output
    assert (
        f"--metric: none of the 23 holdout rows the loop scores is {whose}; raise "
        "--loop-holdout or leave it out" in _said(refused.output)
    )
    assert start(train, held, *prompt, "--loop-holdout", "24").exit_code == _STARTED
    assert start(train, held, *prompt).exit_code == _STARTED


@pytest.mark.parametrize(
    ("task", "rows"),
    [
        ([], 12),
        (["--task", "answer it", "--allow-free-text"], 12),
        (["--task", "answer it", "--allow-free-text"], 2),
    ],
    ids=["table", "prompt", "prompt-on-two-holdout-rows"],
)
def test_free_text_has_no_label_to_pick(
    start: Callable[..., Any], task: list[str], rows: int
) -> None:
    answers = [f"answer {i}" for i in range(40)]
    # They sort ahead of every training answer, so a message that names the first names one.
    held = [*[f"a hidden reply {i}" for i in range(9)], *answers[:3]][:rows]
    refused = start(answers, held, *task, "--metric", "f1 of answer 2")
    assert refused.exit_code == 2
    assert (
        "--metric: 'y' has 40 different answers in 40 training rows and reads as free text, so "
        "there is no label to pick" in _said(refused.output)
    )
    # With no label picked it runs, and none of the holdout's answers is said, or offered,
    # or in the score's name, which the agents read.
    begun = start(answers, held, *task, "--metric", "f1")
    assert begun.exit_code == _STARTED, begun.output
    named = cli_module._resolve_setup(
        dataset=_sides(answers, held),
        explicit="f1",
        data_summary="",
        client=None,
        enabled=False,
        prompt=bool(task),
    )
    assert "hidden" not in begun.output + named.metric
    assert '--metric "' not in begun.output
    # Nor is one named by the refusal of a score that reads probabilities.
    refused = start(answers, held, *task, "--metric", "roc_auc")
    assert refused.exit_code == 2
    assert "probabilit" in refused.output
    assert "hidden" not in refused.output


def test_with_no_metric_given_the_checks_are_of_the_one_the_run_takes(
    start: Callable[..., Any],
) -> None:
    """Past two training labels that is f1_macro, which is about no one label."""
    train, held = ["a", "b", "c"] * 9, ["a", "z"] * 6
    assert start(train, held, *_PROMPT).exit_code == _STARTED
    refused = start(train, held, *_PROMPT, "--metric", "f1")
    assert "no training rows hold 'z', the label f1 scores" in _said(refused.output)


def test_average_binary_needs_two_labels(start: Callable[..., Any]) -> None:
    train, held = ["c1", "c2", "c3"] * 9, ["c1", "c2", "c4"] * 3
    said = "--average: binary needs two labels and the holdout holds 3; leave it out"
    for task in ([], ["--task", "read it"]):
        refused = start(train, held, *task, "--average", "binary")
        assert refused.exit_code == 2
        assert f'{said}, or score one label, as in --metric "f1 of c2"' in _said(refused.output)
        picked = start(train, held, *task, "--average", "binary", "--metric", "f1 of c2")
        assert picked.exit_code == _STARTED, picked.output
    # On free text that label would be one of the holdout's answers.
    answers = [f"answer {i}" for i in range(40)]
    free = start(answers, answers[:3], "--task", "answer it", "--average", "binary")
    assert free.exit_code == 2
    assert said in _said(free.output)
    assert "one label" not in free.output
    check_average("binary", _sides(["a", "b"] * 9, ["a", "b"] * 3))
    check_average("macro", _sides(train, held))


@pytest.mark.parametrize("average", [None, "binary"])
@pytest.mark.parametrize("metric", ["f1", "precision", "recall", "jaccard", "average_precision"])
def test_a_score_of_one_label_says_that_the_holdout_lacks_one(
    metric: str, average: str | None
) -> None:
    """Not that the score cannot take three labels: named with a label, each of them does."""
    lacks = _sides(["a", "b", "c"] * 9, ["a", "b"] * 3)
    with pytest.raises(ValueError, match="the holdout holds 2 of the 3 training labels"):
        check_label(metric, lacks, average=average, table=True)


def test_a_table_with_two_of_three_labels_in_its_holdout_needs_a_score_that_works(
    start: Callable[..., Any],
) -> None:
    """A score that would count two labels is refused, and one that reads every row starts."""
    train, held = ["a", "b", "c"] * 9, ["a", "b"] * 3
    for metric in (["--metric", name] for name in ("f1", "roc_auc", "jaccard")):
        refused = start(train, held, *metric)
        assert refused.exit_code == 2, metric
        assert (
            "--metric: the holdout holds 2 of the 3 training labels, so it would be scored as "
            "two; add holdout rows of the missing ones, or score one label, as in "
            '--metric "f1 of b"' in _said(refused.output)
        )
        assert "the other label" not in refused.output
    average = "f1_macro, the average of f1 over the labels"
    for metric, main in (
        ([], f"{average}, so a rare label counts as much as a common one."),
        (["--metric", "accuracy"], "accuracy, as you asked."),
        (["--metric", "f1", "--average", "macro"], f"{average}, as you asked."),
        (["--metric", "f1 of b"], "f1 of y = b, as you asked."),
    ):
        begun = start(train, held, *metric)
        assert begun.exit_code == _STARTED, begun.output
        assert _main_line(begun.output) == main
    # The labels it counts, and the one it sends you to, are ones the training rows hold too.
    with pytest.raises(ValueError, match=r'holds 1 of the 3 training labels.*"f1 of b"'):
        check_label("f1", _sides(train, ["b", "z"] * 3), table=True)
    assert start(train, held, "--task", "read it").exit_code == _STARTED


_PROMPT = ["--task", "read it"]


@pytest.mark.parametrize(
    ("train", "holdout", "target", "flags", "lines"),
    [
        (
            ["ironic", "not ironic"] * 20,
            ["ironic"] * 121 + ["not ironic"] * 119,
            "verdict",
            [*_PROMPT, "--metric", "f1 of ironic"],
            ["f1 of ironic: 121 of the 240 holdout rows have verdict = 'ironic', from --metric"],
        ),
        (
            ["ironic", "not ironic"] * 20,
            ["ironic"] * 121 + ["not ironic"] * 119,
            "verdict",
            _PROMPT,
            [
                "f1 of not ironic: 119 of the 240 holdout rows have verdict = 'not ironic', the "
                'label that sorts last. For the other label: --metric "f1 of ironic"'
            ],
        ),
        (
            [0, 1] * 20,
            [1] * 374 + [0] * 1035,
            "Churn",
            ["--metric", "f1"],
            [
                "f1 of Churn = 1, the label that sorts last, because you typed f1 and no label. "
                'For the other, type: main is f1 of 0 (in a script: --metric "f1 of 0").'
            ],
        ),
        (
            ["hateful", "neutral", "offensive"] * 20,
            ["hateful"] * 5 + ["neutral"] * 9 + ["offensive"] * 3,
            "verdict",
            [],
            [
                "f1_macro, the average of f1 over the labels, so a rare label counts as much as "
                "a common one."
            ],
        ),
        (
            ["abusive", "clean"] * 20,
            _in_loop_order(["abusive"] * 4 + ["clean"] * 196 + ["abusive"] * 9),
            "verdict",
            [*_PROMPT, "--metric", "f1 of abusive", "--loop-holdout", "200"],
            [
                "f1 of abusive: 4 of the 200 holdout rows the loop scores have verdict = "
                "'abusive', from --metric"
            ],
        ),
        (
            [0, 1] * 20,
            [0, 1] * 6,
            "Churn",
            ["--metric", "accuracy"],
            ["accuracy, as you asked."],
        ),
        ([0, 1] * 20, [0, 1] * 6, "Churn", ["--metric", "roc_auc"], ["roc_auc, as you asked."]),
        (
            [i * 1.7 for i in range(60)],
            [2.5, 3.5, 9.1],
            "price",
            ["--metric", "rmse"],
            ["rmse, as you asked. The lowest wins."],
        ),
        (
            ["a", "b", "c"] * 20,
            ["a"] * 9 + ["b"] * 5 + ["c"] * 7 + ["z"],
            "verdict",
            ["--metric", "recall"],
            ["recall_macro, as you asked."],
        ),
        (
            ["b", "c"] * 20,
            ["a"] * 4 + ["b"] * 5,
            "verdict",
            ["--metric", "f1"],
            ["f1 of verdict = b, the label that sorts last, because you typed f1 and no label."],
        ),
        (
            ["clean", "toxic"] * 20,
            _in_loop_order(["toxic"] * 20 + ["clean"] * 9),
            "verdict",
            [*_PROMPT, "--loop-holdout", "20"],
            [
                "f1 of toxic: every holdout row the loop scores has verdict = 'toxic', so it "
                "cannot tell a good try from one that always says 'toxic'"
            ],
        ),
        (
            ["a", "b", "c"] * 20,
            _in_loop_order(["a"] * 5 + ["b"] * 15 + ["c"] * 2),
            "verdict",
            [*_PROMPT, "--loop-holdout", "20"],
            [
                "f1_macro: the macro average over the 2 labels of the 20 holdout rows the loop "
                'scores. For one label: --metric "f1 of a"'
            ],
        ),
        *(
            (
                ["ham", "spam"] * 20,
                ["ham"] * 9,
                "verdict",
                [*_PROMPT, *flags],
                [
                    f"{name}: every holdout row has verdict = 'ham', so it cannot tell a good try "
                    "from one that always says 'ham'"
                ],
            )
            for name, flags in (
                ("f1 of ham", []),
                ("f1 of ham", ["--metric", "f1 of ham"]),
                ("accuracy", ["--metric", "accuracy"]),
                ("f1_macro", ["--average", "macro"]),
                # Every answer scores 0 on it here, the right one too.
                ("matthews_corrcoef", ["--metric", "matthews_corrcoef"]),
            )
        ),
        (
            [0, 1, 2] * 20,
            [1] * 9,
            "churn",
            _PROMPT,
            [
                "f1_macro: every holdout row has churn = 1, so it cannot tell a good try from one "
                "that always says 1"
            ],
        ),
        (["a", "b"] * 20, ["d"] * 9, "verdict", [*_PROMPT, "--metric", "accuracy"], []),
        (
            ["clean", "toxic"] * 20,
            _in_loop_order(["toxic"] * 20 + ["clean"] * 9),
            "verdict",
            [*_PROMPT, "--loop-holdout", "20", "--metric", "accuracy"],
            [
                "accuracy: every holdout row the loop scores has verdict = 'toxic', so it cannot "
                "tell a good try from one that always says 'toxic'"
            ],
        ),
        (
            ["a", "b", "c"] * 20,
            ["b"] * 5 + ["d"] * 4,
            "verdict",
            _PROMPT,
            ['f1_macro: the macro average over the 2 labels. For one label: --metric "f1 of b"'],
        ),
    ],
    ids=[
        "picked",
        "text",
        "number",
        "three",
        "loop-rows",
        "accuracy",
        "roc_auc",
        "rmse",
        "rarest-not-in-training",
        "other-not-in-training",
        "other-not-in-the-loops-rows",
        "rarest-not-in-the-loops-rows",
        "one-label-in-the-holdout",
        "one-label-in-the-holdout-picked",
        "one-label-in-the-holdout-accuracy",
        "one-label-in-the-holdout-macro",
        "one-label-in-the-holdout-that-scores-all-zero",
        "one-of-three-in-the-holdout",
        "one-label-in-the-holdout-no-training-row-has",
        "one-label-in-the-loops-rows",
        "average-over-two-labels",
    ],
)
def test_the_line_that_says_whose_number_it_is(
    start: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    train: list[Any],
    holdout: list[Any],
    target: str,
    flags: list[str],
    lines: list[str],
) -> None:
    """On a screen of 40 columns, which folds every other line of this length. The command
    at the end of the line is run as well. The main line of the evals says it, and a line of its
    own where a prompt run has none, for they could not be worked out."""
    with_no_evals(monkeypatch)
    begun = start(train, holdout, *flags, target=target, columns=40)
    assert begun.exit_code == _STARTED, begun.output
    about = re.compile(r"holdout rows?.* (have|has) |average over")
    said = [line for line in begun.output.splitlines() if about.search(line)]
    table = "--task" not in flags
    if table:
        said.append(_main_line(begun.output))
    assert said == lines
    for name in re.findall(r'--metric "(.+)"(?:\)\.)?$', "".join(lines)):
        pasted = start(train, holdout, *flags, "--metric", name, target=target)
        assert pasted.exit_code == _STARTED, pasted.output
        score, _, label = name.partition(" of ")
        if table:
            assert _main_line(pasted.output) == f"{score} of {target} = {label}, as you asked."
        else:
            assert re.search(f"^{name}: .*, from --metric$", pasted.output, re.MULTILINE)


_NONE_RARE = "because no label is rare and each counts the same"
_FEW = "because verdict = {} has too few holdout rows for an f1 of its own"


@pytest.mark.parametrize(
    ("train", "holdout", "flags", "main", "only"),
    [
        (
            ["ironic", "not ironic"] * 20,
            ["ironic"] * 121 + ["not ironic"] * 119,
            [],
            f"f1_macro, the average of f1 over both labels, {_NONE_RARE}.",
            "",
        ),
        (
            ["ironic", "not ironic"] * 20,
            ["ironic"] * 121 + ["not ironic"] * 119,
            ["--metric", "f1 of ironic"],
            "f1 of verdict = ironic, as you asked.",
            "",
        ),
        (
            ["clean", "toxic"] * 20,
            _in_loop_order(["toxic"] * 20 + ["clean"] * 9),
            ["--loop-holdout", "20"],
            f"f1_macro, the average of f1 over both labels, {_FEW.format('clean')}.",
            "toxic",
        ),
        (
            ["ham", "spam"] * 20,
            ["ham"] * 9,
            ["--metric", "accuracy"],
            "accuracy, as you asked.",
            "ham",
        ),
        (
            ["a", "b"] * 20,
            ["d"] * 9,
            ["--metric", "accuracy"],
            "accuracy, as you asked.",
            "",
        ),
        (
            ["a", "b", "c"] * 20,
            ["b"] * 5 + ["d"] * 4,
            [],
            "f1_macro, the average of f1 over the labels, so a rare label counts as much as a "
            "common one.",
            "",
        ),
    ],
    ids=[
        *("two labels", "picked", "one label in the loop's rows", "one label held out"),
        *("a label no training row has", "one of three and a new one"),
    ],
)
def test_the_main_line_of_a_prompt_run_whose_files_are_odd(
    start: Callable[..., Any],
    train: list[str],
    holdout: list[str],
    flags: list[str],
    main: str,
    only: str,
) -> None:
    """A prompt run starts on files a table run refuses. Where every row it is scored on has one
    label, the screen says what that means."""
    begun = start(train, holdout, *_PROMPT, *flags, target="verdict")
    assert begun.exit_code == _STARTED, begun.output
    assert _main_line(begun.output) == main
    careful = [line.strip() for line in begun.output.splitlines() if "every holdout row" in line]
    says = (
        f"Careful: every holdout row a try is scored on has verdict = {only}, so no score can tell "
        "a good try from one that always says it."
    )
    assert careful == ([says] if only else [])


def test_a_picked_label_leaves_one_cut_off_to_tune(
    start: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """On three labels the Supervisor refuses to tune a cut-off, for their average has none."""
    supervisors: list[Any] = []

    def loop(**given: Any) -> None:
        supervisors.append(given["supervisor"])
        raise typer.Exit(_STARTED)

    monkeypatch.setattr("iterate.core.agent_loop.run_supervised", loop)
    for metric in ("f1", "f1 of b"):
        start(["a", "b", "c"] * 9, ["a", "b", "c"] * 3, "--metric", metric)
    assert [supervisor._multiclass for supervisor in supervisors] == [True, False]


# ─── a score that reads probabilities, and a label only one side holds ───────


@pytest.mark.parametrize(
    ("train", "holdout", "pictures_say"),
    [
        ("abcd", "abc", "the holdout has no image of 1 training class(es)"),
        ("abc", "abcd", "no training image is of 1 holdout class(es)"),
    ],
    ids=["the-holdout-lacks-one", "the-training-rows-lack-one"],
)
def test_a_table_needs_the_same_labels_on_both_sides_for_a_score_from_probabilities(
    start: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    train: str,
    holdout: str,
    pictures_say: str,
) -> None:
    fit, held = list(train * 9), list(holdout * 3)
    for metric in ("roc_auc", "log_loss", "average_precision", "average_precision of a"):
        refused = start(fit, held, "--metric", metric)
        assert refused.exit_code == 2, metric
        assert (
            f"--metric: {metric.removesuffix(' of a')} reads a probability for each label, so the "
            "training rows and the holdout have to hold the same ones, and only one of them has "
            "'d'" in _said(refused.output)
        )
        check_label(metric, _sides(fit, held))
    assert start(fit, held, "--metric", "accuracy").exit_code == _STARTED
    assert start(fit, fit, "--metric", "roc_auc").exit_code == _STARTED
    # A prompt run and a picture run are told in their own words, or go on.
    prompt = start(fit, held, "--metric", "roc_auc", *_PROMPT)
    assert "needs probabilities, which a prompt run cannot produce" in _said(prompt.output)
    monkeypatch.setattr("iterate.adapters.compute.deps.installed", lambda: {"numpy": "2"})
    pictures = start(list(train * 3), list(holdout * 2), "--metric", "roc_auc", pictures=True)
    assert pictures_say in _said(pictures.output)


@pytest.mark.parametrize("holdout", [[0], [0, 1, 2]], ids=["one-less", "one-more"])
def test_a_proposed_score_from_probabilities_falls_back_where_the_sides_differ(
    holdout: list[int],
) -> None:
    for metric in ("roc_auc", "average_precision", "log_loss"):
        proposed = Setup(metric=metric, why="the target is imbalanced")
        got = resolve(_sides([0, 1] * 9, holdout * 3), proposed=proposed)
        assert (got.metric, got.chosen_by_agent) == ("f1", False)
        assert f"{metric!r} reads a probability for each label" in got.why
        kept = resolve(_sides([0, 1] * 9, [0, 1] * 3), proposed=proposed)
        assert (kept.metric, kept.chosen_by_agent) == (metric, True)


@pytest.mark.parametrize(("prompt", "metric"), [(True, "f1 of 5"), (False, "f1 of 10")])
def test_number_labels_sort_as_text_in_a_prompt_run_and_as_numbers_in_a_table_run(
    prompt: bool, metric: str
) -> None:
    """Which is the order the scorer of each has always read them in."""
    named = cli_module._resolve_setup(
        dataset=_sides([5, 10] * 20, [5, 10] * 5),
        explicit="f1",
        data_summary="",
        client=None,
        enabled=False,
        prompt=prompt,
    )
    assert named.metric == metric


def test_a_picked_label_passes_the_checks_of_a_picture_run() -> None:
    data = _sides(["a", "b", "c"] * 9, ["a", "b", "c"] * 3)
    for name in ONE_LABEL:
        assert refuse_labels(data, metric=f"{name} of b", average=None) is None
    missing = _sides(["a", "b", "c", "d"] * 9, ["a", "b", "c"] * 3)
    assert refuse_labels(missing, metric="f1 of b", average=None) is None
    assert "needs a probability for every class" in str(
        refuse_labels(missing, metric="average_precision of b", average=None)
    )
