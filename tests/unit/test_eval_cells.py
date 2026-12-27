"""The Eval Builder's own Python: what its session holds, which cells run and what the model
reads of them. A kernel that plays back results stands in, and a real one where only that
can tell."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import nbformat
import numpy as np
import pandas as pd
import pytest

from iterate.adapters.compute import confine
from iterate.adapters.compute import kernel as compute_kernel
from iterate.adapters.compute.kernel import CellResult, LocalKernel
from iterate.adapters.data.tabular import dataset_from_frames
from iterate.core import codegen, eval_cells
from iterate.core.eval_cells import _SAYS, Cells
from iterate.core.evals import Look
from iterate.core.weak_spots import First
from iterate.deliver.notebook import save_eval_builder
from tests.unit.evals_fixtures import sides

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset

pytestmark = pytest.mark.unit

sandboxed = pytest.mark.skipif(
    not confine.sandbox_available(), reason="needs macOS sandbox-exec outside another sandbox"
)


class Fake:
    """A kernel, and what makes it. It plays these results back, one for each cell, and one of
    ``opens`` for each opening cell. An exception among them is raised."""

    def __init__(self, *results: Any, opens: Sequence[Any] = (), starts: Any = None) -> None:
        self.results, self.opens, self.starts = list(results), list(opens), starts
        self.made = self.closed = 0
        self.inputs: dict[str, bytes] = {}
        self.openings: list[tuple[str, float]] = []
        self.cells: list[tuple[str, float]] = []

    def __call__(self) -> Fake:
        self.made += 1
        return self

    def start(self, inputs: dict[str, bytes]) -> None:
        self.inputs = inputs
        if self.starts is not None:
            raise self.starts

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        opening = "train = pd.read_csv(" in code
        (self.openings if opening else self.cells).append((code, timeout))
        plays = self.opens if opening else self.results
        result = plays.pop(0) if plays else CellResult("", "")
        if isinstance(result, BaseException):
            raise result
        return result

    def close(self) -> None:
        self.closed += 1


def printed(text: str, **more: Any) -> CellResult:
    return CellResult(
        text, "", outputs=[{"type": "stream", "name": "stdout", "text": text}], **more
    )


def raised(*frames: str, said: str = "") -> CellResult:
    outputs: list[dict[str, Any]] = [{"type": "stream", "name": "stdout", "text": said}]
    outputs.append({"type": "error", "ename": "", "evalue": "", "traceback": list(frames)})
    return CellResult(said, "", error="\n".join(frames), outputs=outputs)


def beside(dataset: TabularDataset, says: Callable[[Any], Any] = lambda label: label) -> Look:
    """A table beside a base that answers with ``says`` of the truth on every third row of
    the user's file, and with the truth on the others."""
    truth = dataset.train_target.to_numpy()
    third = dataset.train_features["a"].to_numpy() % 3 == 0
    said = [says(true) if other else true for true, other in zip(truth, third, strict=True)]
    rows = np.arange(len(truth))
    if dataset.task != "classification":
        return Look(dataset, first=First(np.array(said, dtype=float), truth, None, rows))
    texts = [np.array([str(v) for v in side], dtype=object) for side in (said, truth)]
    return Look(dataset, first=First(*texts, pd.DataFrame(), rows))


def two(rows: int = 40) -> Look:
    """A table with the labels 0 and 1, and a base that is wrong on every third row."""
    return beside(sides([0, 1] * (rows // 2), [0, 1] * 5), lambda label: 1 - label)


@pytest.fixture
def opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Look], tuple[Cells, pd.DataFrame]]:
    """The cells of a look, and ``train`` as their opening cell reads it."""

    def read(look: Look) -> tuple[Cells, pd.DataFrame]:
        kernel = Fake()
        cells = Cells(look, kernel)
        cells.run("1", 60)
        for name, data in kernel.inputs.items():
            (tmp_path / name).write_bytes(data)
        monkeypatch.chdir(tmp_path)
        names: dict[str, Any] = {"pd": pd}
        exec(kernel.openings[0][0].splitlines()[-1], names)
        return cells, names["train"]

    return read


# ─── The session ───────────────────────────────────────────────────────────


def test_no_kernel_is_made_before_a_cell_runs() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    assert kernel.made == 0
    cells.run("print(1)", 60)
    assert kernel.made == 1


def test_every_cell_runs_in_one_session_that_is_opened_once() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    for code in ("x = 1", "print(x)", "print(x + 1)"):
        cells.run(code, 60)
    assert kernel.made == len(kernel.openings) == 1
    assert [code for code, _ in kernel.cells] == ["x = 1", "print(x)", "print(x + 1)"]


def test_the_opening_cell_sets_the_coders_caps_and_seeds_and_the_caps_come_first() -> None:
    kernel = Fake()
    Cells(two(), kernel).run("1", 60)
    caps, rest = kernel.openings[0][0].split("import random, ")
    assert "OMP_NUM_THREADS" in caps
    assert codegen.session_preamble().startswith(caps)
    names, seeds, shown, _ = rest.splitlines()
    assert names == "pandas as pd, numpy as np"
    assert shown == "pd.set_option('display.max_columns', 50)"
    assert "np.random.seed(" in seeds
    assert seeds in codegen.session_preamble().splitlines()


def test_train_holds_each_row_with_the_bases_answer_and_whether_it_is_wrong(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    table = sides([0, 1] * 20, [0, 1] * 5, b=lambda n: ["x, y", 'say "z"'] * (n // 2))
    look = beside(table, lambda label: 1 - label)
    cells, train = opened(look)
    assert (cells.said, cells.missed, cells.rows) == ("base_said", "wrong", 40)
    assert list(train) == ["a", "b", "y", "base_said", "wrong"]
    ours = look.dataset.train_features.reset_index(drop=True)
    pd.testing.assert_frame_equal(train[["a", "b"]], ours, check_dtype=False)
    assert train.y.tolist() == look.dataset.train_target.tolist()
    assert train.wrong.tolist() == (train.a % 3 == 0).astype(int).tolist()
    assert (train.y != train.base_said).astype(int).equals(train.wrong)


def test_only_the_rows_the_base_was_asked_about_are_in_it(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    look = two()
    assert look.first is not None
    some = np.array([3, 8, 21])
    first = replace(look.first, said=look.first.said[some], truth=look.first.truth[some], rows=some)
    cells, train = opened(replace(look, first=first))
    assert cells.rows == 3
    assert train.a.tolist() == look.dataset.train_features["a"].iloc[some].tolist()
    assert train.y.tolist() == look.dataset.train_target.iloc[some].tolist()


def test_of_60_000_rows_50_000_are_in_it_and_each_keeps_its_own_answer(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    cells, train = opened(two(60_000))
    assert cells.rows == len(train) == train.a.nunique() == 50_000
    assert (train.y == train.a % 2).all()
    assert (train.wrong == (train.a % 3 == 0)).all()
    assert (train.base_said == (train.y + train.wrong) % 2).all()


@pytest.mark.parametrize(
    "labels",
    [(0, 1), (1.0, 2.0), (True, False), ("yes", "no"), ("a, b", " "), ("1", "2", "3+")],
    ids=str,
)
def test_labels_are_read_as_pandas_reads_the_file(
    labels: tuple[Any, ...], opened: Callable[[Look], tuple[Cells, pd.DataFrame]]
) -> None:
    first, second, *_ = labels
    look = beside(sides(labels * 10, labels * 3), lambda label: second if label == first else first)
    cells, train = opened(look)
    first_come = tuple(dict.fromkeys(train.y.tolist()))
    assert set(cells.labels) == set(labels)
    assert cells.labels == first_come
    assert [type(x) for x in cells.labels] == [type(x) for x in first_come]
    assert {type(x) for x in cells.labels} == {type(labels[0])}
    assert (train.y != train.base_said).astype(int).equals(train.wrong)


def test_a_label_the_base_never_gives_leaves_both_columns_text(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    look = beside(sides(["1", "2", "3+"] * 10, ["1", "2", "3+"] * 3), lambda label: "1")
    assert look.first is not None
    said = np.where(look.first.said == "3+", "2", look.first.said).astype(object)
    cells, train = opened(replace(look, first=replace(look.first, said=said)))
    assert train.base_said.map(type).eq(str).all()
    assert (train.y != train.base_said).astype(int).equals(train.wrong)
    assert set(cells.labels) == {"1", "2", "3+"}


def test_a_label_only_the_base_gives_does_not_break_the_session(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    look = beside(sides(["1", "2"] * 10, ["1", "2", "3+"]), lambda label: "3+")
    cells, train = opened(look)
    assert set(train.y) == set(cells.labels) == {"1", "2"}
    assert set(train.base_said) == {"1", "2", "3+"}
    assert (train.y != train.base_said).astype(int).equals(train.wrong)


def test_a_word_among_the_holdouts_labels_does_not_make_the_numbers_text(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    look = beside(sides([1, 2] * 10, ["1", "2", "none of them"]))
    assert look.dataset.train_target.map(type).eq(str).all()
    cells, train = opened(look)
    assert sorted(cells.labels) == [1, 2]
    assert train.y.dtype == train.base_said.dtype == "int64"


def test_a_label_that_few_rows_have_stays_out_of_the_labels_a_model_is_told(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    look = beside(sides(["a", "b"] * 100 + ["ann@home.example"] * 9 + ["c"] * 10, ["a", "b"] * 30))
    cells, train = opened(look)
    assert set(cells.labels) == {"a", "b", "c"}
    assert (train.y == "ann@home.example").sum() == 9


@pytest.mark.parametrize("labels", [(0.0, 1.0), ("yes", "no"), (True, False)], ids=str)
def test_a_missing_label_is_empty_on_both_sides_and_is_no_label(
    labels: tuple[Any, Any], opened: Callable[[Look], tuple[Cells, pd.DataFrame]]
) -> None:
    whole = sides(labels * 20, labels * 3)
    target = whole.train_target.astype(object)
    target[whole.train_features["a"].isin([3, 4])] = np.nan
    look = beside(
        replace(whole, train_target=target, task="classification"), lambda label: labels[0]
    )
    cells, train = opened(look)
    assert sorted(train.a[train.y.isna()]) == [3, 4]
    assert train.a[train.base_said.isna()].tolist() == [4]
    assert train.y.dtype == train.base_said.dtype
    assert cells.labels == tuple(dict.fromkeys(train.y.dropna().tolist()))
    assert len(cells.labels) == 2


def test_a_number_comes_with_how_far_off_the_base_is(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    look = beside(sides([x + 0.5 for x in range(40)], [1.5, 2.5]), lambda number: number - 7)
    cells, train = opened(look)
    assert (cells.said, cells.missed, cells.labels) == ("base_said", "off_by", ())
    assert train.y.tolist() == look.dataset.train_target.tolist()
    assert train.off_by.tolist() == [7.0 * (a % 3 == 0) for a in train.a]
    assert (train.y - train.base_said).tolist() == train.off_by.tolist()


def test_a_table_with_columns_of_these_names_keeps_them(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    names = ["train", "wrong", "base_said", "base_said_2"]
    rows = pd.DataFrame({"a": range(40), **{x: f"my {x}" for x in names}, "y": [0, 1] * 20})
    look = beside(dataset_from_frames(rows, rows, "y"), lambda label: 1 - label)
    cells, train = opened(look)
    assert (cells.said, cells.missed) == ("base_said_3", "wrong_2")
    assert all(train[name].eq(f"my {name}").all() for name in names)
    assert (train.y != train.base_said_3).astype(int).equals(train.wrong_2)


def test_a_target_of_such_a_name_keeps_it_too(
    opened: Callable[[Look], tuple[Cells, pd.DataFrame]],
) -> None:
    rows = pd.DataFrame({"a": range(40), "wrong": ["yes", "no"] * 20})
    cells, train = opened(beside(dataset_from_frames(rows, rows, "wrong"), lambda label: "no"))
    assert (cells.target, cells.missed) == ("wrong", "wrong_2")
    assert (train.wrong != train.base_said).astype(int).equals(train.wrong_2)


# ─── Which cells run ───────────────────────────────────────────────────────


def test_six_cells_run_and_the_next_one_does_not() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    answers = [cells.run(f"print({n})", 60) for n in range(8)]
    assert answers == ["(nothing printed)"] * 6 + [_SAYS["no_more"]] * 2
    assert len(kernel.cells) == len(cells.ran) == 6


def test_a_cell_gets_20_seconds_or_what_is_left() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    cells.run("print(1)", 60)
    cells.run("print(2)", 7)
    assert [limit for _, limit in kernel.cells] == [20, 7]
    assert kernel.openings[0][1] == 60


def test_with_no_time_left_no_cell_runs() -> None:
    kernel = Fake()
    assert Cells(two(), kernel).run("print(1)", 0) == _SAYS["no_more"]
    assert kernel.made == 0


def test_a_cell_without_code_is_not_run() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    for code in ("", " \n", "# only a word\n"):
        assert cells.run(code, 60) == _SAYS["empty"]
    assert kernel.made == len(cells.ran) == 0


def test_a_cell_that_stops_in_the_middle_is_not_run() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    for code in ("print(train.head(", "print('to"):
        answer = cells.run(code, 60)
        assert answer.startswith("(not run: the cell stops in the middle")
    assert "unterminated string" in answer
    assert kernel.made == 0


@pytest.mark.parametrize(
    "code",
    [
        "!pip install polars",
        "%pip install polars",
        "import subprocess\nsubprocess.run(['uv', 'pip', 'install', 'polars'])",
        "!pip list",
    ],
)
def test_a_cell_that_runs_an_installer_is_not_run(code: str) -> None:
    kernel = Fake()
    assert Cells(two(), kernel).run(code, 60) == _SAYS["installer"]
    assert kernel.made == 0


def test_the_same_cell_again_is_not_run_until_another_one_has() -> None:
    kernel = Fake(printed("40"), printed("60"), printed("20"))
    cells = Cells(two(), kernel)
    assert cells.run("# how many\nprint(len(train))", 60) == "40"
    assert cells.run("print(len(train))  \n\n# the same\n", 60) == _SAYS["again"]
    assert cells.run("train = train[train.wrong == 1]", 60) == "60"
    assert cells.run("print(len(train))", 60) == "20"
    assert len(kernel.cells) == 3


def test_a_cell_with_another_indent_is_another_cell() -> None:
    kernel = Fake(printed("40"), printed("1 2 3"))
    cells = Cells(two(), kernel)
    loop = "n = 0\nfor c in train.columns:\n    n += 1\n{}print(n)"
    assert cells.run(loop.format(""), 60) == "40"
    assert cells.run(loop.format("    "), 60) == "1 2 3"


def test_a_character_that_cannot_be_read_refuses_the_cell_and_not_the_session() -> None:
    kernel = Fake(printed("next"))
    cells = Cells(two(), kernel)
    assert cells.run("print('\ud83d')", 60) == _SAYS["unreadable"]
    assert cells.run("%time print('\ud83d')", 60) == _SAYS["unreadable"]
    assert kernel.made == 0
    assert cells.run("print('next')", 60) == "next"


def test_cells_that_are_not_run_are_not_counted() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    for n in range(6):
        for code in ("print(", "!pip list", f"print({n})", f"print({n})"):
            cells.run(code, 60)
    assert [code for code, _ in kernel.cells] == [f"print({n})" for n in range(6)]


def test_a_cell_over_its_limit_says_so_and_the_session_goes_on() -> None:
    kernel = Fake(printed("so far", timed_out=True), printed("next"))
    cells = Cells(two(), kernel)
    assert cells.run("slow()", 60).splitlines() == [
        "so far",
        "(the cell was stopped after 20 s. Do less in one cell.)",
    ]
    assert cells.run("print('next')", 60) == "next"
    assert len(kernel.openings) == 1


def test_after_a_restart_the_session_is_opened_again_and_the_answer_says_so() -> None:
    kernel = Fake(CellResult("", "", timed_out=True, restarted=True), printed("next"))
    cells = Cells(two(), kernel)
    answer = cells.run("slow()", 5)
    assert "stopped after 5 s" in answer
    assert answer.endswith(_SAYS["restarted"])
    assert (kernel.made, kernel.closed) == (1, 1)
    assert cells.run("print('next')", 5) == "next"
    assert (kernel.made, kernel.closed) == (2, 1)
    assert kernel.openings[0] == kernel.openings[1]


def test_a_python_that_ended_is_told_as_that_and_the_cell_can_be_sent_again() -> None:
    gone = CellResult("", "", timed_out=True, restarted=True, ended=True)
    kernel = Fake(gone, printed("40"))
    cells = Cells(two(), kernel)
    assert cells.run("print(len(train))", 60).splitlines() == [_SAYS["ended"], _SAYS["restarted"]]
    assert cells.run("print(len(train))", 60) == "40"
    assert kernel.made == 2


def test_after_a_restart_a_cell_can_be_sent_again_but_not_the_one_that_hung() -> None:
    kernel = Fake(CellResult("", ""), CellResult("", "", timed_out=True, restarted=True))
    cells = Cells(two(), kernel)
    cells.run("x = 1", 60)
    cells.run("slow(x)", 60)
    assert cells.run("slow(x)", 60) == _SAYS["again"]
    assert cells.run("x = 1", 60) != _SAYS["again"]


# ─── What the model reads ──────────────────────────────────────────────────


def test_what_is_printed_and_shown_comes_in_its_order_and_the_last_line_is_shown_too() -> None:
    outputs = [
        {"type": "stream", "name": "stdout", "text": "one\n"},
        {"type": "display_data", "data": {"text/plain": "   a\n0  1", "text/html": "<b>"}},
        {"type": "stream", "name": "stdout", "text": "two\n"},
        {"type": "execute_result", "data": {"text/plain": "three"}, "execution_count": 2},
    ]
    kernel = Fake(CellResult("one\ntwo\n", "", outputs=outputs))
    assert Cells(two(), kernel).run("f()", 60) == "one\n   a\n0  1\ntwo\nthree"


def test_a_cell_that_prints_nothing_says_so_and_a_warning_is_left_out() -> None:
    warned = [{"type": "stream", "name": "stderr", "text": "/Users/ann/x.py: UserWarning"}]
    kernel = Fake(CellResult("", "/Users/ann/x.py: UserWarning", outputs=warned))
    assert Cells(two(), kernel).run("x = 1", 60) == "(nothing printed)"


def test_a_magic_that_fails_says_so() -> None:
    said = "UsageError: Line magic function `%nosuch` not found.\n"
    warned = [{"type": "stream", "name": "stderr", "text": said}]
    kernel = Fake(CellResult("", said, outputs=warned))
    assert Cells(two(), kernel).run("%nosuch", 60) == said.strip()


def test_an_error_shows_the_line_of_the_cell_and_what_it_says_and_no_folder() -> None:
    kernel = Fake(
        raised(
            "\x1b[31m-----\x1b[39m",
            "KeyError      Traceback (most recent call last)",
            "File /Users/ann/.venv/pandas/frame.py:4330, in __getitem__(self, key)\n-> 4330 get",
            "KeyError: 'Tenure'",
            "\nThe above exception was the direct cause of the following exception:\n",
            "Cell \x1b[32mIn[2]\x1b[39m, line 2\n      1 x = 1\n----> 2 train['Tenure']\n",
            "File /Users/ann/.venv/pandas/frame.py:4330, in __getitem__(self, key)\n-> 4330 get",
            "\x1b[31mKeyError\x1b[39m: 'Tenure'",
            said="40\n",
        )
    )
    assert Cells(two(), kernel).run("x = 1\ntrain['Tenure']", 60).splitlines() == [
        "40",
        "Cell In[2], line 2",
        "      1 x = 1",
        "----> 2 train['Tenure']",
        "KeyError: 'Tenure'",
    ]


def test_an_error_with_no_lines_of_its_own_is_shown_as_it_is() -> None:
    kernel = Fake(CellResult("", "", error="MemoryError: no room"))
    assert Cells(two(), kernel).run("f()", 60) == "MemoryError: no room"


def test_a_long_print_is_cut_and_the_end_of_the_error_stays() -> None:
    error = raised("ValueError: " + "x" * 5_000 + " the end", said="first\n" + "y" * 9_000)
    kernel = Fake(error, printed("z" * 3_000), printed("z" * 9_000, timed_out=True))
    cells = Cells(two(), kernel)
    failed, whole, stopped = (cells.run(f"f({n})", 60) for n in range(3))
    assert failed.startswith("first\nyyy")
    assert "\n(cut here: print less)\nxxx" in failed
    assert failed.endswith("xxx the end")
    assert whole == "z" * 2_976 + "\n(cut here: print less)"
    assert stopped.endswith("Do less in one cell.)")
    assert max(map(len, (failed, whole, stopped))) <= 3_000


def test_what_fits_is_not_cut() -> None:
    assert Cells(two(), Fake(printed("z" * 2_900))).run("f()", 60) == "z" * 2_900


# ─── Trouble ───────────────────────────────────────────────────────────────


BROKEN = CellResult("", "", error="ModuleNotFoundError: No module named 'pandas'")
HUNG = CellResult("", "", timed_out=True, restarted=True)


@pytest.mark.parametrize(
    ("plays", "of"),
    [
        ([], {"starts": RuntimeError("the kernel did not start: no room")}),
        ([], {"opens": [BROKEN]}),
        ([], {"opens": [CellResult("", "", timed_out=True)]}),
        ([RuntimeError("the kernel did not start again: no room")], {}),
    ],
    ids=["no start", "no pandas", "a slow opening", "no restart"],
)
def test_a_kernel_that_fails_is_closed_and_not_asked_again(
    plays: list[Any], of: dict[str, Any]
) -> None:
    kernel = Fake(*plays, **of)
    cells = Cells(two(), kernel)
    assert cells.run("print(1)", 60) == _SAYS["not_there"]
    asked = len(kernel.cells) + len(kernel.openings)
    assert cells.run("print(2)", 60) == _SAYS["not_there"]
    assert (kernel.made, kernel.closed) == (1, 1)
    assert len(kernel.cells) + len(kernel.openings) == asked


def test_a_session_that_does_not_open_again_is_not_asked_a_third_time() -> None:
    kernel = Fake(HUNG, opens=[CellResult("", ""), BROKEN])
    cells = Cells(two(), kernel)
    assert cells.run("slow()", 60) != _SAYS["not_there"]
    assert [cells.run(f"print({n})", 60) for n in range(2)] == [_SAYS["not_there"]] * 2
    assert (kernel.made, kernel.closed) == (2, 2)


def test_a_kernel_that_cannot_be_made_is_asked_for_once() -> None:
    asked = []

    def none() -> Fake:
        asked.append(1)
        raise OSError("no such file: python")

    cells = Cells(two(), none)
    assert [cells.run(f"print({n})", 60) for n in range(2)] == [_SAYS["not_there"]] * 2
    assert len(asked) == 1
    cells.close()


def test_ctrl_c_gets_through_and_the_session_can_still_be_closed() -> None:
    for kernel in (Fake(KeyboardInterrupt()), Fake(starts=KeyboardInterrupt())):
        cells = Cells(two(), kernel)
        with pytest.raises(KeyboardInterrupt):
            cells.run("slow()", 60)
        cells.close()
        assert kernel.closed == 1


def test_closing_twice_or_with_nothing_started_is_fine_and_ends_the_session() -> None:
    kernel = Fake()
    cells = Cells(two(), kernel)
    cells.close()
    assert cells.run("print(1)", 60) == _SAYS["not_there"]
    assert (kernel.made, kernel.closed) == (0, 0)

    cells = Cells(two(), kernel)
    cells.run("print(1)", 60)
    cells.close()
    cells.close()
    assert kernel.closed == 1
    assert cells.run("print(2)", 60) == _SAYS["not_there"]
    assert [cell.code for cell in cells.ran] == ["print(1)"]


def test_a_kernel_that_cannot_be_closed_raises_nothing() -> None:
    class Stuck(Fake):
        def close(self) -> None:
            raise OSError("still there")

    cells = Cells(two(), Stuck())
    cells.run("print(1)", 60)
    cells.close()


def test_what_it_ran_is_kept_for_the_notebook_and_the_opening_cell_is_not(tmp_path: Path) -> None:
    kernel = Fake(printed("40"), raised("KeyError: 'x'"))
    cells = Cells(two(), kernel)
    for code in ("print(len(train))", "print(", "train['x']"):
        cells.run(code, 60)
    assert [(cell.code, cell.source, cell.error) for cell in cells.ran] == [
        ("print(len(train))", "agent", None),
        ("train['x']", "agent", "KeyError: 'x'"),
    ]
    assert cells.ran[0].outputs == printed("40").outputs
    cells.close()
    assert save_eval_builder(tmp_path, cells) == tmp_path / "eval_builder.ipynb"


def test_the_notebook_says_that_a_cell_was_stopped(tmp_path: Path) -> None:
    cells = Cells(two(), Fake(printed("so far", timed_out=True, restarted=True)))
    cells.run("slow()", 60)
    path = save_eval_builder(tmp_path, cells)
    assert path is not None
    shown = nbformat.read(path, as_version=4).cells[-1].outputs
    assert [(o.name, o.text) for o in shown] == [
        ("stdout", "so far"),
        ("stderr", f"{_SAYS['too_long'].format(seconds=20)}\n{_SAYS['restarted']}\n"),
    ]


# ─── A real kernel ─────────────────────────────────────────────────────────


def leaky() -> Look:
    """A table whose holdout would show wherever it got out: its labels, its towns, its numbers
    and how many rows it has are in no training row."""
    train = pd.DataFrame({"a": range(40), "town": ["Pune", "Goa"] * 20, "y": [0, 1] * 20})
    rows = 211
    holdout = pd.DataFrame(
        {"a": range(90_000, 90_000 + rows), "town": "Zanzibar", "y": [777] * (rows - 1) + [0]}
    )
    return beside(dataset_from_frames(train, holdout, "y"), lambda label: 1 - label)


def test_no_word_and_no_count_of_the_holdout_gets_into_the_session_or_out_of_it() -> None:
    given: list[str] = []

    class Watched(LocalKernel):
        def start(self, inputs: dict[str, bytes]) -> None:
            given.extend([*inputs, *(data.decode() for data in inputs.values())])
            super().start(inputs)

        def run_cell(self, code: str, *, timeout: float) -> CellResult:
            given.append(code)
            return super().run_cell(code, timeout=timeout)

    look = leaky()
    cells = Cells(look, Watched)
    try:
        folder = cells.run("import os\nsorted(os.listdir('.'))", 60)
        names = cells.run("[n for n in dir() if n[0] != '_']", 60)
        answers = [
            cells.run("print(open('train.csv').read())\ntrain.to_string()", 60),
            cells.run("train.describe(include='all').to_string()", 60),
            cells.run("train.groupby('town').wrong.agg(['size', 'mean'])", 60),
        ]
    finally:
        cells.close()
    assert folder == "['train.csv']"
    assert {"pd", "np", "train"} <= set(names.replace("'", " ").replace(",", " ").split())
    assert "Goa" in answers[0]
    told = "\n".join([*given, folder, names, *answers, cells.said, cells.missed, str(cells.labels)])
    for word in ("Zanzibar", "777", "210", "211", "251", "9000", "9010", "holdout", "test"):
        assert word not in told, word


def test_a_real_session_keeps_its_variables_and_shows_its_last_line_and_its_errors() -> None:
    cells = Cells(two(), LocalKernel)
    try:
        assert cells.run("missed = train[train.wrong == 1]\nprint(len(missed))", 60) == "14"
        assert cells.run("bool(missed.y.ne(missed.base_said).all()), len(np.arange(4))", 60) == (
            "(True, 4)"
        )
        error = cells.run("x = 1\ntrain['nothere']", 60)
    finally:
        cells.close()
    assert "----> 2 train['nothere']" in error
    assert error.endswith("KeyError: 'nothere'")
    assert "site-packages" not in error


def test_a_python_that_dies_is_there_again_with_the_rows_it_had_at_first() -> None:
    cells = Cells(two(), LocalKernel)
    try:
        cells.run("train[train.wrong == 1].to_csv('train.csv', index=False)", 60)
        started = time.monotonic()
        died = cells.run("import os\nos._exit(1)", 60)
        took = time.monotonic() - started
        after = cells.run("len(train), int(train.wrong.sum())", 60)
    finally:
        cells.close()
    assert died.splitlines() == [_SAYS["ended"], _SAYS["restarted"]]
    assert took < 15
    assert after == "(40, 14)"


@sandboxed
def test_a_cell_cannot_open_the_users_own_file(tmp_path: Path) -> None:
    own = tmp_path / "churn.csv"
    own.write_text("town\nZanzibar\n")
    guard = confine.Confinement(protected=(own,))
    cells = Cells(two(), lambda: LocalKernel(confinement=guard))
    try:
        refused = cells.run(f"print(open({str(own)!r}).read())", 60)
        rows = cells.run("len(train)", 60)
    finally:
        cells.close()
    assert "PermissionError: [Errno 1] Operation not permitted" in refused
    assert "Zanzibar" not in refused
    assert rows == "40"


def test_a_cell_that_hangs_is_stopped_and_train_is_there_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(compute_kernel, "INTERRUPT_SETTLE_SECONDS", 0.2)
    cells = Cells(two(), LocalKernel)
    try:
        cells.run("kept = 1\ndel train['a']", 60)
        monkeypatch.setattr(eval_cells, "CELL_SECONDS", 1.0)
        hung = cells.run(
            "import signal, time\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "while True: time.sleep(0.05)",
            60,
        )
        monkeypatch.setattr(eval_cells, "CELL_SECONDS", 20.0)
        after = cells.run("'kept' in dir(), 'a' in train", 60)
    finally:
        cells.close()
    assert hung.splitlines() == [
        "(the cell was stopped after 1 s. Do less in one cell.)",
        _SAYS["restarted"],
    ]
    assert after == "(False, True)"
