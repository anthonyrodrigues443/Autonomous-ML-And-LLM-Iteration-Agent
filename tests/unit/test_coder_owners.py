"""The Coder's session and its notebook where whole patients are held back, with a scripted model
in the place of the LLM."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import textwrap
from typing import TYPE_CHECKING, Any

import nbformat
import numpy as np
import pandas as pd
import pytest

from iterate.adapters.compute.kernel import LocalKernel
from iterate.adapters.data.tabular import load_csv, with_smaller_holdout
from iterate.core import codegen
from iterate.core.coder import CodingAgent, _build_messages
from iterate.deliver.notebook import (
    build_notebook,
    build_session_notebook,
    save_inputs,
    save_notebook,
)
from iterate.schemas.experiment import Candidate, Experiment
from iterate.schemas.llm import ChatResponse, Message, ToolCall
from tests.unit.prompt_fixtures import InProcessKernel, keep_import_hooks

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.coder import CodingResult

_HOW_MANY = 60


def _visits() -> pd.DataFrame:
    """Six visits of each patient in no order, and a patient's own risk in the label."""
    rng = np.random.default_rng(3)
    who = rng.permutation(np.repeat(np.arange(_HOW_MANY), 6))
    rows = pd.DataFrame(
        {
            "patient_id": [f"PATIENT-{one:03d}" for one in who],
            "age": rng.integers(20, 90, len(who)),
            "dose": rng.normal(size=len(who)).round(3),
            "ward": rng.choice(["north", "south", "east"], len(who)),
        }
    )
    risk = rng.normal(size=_HOW_MANY)[who]
    rows["sick"] = np.where(rows["dose"] + risk > 0, "yes", "no")
    rows["days"] = (5 + rows["dose"] + risk).round(2)
    return rows


def _file(tmp_path: Path, target: str = "sick") -> Path:
    path = tmp_path / "visits.csv"
    _visits().drop(columns={"sick": "days", "days": "sick"}[target]).to_csv(path, index=False)
    return path


def _table(tmp_path: Path, target: str = "sick") -> TabularDataset:
    return load_csv(_file(tmp_path, target), target=target, split_by="patient_id")


class _Model:
    """Runs these cells, then finishes."""

    model = "fake-model"

    def __init__(self, *cells: str) -> None:
        self._cells = [*cells]
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], **_: Any) -> ChatResponse:
        self.calls.append([*messages])
        name, of = ("run_cell", {"code": self._cells.pop(0)}) if self._cells else ("finish", {})
        return ChatResponse(
            model=self.model, tool_calls=[ToolCall(id="c", name=name, arguments=of)]
        )

    def read(self) -> str:
        return "\n".join(m.model_dump_json() for call in self.calls for m in call)


def _session(
    dataset: TabularDataset, *cells: str, kernel: Any = None, **of: Any
) -> tuple[CodingResult, _Model]:
    model = _Model(*cells)
    agent = CodingAgent(model, kernel or LocalKernel(), metric="f1_macro")  # type: ignore[arg-type]
    return agent.run(dataset=dataset, brief="b", experiment_id="e", **of), model


def _worked_cells(owner: str) -> list[str]:
    """Cells A to G as the prompt shows them, which is what a small model copies."""
    shown = re.findall(r"^Cell [A-G].*\n((?:    .*\n)+)", _told(owner=owner), re.M)
    assert len(shown) == 7
    return [textwrap.dedent(cell) for cell in shown]


_TELL = "print(''.join(str(int(one)) for one in VAL))\nprint(X_train['dose'].round(3).tolist())"
_WRITE = (
    "from sklearn.linear_model import LogisticRegression\n"
    "model = LogisticRegression().fit(X_train[~VAL][['age', 'dose']], y_train[~VAL])\n"
    "print('val', model.score(X_train[VAL][['age', 'dose']], y_train[VAL]))\n"
    "pd.Series(model.predict(X_holdout[['age', 'dose']]))"
    ".to_csv('predictions.csv', index=False, header=False)"
)


def _whole(dataset: TabularDataset, val: np.ndarray) -> bool:
    """Whether about a fifth of the training rows is marked, and no patient is on both sides."""
    whose = dataset.owners_of(dataset.train_features)
    assert whose is not None
    assert 0.1 < val.mean() < 0.3
    return not {*whose[val]} & {*whose[~val]}


def test_the_fifth_cell_still_has_validation_rows_of_whole_patients(tmp_path: Path) -> None:
    dataset = _table(tmp_path)

    done, model = _session(
        dataset,
        "X_train['dose'] = 0\nX_train.drop(X_train.index[:40], inplace=True)",
        "VAL[:] = False",
        "VAL ^= True",
        "print(len(X_train))",
        _TELL,
        _WRITE,
    )

    assert done.result.succeeded, done.result.error
    fifth = [c for c in done.cells if c.source == "agent"][4]
    marks, doses = fifth.stdout.splitlines()
    val = np.array([one == "1" for one in marks])
    assert _whole(dataset, val)
    # The marks are those of these rows, in this order.
    assert json.loads(doses) == dataset.train_features["dose"].tolist()
    # By rows nearly every patient has a row on both sides.
    by_rows = np.random.default_rng(0).permutation(val)
    assert not _whole(dataset, by_rows)
    assert "PATIENT-" not in model.read()


def test_a_kernel_that_starts_anew_has_them_too(tmp_path: Path) -> None:
    done, _ = _session(_table(tmp_path), "import os\nos._exit(1)", _TELL, _WRITE)

    assert [c.source for c in done.cells].count("preamble") == 2
    assert done.result.succeeded, done.result.error
    assert not [c.error for c in done.cells if c.source == "agent"][1]


def test_a_best_that_reads_them_is_banked_as_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_import_hooks(monkeypatch)
    kernel = InProcessKernel(tmp_path / "kernel")

    done, _ = _session(_table(tmp_path), "VAL = None", kernel=kernel, starting_code=_WRITE)

    (floor,) = [c for c in done.cells if c.source == "fallback"]
    assert (floor.code, floor.error) == (_WRITE, None)
    assert done.result.succeeded


def test_a_look_at_the_data_has_them_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keep_import_hooks(monkeypatch)
    model, kernel = _Model("print('rows to validate on:', VAL.any())"), tmp_path / "kernel"
    agent = CodingAgent(model, InProcessKernel(kernel), metric="f1_macro")  # type: ignore[arg-type]

    assert "rows to validate on: True" in agent.inspect(dataset=_table(tmp_path))


@pytest.mark.parametrize("target", ["sick", "days"])
def test_the_session_files_say_which_rows_and_nothing_of_whose(tmp_path: Path, target: str) -> None:
    dataset = _table(tmp_path, target)

    files = codegen.build_inputs(dataset)

    val = np.array(json.loads(files[codegen.META_JSON])["val"], dtype=bool)
    assert _whole(dataset, val)
    assert not any(b"PATIENT-" in data or b"patient_id" in data for data in files.values())
    # Each session of a run compares its models on the same rows, on a part of the holdout too.
    again = codegen.build_inputs(with_smaller_holdout(dataset, 30))
    assert again[codegen.META_JSON] == files[codegen.META_JSON]


def test_the_prompts_own_cells_run_and_so_does_the_notebook_with_the_scored_answers(
    tmp_path: Path,
) -> None:
    dataset = _table(tmp_path)
    done, model = _session(dataset, *_worked_cells(dataset.owner))
    assert done.result.metrics is not None, done.result.error
    assert not [c.error for c in done.cells if c.error]

    folder = tmp_path / "run"
    score = done.result.metrics.primary_value
    node = build_session_notebook(
        done.cells, title="t", metric="f1_macro", score=score, owner=dataset.owner
    )
    path = save_notebook(node, folder / "best.ipynb")
    save_inputs(folder, codegen.build_inputs(dataset))

    kernel = LocalKernel()
    kernel.start({p.name: p.read_bytes() for p in folder.iterdir() if p != path})
    try:
        for cell in nbformat.read(path, as_version=4).cells:
            if cell.cell_type == "code":
                ran = kernel.run_cell(cell.source, timeout=60)
                assert ran.ok, ran.error
        answers = kernel.read_output(codegen.PREDICTIONS_CSV)
    finally:
        kernel.close()
    assert answers is not None
    assert hashlib.sha256(answers).hexdigest() == done.predictions_sha256
    again = codegen.score_predictions(dataset, answers, metric="f1_macro", experiment_id="e")
    assert again.metrics is not None
    assert again.metrics.primary_value == score

    text = path.read_text()
    assert "**Split by patient_id:** rows that share one are all on one side" in text
    assert "PATIENT-" not in text + model.read()


def test_the_notebook_of_one_script_loads_the_same_split(tmp_path: Path) -> None:
    dataset = _table(tmp_path)
    code = (
        "from sklearn.linear_model import LogisticRegression\n"
        "def train_and_predict(X_train, y_train, X_holdout):\n"
        "    model = LogisticRegression().fit(X_train[['age', 'dose']], y_train)\n"
        "    return model.predict(X_holdout[['age', 'dose']])"
    )
    node = build_notebook(
        _tried(code=code),
        data_path=str(tmp_path / "visits.csv"),
        target="sick",
        metric="f1_macro",
        split_by="patient_id",
    )

    assert "**Split by patient_id:**" in node.cells[0].source
    ran: dict[str, Any] = {}
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        for cell in node.cells:
            if cell.cell_type == "code":
                exec(cell.source, ran)
    assert "f1_macro" in printed.getvalue()
    pd.testing.assert_frame_equal(ran["X_holdout"], dataset.test_features)
    pd.testing.assert_series_equal(ran["y_holdout"], dataset.test_target)
    who = _visits()["patient_id"]
    assert not {*who[ran["X_train"].index]} & {*who[ran["X_holdout"].index]}


def test_the_load_cell_leaves_a_column_out_and_holds_patients_back(tmp_path: Path) -> None:
    path = _file(tmp_path)
    data = load_csv(path, target="sick", drop=["ward"], split_by="patient_id")
    how: dict[str, Any] = {"drop": ["ward"], "split_by": "patient_id"}
    node = build_notebook(
        _tried(code="x = 1"), data_path=str(path), target="sick", metric="f1_macro", **how
    )
    ran: dict[str, Any] = {}
    exec(next(cell.source for cell in node.cells if cell.source.startswith("# Load the")), ran)
    pd.testing.assert_frame_equal(ran["X_holdout"], data.test_features)


def test_a_notebook_names_an_owner_inside_an_id_as_the_screen_does(tmp_path: Path) -> None:
    rows = _visits()
    each = rows.groupby("patient_id").cumcount()
    rows["Image ID"] = rows["patient_id"].str.replace("-", "") + "_" + each.astype(str)
    path = tmp_path / "images.csv"
    rows.drop(columns=["patient_id", "days"]).to_csv(path, index=False)
    dataset = load_csv(path, target="sick", split_by="Image ID")
    assert dataset.owner == "the start of Image ID"

    node = build_notebook(
        _tried(code="x = 1"),
        data_path=str(path),
        target="sick",
        metric="f1_macro",
        split_by="Image ID",
        owner=dataset.owner,
    )

    assert "**Split by the start of Image ID:**" in node.cells[0].source
    ran: dict[str, Any] = {}
    exec(next(c.source for c in node.cells if c.source.startswith("# Load the")), ran)
    who = rows["patient_id"]
    assert not {*who[ran["X_train"].index]} & {*who[ran["X_holdout"].index]}
    assert "Image ID" not in ran["X_train"]


def _tried(**changes: Any) -> Experiment:
    candidate = Candidate(description="a try", changes=changes, rationale="r")
    return Experiment(target="sick", hypothesis="h", candidate=candidate, iteration=1)


# ─── what the Coder is told ───


_OPENING: dict[str, Any] = {
    "data_summary": "S",
    "direction": "maximize",
    "brief": "b",
    "preamble_output": "loaded",
}


def _told(**of: Any) -> str:
    said = _build_messages(**{**_OPENING, "metric": "f1_macro", **of})
    return "\n=====\n".join(str(m.content) for m in said)


def test_the_coder_is_told_to_use_them_on_such_a_run_alone() -> None:
    whole, by_rows = _told(owner="patient_id"), _told()

    assert "VAL" not in by_rows
    assert "Rows that share patient_id belong together" in whole
    assert (
        "Xa_raw, Xb_raw, ya, yb = X_train[~VAL], X_train[VAL], y_train[~VAL], y_train[VAL]" in whole
    )
    # A split of its own stands there as what not to do, and nowhere as what to do.
    assert whole.count("train_test_split") == 1
    assert "NEVER make a split or folds of your own (train_test_split," in whole
    assert "stratified for classification" not in whole


def test_a_line_break_in_the_columns_name_breaks_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_import_hooks(monkeypatch)
    path = tmp_path / "visits.csv"
    rows = _visits().drop(columns="days").rename(columns={"patient_id": "patient\nid"})
    rows.to_csv(path, index=False)
    dataset = load_csv(path, target="sick", split_by="patient\nid")

    done, model = _session(dataset, _WRITE, kernel=InProcessKernel(tmp_path / "kernel"))

    assert "rows that share patient id are" in done.cells[0].stdout
    assert "Rows that share patient id belong together" in str(model.calls[0][0].content)


def test_the_best_is_cut_the_same_way_as_on_a_run_by_rows() -> None:
    """The code a next session starts from, and what is said of an earlier try."""
    cut = []
    for owner in ("", "patient_id"):
        cells = _worked_cells(owner)
        tried = "from sklearn.tree import DecisionTreeClassifier\ntree = DecisionTreeClassifier()"
        found = codegen.cut_to_the_answers([*cells[:6], tried, cells[6]], {5: "val 0.6123"})
        assert found is not None
        assert "DecisionTree" not in found[0]
        split = cells[1].splitlines()[:-1]
        cut.append(([line for line in found[0].splitlines() if line not in split], *found[1:]))
    assert cut[0] == cut[1]


# ─── a run by rows ───


def _digest(*parts: str | bytes) -> str:
    each = (part if isinstance(part, bytes) else part.encode() for part in parts)
    return hashlib.sha256(b"\0".join(each)).hexdigest()[:16]


# What main 7f34820, the last commit before a split could go by an owner, gives on a run by rows.
# Where its words are meant to change, record them anew.
_ON_MAIN = {
    "preamble": "94f80ed5331181f8",
    "labels": "9e34eb123eae1280",
    "a number": "ae20163374a919ba",
    "files": "b9dd2d2039dfd796",
    "session": "751cf7921c41295e",
    "notebook": "1d8dc1bf8c3e83b4",
}


def test_a_run_by_rows_is_byte_for_byte_what_it_was(tmp_path: Path) -> None:
    dataset = load_csv(_file(tmp_path), target="sick")
    files = codegen.build_inputs(dataset)
    done, model = _session(
        dataset,
        "print(X_train.shape)",
        "pd.Series(['no'] * len(X_holdout)).to_csv('predictions.csv', index=False, header=False)",
    )
    node = build_session_notebook(done.cells, title="t", metric="f1_macro", hypothesis="h")
    # nbformat gives each cell an id by luck.
    text = "\n".join(x for x in nbformat.writes(node).splitlines() if '"id": "' not in x)

    assert {
        "preamble": _digest(codegen.session_preamble()),
        "labels": _digest(_told()),
        "a number": _digest(_told(metric="mae", direction="minimize")),
        "files": _digest(*(files[name] for name in sorted(files))),
        "session": _digest(*(str(m.content) for m in model.calls[0])),
        "notebook": _digest(text),
    } == _ON_MAIN
