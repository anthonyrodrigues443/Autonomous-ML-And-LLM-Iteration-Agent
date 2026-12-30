"""What the next try of a table run starts from, and what the harness says of the best and of
what was tried. Each case is one of the night of Dec 29 or stands for an ordinary session."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import codegen, dossier
from iterate.core.agent_loop import _to_start_from, _winning_code
from iterate.core.coder import CodingAgent, _build_messages
from iterate.core.scoring import direction
from iterate.core.supervisor import (
    Supervisor,
    _drops_what_is_gone,
    _fallback_move,
    _has_a_wide_column,
    _lever_ledger,
    _recommissions_banked_work,
    _so_far,
    _technique_table,
    canonical_moves,
    run_ledger,
)
from iterate.schemas.experiment import (
    Candidate,
    Experiment,
    ExperimentDigest,
    ExperimentResult,
    Metrics,
)
from tests.unit.prompt_fixtures import InProcessKernel, keep_import_hooks
from tests.unit.test_coder import _dataset, _run, _StopsAnswering
from tests.unit.test_supervisor import _FakeLLM, _plan

if TYPE_CHECKING:
    from pathlib import Path

SPLIT = """from sklearn.model_selection import train_test_split
Xa_raw, Xb_raw, ya, yb = train_test_split(X_train, y_train, test_size=0.2, random_state=0)"""
ONE_HOT = """from sklearn.preprocessing import OneHotEncoder
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
Xa = pd.DataFrame(enc.fit_transform(Xa_raw)); Xb = pd.DataFrame(enc.transform(Xb_raw))"""
TOOLS = """from sklearn.ensemble import HistGradientBoostingRegressor as Boost
from sklearn.metrics import mean_absolute_error as mae"""
PLAIN = """model = Boost(random_state=42).fit(Xa, ya)
print('val', mae(yb, model.predict(Xb)))"""
TARGET = """from sklearn.preprocessing import TargetEncoder
te = TargetEncoder(random_state=42)
Xa_te = pd.DataFrame(te.fit_transform(Xa_raw, ya))
Xb_te = pd.DataFrame(te.transform(Xb_raw))"""
BETTER = """best = Boost(random_state=42).fit(Xa_te, ya)
print('val te', mae(yb, best.predict(Xb_te)))"""
WRITE = """Xh_te = pd.DataFrame(te.transform(X_holdout))
pd.Series(best.predict(Xh_te)).to_csv('predictions.csv', index=False, header=False)"""
NIGHT = [
    ("import pandas as pd", ""),
    (SPLIT, "(833, 12)"),
    (ONE_HOT, ""),
    (f"{TOOLS}\n{PLAIN}", "val 237.8142"),
    (TARGET, ""),
    (BETTER, "val te 166.5629"),
    (WRITE, "saved"),
]
HANDED_ON = "\n\n".join(["import pandas as pd", SPLIT, TOOLS, TARGET, BETTER, WRITE])
FOREST = "from sklearn.ensemble import RandomForestRegressor as Forest"


def _try(
    cells: list[tuple[str, str]],
    score: float = 172.0,
    *,
    metric: str = "mae",
    order: str = "",
    iteration: int = 1,
    title: str = "a try",
) -> Experiment:
    kept = [{"code": c, "stdout": out, "source": "agent", "error": None} for c, out in cells]
    code = "\n\n".join(c for c, _ in cells)
    return Experiment(
        candidate=Candidate(
            description=title, changes={"code": code, "cells": kept}, rationale=order
        ),
        target="tabular-model",
        hypothesis=order,
        status="completed",
        iteration=iteration,
        digest=ExperimentDigest(techniques=codegen.components_used(code), score=score),
        result=ExperimentResult(
            experiment_id="e",
            metrics=Metrics(
                values={metric: score}, primary=metric, direction=direction(metric), n_samples=9
            ),
        ),
    )


def test_the_next_try_gets_the_winner_and_what_it_printed_without_what_it_beat() -> None:
    code, line = _to_start_from(_try(NIGHT), "tabular")
    assert line == "val te 166.5629"
    assert code == HANDED_ON


def test_code_that_cannot_be_read_goes_on_whole_and_costs_no_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: object) -> None:
        raise RecursionError

    monkeypatch.setattr(codegen, "cut_to_the_answers", broken)
    best = _try(NIGHT)
    assert _to_start_from(best, "tabular") == (_winning_code(best), None)


def test_a_cell_that_was_sent_indented_goes_on_whole() -> None:
    best = _try([*NIGHT[:4], ("    " + TARGET.replace("\n", "\n    "), ""), *NIGHT[5:]])
    assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)


@pytest.mark.parametrize("family", ["prompt", "vision"])
def test_a_prompt_or_a_photo_try_is_handed_on_as_before(family: str) -> None:
    best = _try(NIGHT)
    assert _to_start_from(best, family) == (_winning_code(best), None)
    assert _to_start_from(None, "tabular") == (None, None)


@pytest.mark.parametrize(
    "cells",
    [
        [*NIGHT[:-1], (WRITE.replace("to_csv", "head"), "")],
        [*NIGHT[:5], (BETTER.replace("print(", "_ = ("), ""), (WRITE, "saved")],
        [*NIGHT[:5], ("%time Xa_te['r'] = 1", ""), *NIGHT[5:]],
        [*NIGHT[:2], *NIGHT[5:]],
        [*NIGHT[:-1], (WRITE.replace("best.predict", "Boost().fit(Xa_te, ya).predict"), "")],
        [*NIGHT[:5], ("Xa_te['e'] = pd.read_csv('extra.csv')['e']", ""), *NIGHT[5:]],
    ],
    ids=[
        *("no answers", "no score", "a magic", "a name nobody made", "another model writes"),
        "a file nobody wrote",
    ],
)
def test_the_whole_code_goes_on_where_the_cells_do_not_show_what_counts(
    cells: list[tuple[str, str]],
) -> None:
    best = _try(cells)
    assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)


def test_a_loser_under_the_winners_name_is_left_out_too() -> None:
    under_one_name = [(code.replace("best", "model"), out) for code, out in NIGHT]
    code, line = dossier.to_build_on(_try(under_one_name))
    assert (code, line) == (HANDED_ON.replace("best", "model"), "val te 166.5629")


def test_two_statements_on_one_line_are_told_apart() -> None:
    write = WRITE.replace("te.", "enc.").replace("best", "model")
    code, line = dossier.to_build_on(_try([*NIGHT[:4], (write, "")], 229.8))
    assert line == "val 237.8142"
    assert code is not None
    assert code.count("Xa = pd.DataFrame(enc.fit_transform(Xa_raw))") == 1
    assert code.count("Xb = pd.DataFrame(enc.transform(Xb_raw))") == 1


@pytest.mark.parametrize(
    "step",
    [
        "for df in (Xa_te, Xb_te):\n    df['r'] = df[0] / df[1]",
        "def add(df):\n    df['r'] = df[0] / df[1]\nadd(Xa_te)\nadd(Xb_te)",
        "te.set_output(transform='pandas')",
        "del Xa_te[0]",
        "Xa_te.drop(columns=[0], inplace=True)",
        "frames = [Xa_te, Xb_te]\nfor df in frames:\n    df['r'] = df[0] / df[1]",
        "def add(df):\n    df['r'] = df[0] / df[1]\nfor df in (Xa_te, Xb_te):\n    add(df)",
        "def ratio(df):\n    df['r'] = df[0] / df[1]\ndef add(df):\n    ratio(df)\nadd(Xa_te)",
        "def add():\n    Xa_te['r'] = 1\n    Xb_te['r'] = 1\nadd()",
        "def add(*frames):\n    for df in frames:\n        df['r'] = 1\nadd(Xa_te, Xb_te)",
        "Fa = Xa_te\nFa['r'] = 1",
        "_ = [df.drop(columns=[0], inplace=True) for df in (Xa_te, Xb_te)]",
        "out = set()\nfor c in (0, 1):\n    out.add(c)\nXa_te = Xa_te.drop(columns=out)",
        "np.random.shuffle(Xa_te)",
        "np.negative(Xa_te, out=Xa_te)",
        "from sklearn import set_config\nset_config(transform_output='pandas')",
        "rng = np.random.default_rng(0)\nnext_one = rng.random()\nXa_te['r'] = rng.random(833)",
        "import functools\n@functools.cache\ndef one():\n    return 1\nXa_te['r'] = one()",
    ],
    ids=[
        *("a loop", "a function", "a setting", "del", "in place", "a list of frames"),
        *("a function in a loop", "a function in a function", "a function on the session's names"),
        "a function on any number of frames",
        *("a second name", "a comprehension", "a set that a loop fills", "a shuffle", "out"),
        *("a setting for all", "a stream of draws", "a decorated function"),
    ],
)
def test_what_changes_a_frame_or_a_step_in_place_is_handed_on(step: str) -> None:
    code, line = dossier.to_build_on(_try([*NIGHT[:5], (step, ""), *NIGHT[5:]]))
    assert line == "val te 166.5629"
    assert code is not None
    assert step in code.replace("\n\n", "\n")


@pytest.mark.parametrize(
    ("start", "asks"),
    [
        (
            "best = Boost()\nmodels = {'a': best}\nfor m in models.values():\n    m.fit(Xa_te, ya)",
            "",
        ),
        (
            "best = Boost()\nmodels = []\nmodels.append(best)\nfor m in models:\n    m.fit(Xa_te, ya)",
            "",
        ),
        (
            "from sklearn.pipeline import make_pipeline\nbest = Boost()\n"
            "steps = make_pipeline(best)\nsteps.fit(Xa_te, ya)",
            "",
        ),
        (
            "cols = [0, 1]\ndef pick(df):\n    return df[cols]\ndef ask(df):\n    return pick(df)",
            "ask",
        ),
    ],
    ids=["in a dict", "in a list", "in a pipeline", "read when it is called"],
)
def test_what_a_model_was_made_by_under_another_name_is_handed_on(start: str, asks: str) -> None:
    fits = f"{BETTER.splitlines()[0]}\ncols = [0]" if asks else "print('fitted')"
    tell, write = BETTER.splitlines()[1], WRITE
    if asks:
        tell, write = (
            tell.replace("Xb_te", "ask(Xb_te)"),
            WRITE.replace("(Xh_te))", "(ask(Xh_te)))"),
        )
    cells = [*NIGHT[:2], (TOOLS, ""), NIGHT[4], (start, ""), (fits, ""), (tell, "val te 166.5")]
    code, line = dossier.to_build_on(_try([*cells, (write, "")]))
    assert line == "val te 166.5"
    assert code is not None
    assert start.splitlines()[-1] in code
    assert not asks or "cols = [0]\n" in code


def test_a_function_that_was_written_again_counts_as_it_was_first_too() -> None:
    first = "def add(df):\n    df['r'] = 1\nadd(Xa_te)"
    again = "def add(df):\n    df = df.copy()\n    df['r'] = 2\n    return df\nXc = add(Xa_te)"
    cells = [*NIGHT[:5], (first, ""), NIGHT[5], (again, ""), NIGHT[6]]
    code, _ = dossier.to_build_on(_try(cells))
    assert code is not None
    assert first in code


ALSO = "pd.Series(model.predict(X_holdout)).to_csv('predictions.csv', index=False, header=False)"


@pytest.mark.parametrize(
    ("save", "call"),
    [
        ("def save(p, path):", "save(best.predict(Xh_te), 'predictions.csv')"),
        ("def save(p, path='predictions.csv'):", "save(best.predict(Xh_te))"),
    ],
    ids=["handed", "by default"],
)
def test_a_write_by_a_function_that_gets_the_files_name_is_seen(save: str, call: str) -> None:
    save += "\n    pd.Series(p).to_csv(path, index=False, header=False)"
    last = f"{WRITE.splitlines()[0]}\n{save}\n{call}"
    code, line = dossier.to_build_on(_try([*NIGHT[:4], (ALSO, ""), *NIGHT[4:6], (last, "")]))
    assert (line, code) == ("val te 166.5629", HANDED_ON.replace(WRITE, last))


@pytest.mark.parametrize("path", ["'predictions.csv'", "Path('.') / 'predictions.csv'"])
def test_the_whole_code_goes_on_where_a_write_may_not_be_seen(path: str) -> None:
    last = f"path = {path}\npd.Series(best.predict(Xh_te)).to_csv(path)"
    best = _try([*NIGHT[:4], (ALSO, ""), *NIGHT[4:6], (last, "")])
    assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)


@pytest.mark.parametrize("file", ["predictions.csv", "first.csv"])
def test_answers_that_are_read_back_are_handed_on_with_the_model_that_wrote_them(file: str) -> None:
    first = ALSO.replace("predictions.csv", file)
    both = "print('val both', mae(yb, model.predict(Xb) + best.predict(Xb_te)))"
    last = f"old = pd.read_csv('{file}', header=None)[0]\n" + WRITE.replace("best", "old + best")
    cells = [*NIGHT[:4], (first, ""), *NIGHT[4:6], (both, "val both 160.1"), (last, "")]
    code, line = dossier.to_build_on(_try(cells))
    assert line == "val both 160.1"
    assert code is not None
    assert first in code


@pytest.mark.parametrize(
    "beside",
    [
        "Xa_te.head()",
        "X_holdout['r'] = 1\nprint(X_holdout.shape)",
        "Xc = Xa_te.copy()\nXc['r'] = 1",
        "def show(df):\n    df = df.copy()\n    df['r'] = 1\nshow(Xa_te)",
        f"{FOREST}\nother = Forest().fit(Xa_te, ya)\nprint('val', mae(yb, other.predict(Xb_te)))",
    ],
    ids=["a look", "a frame every cell gets anew", "a copy", "a function on its copy", "a loser"],
)
def test_what_leaves_them_as_they_are_is_not(beside: str) -> None:
    code, _ = dossier.to_build_on(_try([*NIGHT[:5], (beside, "val 180.1"), *NIGHT[5:]]))
    assert code == HANDED_ON


def test_answers_written_only_if_better_keep_the_ones_before_them() -> None:
    first = WRITE.replace("best", "model").replace("Xh_te", "Xh").replace("te.", "enc.")
    maybe = f"if mae(yb, best.predict(Xb_te)) < 237:\n    {WRITE.splitlines()[1]}"
    cells = [*NIGHT[:4], (first, ""), *NIGHT[4:6], (WRITE.splitlines()[0], ""), (maybe, "")]
    best = _try(cells)
    assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)


@pytest.mark.parametrize(
    "call",
    [WRITE.splitlines()[1], "save(best.predict(Xh_te))"],
    ids=["itself", "by a function"],
)
def test_answers_written_in_a_try_keep_the_ones_before_them(call: str) -> None:
    save = "def save(p):\n    pd.Series(p).to_csv('predictions.csv', index=False, header=False)"
    tried = f"try:\n    {call}\nexcept ValueError as e:\n    print('not saved:', e)"
    cells = [*NIGHT[:4], (ALSO, ""), *NIGHT[4:6], (f"{save}\n{WRITE.splitlines()[0]}", "")]
    best = _try([*cells, (tried, "not saved: 13 features")])
    assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)


@pytest.mark.parametrize(
    ("file", "told"),
    [("'te.csv'", "val te 166.5629"), ("f'{name}.csv'", None)],
    ids=["typed", "a name"],
)
def test_answers_moved_into_place_are_of_the_model_that_wrote_them(
    file: str, told: str | None
) -> None:
    kept = "name = 'te'\n" + WRITE.replace("'predictions.csv'", file)
    move = f"os.replace({file}, 'predictions.csv')"
    cells = [*NIGHT[:4], (f"import os\n{ALSO}", ""), *NIGHT[4:6], (kept, "")]
    for unsure in (
        f"if os.path.exists({file}):\n    {move}",
        "os.system('cp te.csv predictions.csv')",
    ):
        best = _try([*cells, (unsure, "")])
        assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)
    code, line = dossier.to_build_on(_try([*cells, (move, "")]))
    assert code is not None
    assert "best.predict(Xh_te)" in code
    assert line == told


@pytest.mark.parametrize(
    ("printed", "metric", "read"),
    [
        ("val balanced 0.6170 recall 0.6789", "f1", 0.617),
        ("val f1=0.6170 precision=0.5612 recall=0.6789", "f1", 0.617),
        ("val precision 0.5612 recall 0.6789 f1 0.6170", "f1", 0.617),
        ("val f1 0.6170 (p 0.5612, r 0.6789)", "f1", 0.617),
        ("val f1 (class 1): 0.6170, recall (class 1): 0.6789", "f1", 0.617),
        ("val 0.6170 weighted f1 0.7012", "f1_macro", 0.617),
        ("new val PR-AUC: 0.6461 roc auc 0.8412", "average_precision", 0.6461),
        ("val auc 0.8412", "roc_auc", 0.8412),
        ("val auc 0.8412 f1 0.6170", "roc_auc", 0.8412),
        ("val acc 0.7912 f1 0.6170", "accuracy", 0.7912),
        ("val rmse 255.31 mae 170.12", "root_mean_squared_error", 255.31),
        ("val 170.12 R2 0.8712", "mae", 170.12),
        ("val f1/precision/recall: 0.6170 0.5612 0.6789", "f1", 0.617),
        ("val (F1, precision, recall): 0.6170, 0.5612, 0.6789", "f1", 0.617),
        ("val P/R/F1 0.5612/0.6789/0.6170", "f1", 0.617),
        ("val mae and rmse: 170.12, 255.31", "mae", 170.12),
        ("val p 0.6212 r 0.5012", "precision", 0.6212),
        ("F1 / ROC AUC: 0.6170 / 0.8412", "f1", 0.617),
        ("f1_macro, accuracy: 0.6170, 0.7912", "f1_macro", 0.617),
        ("C=0.5 val f1 (tuned for recall): 0.6170", "f1", 0.617),
        ("val MAE: 170.12, R\u00b2: 0.8712", "r2", 0.8712),
        ("val AUC-PR: 0.6461", "average_precision", 0.6461),
        ("C=0.5 val MCC 0.5612", "matthews_corrcoef", 0.5612),
        ("alpha=0.5 val r 0.8712", "pearson", 0.8712),
        ("C=0.5 val without account_age 0.6170", "f1", 0.617),
        ("val without accommodates 170.12 +/- 3.12", "mae", 170.12),
        ("Best value: 0.6170", "f1", 0.617),
    ],
)
def test_another_score_on_the_line_is_not_read_as_the_runs_own(
    printed: str, metric: str, read: float
) -> None:
    words = printed.partition(".")[0].rstrip("0123456789")
    tell = f"{BETTER.splitlines()[0]}\nprint({words!r}, mae(yb, best.predict(Xb_te)))"
    best = _try([*NIGHT[:5], (tell, printed), NIGHT[6]], read, metric=metric)
    assert dossier.to_build_on(best) == (HANDED_ON.replace(BETTER, tell), printed)
    assert dossier.build(best).val_trail[-1:] == [read]


def test_the_line_told_is_the_one_at_the_cut_off_of_the_answers() -> None:
    probe = "p = best.predict_proba(Xb_te)[:, 1]\nprint('at 0.3:', mae(yb, p > 0.3))"
    write = WRITE.replace("best.predict(Xh_te)", "(best.predict_proba(Xh_te)[:, 1] > 0.3) * 1")
    cells = [*NIGHT[:5], (BETTER, "val f1 0.5568"), (probe, "score at 0.3: 0.6364"), (write, "")]
    code, line = dossier.to_build_on(_try(cells, 0.6251, metric="f1"))
    assert line == "score at 0.3: 0.6364"
    assert code is not None
    assert probe in code


def test_the_probabilities_a_score_is_read_from_are_handed_on_too() -> None:
    ask = "best.predict_proba(Xh_te)"
    probabilities = f"pd.DataFrame({ask}).to_csv('probabilities.csv', index=False, header=False)"
    cells = [*NIGHT[:5], (BETTER, "val te 0.7123"), NIGHT[6], (probabilities, "")]
    told = dossier.to_build_on(_try(cells, 0.7, metric="roc_auc"))
    assert told == (f"{HANDED_ON}\n\n{probabilities}", "val te 0.7123")
    looked = "with open('probabilities.csv') as f:\n    print(len(f.readlines()))"
    assert dossier.to_build_on(_try([*cells, (looked, "261")], 0.7, metric="roc_auc")) == told


def test_a_blend_that_was_measured_beside_the_winner_is_not_its_score() -> None:
    both = "best.predict(Xb_te) + other.predict(Xb_te)"
    blend = f"{FOREST}\nother = Forest().fit(Xa_te, ya)\nprint('val', mae(yb, {both}))"
    code, line = dossier.to_build_on(_try([*NIGHT[:6], (blend, "val 160.1"), NIGHT[6]]))
    assert (line, "Forest" in str(code)) == ("val te 166.5629", False)


def test_a_cell_that_only_saves_what_the_winner_says_does_not_give_its_score() -> None:
    """It prints the score of another model, and the winner's stands beside the plain one's."""
    beside = BETTER.replace("(Xb_te)))", "(Xb_te)), 'before', mae(yb, model.predict(Xb)))")
    saved = f"{FOREST}\nother = Forest().fit(Xa_te, ya)\nprint('val', mae(yb, other.predict(Xb_te)))"
    saved += "\npd.Series(best.predict(Xb_te)).to_csv('val_te.csv')"
    line = "val te 166.5629 before 237.8142"
    cells = [*NIGHT[:5], (beside, line), (saved, "val 160.1"), NIGHT[6]]
    assert dossier.to_build_on(_try(cells))[1] == line


def test_what_gives_only_a_threshold_is_not_told() -> None:
    best = _try([*NIGHT[:5], (BETTER, "val te 0.51"), NIGHT[6]], 0.8766, metric="f1")
    code, line = dossier.to_build_on(best)
    assert line is None
    assert code == HANDED_ON


ITS_OWN = "val te 166.5629"
OTHER = (
    f"{FOREST}\nother = Forest().fit(Xa_te, ya)\nprint('val forest', mae(yb, other.predict(Xb_te)))"
)
ON_ALL = "best.fit(pd.concat([Xa_te, Xb_te]), pd.concat([ya, yb]))"
ON_THE_FRAME = "best.fit(pd.DataFrame(te.transform(X_train)), y_train)"
SEARCH = """from sklearn.model_selection import GridSearchCV
best = GridSearchCV(Boost(), {'max_depth': [2, 3]}).fit(Xa_te, ya)"""


@pytest.mark.parametrize(
    ("cells", "told"),
    [
        ([(f"{OTHER}\n{WRITE}\nprint('saved')", "val forest 160.1\nsaved"), NIGHT[5]], ITS_OWN),
        (
            [
                (
                    f"{BETTER.splitlines()[0]}\nprint('val on a', mae(ya, best.predict(Xa_te)))",
                    "val on a 150.1",
                ),
                (BETTER.splitlines()[1], ITS_OWN),
            ],
            ITS_OWN,
        ),
        ([(f"{WRITE}\nprint('saved, val 170.1')", "saved, val 170.1"), NIGHT[5]], ITS_OWN),
        (
            [
                (f"{SEARCH}\nprint('val folds', best.best_score_)", "val folds 150.1"),
                (BETTER.splitlines()[1], ITS_OWN),
            ],
            ITS_OWN,
        ),
        ([NIGHT[5], (f"{ON_ALL}\n{BETTER.splitlines()[1]}", "val te 150.1")], None),
        ([NIGHT[5], (f"{ON_THE_FRAME}\n{BETTER.splitlines()[1]}", "val te 150.1")], None),
    ],
    ids=[
        *("a loser's", "on its own rows", "typed by hand", "the mean of its folds"),
        "a refit on both parts",
        "a refit on the frame",
    ],
)
def test_the_line_told_is_its_own_on_rows_held_back(
    cells: list[tuple[str, str]], told: str | None
) -> None:
    code, line = dossier.to_build_on(_try([*NIGHT[:3], (TOOLS, ""), NIGHT[4], *cells, NIGHT[6]]))
    assert line == told
    assert code is not None
    assert BETTER.splitlines()[1] in code


@pytest.mark.parametrize(
    ("beside", "said"),
    [
        (
            "cheap = yb < 1500\nprint('val on cheap', mae(yb[cheap], best.predict(Xb_te)[cheap]))",
            "val on cheap 150.1",
        ),
        ("print('val on logs', mae(np.log1p(yb), np.log1p(best.predict(Xb_te))))", "val on logs 0.1"),
    ],
    ids=["a part of the rows", "another scale"],
)
def test_the_first_cell_on_the_winner_is_told_and_not_one_behind_it(beside: str, said: str) -> None:
    code, line = dossier.to_build_on(_try([*NIGHT[:6], (beside, said), NIGHT[6]]))
    assert (code, line) == (HANDED_ON, ITS_OWN)


def test_no_line_is_told_where_the_winner_learned_from_all_rows_there_are() -> None:
    first = "import pandas as pd\ny_train = y_train.astype(float)"
    last = (f"{ON_THE_FRAME}\n{BETTER.splitlines()[1]}", "val te 150.1")
    cells = [(first, ""), *NIGHT[1:3], (TOOLS, ""), *NIGHT[4:6], last, NIGHT[6]]
    assert dossier.to_build_on(_try(cells))[1] is None


@pytest.mark.parametrize(
    ("printed", "metric"),
    [
        ("p-value 0.6312 of tenure", "precision"),
        ("r = 0.6312 with tenure", "recall"),
        ("mean value 0.6312", "f1"),
    ],
)
def test_a_number_that_is_no_score_is_not_told_as_one(printed: str, metric: str) -> None:
    tell = f"{BETTER.splitlines()[0]}\nprint({printed.partition('0')[0]!r}, best.score(Xb_te, yb))"
    best = _try([*NIGHT[:5], (tell, printed), NIGHT[6]], 0.62, metric=metric)
    assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)


REPORT = """def show(name, X, y, model):
    p = model.predict(X)
    print(name, mae(y, p))
    for kind in ('Gaming', 'Notebook'):
        rows = (Xb_raw['TypeName'] == kind).to_numpy()
        print('   ', kind, mae(y[rows], p[rows]))"""
TRAINS = BETTER.splitlines()[0]


@pytest.mark.parametrize(
    ("tell", "printed", "kept"),
    [
        (
            f"{REPORT}\nshow('train', Xa_te, ya, best)\nshow('val', Xb_te, yb, best)",
            "train 81.2\n    Gaming 90.1\nval 166.5629\n    Gaming 240.1",
            f"{REPORT}\nshow('train', Xa_te, ya, best)\nshow('val', Xb_te, yb, best)",
        ),
        (
            "print('val', mae(y_train.iloc[held], best.predict(Xb_te)))",
            "val 166.5629",
            "print('val', mae(y_train.iloc[held], best.predict(Xb_te)))",
        ),
        (
            "print('val te', a, 'vs raw', mae(yb, model.predict(Xb)))",
            "val te 166.5629 vs raw 201.4",
            "print('val te', a, 'vs raw', mae(yb, model.predict(Xb)))",
        ),
        (
            f"print('base: val', mae(yb, model.predict(Xb)))\n{BETTER.splitlines()[1]}",
            "base: val 237.8142\nbest: val 166.5629",
            BETTER.splitlines()[1],
        ),
        (
            f"{BETTER.splitlines()[1]}\nprint(pd.read_csv('predictions.csv').shape)",
            "val te 166.5629\n(261, 1)",
            BETTER.splitlines()[1],
        ),
    ],
    ids=[
        *("train and validation", "rows picked by hand", "beside the loser", "a loser's first"),
        "the answers read back",
    ],
)
def test_all_that_the_cell_printed_is_told_with_its_prints_on_the_winner(
    tell: str, printed: str, kept: str
) -> None:
    held = "a = mae(yb, best.predict(Xb_te))\nheld = np.arange(800, 1042)"
    first = f"{ALSO}\n{TRAINS}\n{held}"
    code, told = dossier.to_build_on(_try([*NIGHT[:5], (first, ""), (tell, printed), NIGHT[6]]))
    assert told == printed
    assert code is not None
    assert f"\n\n{kept}\n\n{WRITE}" in code


@pytest.mark.parametrize(
    ("first", "said"),
    [
        (
            "p = best.predict(Xa_te)\nprint('predictions', p.shape)\nprint('MAE', mae(ya, p))",
            "predictions (833,)\nMAE 81.2",
        ),
        (
            f"{FOREST}\nother = Forest().fit(Xa_te, ya)\nprint(best)\n"
            "print('val forest', mae(yb, other.predict(Xb_te)))",
            "Boost(random_state=42)\nval forest 201.4",
        ),
    ],
    ids=["its training score", "a loser's under its name"],
)
def test_a_print_that_scores_nothing_does_not_pick_the_cell(first: str, said: str) -> None:
    cells = [*NIGHT[:5], (TRAINS, ""), (first, said), (BETTER.splitlines()[1], ITS_OWN), NIGHT[6]]
    assert dossier.to_build_on(_try(cells)) == (HANDED_ON.replace("\nprint", "\n\nprint"), ITS_OWN)


def test_the_cell_that_names_the_runs_own_score_goes_before_another_scores() -> None:
    other = ("print('val accuracy', best.score(Xb_te, yb))", "val accuracy 0.7773")
    cells = [*NIGHT[:5], (TRAINS, ""), other]
    named = [*cells, ("print('val f1', mae(yb, best.predict(Xb_te)))", "val f1 0.6346"), NIGHT[6]]
    assert dossier.to_build_on(_try(named, 0.63, metric="f1"))[1] == "val f1 0.6346"
    code, told = dossier.to_build_on(_try([*cells, NIGHT[6]], 0.7, metric="f1"))
    assert (told, other[0] in str(code)) == (None, True)


READ_BACK = "pd.read_csv('predictions.csv').shape"


def test_the_answers_read_back_are_no_print_of_a_score() -> None:
    tell = f"{BETTER.splitlines()[1]}\nprint({READ_BACK})"
    cells = [*NIGHT[:5], (TRAINS, ""), NIGHT[6], (tell, "val te 166.5629\n(261, 1)")]
    code, told = dossier.to_build_on(_try(cells))
    assert told == "val te 166.5629\n(261, 1)"
    assert code is not None
    assert code.endswith(BETTER.splitlines()[1])


def test_a_print_beside_the_answers_goes_before_one_that_needs_a_loser() -> None:
    beside = "print('val', mae(yb, best.predict(Xb_te)), 'vs raw', mae(yb, model.predict(Xb)))"
    own = f"print({READ_BACK}, 'val', mae(yb, best.predict(Xb_te)))"
    cells = [*NIGHT[:5], (TRAINS, ""), (beside, "val 166.5 vs raw 201.4"), NIGHT[6]]
    code, told = dossier.to_build_on(_try([*cells, (own, "(261, 1) val 166.5629")]))
    assert told == "(261, 1) val 166.5629"
    assert code is not None
    assert "model = Boost" not in code


@pytest.mark.parametrize("own", ["te", "val te"])
def test_a_blend_that_was_dropped_is_never_told_as_the_winners(own: str) -> None:
    """Without a score of the winner alone the whole code goes on."""
    both = "best.predict(Xb_te) + other.predict(Xb_te)"
    alone = f"{FOREST}\nother = Forest().fit(Xa_te, ya)\n{TRAINS}\n"
    alone += f"print('forest', mae(yb, other.predict(Xb_te)))\n{BETTER.splitlines()[1]}"
    blend = (f"w = 0.5\nprint('mix', w, 'val', mae(yb, {both}))", "mix 0.5 val 160.1")
    said = f"forest 201.4\n{own} 166.5629"
    best = _try([*NIGHT[:5], (alone, said), blend, NIGHT[6]])
    if own == "te":
        assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)
    else:
        assert dossier.to_build_on(best) == (HANDED_ON, said)


@pytest.mark.parametrize(
    ("start", "one", "two"),
    [
        (
            "clf = Boost(random_state=42)",
            "best = clf.fit(Xa_te, ya)",
            "clf.set_params(max_depth=3)\nother = clf.fit(Xa_te, ya)",
        ),
        (
            "clf = Boost(random_state=42)",
            "best = clf.set_params(max_depth=8).fit(Xa_te, ya)",
            "other = clf.set_params(max_depth=3).fit(Xa_te, ya)",
        ),
        (
            "rng = np.random.default_rng(0)\ndef more(X):\n"
            "    at = rng.integers(0, len(X), len(X))\n    return X.iloc[at], ya.iloc[at]",
            "other = Boost().fit(*more(Xa_te))",
            "best = Boost().fit(*more(Xa_te))",
        ),
        (
            "columns = {}\nfor c in Xa_te:\n    columns.setdefault('all', []).append(c)",
            "best = Boost().fit(Xa_te[columns['all']], ya)",
            "",
        ),
    ],
    ids=[
        *("one estimator fitted twice", "one estimator set and fitted twice"),
        *("a stream that a function draws from", "a dict filled"),
    ],
)
def test_what_changes_the_winner_without_naming_it_is_handed_on(
    start: str, one: str, two: str
) -> None:
    told = (BETTER.splitlines()[1], "val te 166.5629")
    cells = [*NIGHT[:3], (TOOLS, ""), NIGHT[4], (start, ""), (one, ""), (two, ""), told, NIGHT[6]]
    code, _ = dossier.to_build_on(_try(cells))
    assert code is not None
    assert all(each in code for each in (start, one, two))


@pytest.mark.parametrize(
    ("kept", "read"),
    [
        ("Xa_te.to_csv(PATH, index=False)", "pd.read_csv(PATH)"),
        ("np.save(PATH, Xa_te)", "pd.DataFrame(np.load(PATH))"),
    ],
    ids=["a frame", "an array"],
)
def test_the_whole_code_goes_on_where_a_file_is_read_by_a_name(kept: str, read: str) -> None:
    cells = [(f"PATH = 'te.file'\n{kept}", ""), (f"Xa_te = {read}", "")]
    best = _try([*NIGHT[:5], *cells, *NIGHT[5:]])
    assert dossier.to_build_on(best) == (dossier.code_that_ran(best), None)


def test_a_file_that_is_opened_by_its_name_and_then_loaded_does_not_keep_the_losers() -> None:
    settings = "with open('meta.json') as f:\n    meta = json.load(f)"
    fits = BETTER.replace("random_state=42", "random_state=len(meta['target'])")
    cells = [(f"import json\n{settings}", ""), (fits, "val te 166.5629"), NIGHT[6]]
    code, line = dossier.to_build_on(_try([*NIGHT[:5], *cells]))
    assert code is not None
    assert (PLAIN in code, settings in code, line) == (False, True, ITS_OWN)


def test_a_loser_that_was_not_written_gives_no_score() -> None:
    maybe = f"{BETTER}\nif mae(yb, best.predict(Xb_te)) < 237:\n    {ALSO.replace('model', 'best')}"
    cells = [*NIGHT[:4], (ALSO, ""), NIGHT[4], (maybe, "val te 254.1")]
    code, line = dossier.to_build_on(_try(cells, 230.1))
    assert line is None
    assert code is not None
    assert ALSO in code


TUNED = "best cut-off 0.41 score 0.6364"


@pytest.mark.parametrize(
    ("cut", "told"),
    [("> 0.3", None), ("> at", TUNED), ("> 0.41", TUNED), ("> 0.5", "val te 0.5568")],
    ids=["typed", "the tuned one", "the one the line names", "one half"],
)
def test_a_score_at_another_cut_off_is_not_told(cut: str, told: str | None) -> None:
    ask = "best.predict_proba(Xb_te)[:, 1]"
    tune = f"at, top = 0.5, 0\nfor t in (0.3, 0.41):\n    f = mae(yb, {ask} > t)\n    if f > top:"
    tune += "\n        at, top = t, f\nprint('best cut-off', at, 'score', top)"
    write = WRITE.replace("best.predict(Xh_te)", f"(best.predict_proba(Xh_te)[:, 1] {cut}) * 1")
    found = (tune, TUNED)
    cells = [*NIGHT[:5], (BETTER, "val te 0.5568"), found, (write, "")]
    assert dossier.to_build_on(_try(cells, 0.6251, metric="f1"))[1] == told


def test_the_coder_reads_what_the_bests_scoring_cell_printed_below_its_code() -> None:
    def reads(**more: Any) -> str:
        said = _build_messages(
            data_summary="d",
            metric="mae",
            direction="minimize",
            brief="b",
            preamble_output="o",
            starting_code="x = 1",
            starting_score=172.3803,
            **more,
        )
        return str(said[1].content)

    heading = "BEST APPROACH SO FAR (scored mae=172.3803 on the sealed holdout) — start from this"
    below = "\nx = 1\n```\nWhen that ran, the cell with its validation score printed:\n"
    then = "\nHold your own validation score against that, not against the one on the sealed holdout."
    assert heading in reads()
    assert "```\nWhen that ran" not in reads()
    assert f"{below}val {{a}} 163.5\nr2 0.87{then}" in reads(starting_output="val {a} 163.5\nr2 0.87")
    assert f"{below}...(truncated)\n{'9' * 2000}{then}" in reads(starting_output="9" * 2100)


def test_a_try_that_broke_off_on_an_earlier_tries_answers_leaves_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its own change was measured and not handed in yet: a record would close that idea."""
    keep_import_hooks(monkeypatch)
    ds = _dataset(tmp_path)
    answers = b"0\n" * ds.n_test
    write = f"open('predictions.csv', 'wb').write({answers!r})"

    def session(seen: set[str]) -> Any:
        kernel: Any = InProcessKernel(tmp_path / f"kernel{len(seen)}")
        agent = CodingAgent(_StopsAnswering([_run(write)]), kernel, metric="f1 of 1")
        return agent.run(dataset=ds, brief="b", experiment_id="e", seen_digests=seen)

    assert session(set()).broke
    with pytest.raises(Exception, match="500"):
        session({hashlib.sha256(answers).hexdigest()})


@pytest.mark.parametrize(
    ("metric", "family"), [("average_precision", "tabular"), ("accuracy", "vision")]
)
def test_equal_answers_can_be_new_work_where_labels_do_not_tell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str, family: str
) -> None:
    keep_import_hooks(monkeypatch)
    ds = _dataset(tmp_path)
    answers = b"0\n" * ds.n_test
    write = f"open('predictions.csv', 'wb').write({answers!r})\n"
    write += f"open('probabilities.csv', 'w').write('0.2\\n' * {ds.n_test})"
    kernel: Any = InProcessKernel(tmp_path / "kernel")
    more = {"preamble": "import pandas as pd", "cell_prefix": ""} if family == "vision" else {}
    model: Any = _StopsAnswering([_run(write)])
    agent = CodingAgent(model, kernel, metric=metric, family=family, **more)
    seen = {hashlib.sha256(answers).hexdigest()}
    done = agent.run(dataset=ds, brief="b", experiment_id="e", seen_digests=seen)
    assert done.broke
    assert done.result.metrics is not None


WIDE = (
    "Features (3): 2 numeric, 2 categorical.\nNumeric: laptop_ID, Inches.\n"
    "Categorical (cardinality): Product=535, Company=19."
)
NARROW = WIDE.replace("Product=535", "Contract=3")


IDS = f"Rows: 540 train / 135 test (sealed holdout).\n{WIDE}"


@pytest.mark.parametrize(
    ("data", "opens"),
    [
        *((WIDE, True), (NARROW, False), ("d", False), (IDS, False)),
        (IDS.replace("Company=19", "City=90"), True),
    ],
)
def test_one_hot_settles_the_encoding_only_where_no_column_is_wide(data: str, opens: bool) -> None:
    wide = _has_a_wide_column(data)
    plain, target = _try(NIGHT[:4]), _try(NIGHT)
    assert ("categorical-encoding" in run_ledger([plain], wide=wide).untried_levers) is opens
    line = _lever_ledger([plain], "mae", wide=wide)
    assert ("categorical-encoding" in line.split("NOT yet tried: ")[1]) is opens
    order = _fallback_move([plain], moves=canonical_moves("mae", data_summary=data), wide=wide)
    assert order is not None
    assert (order[0] == "untried lever: categorical-encoding") is opens
    assert "categorical-encoding" in run_ledger([plain, target], wide=wide).tried_levers


def test_a_score_is_credited_to_what_was_handed_in() -> None:
    lost = [*NIGHT[:4], ("te = TargetEncoder()\nte.fit(Xa_raw, ya)", "")]
    plain = WRITE.replace("best", "model").replace("Xh_te", "Xh").replace("te.", "enc.")
    tried = _try([*lost, (plain, "")], 229.7633)
    assert "TargetEncoder 229.7633" in _technique_table([tried], "mae")
    table = _technique_table([tried], "mae", handed_in=True)
    assert "OneHotEncoder 229.7633 (x1)" in table
    assert "TargetEncoder" not in table


def test_the_fact_on_the_best_names_the_steps_of_its_answers() -> None:
    spread = TARGET.replace("(random_state=42)", "(\n    random_state=42\n)")
    said = _so_far("mae", 220.6, _try([*NIGHT[:4], (spread, ""), *NIGHT[5:]], 177.0382))
    assert "used: TargetEncoder;" in said


DROPS = "so far: x. next: feature-selection: laptop_ID has low correlation; drop 'laptop_ID'."
WITHOUT = ("cols = [c for c in Xa_raw.columns if c != 'laptop_ID']\nXa_raw = Xa_raw[cols]", "")


def _handed_in_without() -> Experiment:
    write = WRITE.replace("te.transform(X_holdout)", "te.transform(X_holdout[cols])")
    return _try([*NIGHT[:2], WITHOUT, *NIGHT[4:6], (write, "")], 227.5876)


@pytest.mark.parametrize("beat_the_base", [True, False])
def test_a_column_that_is_out_already_is_not_left_out_again(beat_the_base: bool) -> None:
    out = _handed_in_without()
    said = _drops_what_is_gone(DROPS, WIDE, [out], out if beat_the_base else None)
    whose = "the carried best" if beat_the_base else "iteration 1"
    assert said is not None
    assert said.startswith(f"laptop_ID is already left out in {whose}, so this only makes")


@pytest.mark.parametrize(
    "order",
    [
        DROPS.replace("drop 'laptop_ID'", "drop 'laptop_ID' and 'Inches'"),
        DROPS.replace("feature-selection", "categorical-encoding"),
        DROPS.replace("drop 'laptop_ID'", "drop 'laptop_ID' and keep the top 20 by importance"),
        DROPS.replace("drop 'laptop_ID'", "bring 'laptop_ID' back"),
        "so far: x. next: feature-selection: drop the columns of low importance.",
    ],
    ids=["one more column", "another lever", "by a measure too", "brings it back", "no name"],
)
def test_an_order_that_asks_for_more_passes(order: str) -> None:
    out = _handed_in_without()
    assert _drops_what_is_gone(order, WIDE, [out], out) is None


@pytest.mark.parametrize(
    "more",
    [
        "drop 'laptop_ID' and tune max_iter to 600",
        "drop 'laptop_ID', then fit a forest of 800 trees",
        "drop 'laptop_ID' and log-transform the target",
        "drop 'laptop_ID' and V25, the two weakest",
        "drop 'laptop_ID', V24 and V25",
        "drop 'laptop_ID' and every column whose signal is near zero",
        "drop 'laptop_ID' and prune the encoded columns with an L1 penalty",
        "dropping 'laptop_ID' was a mistake, restore it",
        "put 'laptop_ID' back in, dropping it cost 3 euros",
        "on the pipeline of iteration 2, drop 'laptop_ID'",
        "keep only the 8 strongest columns by permutation importance and drop 'laptop_ID'",
        "SelectKBest(k=20) on the encoded columns; drop 'laptop_ID'",
        "keep the top 8 columns without laptop_ID and drop 'laptop_ID'",
        "select the 15 strongest encoded columns and drop 'laptop_ID'",
    ],
)
def test_an_order_with_more_than_the_drop_passes(more: str) -> None:
    out = _handed_in_without()
    order = DROPS.replace("drop 'laptop_ID'", more)
    assert _drops_what_is_gone(order, WIDE, [out], out) is None


@pytest.mark.parametrize(
    "words",
    [
        "remove it to reduce noise and improve generalization",
        "and remove the low-signal 'laptop_ID' (corr 0.09) to reduce noise",
        "drop laptop_ID as the one change; if the score does not improve, it carried no signal",
        "so drop the laptop_ID numeric column, since it is an arbitrary identifier",
        "and drop 'laptop_ID' to remove noise",
        "'laptop_ID' has near-zero permutation importance too, so drop it",
        "remove 'laptop_ID' to reduce variance; it has the lowest importance",
    ],
)
def test_an_order_that_only_drops_what_is_gone_goes_back(words: str) -> None:
    out = _handed_in_without()
    order = DROPS.replace("drop 'laptop_ID'", words)
    assert _drops_what_is_gone(order, WIDE, [out], out) is not None


def test_a_column_can_be_left_out_of_the_baseline_after_another_model_lost_without_it() -> None:
    write = WRITE.replace("te.transform(X_holdout)", "te.transform(X_holdout[cols])")
    cells = [*NIGHT[:2], WITHOUT, (TOOLS, ""), *NIGHT[4:6], (write, "")]
    same = _try(cells, 247.6)
    out = _try([(cell.replace("Boost(", "RandomForestRegressor("), said) for cell, said in cells])
    assert _drops_what_is_gone(DROPS, WIDE, [out], None) is None
    assert _drops_what_is_gone(DROPS, WIDE, [out], out) is not None
    assert _drops_what_is_gone(DROPS, WIDE, [same], None) is not None


@pytest.mark.parametrize("beat_the_base", [True, False])
def test_the_refusal_speaks_of_a_carried_best_only_where_there_is_one(beat_the_base: bool) -> None:
    out = _handed_in_without()
    model = _FakeLLM([_plan(False, "again", DROPS), _plan(False, "swap", "next: model-swap: Ridge.")])
    metrics = Metrics(values={"mae": 220.6}, primary="mae", direction="minimize", n_samples=261)
    decision = Supervisor(model, metric="mae").decide(
        data_summary=WIDE,
        baseline=ExperimentResult(experiment_id="b", metrics=metrics),
        history=[out],
        carried_best=out if beat_the_base else None,
    )
    refused = model.calls[1][-1].content or ""
    assert decision.title == "swap"
    assert "laptop_ID is already left out in" in refused
    assert ("carried best ALREADY contains" in refused) is beat_the_base


def test_a_column_that_is_still_in_can_be_left_out() -> None:
    assert _drops_what_is_gone(DROPS, WIDE, [_try(NIGHT)], None) is None
    assert _drops_what_is_gone(DROPS, WIDE, [], None) is None


@pytest.mark.parametrize(
    "beside",
    [
        "Xa_raw['laptop_ID'] = Xa_raw['laptop_ID'] // 100",
        "Xb_te = pd.concat([Xb_te, Xb_raw[['laptop_ID']]], axis=1)",
    ],
    ids=["made into a number", "in another list"],
)
def test_a_column_that_is_named_once_more_is_still_in(beside: str) -> None:
    write = WRITE.replace("te.transform(X_holdout)", "te.transform(X_holdout[cols])")
    cells = [*NIGHT[:2], WITHOUT, NIGHT[4], (beside, ""), NIGHT[5], (write, "")]
    assert _drops_what_is_gone(DROPS, WIDE, [], _try(cells)) is None


def test_one_model_of_a_blend_can_go_without_a_column_that_the_other_has() -> None:
    line = "line = Boost().fit(Xa_te.drop(columns=['laptop_ID']), ya)"
    both = "best.predict({0}) + line.predict({0}.drop(columns=['laptop_ID']))"
    tell = f"print('val both', mae(yb, {both.format('Xb_te')}))"
    write = WRITE.replace("best.predict(Xh_te)", both.format("Xh_te"))
    cells = [*NIGHT[:6], (f"{line}\n{tell}", "val both 160.1"), (write, "")]
    assert _drops_what_is_gone(DROPS, WIDE, [], _try(cells)) is None


def test_a_loser_s_feature_can_be_ordered_and_the_winner_s_can_not() -> None:
    def best(name: str) -> Experiment:
        other = OTHER.replace("other = ", "Xa_te['ram_ratio'] = 1\nother = ")
        feature = f"{name}['size_ratio'] = 1"
        return _try([*NIGHT[:5], (feature, ""), NIGHT[5], (WRITE, ""), (other, "val forest 190.1")])

    order = "so far: x. next: interactions-or-ratios: add the feature {}."
    assert _recommissions_banked_work(order.format("ram_ratio"), best("Xa_te")) is None
    said = _recommissions_banked_work(order.format("size_ratio"), best("Xa_te"))
    assert said == "the engineered feature 'size_ratio' already exists in the carried best"
