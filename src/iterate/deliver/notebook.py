"""Render a finished experiment as a runnable Jupyter notebook.

The human-facing deliverable: each notebook reproduces ONE experiment top to
bottom — load the data with the exact same split, run the approach, recompute the
score. Faithfulness is the point (reproduce the reported number, not a lookalike),
so the cells load + score through `iterate`'s own helpers rather than a hand-rolled
split that might drift.

Backend capture (the full record of every experiment) is Memory; this just renders
it. A run can emit the winner only (`best`) or one notebook per experiment (`all`).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

from iterate.core.codegen import is_code_candidate
from iterate.core.groups import on_one_line

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from nbformat import NotebookNode

    from iterate.core.eval_cells import Cells
    from iterate.schemas.experiment import Candidate, Experiment

# nbclient and Jupyter's Run All read this tag: a cell carrying it may raise without
# stopping the cells after it. A session's dead ends are the reason Run All stopped.
RAISES = "raises-exception"

EVAL_BUILDER = "eval_builder.ipynb"

_SETUP_MD = (
    "## Setup (added by iterate, not part of the session)\n\n"
    "_Writes the recipe this session started from and clears what an earlier Run All"
    " left here, so every Run All starts where the session did. Your delivered"
    " `best_model.pt` is never touched: a re-run trains again and writes its own"
    " network file. Cells that errored in the session are tagged so Jupyter and"
    " `jupyter nbconvert --execute` carry on past them; VS Code stops at an errored"
    " cell whatever the tag says, so there you continue from the cell below it._"
)


def build_notebook(
    experiment: Experiment,
    *,
    data_path: str,
    target: str,
    metric: str,
    baseline_score: float | None = None,
    is_best: bool = False,
    leaderboard: list[Experiment] | None = None,
    holdout_path: str | None = None,
    task: str | None = None,
    drop: Sequence[str] = (),
    split_by: str = "",
    owner: str = "",
) -> NotebookNode:
    """Render one experiment into a self-reproducing notebook.

    ``leaderboard`` (the full run history) adds a "what was tried" table at the top
    — used for the winner notebook so one file tells the whole story.

    ``task`` is the task the run read its labels as, which the load cell names so the
    split is the run's even where --labels-as or --metric read the labels the other way.

    ``drop`` is what the run left out: the load cell reads the user's whole file again.

    ``split_by`` is the column whose rows the run held back whole, and ``owner`` what a screen
    calls that, where the two differ.
    """
    candidate = experiment.candidate
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            _header_md(experiment, target, metric, baseline_score, is_best=is_best)
            + _split_md(owner or split_by)
        ),
    ]
    if leaderboard:
        nb.cells.append(new_markdown_cell(_leaderboard_md(leaderboard, metric, baseline_score)))
    load = _load_cell(data_path, target, holdout_path, task, drop, split_by)
    nb.cells.append(new_code_cell(load))
    if is_code_candidate(candidate.changes):
        nb.cells.append(new_code_cell(str(candidate.changes["code"]).strip()))
        nb.cells.append(new_code_cell(_score_code_cell(metric)))
    else:
        nb.cells.append(new_code_cell(_spec_cell(candidate, metric)))
    nb.cells.append(new_markdown_cell(_rationale_md(candidate)))
    return nb


def build_session_notebook(
    cells: list[Any],
    *,
    title: str,
    metric: str,
    score: float | None = None,
    baseline_score: float | None = None,
    hypothesis: str | None = None,
    findings: Any = None,
    honesty_note: str | None = None,
    setup: str | None = None,
    pair: str | None = None,
    switch: str | None = None,
    owner: str = "",
) -> NotebookNode:
    """Render a cell-by-cell coding session as a runnable notebook.

    Each `Cell` becomes a code cell with a markdown note of what it printed, and a
    cell's `thinking` renders as a reasoning block above its code. ``hypothesis``
    opens the notebook and ``findings`` closes it.

    ``setup`` is one host-written cell placed ahead of the session, for a family that
    needs the folder put back the way the session found it. Without it the notebook is
    the session and nothing else.

    ``pair`` names the (model, setting) a prompt run asked at, where its loop may switch
    between pairs; ``switch`` is a switch's scores and outcome, said after the header.

    ``owner`` is what the run held its rows back whole by.
    """
    nb = new_notebook()
    head = [f"# {title}", ""]
    if score is not None:
        line = f"**{metric} = {score:.4f}**"
        if baseline_score is not None:
            line += f"  ({score - baseline_score:+.4f} vs baseline {baseline_score:.4f})"
        head.append(line)
    if pair:
        head.append(f"\n**Model and settings:** {pair}")
    if honesty_note:
        # The score alone can mislead (a duplicate submission still shows a
        # positive delta vs baseline) — the machine verdict rides the header.
        head.append(f"\n**Note:** _{honesty_note}_")
    if switch:
        head.append(
            "\n_a switch, run by the harness with no session: Run All asks its prompt at this "
            "pair, and the answers come from the cache_"
        )
    else:
        head.append("\n_cell-by-cell session — outputs are the actual execution results_")
    nb.cells = [new_markdown_cell("\n".join(head) + _split_md(owner))]
    if switch:
        nb.cells.append(new_markdown_cell(f"## Switch\n\n{switch}"))
    if hypothesis and hypothesis.strip():
        said = (
            "## What the loop asked\n\n> "
            if switch
            else "## Hypothesis\n\n_The supervisor's brief for this experiment (the run's"
            " findings so far, then the move under test):_\n\n> "
        )
        nb.cells.append(new_markdown_cell(said + hypothesis.strip().replace("\n", "\n> ")))
    if setup is not None:
        nb.cells.append(new_markdown_cell(_SETUP_MD))
        nb.cells.append(new_code_cell(setup.strip()))
    for count, cell in enumerate(cells, start=1):
        thinking = _cell_get(cell, "thinking").strip()
        if thinking:
            nb.cells.append(new_markdown_cell(_thinking_markdown(thinking)))
        if _cell_get(cell, "source") == "fallback":
            # Honesty marker: this submission was banked by the harness, not the coder.
            nb.cells.append(
                new_markdown_cell(
                    "## Harness fallback\n\n_The session ended without a valid submission,"
                    " so the harness banked this floor submission (not written by the"
                    " coding agent this iteration)._"
                )
            )
        elif _cell_get(cell, "error"):
            # A dead end in the R&D journey — annotated so a reader of the deliverable
            # sees it was part of the process, not an unnoticed failure.
            nb.cells.append(
                new_markdown_cell("_(dead end — this cell errored; kept for the record)_")
            )
        node = new_code_cell(_cell_get(cell, "code").strip())
        if _cell_get(cell, "error"):
            node.metadata["tags"] = [RAISES]
        node.execution_count = count
        node.outputs = _cell_outputs(cell)
        nb.cells.append(node)
    findings_md = _findings_markdown(findings)
    if findings_md:
        nb.cells.append(new_markdown_cell(findings_md))
    return nb


def _findings_markdown(digest: Any) -> str | None:
    """The Summarizer's digest as a Findings cell (dict or `ExperimentDigest`).
    Returns None when there is nothing worth rendering."""
    if digest is None:
        return None

    def get(key: str) -> Any:
        return digest.get(key) if isinstance(digest, dict) else getattr(digest, key, None)

    parts = ["## Findings"]
    for label, key in (
        ("What helped", "what_helped"),
        ("What hurt or did nothing", "what_hurt"),
        ("Data insights", "data_insights"),
    ):
        items = get(key) or []
        if items:
            parts.append(f"**{label}**\n" + "\n".join(f"- {item}" for item in items))
    trail = get("val_trail")
    if trail:
        parts.append(f"**Validation trail:** {trail}")
    takeaway = get("takeaway")
    if takeaway:
        parts.append(f"**Takeaway:** {takeaway}")
    return "\n\n".join(parts) if len(parts) > 1 else None


def _thinking_markdown(thinking: str) -> str:
    """The model's reasoning as a quoted markdown block (full text — it exists to
    debug what the prompt made the model think, so nothing is trimmed)."""
    quoted = "\n".join(f"> {line}" if line.strip() else ">" for line in thinking.splitlines())
    return "**Model reasoning**\n\n" + quoted


def _cell_outputs(cell: Any) -> list[Any]:
    """Build the code cell's outputs: the real captured outputs if present, else
    synthesize from the captured stdout/error strings (older cells / fallback)."""
    captured = cell.get("outputs") if isinstance(cell, dict) else getattr(cell, "outputs", None)
    if captured:
        return [_to_nb_output(o) for o in _settled(captured)]
    error = _cell_get(cell, "error")
    if error:
        return [new_output("error", ename="Error", evalue=_error_oneline(error),
                           traceback=error.splitlines())]
    stdout = _cell_get(cell, "stdout")
    if stdout.strip():
        return [new_output("stream", name="stdout", text=stdout)]
    return []


def _settled(captured: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neighbouring stream outputs of one name joined into one, then every line
    reduced to what a terminal shows once its carriage returns have played out.
    Returns copies: the captured record is the run's memory and must not change.

    A run's texts are joined once at the end: adding each one to the text so far
    copies that text every time, which is quadratic in the run's length."""
    settled: list[dict[str, Any]] = []
    runs: list[list[str]] = []
    for output in captured:
        last = settled[-1] if settled else None
        if (
            last is not None
            and _is_stream(last)
            and _is_stream(output)
            and last.get("name", "stdout") == output.get("name", "stdout")
        ):
            runs[-1].append(output["text"])
        else:
            settled.append(dict(output))
            runs.append([output["text"]] if _is_stream(output) else [])
    for output, texts in zip(settled, runs, strict=True):
        if texts:
            text = "".join(texts)
            output["text"] = _after_carriage_returns(text) if "\r" in text else text
    return settled


def _is_stream(output: dict[str, Any]) -> bool:
    return output.get("type", "stream") == "stream" and isinstance(output.get("text"), str)


def _after_carriage_returns(text: str) -> str:
    """Keep what follows the last carriage return on each line. Carriage returns
    that end a line (a Windows ``\\r\\n``) are its line ending and stay.

    Line by line, not one regex over the text: a regex retries from every start
    of a long unbroken line, which is quadratic in that line's length."""
    lines = []
    for line in text.split("\n"):
        body = line.rstrip("\r")
        lines.append(body.rsplit("\r", 1)[-1] + line[len(body) :])
    return "\n".join(lines)


def _to_nb_output(captured: dict[str, Any]) -> Any:
    """Convert a captured output dict (from a kernel) to an nbformat output."""
    kind = captured.get("type", "stream")
    rest = {k: v for k, v in captured.items() if k != "type"}
    # Defensive: cells recorded before the e2b traceback normalization (or by any
    # future kernel drift) may carry the traceback as ONE string; the notebook
    # schema requires an array and rendering must not crash a finished run.
    if kind == "error" and isinstance(rest.get("traceback"), str):
        rest["traceback"] = rest["traceback"].splitlines()
    return new_output(kind, **rest)


def _cell_get(cell: Any, key: str) -> str:
    """Read a string cell field whether it's a `Cell` object or a dict."""
    value = cell.get(key) if isinstance(cell, dict) else getattr(cell, key, None)
    return value or ""


def save_inputs(folder: Path, inputs: Mapping[str, bytes]) -> list[Path]:
    """Write the bytes the kernel was given beside the notebook that replays it.

    The session's first cell reads these names from its own folder, and the folder it
    read them from was the kernel's, deleted when the session ended. Same bytes, so a
    Run All loads the same rows in the same order: the holdout among them carries no
    labels, because the kernel never got them either."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in sorted(inputs.items()):
        path = folder / name
        path.write_bytes(data)
        written.append(path)
    return written


def save_notebook(node: NotebookNode, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        nbformat.write(node, handle)
    return path


def save_eval_builder(folder: Path, cells: Cells) -> Path | None:
    """Write the cells the Eval Builder ran before the first try into a run's folder. None,
    and no file, where it ran none."""
    if not cells.ran:
        return None
    if cells.labels:
        missed = f"a 1 in `{cells.missed}` where that is not the row's `{cells.target}`"
    else:
        missed = f"how far that is from the row's `{cells.target}` in `{cells.missed}`"
    held = (
        f"`train` holds {cells.rows:,} training rows with all their columns, the first model's"
        f" answer to each in `{cells.said}`, and {missed}. No row of the holdout was in it, and"
        " the session it lived in is closed, so these cells are here to read, not to run."
    )
    nb = build_session_notebook(cells.ran, title="What the Eval Builder ran", metric="")
    for node in nb.cells:
        if node.cell_type == "code":
            # The session's first cell read `train`, and the outputs count it.
            node.execution_count += 1
    nb.cells.insert(1, new_markdown_cell(held))
    return save_notebook(nb, folder / EVAL_BUILDER)


def slug(text: str, *, limit: int = 40) -> str:
    """A filesystem-safe slug from a free-text description."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (cleaned[:limit].rstrip("-")) or "experiment"


def _header_md(
    experiment: Experiment,
    target: str,
    metric: str,
    baseline_score: float | None,
    *,
    is_best: bool,
) -> str:
    result = experiment.result
    title = experiment.candidate.description.strip() or "experiment"
    lines = [f"# {'best: ' if is_best else ''}{title}", ""]
    if result is not None and result.succeeded and result.metrics is not None:
        score = result.metrics.primary_value
        line = f"**{metric} = {score:.4f}**"
        if baseline_score is not None:
            line += f"  ({score - baseline_score:+.4f} vs baseline {baseline_score:.4f})"
        lines.append(line)
    elif result is not None and result.error:
        lines.append(f"**FAILED:** {_error_oneline(result.error)}")
    lines.append("")
    lines.append(f"_iteration {experiment.iteration} · target column `{target}`_")
    return "\n".join(lines)


def _split_md(owner: str) -> str:
    if not owner:
        return ""
    return (
        f"\n\n**Split by {on_one_line(owner)}:** rows that share one are all on one side, so the "
        "holdout has only ones that no training row is about."
    )


def _error_oneline(error: str) -> str:
    """The most informative single line of an error — the last non-empty line,
    which for a traceback is the actual exception (not 'code script failed:')."""
    lines = [ln.strip() for ln in error.strip().splitlines() if ln.strip()]
    return (lines[-1] if lines else "failed")[:80]


def _leaderboard_md(
    history: list[Experiment], metric: str, baseline_score: float | None
) -> str:
    """A compact "what was tried" table: every experiment, its score, pass/fail."""
    # A bar or a line break in a label would end the cell.
    name = " ".join(metric.split()).replace("|", "\\|")
    rows = ["## What was tried", "", f"| iter | approach | {name} | result |", "|---|---|---|---|"]
    if baseline_score is not None:
        rows.append(f"| base | baseline | {baseline_score:.4f} | — |")
    for exp in history:
        approach = exp.candidate.description.strip().replace("|", "/")[:60] or "?"
        result = exp.result
        if result is not None and result.succeeded and result.metrics is not None:
            rows.append(f"| {exp.iteration} | {approach} | {result.metrics.primary_value:.4f} | ✓ |")
        else:
            why = _error_oneline(result.error) if result and result.error else "failed"
            rows.append(f"| {exp.iteration} | {approach} | — | ✗ {why.replace('|', '/')} |")
    return "\n".join(rows)


def _load_cell(
    data_path: str,
    target: str,
    holdout_path: str | None = None,
    task: str | None = None,
    drop: Sequence[str] = (),
    split_by: str = "",
) -> str:
    read_as = f", task={task!r}" if task is not None else ""
    if drop:
        read_as += f", drop={[*drop]!r}"
    if split_by:
        read_as += f", split_by={split_by!r}"
    if holdout_path is not None:
        return (
            "# Load the split you supplied, the holdout sealed exactly as iterate measured it.\n"
            "from iterate.adapters.data.tabular import load_split\n\n"
            f"ds = load_split({data_path!r}, {holdout_path!r}, target={target!r}{read_as})\n"
            "X_train, y_train = ds.train_features, ds.train_target\n"
            "X_holdout, y_holdout = ds.test_features, ds.test_target"
        )
    return (
        "# Load the data with the exact split iterate measured on (same seed/stratify).\n"
        "from iterate.adapters.data.tabular import load_csv\n\n"
        f"ds = load_csv({data_path!r}, target={target!r}{read_as})\n"
        "X_train, y_train = ds.train_features, ds.train_target\n"
        "X_holdout, y_holdout = ds.test_features, ds.test_target"
    )


def _score_code_cell(metric: str) -> str:
    """The delivered notebook's scoring cell.

    It claims to be "the same ruler iterate used", so it has to unpack the same
    2-tuple probability contract the run harness does. Without that, a notebook
    from a roc_auc run would print a panel with no roc_auc in it.
    """
    return (
        "# Run the approach and score it on the sealed holdout, the same ruler iterate used.\n"
        "from iterate.core.scoring import score, task_for_metric\n\n"
        "_out = train_and_predict(X_train, y_train, X_holdout)\n"
        "predictions, probabilities = (\n"
        "    _out if isinstance(_out, tuple) and len(_out) == 2 else (_out, None)\n"
        ")\n"
        f"print(score(task_for_metric({metric!r}), y_holdout, list(predictions), "
        f"y_proba=probabilities, include=({metric!r},)))"
    )


def _spec_cell(candidate: Candidate, metric: str) -> str:
    return (
        "# Spec-path candidate: rebuild + score through the same pipeline iterate used.\n"
        "from iterate.adapters.data.tabular import load_csv  # noqa: F811 (ds already loaded)\n"
        "from iterate.schemas.experiment import Candidate\n"
        "from iterate.targets.model import ModelTarget\n\n"
        f"target = ModelTarget(ds, metric={metric!r})\n"
        f"candidate = Candidate(description={candidate.description!r}, "
        f"changes={candidate.changes!r}, rationale={candidate.rationale!r})\n"
        "result = target.run(candidate)\n"
        "print(result.metrics.values if result.metrics else result.error)"
    )


def _rationale_md(candidate: Candidate) -> str:
    return f"### Rationale\n\n{candidate.rationale.strip() or '(none given)'}"


__all__ = [
    "build_notebook",
    "build_session_notebook",
    "save_eval_builder",
    "save_inputs",
    "save_notebook",
    "slug",
]
