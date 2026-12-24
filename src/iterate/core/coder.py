"""The coding agent: one experiment as a cell-by-cell kernel session.

A multi-turn tool loop: the LLM calls ``run_cell(code)`` and sees the real output,
or ``finish`` once `predictions.csv` is written. A host-authored preamble loads the
inputs first; holdout labels never enter the kernel, and predictions are scored
host-side through `core.scoring`.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from iterate.core import codegen
from iterate.core.scoring import (
    PICTURE_NUMBER_EXTRAS,
    direction,
    equals,
    metric_guidance,
    own_call,
    requires_proba,
    split_name,
    task_for_metric,
)
from iterate.prompts import PROMPTS
from iterate.schemas.experiment import ExperimentResult
from iterate.schemas.llm import Message, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from pathlib import Path

    from iterate.adapters.compute.deps import Installer, Plan
    from iterate.adapters.compute.kernel import CellResult, StatefulKernel
    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.interactive import RunController
    from iterate.llm.base import LLMClient


class CodingAgentError(RuntimeError):
    """The coding session failed irrecoverably (e.g. the LLM backend errored)."""


log = logging.getLogger(__name__)

_PROMPTS = PROMPTS["coder"]
# Feed the agent the FULL cell output (EDA tables, value_counts, etc.) — modern
# context windows are large and that output is what it reasons from. Only a very
# high ceiling remains, to bound a pathological dump (e.g. printing the whole frame).
_OBSERVATION_TAIL = 20000
_MISSING_MODULE = re.compile(r"No module named ['\"]([\w.]+)['\"]")
# The watch's file is written by cells; anything that is not an import name is ignored.
_MODULE_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
# Modules a notebook imports only to learn where it is running. They are missing here by
# definition, and installing what PyPI happens to hold under those names buys nothing.
# `google` is here beside `google.colab` because a dotted import whose top-level package
# is absent fails on the parent, so that is the name the watch records.
_PROBES = frozenset(
    {
        "google",
        "google.colab",
        "kaggle_secrets",
        "kaggle_datasets",
        "kaggle_web_client",
        "torch_xla",
        "apex",
    }
)
_REPEAT_WINDOW = 6  # how many recent executed cells the repeated-cell breaker remembers
_SAME_ERROR_LIMIT = 3  # recurrences of one error signature before escalating the nudge
# Consecutive errored cells (no success in between) before the session is ended
# early. The repeat/same-error breakers catch identical code and identical error
# signatures; a weak model can also thrash with a DIFFERENT typo each cell (live:
# 'X_holdut', a truncated cell, a bad column name — 32 cells, 8s of kernel time).
# Ending the session hands over to the submission guarantee, which banks a floor.
_MAX_CONSECUTIVE_ERRORS = 6


def _error_signature(error: str) -> str:
    """A stable one-line fingerprint of an error for the same-error breaker: the last
    non-empty traceback line (the `ExceptionType: message`), so two cells that fail
    the same way collapse to one signature even when their code differs."""
    lines = [ln.strip() for ln in (error or "").splitlines() if ln.strip()]
    return lines[-1][:160] if lines else ""


# SyntaxError messages that mean the CELL WAS CUT OFF mid-generation, not that the
# model wrote wrong syntax — executing a chopped cell wastes a turn on a misleading
# traceback (live: cells ending "Xa_cat_" / "class_weight='balanced')." died as
# 'unexpected EOF while parsing').
_TRUNCATION_SIGNS = (
    "unexpected EOF",
    "was never closed",
    "unterminated string literal",
    "unterminated triple-quoted string",
)


def _looks_truncated(code: str) -> str | None:
    """The truncation reason when a cell reads as cut off mid-token, else None.
    Deliberately narrow: ordinary syntax errors still execute so the model sees the
    real traceback, and IPython magics (which ast cannot parse) pass through."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        message = str(exc)
        if any(sign in message for sign in _TRUNCATION_SIGNS):
            return message.splitlines()[0][:120]
    return None


def _carried_lines(starting_code: str | None) -> frozenset[str]:
    """The carried best's code, as a set of stripped non-comment lines — the
    reference for what counts as NEW code in this session."""
    if not starting_code:
        return frozenset()
    return frozenset(
        line.strip()
        for line in starting_code.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def lever_executed(cells: list[Cell], markers: tuple[str, ...], starting_code: str | None) -> bool:
    """True when the briefed lever's markers appear on a NEW line of a SUCCESSFULLY
    executed agent cell — the post-session verdict on whether the commissioned lever
    was actually measured (an errored attempt does not count as measured)."""
    successful = [c for c in cells if not c.error]
    return _markers_present(successful, markers, _carried_lines(starting_code))


def _markers_present(
    cells: list[Cell], markers: tuple[str, ...], carried: frozenset[str] = frozenset()
) -> bool:
    """True when any lever-class marker appears on a NEW agent-cell code line.

    Diff-scoped on purpose: sessions rebuild the carried best, so its code (with
    the PREVIOUS levers' markers, e.g. an inherited threshold write) is present in
    every session — scanning the whole corpus let the gate false-pass while the
    briefed lever was never fit (live: class_weight briefed, never coded, gate
    silent because the carried pipeline contained the string 'threshold'). Only
    lines not byte-copied from the carried code count as evidence of the lever."""
    new_lines = [
        line.strip().lower()
        for c in cells
        if c.source == "agent"
        for line in c.code.splitlines()
        if line.strip() and not line.strip().startswith("#") and line.strip() not in carried
    ]
    # Same neutralization as the supervisor's marker matching: the model-swap
    # marker "gradientboosting" must not match inside the default estimator's
    # "histgradientboosting" (rebuilt in every session).
    corpus = "\n".join(new_lines).replace("histgradientboosting", "hgb")
    return any(m in corpus for m in markers)


def _normalize_code(code: str) -> str:
    """Code reduced to what actually runs, for duplicate detection: strip each line,
    drop blank and comment-only lines. So a re-submitted cell with only whitespace or
    comment edits still reads as a repeat, but any real code change does not."""
    lines = []
    for raw in code.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines)


def _missing_module(error: str | None) -> str | None:
    match = _MISSING_MODULE.search(error or "")
    return match.group(1) if match else None


def _validate_predictions(
    preds: bytes | None, n_test: int, *, train: Any = None, task: str = "classification"
) -> str | None:
    """Why a `finish` should be rejected, or None if predictions are valid. Same
    front-half checks as scoring, run at finish time so we don't end empty-handed."""
    if not preds:
        return "predictions.csv was not found in the working directory"
    raw = preds.decode(errors="replace")
    if not raw.strip():
        return "predictions.csv is empty"
    lines = codegen.prediction_rows(raw, expected=n_test)
    count = len(lines)
    if count != n_test:
        return f"expected {n_test} predictions (one per holdout row), found {count}"
    # An index column rode into the file (to_csv without index=False): every line
    # reads "i,value" with i counting 0..n-1. Passed the count check in a live run,
    # then scoring choked on "could not convert string to float: '0,0'" — the one
    # FAILED iteration in 100+. Catch it here so the coder fixes it in-session.
    first_fields = [line.split(",", 1)[0] for line in lines[:50]]
    if all("," in line for line in lines) and first_fields == [
        str(i) for i in range(len(first_fields))
    ]:
        return (
            "each line must be ONE value, but the file has an index column "
            "(lines look like '0,1'); rewrite with .to_csv(..., index=False, header=False)"
        )
    if train is not None:
        try:
            codegen.read_predictions(lines, train, task=task)
        except codegen.PredictionsError as exc:
            return str(exc)
    return None


def _proba_requirement(metric: str) -> str:
    """The extra submission rule for a probability metric, or "" for a label metric.

    Appended to the coder's system prompt rather than made permanent: a run on f1
    should not carry an instruction about a file it must never write, and every
    line in that prompt is competing for a weak model's attention.
    """
    if not requires_proba(metric):
        return ""
    label = split_name(metric)[1]
    whose = f"probability of '{label}'" if label else "positive-class probability"
    return (
        f"\n    6. '{metric}' is scored from PROBABILITIES, not labels. As well as "
        f"'{codegen.PREDICTIONS_CSV}', write predict_proba output to "
        f"'{codegen.PROBABILITIES_CSV}' in the same X_holdout order: for two classes "
        f"one {whose} per line, for more one comma-separated value "
        "per class per line, no header, no index. finish is rejected without it."
    )


def _validate_probabilities(
    probs: bytes | None, n_test: int, labels: int | None = None
) -> str | None:
    """Why a `finish` should be rejected for want of probabilities, or None if they
    are valid. Only consulted when the primary metric needs them.

    Deliberately a separate file from predictions.csv rather than a second column:
    that file's validator reads a two-field line as an index-column mistake, and
    that guard already caught the worst failure of the v0.2 live runs.
    """
    try:
        codegen.parse_probabilities(probs, expected=n_test, labels=labels)
    except ValueError as exc:
        return str(exc)
    return None


@dataclass(frozen=True)
class Cell:
    """One cell of the session — for the notebook deliverable + memory."""

    code: str
    stdout: str
    stderr: str
    error: str | None
    source: str  # "preamble" (trusted host cell) | "agent" | "fallback" (host floor submit)
    outputs: list[dict[str, Any]] = field(default_factory=list)  # nbformat-ready cell outputs
    thinking: str | None = None  # the model's reasoning that produced this cell (think mode)
    timed_out: bool = False  # killed at the per-cell limit — the failure record needs the WHY


@dataclass(frozen=True)
class CodingResult:
    """A finished session: the scored result + the full cell transcript."""

    result: ExperimentResult
    cells: list[Cell]
    # sha256 of the submitted predictions bytes — the loop hands the best's digest
    # to the NEXT session so a byte-identical re-submission can be caught in-session.
    predictions_sha256: str | None = None


def _build_tool(key: str) -> ToolSpec:
    tool = _PROMPTS["tools"][key]
    spec: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
    if key == "run_cell":
        spec["properties"] = {"code": {"type": "string", "description": tool["code"]}}
        spec["required"] = ["code"]
    return ToolSpec(name=tool["name"], description=tool["description"], parameters=spec)


RUN_CELL = _build_tool("run_cell")
FINISH = _build_tool("finish")


class CodingAgent:
    """Runs one experiment as a cell-by-cell session on a stateful kernel."""

    def __init__(
        self,
        client: LLMClient,
        kernel: StatefulKernel,
        *,
        metric: str,
        average: str | None = None,
        deadline_seconds: float = 300.0,
        cell_timeout: float = 120.0,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        install: bool = True,
        max_cells: int = 50,  # safety backstop against a non-finishing loop; time is the real bound
        context_budget_chars: int = 400_000,  # prompt cap; oldest observations elide first
        wall_ceiling_seconds: float = 1800.0,  # hard wall-clock bound on one session
        controller: RunController | None = None,  # interactive pause/chat; None = today's behavior
        # Target family. Defaults keep the tabular path unchanged; the prompt
        # family supplies all four.
        preamble: str | None = None,
        extra_inputs: dict[str, bytes] | None = None,
        floor_cell: str | None = None,
        family: str = "tabular",
        installer: Installer | None = None,
        cell_prefix: str | Callable[[float], str] = codegen.RESET_INPUTS,
        floor_carries_code: bool = True,
        data_summary: str | None = None,
        keep_model: Path | None = None,
    ) -> None:
        self._client = client
        self._kernel = kernel
        self._metric = metric
        self._average = average
        self._deadline_seconds = deadline_seconds
        self._cell_timeout = cell_timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._install = install
        self._max_cells = max_cells
        self._context_budget_chars = context_budget_chars
        self._controller = controller
        # The kernel-time deadline does not charge LLM latency, so a session of
        # tiny errored cells is unbounded in wall-clock without this.
        self._wall_ceiling_seconds = wall_ceiling_seconds
        self._preamble = preamble
        self._extra_inputs = extra_inputs
        self._floor_cell = floor_cell
        self._family = family
        # None installs through the kernel itself: an e2b sandbox is disposable.
        self._installer = installer
        # A callable is handed the kernel seconds the session has used before the cell.
        self._cell_prefix = cell_prefix
        self._work = 0.0
        # An image floor writes predictions from the labels alone: there is no recipe in
        # the carried code for it to re-run, and re-running one is a fit of minutes.
        self._floor_carries_code = floor_carries_code
        self._data_summary = data_summary
        # One host-side slot for the session's saved network: `close()` deletes the
        # kernel's folder before the loop knows whether the try won.
        self._keep_model = keep_model
        self._watched: set[str] = set()
        self._train: Any = None

    def _nudge(self, key: str) -> str:
        """The family's own wording for a nudge where it has one. The tabular nudges
        name LogisticRegression and fitted transformers, which an image cell has not
        got, and a floor model follows what it reads."""
        return str(_PROMPTS.get(f"{self._family}_{key}") or _PROMPTS[key])

    def _prefixed(self, code: str) -> str:
        prefix = self._cell_prefix
        return (prefix(self._work) if callable(prefix) else prefix) + code

    def _session_preamble(self) -> str:
        return self._preamble if self._preamble is not None else codegen.session_preamble()

    def _summary(self, dataset: TabularDataset) -> str:
        from iterate.core.proposer import summarize_dataset

        return self._data_summary if self._data_summary is not None else summarize_dataset(dataset)

    def run(
        self,
        *,
        dataset: TabularDataset,
        brief: str,
        experiment_id: str,
        starting_code: str | None = None,
        starting_score: float | None = None,
        brief_markers: Sequence[str] | None = None,
        seen_digests: Collection[str] | None = None,
        starting_files: dict[str, bytes] | None = None,
        starting_recipe: dict[str, Any] | None = None,
        lever_gate: Callable[[list[Cell]], bool] | None = None,
        lever_name: str = "",
    ) -> CodingResult:
        cells: list[Cell] = []
        if self._controller is not None:
            # Share the live transcript by reference: a question typed mid-run
            # is usually about the work on screen, which is not in Memory until
            # this experiment finishes.
            self._controller.live_cells = cells
        inputs = codegen.build_inputs(dataset)
        if self._extra_inputs:
            inputs.update(self._extra_inputs)
        if starting_files:
            inputs.update(starting_files)
        self._train = dataset.train_target
        if self._keep_model is not None:
            self._keep_model.unlink(missing_ok=True)
        self._kernel.start(inputs)
        try:
            pre = self._session_preamble()
            pre_result = self._kernel.run_cell(pre, timeout=self._cell_timeout)
            cells.append(_cell(pre, pre_result, "preamble"))

            messages = _build_messages(
                data_summary=self._summary(dataset),
                metric=self._metric,
                direction=direction(self._metric),
                brief=brief,
                preamble_output=_observation(pre_result),
                starting_code=starting_code,
                starting_score=starting_score,
                family=self._family,
                starting_recipe=starting_recipe,
                labels=codegen.session_labels(inputs[codegen.TRAIN_CSV], dataset.target),
            )
            self._drive(
                messages,
                cells,
                n_test=dataset.n_test,
                experiment_id=experiment_id,
                brief_markers=tuple(brief_markers or ()),
                seen_digests=frozenset(seen_digests or ()),
                carried=_carried_lines(starting_code),
                lever_gate=lever_gate,
                lever_name=lever_name,
            )

            preds = self._kernel.read_output(codegen.PREDICTIONS_CSV)
            probs = self._kernel.read_output(codegen.PROBABILITIES_CSV)
            # A probability metric with no probabilities is as empty-handed as no
            # predictions at all, so it takes the floor path too.
            unusable = self._unusable(preds, probs, dataset.n_test)
            # Only a submit that finished before the stop is scored: the floor and the
            # carried code would call the model again, and what a cell wrote after the
            # stop did not come from it.
            if (spent := self._budget_spent()) is not None and not self._submitted_whole(
                preds, unusable=unusable, n_test=dataset.n_test
            ):
                return _not_scored(experiment_id, spent, cells)
            missed = self._kernel.read_output(codegen.NO_REPLY_TXT) if unusable else None
            if unusable and missed is None:
                self._bank_floor(
                    cells,
                    starting_code=starting_code,
                    n_test=dataset.n_test,
                    experiment_id=experiment_id,
                )
                preds = self._kernel.read_output(codegen.PREDICTIONS_CSV)
                probs = self._kernel.read_output(codegen.PROBABILITIES_CSV)
                whole = self._submitted_whole(
                    preds,
                    unusable=self._unusable(preds, probs, dataset.n_test),
                    n_test=dataset.n_test,
                )
                # The carried code asks the provider too, and the budget can stop it. A
                # submit it finished stands, as in the session; the canned floor's
                # prompt.json holds no fingerprint, so it is never banked for a prompt
                # the provider left unanswered.
                missed = None if whole else self._kernel.read_output(codegen.NO_REPLY_TXT)
                if (spent := self._budget_spent()) is not None and not whole:
                    return _not_scored(experiment_id, spent, cells)
            if missed is not None:
                # The prompts were not answered in full, and a floor banked in their
                # place would be credited to the brief.
                return _not_scored(experiment_id, missed, cells)
            result = codegen.score_predictions(
                dataset,
                preds,
                metric=self._metric,
                experiment_id=experiment_id,
                probabilities_csv=probs,
                average=self._average,
                open_vocabulary=self._family == "prompt",
                also=PICTURE_NUMBER_EXTRAS if self._family == "vision" else (),
            )
            # The live path reads outputs here, not through `score_code_job`, so
            # the submitted prompt must be picked up here or it never reaches the
            # experiment record.
            if (submitted := self._kernel.read_output(codegen.PROMPT_JSON)) is not None:
                if swapped := codegen.submission_was_swapped(
                    submitted, preds, expected=dataset.n_test
                ) or codegen.unreported_no_reply(submitted, preds, expected=dataset.n_test):
                    # Predictions on disk are not the ones `submit()` produced, so
                    # they did not come from the model under test. Verifiable, so a
                    # hard rejection rather than a Critic flag.
                    log.warning("coder[%s]: %s", experiment_id, swapped)
                    result = codegen.rejected(result, swapped)
                artifacts = {
                    **result.artifacts,
                    codegen.PROMPT_JSON: submitted.decode(errors="replace"),
                }
                result = result.model_copy(update={"artifacts": artifacts})
            elif self._family == "prompt" and (
                unreported := codegen.unreported_no_reply(None, preds, expected=dataset.n_test)
            ):
                result = codegen.rejected(result, unreported)
            if (
                self._family == "prompt"
                and (board := self._kernel.read_output(codegen.BOARD_JSONL)) is not None
            ):
                artifacts = {
                    **result.artifacts,
                    codegen.BOARD_JSONL: board.decode(errors="replace"),
                }
                result = result.model_copy(update={"artifacts": artifacts})
            # The image path's twin: the recipe a submit helper recorded, kept only when
            # it still describes the predictions on disk (a later cell, or the floor,
            # can have written over them).
            recorded = self._kernel.read_output(codegen.RECIPE_JSON)
            if recorded is not None and _recipe_describes(recorded, preds):
                artifacts = {
                    **result.artifacts,
                    codegen.RECIPE_JSON: recorded.decode(errors="replace"),
                }
                result = result.model_copy(update={"artifacts": artifacts})
                self._keep(recorded, experiment_id)
            if result.error:
                forensics = _failure_forensics(cells)
                if forensics:
                    result = result.model_copy(update={"error": f"{result.error} ({forensics})"})
            logs = _tail("\n".join(c.stdout for c in cells if c.stdout))
            return CodingResult(
                result=result.model_copy(update={"logs": logs or None}),
                cells=cells,
                predictions_sha256=hashlib.sha256(preds).hexdigest() if preds else None,
            )
        finally:
            if self._controller is not None:
                self._controller.live_cells = None
            self._kernel.close()

    def _refused(self, preds: bytes | None, n_test: int) -> str | None:
        """Why these predictions cannot be scored, or None. A prompt session's answers are
        written by the harness, unusable ones included, so only their count is checked."""
        train = None if self._family == "prompt" else self._train
        return _validate_predictions(preds, n_test, train=train, task=task_for_metric(self._metric))

    def _unusable(self, preds: bytes | None, probs: bytes | None, n_test: int) -> bool:
        return self._refused(preds, n_test) is not None or (
            requires_proba(self._metric) and self._no_probabilities(probs, n_test) is not None
        )

    def _no_probabilities(self, probs: bytes | None, n_test: int) -> str | None:
        return _validate_probabilities(probs, n_test, self._train.nunique())

    def _budget_spent(self) -> bytes | None:
        """Why the session's calls to the model under test were stopped for money, or
        None. Only a prompt session calls a model it pays for."""
        if self._family != "prompt":
            return None
        return self._kernel.read_output(codegen.TUNING_BUDGET_TXT)

    def _submitted_whole(self, preds: bytes | None, *, unusable: bool, n_test: int) -> bool:
        """Whether the predictions on disk are the ones a finished `submit()` wrote: its
        prompt.json holds their fingerprint. The floor's prompt.json holds none."""
        if unusable:
            return False
        submitted = self._kernel.read_output(codegen.PROMPT_JSON)
        try:
            recorded = json.loads(submitted or b"{}").get("answers_sha256")
        except (ValueError, TypeError, AttributeError):
            return False
        return bool(recorded) and not codegen.submission_was_swapped(
            submitted, preds, expected=n_test
        )

    def _keep(self, recipe_json: bytes, experiment_id: str) -> None:
        """The network recipe.json names, copied out before `close()` deletes the kernel's
        folder, and only when its digest is the recorded one."""
        if self._keep_model is None:
            return
        wanted = json.loads(recipe_json).get("model_sha256")
        saved = self._kernel.read_output(codegen.NETWORK_PT) if wanted else None
        if saved is None or hashlib.sha256(saved).hexdigest() != wanted:
            if wanted:
                log.warning(
                    "coder[%s]: the saved network does not match recipe.json", experiment_id
                )
            return
        # Through a second name: a copy that stops part way must never sit in the slot,
        # where the loop would take it for the winner's network.
        part = self._keep_model.with_name(self._keep_model.name + ".part")
        try:
            part.write_bytes(saved)
            part.replace(self._keep_model)
        except OSError as exc:
            log.warning("coder[%s]: could not keep %s: %s", experiment_id, self._keep_model, exc)

    def inspect(
        self,
        *,
        dataset: TabularDataset,
        brief: str = "",
        experiment_id: str = "inspect",
        max_cells: int = 6,
    ) -> str:
        """An unscored look at the data: run cells that PRINT, return what they printed.

        Not an experiment: no predictions, no floor, no score, no `Experiment`.
        The findings travel the Researcher's seam, as text folded into the next
        `decide()`. Returns "" when nothing worth carrying was printed.
        """
        cells: list[Cell] = []
        if self._controller is not None:
            self._controller.live_cells = cells
        inputs = codegen.build_inputs(dataset)
        if self._extra_inputs:
            inputs.update(self._extra_inputs)
        try:
            self._kernel.start(inputs)
            pre = self._session_preamble()
            pre_result = self._kernel.run_cell(pre, timeout=self._cell_timeout)
            cells.append(_cell(pre, pre_result, "preamble"))
            messages = [
                Message(role="system", content=_PROMPTS["inspect_system"]),
                Message(
                    role="user",
                    content=_PROMPTS["inspect_user_template"].format(
                        data_summary=self._summary(dataset),
                        metric=self._metric,
                        brief=brief.strip() or "(no particular question — profile the data)",
                        preamble_output=_observation(pre_result),
                    ),
                ),
            ]
            self._drive(
                messages,
                cells,
                n_test=dataset.n_test,
                experiment_id=experiment_id,
                inspect=True,
                max_cells=max_cells,
            )
        except Exception as exc:  # a free step must never be able to cost the run
            log.warning("coder[%s]: inspection failed: %s", experiment_id, exc)
            return ""
        finally:
            if self._controller is not None:
                self._controller.live_cells = None
            self._kernel.close()
        return _inspection_findings(cells)

    def _drive(
        self,
        messages: list[Message],
        cells: list[Cell],
        *,
        n_test: int,
        experiment_id: str,
        brief_markers: tuple[str, ...] = (),
        seen_digests: frozenset[str] = frozenset(),
        carried: frozenset[str] = frozenset(),
        inspect: bool = False,
        max_cells: int | None = None,
        lever_gate: Callable[[list[Cell]], bool] | None = None,
        lever_name: str = "",
    ) -> None:
        """The tool loop: run_cell, feed the output back, repeat, until a VERIFIED
        finish or the deadline. The deadline charges kernel-execution seconds only.

        `finish` is rejected unless valid predictions are written. Three nudges each
        fire at most once, and the next finish is accepted: a first valid finish with
        most of the budget unspent, a submission whose executed cells carry none of
        the brief's lever markers, and a submission byte-identical to ANY earlier
        experiment's. An ``inspect`` session writes no predictions, so every gate
        is skipped."""
        work = 0.0  # kernel-execution seconds spent — the budget the deadline bounds
        self._work = work
        warned = False
        improve_nudged = False
        lever_nudged = False
        identical_nudged = False
        recent_cells: list[str] = []  # normalized code of the last few executed cells
        error_sig_counts: dict[str, int] = {}  # how often each error signature has recurred
        consecutive_errors = 0  # errored cells since the last successful one
        truncation_rejections = 0  # consecutive truncated cells rejected unexecuted
        session_start = time.monotonic()
        for _ in range(max_cells if max_cells is not None else self._max_cells):
            if self._controller is not None:
                # Interactive boundary FIRST: a pause blocks in place (a return
                # would kill the kernel) and shifts the wall-ceiling anchor so the
                # checks below see the credit. A user note is injected here because
                # the loop top is the only point where the last message is not a
                # tool result.
                self._controller.status = f"session {experiment_id}: at a cell boundary"
                paused = self._controller.checkpoint(self._kernel)
                if paused:
                    session_start += paused
                if self._controller.abort_requested:
                    log.info("coder[%s]: user stop; ending session", experiment_id)
                    self._controller.reply(
                        "session ended — banking a floor submission so this iteration "
                        "still scores, then winding down"
                    )
                    return
                for user_note in self._controller.take_session_notes():
                    messages.append(
                        Message(role="user", content=_PROMPTS["user_note_prefix"] + user_note)
                    )
                self._controller.status = f"session {experiment_id}: model writing the next cell"
            if work >= self._deadline_seconds:
                break
            if self._budget_spent() is not None:
                log.info(
                    "coder[%s]: the tuning spend stopped a pass; ending the session", experiment_id
                )
                break
            if time.monotonic() - session_start >= self._wall_ceiling_seconds:
                log.info(
                    "coder[%s]: wall-clock ceiling (%.0fs) reached after %d cells; ending session",
                    experiment_id,
                    self._wall_ceiling_seconds,
                    sum(1 for c in cells if c.source == "agent"),
                )
                break
            if work >= 0.8 * self._deadline_seconds and not warned:
                messages.append(
                    Message(
                        role="user",
                        content=self._nudge("budget_nudge").format(
                            predictions_csv=codegen.PREDICTIONS_CSV
                        ),
                    )
                )
                warned = True
            _fit_context(messages, self._context_budget_chars)
            response = self._client.chat(
                messages,
                tools=[RUN_CELL, FINISH],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
            call = next(
                (c for c in response.tool_calls if c.name in (RUN_CELL.name, FINISH.name)), None
            )
            if call is None:
                messages.append(Message(role="user", content=_PROMPTS["retry_nudge"]))
                continue
            messages.append(Message(role="assistant", tool_calls=[call]))
            if call.name == FINISH.name:
                if inspect:
                    return  # nothing to verify: an inspection submits nothing
                # Verified finish: only end if valid predictions were actually written.
                preds = self._kernel.read_output(codegen.PREDICTIONS_CSV)
                reason = self._refused(preds, n_test)
                if reason is None and requires_proba(self._metric):
                    # Caught here rather than at scoring time: rejecting the finish
                    # sends the model back into the session with a turn left to write
                    # the file, instead of losing the whole iteration to the floor.
                    probs = self._kernel.read_output(codegen.PROBABILITIES_CSV)
                    proba_reason = self._no_probabilities(probs, n_test)
                    if proba_reason is not None:
                        reason = (
                            f"{self._metric} is scored from probabilities, so "
                            f"{codegen.PROBABILITIES_CSV} is required as well: {proba_reason}"
                        )
                if reason is None:
                    # Lever gate (once): the briefed change never reached a single
                    # executed cell — a submission without it is not this experiment.
                    gate_open = (
                        not lever_gate(cells)
                        if lever_gate is not None
                        else bool(brief_markers)
                        and not _markers_present(cells, brief_markers, carried)
                    )
                    if gate_open and not lever_nudged:
                        lever_nudged = True
                        log.info(
                            "coder[%s]: lever gate fired — briefed change absent from all cells",
                            experiment_id,
                        )
                        messages.append(
                            _tool_msg(
                                call,
                                self._nudge("lever_missing_nudge").format(
                                    lever=lever_name or ", ".join(brief_markers[:3]),
                                    predictions_csv=codegen.PREDICTIONS_CSV,
                                ),
                            )
                        )
                        continue
                    # Identical gate (once): the submission is byte-identical to an
                    # earlier experiment's — zero information gained this iteration.
                    if (
                        seen_digests
                        and not identical_nudged
                        and preds is not None
                        and hashlib.sha256(preds).hexdigest() in seen_digests
                    ):
                        identical_nudged = True
                        log.info(
                            "coder[%s]: identical gate fired — submission matches an earlier experiment",
                            experiment_id,
                        )
                        messages.append(
                            _tool_msg(
                                call,
                                self._nudge("identical_submission_nudge").format(
                                    predictions_csv=codegen.PREDICTIONS_CSV
                                ),
                            )
                        )
                        continue
                    # Improve nudge (once): a first valid submission with most of the
                    # working budget unspent should be iterated on, not banked. The
                    # next finish is always accepted — a nudge, not a wall.
                    if not improve_nudged and work < 0.5 * self._deadline_seconds:
                        improve_nudged = True
                        messages.append(
                            _tool_msg(
                                call,
                                self._nudge("improve_nudge").format(
                                    predictions_csv=codegen.PREDICTIONS_CSV
                                ),
                            )
                        )
                        continue
                    messages.append(_tool_msg(call, "predictions verified; ending session"))
                    return
                messages.append(
                    _tool_msg(
                        call,
                        self._nudge("finish_rejected").format(
                            reason=reason, predictions_csv=codegen.PREDICTIONS_CSV
                        ),
                    )
                )
                # An earlier cell can put the file right. Only the last one is a repeat.
                del recent_cells[:-1]
                continue
            code = call.arguments.get("code")
            if not isinstance(code, str) or not code.strip():
                messages.append(_tool_msg(call, "error: run_cell needs non-empty 'code'"))
                continue
            # Truncated-cell guard: a mid-token cutoff is a transport artifact, not
            # the model's intent — reject it unexecuted (free) so the retry sends
            # the complete cell. Capped so a persistently-truncating model still
            # falls through to real execution and the error breakers.
            truncation = _looks_truncated(code)
            if truncation and truncation_rejections < 3:
                truncation_rejections += 1
                messages.append(
                    _tool_msg(call, _PROMPTS["truncated_cell_nudge"].format(error=truncation))
                )
                continue
            truncation_rejections = 0
            # Before the repeat breaker, so a re-sent installer cell is still named as one.
            if found := codegen.runs_installer(code):
                consecutive_errors += 1
                log.info(
                    "coder[%s]: refused a cell that runs an installer (%s)",
                    experiment_id,
                    found.evidence,
                )
                if found.query:
                    key = "installer_query_refused"
                else:
                    key = "installer_refused" if self._install else "installer_refused_no_install"
                messages.append(_tool_msg(call, _PROMPTS[key]))
                if consecutive_errors >= _MAX_CONSECUTIVE_ERRORS:
                    return
                continue
            # Repeated-cell breaker: a weak model can lock into re-running an identical
            # cell (or cycling a few) whose output never changes — burning turns for no
            # new evidence. Refuse the duplicate (free, no kernel time) and tell it to
            # act differently. Window, not just last cell, because the loop can cycle.
            normalized = _normalize_code(code)
            if normalized in recent_cells:
                messages.append(_tool_msg(call, _PROMPTS["repeat_rejected"]))
                continue
            recent_cells.append(normalized)
            del recent_cells[:-_REPEAT_WINDOW]
            cell_result, note, spent, restarted = self._run_with_installs(
                code, cells, experiment_id
            )
            if restarted:
                # A restart emptied the namespace, so every earlier output is stale.
                recent_cells[:] = [normalized]
                error_sig_counts.clear()
                # A cell that had to be restarted out of the way still failed: leaving
                # the count intact keeps the timeout breaker able to end the session.
                if not cell_result.timed_out:
                    consecutive_errors = 0
            goes_on = codegen.GOES_ON in cell_result.stdout
            if goes_on and normalized in recent_cells:
                # rank(), best() and a cut submit go on from the answers already cached, so
                # the same cell sent again is the next step, not a repeat.
                recent_cells.remove(normalized)
            work += spent
            self._work = work
            cells.append(_cell(code, cell_result, "agent", thinking=response.thinking))
            # Per-cell progress: a long local-model session is otherwise silent for
            # minutes. One line per executed cell shows it IS moving — which cell, how
            # it landed, and how much of the kernel-time budget is gone.
            n_agent_cells = sum(1 for c in cells if c.source == "agent")
            if cell_result.timed_out:
                status = "timed out"
            elif cell_result.error:
                status = f"error: {_error_signature(cell_result.error)}"
            else:
                status = "ok"
            log.info(
                "coder[%s]: cell %d %s (%.1fs, %.0f/%.0fs budget)",
                experiment_id,
                n_agent_cells,
                status,
                spent,
                work,
                self._deadline_seconds,
            )
            if self._controller is not None:
                self._controller.emit(
                    "cell",
                    code=code,
                    index=n_agent_cells,
                    status=status,
                    seconds=spent,
                    ok=not (cell_result.error or cell_result.timed_out),
                    budget_spent=work,
                    budget_total=self._deadline_seconds,
                )
            obs = _observation(cell_result)
            if note:
                obs = note + "\n\n" + obs
            if blocked := self._kernel.blocked(cell_result.error):
                if blocked.program:
                    extra = _PROMPTS["blocked_program_note"].format(path=blocked.path)
                else:
                    extra = _PROMPTS["outside_folder_note"].format(
                        path=blocked.path, inputs=_PROMPTS["outside_folder_inputs"][self._family]
                    )
                obs = extra + "\n\n" + obs
            # Same-error breaker: the repeated-cell breaker only catches IDENTICAL code;
            # a weak model also thrashes by re-hitting the SAME error with cosmetically
            # different cells (e.g. swapping the encoder while the real cause — a string
            # column reaching a numeric step — is unchanged). When an error signature
            # recurs, escalate with a nudge that names it and forbids cosmetic retries.
            if cell_result.timed_out:
                # A timeout is a failure the breakers must see: a live run burned
                # its whole budget re-running an identical two-minute fit because
                # timeouts didn't count and carried no corrective nudge.
                consecutive_errors += 1
                if consecutive_errors >= _MAX_CONSECUTIVE_ERRORS:
                    log.info(
                        "coder[%s]: %d consecutive failed cells (timeouts included); ending session early",
                        experiment_id,
                        consecutive_errors,
                    )
                    return
                obs = (
                    self._nudge("timeout_nudge").format(seconds=int(self._cell_timeout))
                    + "\n\n"
                    + obs
                )
            elif cell_result.error and not goes_on:
                consecutive_errors += 1
                if consecutive_errors >= _MAX_CONSECUTIVE_ERRORS:
                    # A DIFFERENT error each time evades the repeat and same-error
                    # breakers; this many in a row means the session is lost. End it
                    # — the submission guarantee banks a floor.
                    log.info(
                        "coder[%s]: %d consecutive errored cells; ending session early",
                        experiment_id,
                        consecutive_errors,
                    )
                    return
                sig = _error_signature(cell_result.error)
                error_sig_counts[sig] = error_sig_counts.get(sig, 0) + 1
                if error_sig_counts[sig] >= _SAME_ERROR_LIMIT:
                    obs = self._nudge("same_error_nudge").format(error=sig) + "\n\n" + obs
            else:
                consecutive_errors = 0
            if not cell_result.timed_out:
                namespace = self._kernel.namespace_summary()
                if namespace:
                    # The correction goes FIRST, where a misspelling is read, rather
                    # than being left for the model to spot in the listing below.
                    if hint := name_error_hint(cell_result.error, namespace):
                        obs = hint + "\n\n" + obs
                    obs += (
                        "\n\nVariables defined now (build on these; don't re-import or re-load):\n"
                    )
                    obs += namespace
            messages.append(_tool_msg(call, obs))

    def _bank_floor(
        self, cells: list[Cell], *, starting_code: str | None, n_test: int, experiment_id: str
    ) -> None:
        """The submission guarantee: the session ended with NO valid predictions (a
        heavy lever ate the whole budget, or the approach was abandoned), so bank a
        floor instead of recording a total loss. Host-authored and run AFTER the
        agent's kernel budget: first the carried-forward best code (reproduces
        roughly the best score), else a canned deterministic baseline. The cell is
        labeled "fallback" so the notebook shows the harness banked it, not the
        coder — and the coder's prompt never mentions it, so the pressure to submit
        stays on the model."""
        candidates: list[tuple[str, str]] = []
        if self._floor_carries_code and starting_code and starting_code.strip():
            candidates.append(("carried-forward best", starting_code.strip()))
        candidates.append(
            (
                "canned baseline",
                self._floor_cell
                if self._floor_cell is not None
                else codegen.fallback_baseline(
                    task_for_metric(self._metric), with_proba=requires_proba(self._metric)
                ),
            )
        )
        # A dead session's namespace is untrusted: a stale or mutated variable could
        # steer the carried code into a silently different pipeline. Wipe it and
        # reload the pristine inputs first (plumbing, not recorded as cells).
        self._kernel.run_cell("%reset -f", timeout=self._cell_timeout)
        self._kernel.run_cell(self._session_preamble(), timeout=self._cell_timeout)
        for label, code in candidates:
            cell_result = self._kernel.run_cell(self._prefixed(code), timeout=self._cell_timeout)
            cells.append(_cell(code, cell_result, "fallback"))
            if self._refused(self._kernel.read_output(codegen.PREDICTIONS_CSV), n_test) is None:
                log.info(
                    "coder[%s]: session ended without a valid submission; banked the %s as a floor",
                    experiment_id,
                    label,
                )
                return
        log.warning(
            "coder[%s]: fallback submission failed too; recording the iteration as a failure",
            experiment_id,
        )

    def _run_with_installs(
        self, code: str, cells: list[Cell], experiment_id: str
    ) -> tuple[CellResult, str | None, float, bool]:
        """Run a cell; on a missing import, take the route the installer plans.
        Returns (result, note for the agent, kernel seconds, whether the kernel
        restarted). Planning, installing, restarting and the preamble are harness
        time and never charged.

        Each run is prefixed with the family's cell prefix, so the canonical
        X_train/y_train/X_holdout are pristine at the top of every cell."""
        runnable = self._prefixed(code)
        t0 = time.monotonic()
        result = self._kernel.run_cell(runnable, timeout=self._cell_timeout)
        spent = time.monotonic() - t0
        if result.restarted:
            # The cell ignored the interrupt, so the kernel was replaced under it.
            pre = self._kernel.run_cell(self._session_preamble(), timeout=self._cell_timeout)
            cells.append(_cell(self._session_preamble(), pre, "preamble"))
            note = _PROMPTS["timeout_restarted"].format(preamble_output=_observation(pre))
            return result, note, spent, True
        missing = _missing_module(result.error)
        if missing is None:
            # No traceback names a module, so the only evidence of a missing import is
            # what the watch recorded: the cell caught the ImportError itself.
            caught = self._caught_imports()
            note = self._caught_import_note(caught[0], result, experiment_id) if caught else None
            return result, note, spent, False
        self._watched.add(missing)
        if not self._install:
            return result, _PROMPTS["install_off_note"].format(module=missing), spent, False
        package = codegen.package_for_import(missing)
        if self._installer is None:
            return (*self._install_in_sandbox(runnable, result, package, spent), False)
        plan = self._installer.plan(
            package, kernel_modules=self._kernel.loaded_modules(), module=missing
        )
        log.info("coder[%s]: %s", experiment_id, _install_line(plan, missing))
        if plan.route in ("refuse", "next_run"):
            return result, self._route_note(plan, missing), spent, False
        if error_log := self._installer.install(plan):
            note = _PROMPTS["install_failed"].format(
                package=plan.package, error=error_log.strip()[-300:]
            )
            return result, note, spent, False
        if plan.route == "restart":
            self._kernel.restart()
            pre = self._kernel.run_cell(self._session_preamble(), timeout=self._cell_timeout)
            cells.append(_cell(self._session_preamble(), pre, "preamble"))
            note = _PROMPTS["install_restarted"].format(
                package=plan.package,
                version=plan.version,
                moves=plan.moved(),
                preamble_output=_observation(pre),
            )
        else:
            note = _PROMPTS["install_done"].format(package=plan.package, version=plan.version)
        t1 = time.monotonic()
        retried = self._kernel.run_cell(_INVALIDATE + runnable, timeout=self._cell_timeout)
        return retried, note, spent + time.monotonic() - t1, plan.route == "restart"

    def _route_note(self, plan: Plan, module: str) -> str:
        """The note for a plan that installs nothing now: refused, or saved for the next
        run. Shared by a raised import and one a cell caught."""
        if plan.route == "next_run":
            if self._installer is not None:
                self._installer.save_for_next_run(plan, module=module)
            return str(
                _PROMPTS["install_next_run"].format(
                    package=plan.package, version=plan.version, moves=plan.moved()
                )
            )
        template = _PROMPTS.get(
            f"install_refused_{plan.reason}", _PROMPTS["install_refused_unresolvable"]
        )
        return str(
            template.format(
                module=module,
                package=plan.detail if plan.reason == "installed" and plan.detail else plan.package,
                version=plan.version or "",
                detail=plan.detail,
            )
        )

    def _caught_imports(self) -> list[str]:
        """Modules this session's cells failed to import without raising. Local only: an
        e2b sandbox is disposable and installs through the kernel, and it is the one
        venue where installs are on and the harness holds no installer of its own. A
        local run without `--install` still reads the watch, so a caught import reaches
        the agent as a note rather than as silence."""
        if self._installer is None and self._install:
            return []
        raw = self._kernel.read_output(codegen.MISSING_IMPORTS) or b""
        names = dict.fromkeys(raw.decode(errors="replace").split())
        return [
            n
            for n in names
            if _MODULE_NAME.fullmatch(n) and n not in self._watched and n not in _PROBES
        ]

    def _caught_import_note(self, module: str, result: CellResult, experiment_id: str) -> str:
        """Install what a cell caught, and tell the agent to import it plainly next time.

        The cell is never re-run and the kernel is never restarted here, whatever the
        cell did: an image cell is a fit of minutes, and re-running one to reach an
        import it already worked around would cost the session twice over.
        """
        self._watched.add(module)
        lead = str(_PROMPTS["install_caught"].format(module=module))
        if result.ok:
            lead += str(_PROMPTS["install_caught_ran_without"])
        lead += " "
        if not self._install or self._installer is None:
            return lead + str(_PROMPTS["install_off_note"].format(module=module))
        plan = self._installer.plan(
            codegen.package_for_import(module),
            kernel_modules=self._kernel.loaded_modules(),
            module=module,
        )
        log.info("coder[%s]: caught import: %s", experiment_id, _install_line(plan, module))
        if plan.route == "restart":
            return lead + str(
                _PROMPTS["install_caught_restart"].format(
                    package=plan.package, version=plan.version, moves=plan.moved(), module=module
                )
            )
        if plan.route != "install":
            return lead + self._route_note(plan, module)
        if error_log := self._installer.install(plan):
            return lead + str(
                _PROMPTS["install_failed"].format(
                    package=plan.package, error=error_log.strip()[-300:]
                )
            )
        self._kernel.run_cell(_INVALIDATE, timeout=self._cell_timeout)
        return lead + str(
            _PROMPTS["install_caught_done"].format(package=plan.package, version=plan.version)
        )

    def _install_in_sandbox(
        self, runnable: str, result: CellResult, package: str, spent: float
    ) -> tuple[CellResult, str | None, float]:
        if error_log := self._kernel.install([package]):
            note = _PROMPTS["install_failed"].format(
                package=package, error=error_log.strip()[-300:]
            )
            return result, note, spent
        t1 = time.monotonic()
        retried = self._kernel.run_cell(runnable, timeout=self._cell_timeout)
        note = f"({package!r} was auto-installed and the cell re-ran)"
        return retried, note, spent + time.monotonic() - t1


# The kernel's import caches predate a package the host has just installed.
_INVALIDATE = "__import__('importlib').invalidate_caches()\n"


def _recipe_describes(recipe_json: bytes, predictions: bytes | None) -> bool:
    """True when recipe.json still describes the predictions on disk. A submit helper
    records their digest, so a later cell (or the floor) writing over them is visible."""
    if not predictions:
        return False
    try:
        recorded = json.loads(recipe_json).get("predictions_sha256")
    except (ValueError, TypeError, AttributeError):
        return False
    return bool(recorded) and hashlib.sha256(predictions).hexdigest() == recorded


def _install_line(plan: Plan, module: str) -> str:
    took = f"({plan.seconds:.1f}s)"
    if plan.route == "install":
        return f"install: {plan.package} {plan.version} for import {module} {took}"
    if plan.route == "restart":
        return (
            f"install: {plan.package} {plan.version} moves {plan.moved()}, which the kernel "
            f"had loaded; restarting the kernel with it {took}"
        )
    if plan.route == "next_run":
        return (
            f"install: {plan.package} {plan.version} moves {plan.moved()}, which iterate is "
            f"running on; saved for the next run {took}"
        )
    return (
        f"install: refused {plan.package} for import {module}: {plan.reason} {plan.detail}".rstrip()
    )


_NAME_ERROR = re.compile(r"name '([A-Za-z_][A-Za-z0-9_]*)' is not defined")


def name_error_hint(error: str | None, namespace: str) -> str:
    """For a NameError, name the miss and the closest thing that IS defined.

    The live namespace was already appended to every observation, and a model
    still misspelled one variable four different ways across two runs
    (BASEL_PROMPT, BASELINES_PROMPT, BASELIN_PROMPT). A list at the end of an
    observation is not the same as being told which name was wrong: this puts the
    correction next to the error, which is where it gets read. General on purpose —
    a mistyped variable is not a prompt-path mistake.
    """
    match = _NAME_ERROR.search(error or "")
    if not match:
        return ""
    missing = match.group(1)
    defined = [line.split()[0] for line in namespace.splitlines() if line.strip()]
    close = difflib.get_close_matches(missing, defined, n=3, cutoff=0.6)
    if not close:
        return ""
    return (
        f"{missing!r} does not exist. You almost certainly meant: {', '.join(close)}. "
        "Use the exact name; do not define it yourself."
    )


def _build_messages(
    *,
    data_summary: str,
    metric: str,
    direction: str,
    brief: str,
    preamble_output: str,
    starting_code: str | None = None,
    starting_score: float | None = None,
    family: str = "tabular",
    starting_recipe: dict[str, Any] | None = None,
    labels: Sequence[Any] = (),
) -> list[Message]:
    """The session's opening messages.

    The prompt family gets its own pair rather than a shared message with a few
    swapped words. The tabular system message is dense with advice about dtype
    splits, imputation and encoders, and on a floor model that advice is not merely
    irrelevant to prompt work — it gets followed."""
    if family == "vision":
        return _vision_messages(
            data_summary=data_summary,
            metric=metric,
            direction=direction,
            brief=brief,
            preamble_output=preamble_output,
            starting_code=starting_code,
            starting_score=starting_score,
            starting_recipe=starting_recipe,
        )
    if family == "prompt":
        system = _PROMPTS["prompt_system"].format(
            metric=metric,
            direction=direction,
            predictions_csv=codegen.PREDICTIONS_CSV,
            metric_note=metric_guidance(metric),
            better=_PROMPTS["better"]["minimize" if direction == "minimize" else "maximize"],
        )
    else:
        val_import, val_call = own_call(metric, labels)
        system = _PROMPTS["system"].format(
            metric=metric,
            direction=direction,
            predictions_csv=codegen.PREDICTIONS_CSV,
            proba_requirement=_proba_requirement(metric),
            metric_note=metric_guidance(metric),
            val_import=val_import,
            val_call=val_call,
        )
    if starting_code and starting_code.strip():
        score = f" (scored {equals(metric, starting_score)})" if starting_score is not None else ""
        # Built by concatenation, not str.format — the code may contain braces.
        starting_point = (
            f"\nBEST APPROACH SO FAR{score} — start from this and apply the brief's "
            "change; do NOT rebuild from scratch:\n```python\n" + starting_code.strip() + "\n```\n"
        )
    else:
        starting_point = ""
    template = _PROMPTS["prompt_user_template" if family == "prompt" else "user_template"]
    user = template.format(
        data_summary=data_summary,
        brief=brief or "(no brief — choose a strong first approach yourself)",
        metric=metric,
        predictions_csv=codegen.PREDICTIONS_CSV,
        preamble_output=preamble_output,
        starting_point=starting_point,
    )
    return [Message(role="system", content=system), Message(role="user", content=user)]


def _vision_messages(
    *,
    data_summary: str,
    metric: str,
    direction: str,
    brief: str,
    preamble_output: str,
    starting_code: str | None,
    starting_score: float | None,
    starting_recipe: dict[str, Any] | None,
) -> list[Message]:
    """The image pair. The best is carried as a RECIPE, not as code to rebuild: fit()
    already starts from it, and re-running it costs a whole fit's budget. Only an
    own-code best has no recipe fit() can take, so that one travels as its code."""
    from iterate.core import vision_levers

    system = _PROMPTS["vision_system"].format(
        metric=metric,
        direction=direction,
        predictions_csv=codegen.PREDICTIONS_CSV,
        metric_note=metric_guidance(metric),
    )
    starting_point = ""
    if starting_recipe:
        score = f"{starting_score:.4f}" if starting_score is not None else "unscored"
        score = f"= {score}" if " " in metric else score
        recipe = vision_levers.describe(starting_recipe)
        if starting_recipe.get("model") and starting_code and starting_code.strip():
            # Concatenation, not str.format — the code carries braces.
            head, tail = _PROMPTS["vision_starting_code"].split("{code}", 1)
            starting_point = (
                head.replace("{metric}", metric)
                .replace("{score}", score)
                .replace("{recipe}", recipe)
                + starting_code.strip()
                + tail
            )
        else:
            starting_point = _PROMPTS["vision_starting_point"].format(
                metric=metric, score=score, recipe=recipe
            )
    user = (
        _PROMPTS["vision_user_template"]
        .replace("{data_summary}", data_summary)
        .replace("{brief}", brief or "(no brief: choose a strong first try yourself)")
        .replace("{starting_point}", starting_point)
        .replace("{predictions_csv}", codegen.PREDICTIONS_CSV)
        .replace("{preamble_output}", preamble_output)
    )
    # Only the two layer classes: every other brief names a value fit() already takes by
    # name, and the call is the one thing a stack in prose keeps losing on the way here.
    call = vision_levers.brief_call(brief or "")
    if call is not None:
        user += "\n\n" + _PROMPTS["vision_brief_call"].replace("{call}", call)
    return [Message(role="system", content=system), Message(role="user", content=user)]


def _inspection_findings(cells: list[Cell]) -> str:
    """What the inspection printed, as lines a supervisor can plan from.

    Reuses the dossier's extractor rather than defining a second idea of what
    counts as a data fact: the same rule that keeps "fitting model" out of a digest
    keeps it out of here, and a fact reads identically whichever step produced it.

    Deduped and capped, because this text lands in the planning prompt and the June
    revert is what dense planning context did to a 12B.
    """
    from iterate.core.dossier import data_facts_from_cells

    agent_cells = [
        {"stdout": cell.stdout, "code": cell.code}
        for cell in cells
        if cell.source == "agent" and cell.stdout
    ]
    facts = data_facts_from_cells(agent_cells)[:_INSPECTION_FACTS]
    return "\n".join(f"- {fact}" for fact in facts)


_INSPECTION_FACTS = 8

_ELIDED = "(this earlier cell's output was elided to fit the context window — rely on more recent cells and the variables list)"


def _fit_context(messages: list[Message], budget_chars: int) -> None:
    """Keep the prompt under `budget_chars` by eliding the OLDEST cell observations
    first (in place). The system prompt, the task message, and the two newest
    observations are never touched — the model always keeps its rules, the brief,
    and its recent state; only stale middle output gives way. Without this, a long
    session overflows the backend's context and the FRONT (system prompt + tool
    schema) is what gets silently truncated."""

    def size() -> int:
        total = 0
        for m in messages:
            total += len(m.content or "")
            for tc in m.tool_calls or []:
                total += sum(len(str(v)) for v in tc.arguments.values())
        return total

    if size() <= budget_chars:
        return
    observations = [i for i, m in enumerate(messages) if m.role == "tool"]
    for i in observations[:-2]:  # oldest first; never the two newest
        content = messages[i].content or ""
        if content == _ELIDED or len(content) <= len(_ELIDED):
            continue
        messages[i] = messages[i].model_copy(update={"content": _ELIDED})
        if size() <= budget_chars:
            return


def _tool_msg(call: Any, content: str) -> Message:
    # name (Ollama) + tool_call_id (OpenAI) so the result threads back on either backend.
    return Message(role="tool", name=call.name, tool_call_id=call.id, content=content)


def _observation(result: CellResult) -> str:
    parts = []
    if result.stdout.strip():
        parts.append(result.stdout.strip())
    if result.error:
        parts.append(f"ERROR:\n{result.error.strip()}")
    elif result.stderr.strip():
        parts.append(result.stderr.strip())
    if result.timed_out:
        parts.append("(cell timed out)")
    return _tail("\n".join(parts)) or "(no output)"


def _cell(code: str, result: CellResult, source: str, *, thinking: str | None = None) -> Cell:
    return Cell(
        code=code,
        stdout=result.stdout,
        stderr=result.stderr,
        error=result.error,
        source=source,
        outputs=list(result.outputs),
        thinking=thinking,
        timed_out=result.timed_out,
    )


def _failure_forensics(cells: list[Cell]) -> str:
    """One line on WHY a session died, appended to the failure record — the
    supervisor's REPAIR rung and the dead-ends channel need the cause ("2 cells
    timed out; last killed: model.fit(...)"), not just the contract violation."""
    ran = [c for c in cells if c.source != "preamble"]
    timeouts = [c for c in ran if c.timed_out]
    errors = [c for c in ran if c.error and not c.timed_out]
    parts: list[str] = []
    if timeouts:
        code = timeouts[-1].code
        hot = next((ln.strip() for ln in code.splitlines() if ".fit(" in ln), None)
        if hot is None:
            hot = next(
                (
                    ln.strip()
                    for ln in code.splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ),
                "",
            )
        parts.append(f"{len(timeouts)} cell(s) timed out; last killed: {hot[:80]!r}")
    if errors:
        parts.append(
            f"{len(errors)} cell(s) errored; last: {_error_signature(errors[-1].error or '')}"
        )
    return "; ".join(parts)


def _tail(text: str, limit: int = _OBSERVATION_TAIL) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return "...(truncated)\n" + text[-limit:]


def _not_scored(experiment_id: str, why: bytes, cells: list[Cell]) -> CodingResult:
    return CodingResult(
        result=ExperimentResult(
            experiment_id=experiment_id,
            error=f"not scored: {why.decode(errors='replace')}",
            logs=_tail("\n".join(c.stdout for c in cells if c.stdout)) or None,
        ),
        cells=cells,
        predictions_sha256=None,
    )


__all__ = [
    "FINISH",
    "RUN_CELL",
    "Cell",
    "CodingAgent",
    "CodingAgentError",
    "CodingResult",
    "lever_executed",
]
