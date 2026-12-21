"""`PromptTarget`: the second problem type, on the same machine as the first.

A prompt eval set is tabular, so this reuses `TabularDataset`, the same split, the
same sealed holdout and the same scoring. The only difference is one LLM call per
record. Holdout answers never enter the session, and the floor is the majority
training answer, computed with no model involved.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import TYPE_CHECKING, Any

import pandas as pd

from iterate.adapters.compute.base import CodeJob
from iterate.core import codegen
from iterate.core.prompt_runtime import (
    _DEFAULT_WORKERS,
    NO_REPLY,
    UNPARSEABLE,
    AnswerCache,
    AskStats,
    NoReplyError,
    PassTooBig,
    _answer_cap,
    _key,
    call_key_for,
    cap_from_answers,
    make_ask,
)
from iterate.core.prompting import Prompt, baseline_prompt
from iterate.core.scoring import score, task_for_metric
from iterate.core.spend import SpendLedger
from iterate.schemas.experiment import ExperimentResult, Metrics

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from iterate.adapters.compute.runner import RunResult
    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.call_settings import CallSettings
    from iterate.core.prompt_runtime import FreeTextCap
    from iterate.core.switch import Chunks
    from iterate.schemas.experiment import Candidate

log = logging.getLogger(__name__)

# Above this many distinct answers the target is treated as free text rather than a
# closed label set, so the answer tool stops constraining and parsing takes over.
# The enum the answer tool can carry before a prompt is mostly a list of options.
_MAX_LABELS = 50
# Above this share of rows carrying their own distinct answer, the column is one-off
# text rather than a set of categories — 48 unique summaries in 60 rows is not a
# 48-class problem, and a count alone cannot tell the two apart.
_MOSTLY_UNIQUE = 0.5
_OUTPUT_TAIL_CHARS = 2000


class UnscorableTargetError(Exception):
    """The answer column is something this target has no honest way to score."""


def target_kind(dataset: TabularDataset) -> str:
    """`closed_set`, `numeric`, or `free_text`: what the answer column IS.

    Not "classification or regression", which the metric settles. Free text needs
    both signals, more distinct answers than the enum can carry AND nearly every
    row carrying its own, because a count alone cannot separate 48 intents from
    48 one-off sentences.
    """
    from iterate.adapters.data.tabular import looks_like_classification

    target = dataset.train_target.dropna()
    distinct = int(target.nunique())
    rows = max(1, len(target))

    classes = (
        looks_like_classification(target)
        if dataset.labels_as is None
        else dataset.labels_as == "classes"
    )
    if pd.api.types.is_numeric_dtype(target) and not classes:
        return "numeric"
    # The RATIO decides this, not the count. Conflating the two refused full
    # CLINC150 — 150 intents across 2400 rows, ratio 0.06 — as free text, which is
    # plainly wrong: it is a closed set, just a big one. Whether those answers FIT
    # in an enum is a separate question, answered by `label_set`.
    if distinct / rows <= _MOSTLY_UNIQUE:
        return "closed_set"
    return "numeric" if pd.api.types.is_numeric_dtype(target) else "free_text"


def label_set(dataset: TabularDataset, *, warn: bool = True) -> list[str] | None:
    """The allowed answers, taken from the TRAINING column only.

    Reading the holdout column to build the enum would leak the answer key's shape
    into every call, including labels that appear nowhere in training. A label the
    training data never shows is one the agent has no way to know about, and the
    model should not be handed it either.

    None when the target is not a closed set — the answer tool then stops
    constraining and coercion does the work instead.
    """
    if target_kind(dataset) != "closed_set":
        return None
    values = sorted({str(v) for v in dataset.train_target.dropna().unique()})
    if len(values) > _MAX_LABELS:
        # A real closed set, too large to put in every call. Dropping the enum is
        # the right call — the prompt would otherwise be mostly a list of options —
        # but it removes the guarantee that an answer is IN the set, so coercion
        # takes over and the user is told rather than left to find out.
        if not warn:
            return None
        log.warning(
            "%d distinct answers is more than the %d-item answer tool can carry, so "
            "replies are matched by text instead of constrained. Expect more "
            "unparseable answers; narrowing the label set usually scores better.",
            len(values),
            _MAX_LABELS,
        )
        return None
    return values


def answer_keys(
    prompt: Prompt,
    rendered: Sequence[str],
    *,
    backend: str,
    model: str,
    base_url: str | None,
    settings: CallSettings | None = None,
    default_cap: int | None = None,
) -> list[str]:
    """Where the host's own pass files the answer to each rendered record under
    ``prompt`` in the answer cache: what finds a record already answered.

    With ``settings``, ``default_cap`` is the answer cap the run's labels give
    (`prompt_runtime._answer_cap`), Day 7's for this model.
    """
    from iterate.llm import factory

    if settings is not None and default_cap is None:
        raise TypeError("answer_keys: settings need the run's default_cap to be filed under")
    scope = factory.cache_scope(backend, base_url)
    call = call_key_for(
        settings,
        provider=factory.provider_name(backend, base_url),
        model=model,
        default_cap=default_cap or 0,
    )
    return [_key(scope, model, prompt, text, call) for text in rendered]


def settings_line(settings: CallSettings) -> str:
    """The settings a settings search chose, as the session's opening cell prints them:
    'settings: thinks first at effort medium, up to 1,024 tokens (chosen by the settings
    search)'."""
    return f"settings: {settings.describe(names_tool=False)} (chosen by the settings search)"


def sample_kind(dataset: TabularDataset, metric: str) -> str:
    """The kind `slices.slice_order` draws the training sample by: the labels, five
    bands of the number, or one shuffle for free text."""
    kind = task_for_metric(metric)
    if kind == "classification" and target_kind(dataset) == "free_text":
        return "free_text"
    return kind


def majority_answer(dataset: TabularDataset) -> str:
    """The most common training answer. The safety net, and it cannot time out."""
    counts = dataset.train_target.astype(str).value_counts()
    return str(counts.index[0]) if len(counts) else ""


def free_text_cap(dataset: TabularDataset) -> FreeTextCap:
    """The tokens a free-text answer may take, sized from the TRAINING answers only, as
    the label set is: sized from the holdout, the cap every call carries would hand the
    model the length of the answer key's longest answer."""
    return cap_from_answers(dataset.train_target.dropna().unique())


def numeric_range(dataset: TabularDataset) -> tuple[float | None, float | None]:
    """The range the TRAINING answers actually span."""
    values = pd.to_numeric(dataset.train_target, errors="coerce").dropna()
    return (float(values.min()), float(values.max())) if len(values) else (None, None)


def median_answer(dataset: TabularDataset) -> float:
    """The floor for a numeric target, and what an unusable answer becomes.

    Measured before choosing, the same way the label case was. Of four options on a
    300-row rating task with 10% refusals: DROPPING the unparseable rows scored
    BETTER than answering them honestly (rmse 0.691 against 0.701, pearson 0.894
    against 0.890) — so refusing the hard rows would be a winning strategy.
    Substituting the median costs 0.10 rmse against an honest answer, and unlike a
    worst-case substitution it cannot let a handful of refusals swamp the score.
    """
    values = pd.to_numeric(dataset.train_target, errors="coerce").dropna()
    return float(values.median()) if len(values) else 0.0


class PromptTarget:
    """An LLM prompt scored against a labelled eval set on a sealed holdout."""

    def __init__(
        self,
        dataset: TabularDataset,
        *,
        metric: str,
        task: str,
        target_backend: str,
        target_model: str,
        target_base_url: str | None = None,
        target_api_key: str | None = None,
        average: str | None = None,
        name: str = "prompt",
        cache_path: Path | str | None = None,
        # The token of the run whose tuning spend these calls count into, or None where
        # nothing is counted. No default: a site that forgets it fails at once.
        run: str | None,
        max_workers: int = _DEFAULT_WORKERS,
        starting_prompt: Prompt | None = None,
        # The request every call sends, in the kernel too; None is Day 7's request.
        settings: CallSettings | None = None,
        settings_searched: bool = False,
    ) -> None:
        self.name = name
        self._dataset = dataset
        self._metric = metric
        self._average = average
        self._task = task
        self._task_kind = task_for_metric(metric)
        self._labels = label_set(dataset) if self._task_kind == "classification" else None
        # Bounds come from the TRAINING answers, so the tool cannot express a rating
        # outside the range the data actually uses — the numeric counterpart of the
        # label enum. Holdout values are never consulted; a range widened by the
        # answer key would be a leak.
        self._numeric_range = numeric_range(dataset) if self._task_kind == "regression" else None
        self._target_backend = target_backend
        self._target_model = target_model
        self._target_base_url = target_base_url
        # Held in memory for the host's own calls. Never written to meta.json.
        self._target_api_key = target_api_key
        self._cache_path = cache_path
        self._run = run
        self._max_workers = max_workers
        self._settings = settings
        self._settings_searched = settings_searched
        # The line a session's opening cell prints after the loop switched pairs.
        self._opening: str | None = None
        # The user's production prompt when they have one, otherwise the minimal
        # honest prompt built from their one-line task. Either way it is measured
        # rather than assumed: `baseline()` runs it like any other candidate.
        self._baseline_prompt = starting_prompt or baseline_prompt(task, self._labels)

    @property
    def baseline_prompt(self) -> Prompt:
        return self._baseline_prompt

    @property
    def labels(self) -> list[str] | None:
        return self._labels

    @property
    def model_under_test(self) -> str:
        return self._target_model

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def settings(self) -> CallSettings | None:
        return self._settings

    def rescored_on(self, dataset: TabularDataset, prompt: Prompt) -> PromptTarget:
        """This target over ``dataset``'s holdout with ``prompt`` as its baseline, every
        other field carried over, the run's token among them.

        The labels, the numeric range and the median come from the training rows, which
        a holdout of another size leaves as they were.
        """
        twin = copy.copy(self)
        twin._dataset = dataset
        twin._baseline_prompt = prompt
        return twin

    def at(
        self,
        *,
        backend: str,
        model: str,
        base_url: str | None,
        api_key: str | None,
        settings: CallSettings | None,
        opening: str | None = None,
    ) -> PromptTarget:
        """This target at another (model, setting) pair, for a switch and every session
        after one: its calls, meta.json and answers at that pair, the run's token, data
        and starting prompt kept. ``opening`` is the line naming the pair that a session's
        opening cell prints in place of the settings search's."""
        twin = copy.copy(self)
        twin._target_backend = backend
        twin._target_model = model
        twin._target_base_url = base_url
        twin._target_api_key = api_key
        twin._settings = settings
        twin._opening = opening
        return twin

    def training_chunks(self) -> Chunks:
        """The training rows in the session's order as it reads train.csv, their answers,
        the base and check sizes and the session's scorer: where a switch's second pass
        takes its rows from."""
        from iterate.core import slices
        from iterate.core.prompt_runtime import scorer_for
        from iterate.core.scoring import direction
        from iterate.core.switch import Chunks

        frame = codegen.kernel_train_frame(self._dataset)
        truth = frame[self._dataset.target].tolist()
        kind = sample_kind(self._dataset, self._metric)
        order = slices.slice_order(truth, kind=kind)
        base = slices.base_size(order, truth, kind=kind)
        median = median_answer(self._dataset) if self._task_kind == "regression" else None
        return Chunks(
            rows=frame.drop(columns=[self._dataset.target]).iloc[order].to_dict(orient="records"),
            truth=[truth[i] for i in order],
            base=base,
            check=slices.check_size(base, len(frame)),
            score=scorer_for(self._metric, self._task_kind, median=median),
            sign=1.0 if direction(self._metric) == "maximize" else -1.0,
        )

    def uncached_for(self, prompt: Prompt, rows: Sequence[Mapping[str, Any]] | None = None) -> int:
        """How many of these records (the holdout as a session reads it, with none) a
        pass of ``prompt`` at this target's pair would pay for."""
        from pathlib import Path

        from iterate.core.tuning import cached_count

        if rows is None:
            rows = codegen.kernel_holdout_frame(self._dataset).to_dict(orient="records")
        columns = list(self._dataset.features)
        keys = answer_keys(
            prompt,
            [prompt.rendered_for(row, columns) for row in rows],
            backend=self._target_backend,
            model=self._target_model,
            base_url=self._target_base_url,
            settings=self._settings,
            default_cap=_answer_cap(self._labels, self._numeric_range),
        )
        if self._cache_path is None:
            return len(keys)
        return len(keys) - cached_count(Path(self._cache_path), keys)

    def switch_pass(
        self, prompt: Prompt, *, call_usd: float | None = None, experiment_id: str = "switch"
    ) -> ExperimentResult:
        """``prompt`` over the holdout at this target's pair, for a switch: the records
        rendered as a session reads holdout.csv, the pass admitted at ``call_usd`` a call,
        and its prompt.json kept with the tokens it served a record, as submit() keeps
        them, so the wall, the record and a later submit read it alike."""
        return self._evaluate(
            prompt,
            experiment_id=experiment_id,
            frame=codegen.kernel_holdout_frame(self._dataset),
            call_usd=call_usd,
            keep_prompt=True,
        )

    def chunk_answers(
        self,
        prompt: Prompt,
        rows: Sequence[Mapping[str, Any]],
        *,
        call_usd: float | None = None,
    ) -> list[str]:
        """``prompt``'s answers on training rows at this target's pair, NO_REPLY for a
        record the provider never answered. An answer the cache holds costs no call."""
        more: dict[str, Any] = {"call_usd": call_usd} if call_usd is not None else {}
        return self._ask()(prompt, list(rows), strict=False, **more)

    def uncached_records(self) -> int:
        """How many holdout records a pass of the baseline prompt would pay for: the
        ones the answer cache does not already answer."""
        from pathlib import Path

        from iterate.core.tuning import cached_count

        columns = list(self._dataset.features)
        rendered = [
            self._baseline_prompt.rendered_for(row, columns)
            for row in self._dataset.test_features.to_dict(orient="records")
        ]
        keys = answer_keys(
            self._baseline_prompt,
            rendered,
            backend=self._target_backend,
            model=self._target_model,
            base_url=self._target_base_url,
            settings=self._settings,
            default_cap=_answer_cap(self._labels, self._numeric_range),
        )
        if self._cache_path is None:
            return len(keys)
        return len(keys) - cached_count(Path(self._cache_path), keys)

    # ─── BenchmarkTarget ───────────────────────────────────────────────────
    def baseline(self) -> ExperimentResult:
        return self._evaluate(self._baseline_prompt, experiment_id="baseline")

    def run(self, candidate: Candidate) -> ExperimentResult:
        prompt = Prompt.from_dict(candidate.changes.get("prompt") or {})
        return self._evaluate(prompt, experiment_id=candidate.id)

    # ─── SupportsCodeGen ───────────────────────────────────────────────────
    def build_code_job(self, candidate: Candidate) -> CodeJob:
        code = str(candidate.changes["code"])
        inputs = codegen.build_inputs(self._dataset)
        inputs[codegen.META_JSON] = self.meta_json()
        return CodeJob(
            script=codegen.assemble_script(code),
            inputs=inputs,
            outputs=[codegen.PREDICTIONS_CSV, codegen.PROMPT_JSON, codegen.BOARD_JSONL],
            packages=codegen.required_imports(code),
        )

    def score_code_job(self, run_result: RunResult, experiment_id: str) -> ExperimentResult:
        stdout_tail = _tail(run_result.stdout) or None
        if not run_result.succeeded:
            reason = "timed out" if run_result.timed_out else "script failed"
            detail = _tail(run_result.stderr) or "(no stderr)"
            return ExperimentResult(
                experiment_id=experiment_id, error=f"code {reason}:\n{detail}", logs=stdout_tail
            )
        result = codegen.score_predictions(
            self._dataset,
            run_result.outputs.get(codegen.PREDICTIONS_CSV),
            metric=self._metric,
            experiment_id=experiment_id,
            open_vocabulary=True,
        )
        artifacts = dict(result.artifacts)
        if (submitted := run_result.outputs.get(codegen.PROMPT_JSON)) is not None:
            artifacts[codegen.PROMPT_JSON] = submitted.decode(errors="replace")
        if (board := run_result.outputs.get(codegen.BOARD_JSONL)) is not None:
            artifacts[codegen.BOARD_JSONL] = board.decode(errors="replace")
        if unreported := codegen.unreported_no_reply(
            submitted,
            run_result.outputs.get(codegen.PREDICTIONS_CSV),
            expected=self._dataset.n_test,
        ):
            result = result.model_copy(update={"error": unreported, "metrics": None})
        return result.model_copy(update={"logs": stdout_tail, "artifacts": artifacts})

    # ─── session wiring ────────────────────────────────────────────────────
    def session_preamble(self) -> str:
        """The prompt path's opening cell: the data, plus `ask`, and the settings a
        settings search chose, in one line."""
        if self._opening is not None:
            return codegen.prompt_session_preamble(self._opening)
        if self._settings is None or not self._settings_searched:
            return codegen.prompt_session_preamble()
        return codegen.prompt_session_preamble(settings_line(self._settings))

    def meta_json(self) -> bytes:
        """Everything the in-kernel `ask` needs to reach the model under test.

        The api key is deliberately absent — it travels in the environment, so it
        never lands on disk beside data the generated code reads.
        """
        payload: dict[str, object] = {
            "target": self._dataset.target,
            "task": self._task,
            "features": list(self._dataset.features),
            "labels": self._labels,
            "metric": self._metric,
            "family": "prompt",
            # The session must ask and score the SAME way the host does. Without
            # these the in-kernel helpers fell back to the label tool and the
            # classification scorer, so on a regression run the agent iterated
            # against a different ruler than the one deciding its score.
            "task_kind": self._task_kind,
            "numeric_range": list(self._numeric_range) if self._numeric_range else None,
            "median": median_answer(self._dataset) if self._task_kind == "regression" else None,
            "target_backend": self._target_backend,
            "target_model": self._target_model,
            "target_base_url": self._target_base_url,
            "cache_path": str(self._cache_path) if self._cache_path else None,
            "max_workers": self._max_workers,
            "baseline_prompt": self._baseline_prompt.as_dict(),
            "sample_kind": sample_kind(self._dataset, self._metric),
            "cell_timeout": codegen.PROMPT_CELL_SECONDS,
            "session_seconds": codegen.PROMPT_SESSION_SECONDS,
        }
        if self._settings is not None:
            payload["target_settings"] = self._settings.as_dict()
        return json.dumps(payload).encode()

    _warned_about_parallelism = False

    def _warn_if_serialised(self) -> None:
        """Say so, once, when the concurrency is probably not real.

        Measured on a default local Ollama: 8 workers gave a 1.10x speedup — 3.44s
        per call sequential against 3.14s at 8-wide. The server answers one request
        at a time unless OLLAMA_NUM_PARALLEL is set, so the worker pool is only a
        queue and a 300-record pass costs 300 sequential calls whatever the pool
        size. Not a bug in iterate, but it is the difference between a four-minute
        pass and a thirty-second one, and a user cannot fix what they cannot see.
        """
        if PromptTarget._warned_about_parallelism or self._target_backend != "ollama":
            return
        if os.environ.get("OLLAMA_NUM_PARALLEL"):
            return
        PromptTarget._warned_about_parallelism = True
        log.info(
            "OLLAMA_NUM_PARALLEL is not set, so the server answers one request at a "
            "time and the %d concurrent workers are only a queue. Restarting ollama "
            "with OLLAMA_NUM_PARALLEL=%d makes a pass roughly that many times "
            "faster (measured without it: 1.10x from 8 workers).",
            self._max_workers,
            self._max_workers,
        )

    def _ask(self) -> Callable[..., list[str]]:
        return make_ask(
            columns=list(self._dataset.features),
            labels=self._labels,
            numeric_range=self._numeric_range,
            backend=self._target_backend,
            model=self._target_model,
            base_url=self._target_base_url,
            api_key=self._target_api_key,
            cache_path=self._cache_path,
            max_workers=self._max_workers,
            scoped=True,
            run=self._run,
            settings=None if self._settings is None else self._settings.as_dict(),
        )

    def _evaluate(
        self,
        prompt: Prompt,
        *,
        experiment_id: str,
        frame: pd.DataFrame | None = None,
        call_usd: float | None = None,
        keep_prompt: bool = False,
    ) -> ExperimentResult:
        """Run one prompt over the sealed holdout, host-side.

        The direct path, used for the baseline and for a typed prompt candidate. The
        code path goes through the session instead, but lands on the same scorer. A
        switch's pass renders ``frame``, admits at ``call_usd`` and keeps its prompt.json.
        """
        ask = self._ask()
        source = self._dataset.test_features if frame is None else frame
        rows = source.to_dict(orient="records")
        log.info(
            "%s: running the prompt over %d holdout records (one model call each, %d at a time)",
            experiment_id,
            len(rows),
            self._max_workers,
        )
        self._warn_if_serialised()
        stats = AskStats()
        more: dict[str, Any] = {"call_usd": call_usd} if call_usd is not None else {}
        try:
            answers = ask(prompt, rows, stats=stats, **more)
        except PassTooBig as exc:
            # Admission stores no stop, and the loop reads only a stop the run holds: a
            # host pass it refused cannot be made smaller, so it stops the run here. A
            # switch's refused pass only loses the switch: the run goes on where it is.
            ledger = (
                SpendLedger.attach(AnswerCache(self._cache_path), self._run)
                if self._run and self._cache_path is not None and not keep_prompt
                else None
            )
            if ledger is not None:
                ledger.stop(exc.code, str(exc))
            return ExperimentResult(
                experiment_id=experiment_id, error=f"not scored: {exc}", logs=stats.summary()
            )
        except NoReplyError as exc:
            return ExperimentResult(
                experiment_id=experiment_id, error=f"not scored: {exc}", logs=stats.summary()
            )
        except Exception as exc:
            return ExperimentResult(
                experiment_id=experiment_id, error=f"prompt run failed: {type(exc).__name__}: {exc}"
            )

        answered = [i for i, answer in enumerate(answers) if answer != NO_REPLY]
        if answered and all(answers[i] == UNPARSEABLE for i in answered):
            # Every row unusable is not a score of zero, it is a broken run: the
            # endpoint is down, the model is missing, or the prompt provokes nothing.
            # Reporting 0.0 would bank a number and teach the next iteration a lie.
            detail = stats.errors[0] if stats.errors else "no usable answers"
            return ExperimentResult(
                experiment_id=experiment_id,
                error=f"every record came back unusable ({detail})",
                logs=stats.summary(),
            )
        artifacts = {ANSWERS: json.dumps(answers)}
        if keep_prompt:
            artifacts[codegen.PROMPT_JSON] = _submitted(prompt, answers, stats)
        return ExperimentResult(
            experiment_id=experiment_id,
            metrics=Metrics(
                values=self._score(answers, answered),
                primary=self._metric,
                direction=_direction(self._metric),
                n_samples=len(answered),
            ),
            logs=stats.summary(),
            artifacts=artifacts,
        )

    def paired_scores(
        self, result: ExperimentResult, bar: ExperimentResult
    ) -> tuple[float, float] | None:
        """Both scores over the records both got an answer for, when either pass left
        some out; None when neither did, and each stored score stands."""
        answers = [_answers(r, self._dataset.n_test) for r in (result, bar)]
        if answers[0] is None or answers[1] is None:
            return None
        if NO_REPLY not in answers[0] and NO_REPLY not in answers[1]:
            return None
        common = [
            i
            for i in range(self._dataset.n_test)
            if answers[0][i] != NO_REPLY and answers[1][i] != NO_REPLY
        ]
        if not common:
            # Not comparable: never a reason to bank a pass.
            return (float("nan"), float("nan"))
        return (
            self._score(answers[0], common)[self._metric],
            self._score(answers[1], common)[self._metric],
        )

    def _score(self, answers: list[str], rows: list[int]) -> dict[str, float]:
        """The run's metric over the holdout records at `rows`."""
        truth = self._dataset.test_target.iloc[rows]
        picked = [answers[i] for i in rows]
        if self._task_kind == "regression":
            # An unusable answer becomes the training median. Measured across four
            # options: DROPPING the unparseable rows scores BETTER than answering
            # them honestly, so refusing the hard ones would be a winning strategy.
            # The median penalises without letting a few refusals swamp the score.
            floor = median_answer(self._dataset)
            numeric = [floor if a == UNPARSEABLE else float(a) for a in picked]
            return score(
                "regression",
                pd.to_numeric(truth, errors="coerce").to_numpy(),
                numeric,
                include=(self._metric,),
            )
        return score(
            "classification",
            # Without the spaces at either end, as the kernel's pass is scored.
            truth.astype(str).str.strip(),
            [answer.strip() for answer in picked],
            average=self._average,
            include=(self._metric,),
            # A model that will not answer usably yields a sentinel, which is a
            # value the target column never contains. It has to count as wrong
            # rather than register as a new class — untagged, ONE such answer in
            # 300 turns a binary target multiclass and the metric refuses to
            # score at all. Measured on the first live run.
            open_vocabulary=True,
        )


# The answer to every holdout record, in order, kept on a prompt experiment so two
# passes can be compared on the records both got an answer for.
ANSWERS = codegen.ANSWERS_JSON


def _answers(result: ExperimentResult, n_test: int) -> list[str] | None:
    try:
        answers = json.loads(result.artifacts.get(ANSWERS) or "null")
    except ValueError:
        return None
    if not isinstance(answers, list) or len(answers) != n_test:
        return None
    return [str(a) for a in answers]


def _submitted(prompt: Prompt, answers: Sequence[str], stats: AskStats) -> str:
    """A host pass's prompt.json, as submit() writes it: the prompt, the fingerprint of
    what the model answered, and the tokens it served and paid a record."""
    import hashlib

    served = stats.served_records
    return json.dumps(
        {
            **prompt.as_dict(),
            "answers_sha256": hashlib.sha256(
                chr(10).join(str(a) for a in answers).encode()
            ).hexdigest(),
            "tokens_in_per_record": stats.served_prompt_tokens / served if served else None,
            "tokens_out_per_record": stats.served_completion_tokens / served if served else None,
            "records_measured": served,
            "records_unmetered": stats.unmetered,
            "tokens_paid_in": stats.prompt_tokens,
            "tokens_paid_out": stats.completion_tokens,
            "tokens_retried_in": stats.retried_prompt_tokens,
            "tokens_retried_out": stats.retried_completion_tokens,
            "no_reply_rows": list(stats.no_reply_rows),
        }
    )


def _direction(metric: str) -> Any:
    from iterate.core.scoring import direction

    return direction(metric)


def _tail(text: str | None) -> str:
    if not text:
        return ""
    return text[-_OUTPUT_TAIL_CHARS:]


__all__ = [
    "PromptTarget",
    "answer_keys",
    "free_text_cap",
    "label_set",
    "majority_answer",
    "sample_kind",
    "settings_line",
]
