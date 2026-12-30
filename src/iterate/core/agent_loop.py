"""The supervised agent loop — the multi-agent (Supervisor + Coder) code path.

Mirrors the spec `Orchestrator`, but each iteration is: the Supervisor reads the
history and briefs the next experiment → the Coding agent runs that brief as a
cell-by-cell session and returns a scored result. Reuses `Memory`, the `Terminator`,
and the spec baseline as the bar to beat. Returns the same `RunResult` so the CLI
treats both paths uniformly.

The Coder is rebuilt per experiment (a fresh kernel = a fresh session); the cells
are stored on the candidate so the notebook deliverable can render the real session.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any

from iterate.adapters.compute.local import run_in_process
from iterate.core import dossier, eval_builder, evals
from iterate.core import vision_levers as vl
from iterate.core.critic import stamp as stamp_verdict
from iterate.core.critic import was_rejected
from iterate.core.evals import REACHED, STAMP, Evals
from iterate.core.orchestrator import NO_ANSWER, RunResult
from iterate.core.researcher import cited, credited
from iterate.core.scoring import equals
from iterate.core.supervisor import (
    COMPARED_ON_COMMON,
    SupervisorError,
    best_of_run,
    earlier_runs_chosen,
    earlier_runs_index,
    earlier_runs_read,
    every_idea,
    ideas_in_view,
    ideas_so_far,
    ideas_taken,
    its_move,
    last_step_question,
    lever_markers_for_brief,
    prompt_floor,
    render_live_cells,
    run_ledger,
    stuck_question,
)
from iterate.core.terminator import AttemptOutcome, Composite, LoopState, MaxIterations, Patience
from iterate.prompts import PROMPTS
from iterate.schemas.experiment import Candidate, Experiment

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.core.coder import CodingAgent
    from iterate.core.critic import Critic
    from iterate.core.eval_words import Reading
    from iterate.core.evals import Judge, Look
    from iterate.core.interactive import RunController
    from iterate.core.memory import EarlierRun, Memory, RunRecord
    from iterate.core.operating import OperatingTally
    from iterate.core.researcher import Findings, Researcher
    from iterate.core.serving import Wall
    from iterate.core.summarizer import Summarizer
    from iterate.core.supervisor import Supervisor, SupervisorDecision
    from iterate.core.switch import Planned, Switcher
    from iterate.core.terminator import Terminator
    from iterate.schemas.experiment import ExperimentResult
    from iterate.targets.base import BenchmarkTarget

log = logging.getLogger(__name__)

# What a typed line has to look like to move the wall: "budget $80", "budget 80 a month",
# "serving budget is $120/month"; and "no budget" (or drop / lift / remove the budget) to
# take it down. Read before the Supervisor routes the line, so a budget is never a steer.
_BUDGET_LINE = re.compile(
    r"^\s*(?:serving\s+)?budget\s*(?:is|=|:|to|of)?\s*\$?\s*"
    r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?:usd|dollars)?\s*(?:(?:a|per|/)\s*(?:month|mo))?\s*[.!]?\s*$",
    re.IGNORECASE,
)
_NO_BUDGET_LINE = re.compile(
    r"^\s*(?:no|drop|lift|remove|clear)\s+(?:the\s+)?(?:serving\s+)?budget\s*[.!]?\s*$",
    re.IGNORECASE,
)
# What a typed line has to look like to raise the tuning budget: "tuning $10",
# "tuning budget 10", "tuning budget is $12.50". Never "budget $N", which moves the wall.
_TUNING_LINE = re.compile(
    r"^\s*tuning(?:\s+budget)?\s*(?:is|=|:|to|of)?\s*\$?\s*"
    r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:usd|dollars)?\s*[.!]?\s*$",
    re.IGNORECASE,
)
_ASK_SHOWN = 5
# The kinds of runs whose Supervisor keeps every idea of the papers in view.
_KEEPS_IDEAS = frozenset({"tabular", "prompt", "prompt_scoring"})
# So many tries in a row that brought nothing make code ask the Eval Builder to look again. One
# more ends a run of the default patience.
_STUCK = 2
# Before the line on the bars, for a session whose brief holds the old one.
_BARS_NOW = "The bars changed. This takes the place of what your brief says throws a try out: "
# What stands before the answers of a look while the run goes.
_LOOKED = PROMPTS["supervisor"]["looked_prefix"]
# What becomes of the hint a brief was built on when its session breaks.
_HINT_AGAIN = "that session broke before it was done. This goes into the next brief again: {hint}"
_HINT_TOO_LATE = (
    "that session broke before it was done, and the run is over. This may not have been tried: "
    "{hint}"
)
_HINT_DROPPED = (
    "that session broke too, so this is dropped. Type it again if you still want it: {hint}"
)


@dataclass
class TuningTopUp:
    """How an interactive prompt run raises its tuning budget. ``raise_to`` applies a
    typed budget in dollars and returns whether it moved and the reply; ``ask`` is what
    the run says when it waits for one; ``short`` weighs the spend again after a raise,
    the ledger's stop reason."""

    raise_to: Callable[[float], tuple[bool, str]]
    ask: Callable[[], str]
    short: Callable[[], str | None] | None = None
    moves: int = 0

    def read(self, text: str) -> str | None:
        """The reply to a typed tuning line, or None for any other line."""
        found = _TUNING_LINE.match(text)
        if found is None:
            return None
        moved, reply = self.raise_to(float(found.group(1).replace(",", "")))
        if moved:
            self.moves += 1
        return reply


def _now() -> datetime:
    return datetime.now(UTC)


def _improves(
    result: ExperimentResult,
    best: Experiment | None,
    baseline: ExperimentResult,
    direction: str,
    paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None]
    | None = None,
) -> bool:
    """Whether `result` beats the best so far. ``paired`` scores the two over the
    same records when a target's passes can leave some out."""
    if result.metrics is None:
        return False
    against: ExperimentResult | None = None
    if best is not None and best.result is not None and best.result.metrics is not None:
        against = best.result
    elif baseline.metrics is not None:
        against = baseline
    if against is None or against.metrics is None:
        return True
    new, bar = result.metrics.primary_value, against.metrics.primary_value
    if paired is not None and (both := paired(result, against)) is not None:
        new, bar = both
    if new != new or bar != bar:
        return False
    return new < bar if direction == "minimize" else new > bar


def _stamp_pairing(
    experiment: Experiment,
    best: Experiment | None,
    baseline: ExperimentResult,
    paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None] | None,
) -> None:
    result = experiment.result
    if paired is None or result is None or result.metrics is None:
        return
    against = best.result if best is not None and best.result is not None else baseline
    if against.metrics is None or (pair := paired(result, against)) is None:
        return
    if pair[0] == pair[0] and pair[1] == pair[1]:
        experiment.candidate.changes[COMPARED_ON_COMMON] = [round(v, 4) for v in pair]


def run_supervised(
    *,
    target: BenchmarkTarget,
    dataset: TabularDataset,
    supervisor: Supervisor,
    make_coder: Callable[[], CodingAgent],
    terminator: Terminator,
    memory: Memory,
    data_summary: str,
    summarizer: Summarizer | None = None,
    researcher: Researcher | None = None,
    critic: Critic | None = None,
    max_research_calls: int = 3,
    max_inspect_calls: int = 2,
    max_budget_rounds: int = 2,
    on_experiment: Callable[..., None] | None = None,
    controller: RunController | None = None,
    # Which family's arm each iteration takes. "vision" carries the recipe the coder
    # starts from and gates the briefed lever on this run's own helper lines.
    family: str = "tabular",
    # The serving budget as a wall, shared with the Supervisor. After every experiment
    # the finished work is priced from what it did; one over the budget is stamped with
    # its price and can never become the best, whatever it scored.
    wall: Wall | None = None,
    # The stop the spend ledger holds on a prompt run: a baseline the tuning budget or the
    # provider's spend limit stopped says so, rather than that it failed.
    tuning_stop: Callable[[], str | None] | None = None,
    # The spend ledger's stop reason, read once after a scored baseline: a stop it holds,
    # or a budget the baseline left short of one experiment.
    tuning_check: Callable[[], str | None] | None = None,
    # An interactive run waits on a typed "tuning $N" when the tuning budget runs out,
    # and goes on from where it is; a scripted one stops with its best so far.
    tuning_top_up: TuningTopUp | None = None,
    # A prompt run whose pool holds more than one (model, setting) pair: at the top of an
    # iteration it may ask the best prompt at another pair in place of a session. None is
    # the loop with one pair.
    switcher: Switcher | None = None,
    # The run's harness calls, told the run id and each iteration, and each experiment's
    # cost_usd read from it. Reported only: nothing here decides on it.
    operating: OperatingTally | None = None,
    # Whether the harness answers nothing at all, so that no later try can be made.
    silent: Callable[[], bool] | None = None,
    # What this run ran on, kept in memory for the runs after it to read.
    run_record: RunRecord | None = None,
    # Holds every try to the run's bars. One that breaks a bar can never become the best,
    # whatever it scored.
    judge: Judge | None = None,
    # Reads a bar or a group in free words typed while the run goes, with a model.
    read_words: Callable[[str, Evals, Look], Reading] | None = None,
    # The Eval Builder's look at the training rows for a question the Supervisor has while the
    # run goes, "" where it brought nothing. None: a session of the Coder looks.
    look_again: Callable[[str, Evals, Look], str] | None = None,
    on_best_moved: Callable[..., None] | None = None,
    # Called once, between the baseline and the first try, for what a run asks its baseline
    # about the training rows. What it adds to the evals is kept with them.
    before_the_first_try: Callable[[], str | None] | None = None,
) -> RunResult:
    """Run the Supervisor + Coder loop until the terminator, the user or the serving
    budget stops it; the Supervisor's model never does.

    The optional collaborators never raise into the loop. ``summarizer`` attaches a
    digest to each experiment before it is recorded. ``researcher`` runs when the
    supervisor asks via ``want_research``, always on iteration 1, and at most
    ``max_research_calls`` times. ``want_inspect`` runs an unscored session that
    records no experiment and spends no patience, capped by ``max_inspect_calls``. On a table
    run with a ``judge`` the Supervisor is told what the Eval Builder found, sends the
    Researcher off with a question of its own, and ``look_again`` does that look, also once
    without being asked where two tries in a row brought nothing.
    When the serving budget empties the line, the same iteration goes back to the
    Researcher for models the wall has not refused, up to ``max_budget_rounds`` times and
    apart from ``max_research_calls``; when it runs dry, an interactive run waits for a
    typed budget and a scripted one stops with ``over_budget``.
    ``on_experiment`` is called after EVERY completed experiment with
    ``experiment=, baseline=, is_best=, run_id=``, and ``on_best_moved`` with ``best=,
    baseline=, run_id=`` where a bar typed while the run goes makes another finished try the
    best, or none. ``controller`` is the interactive
    seam: checkpoints at every iteration boundary, deadline suspended while paused,
    drained guidance and rules folded into ``decide``, and guidance whose session broke
    comes back once. ``switcher`` runs a switch iteration with no Supervisor, Coder, Critic
    or Summarizer: it counts as an experiment, and one that wins is the best, its outcome
    "improved".

    Everything the loop weighs is this run's own. When memory holds earlier runs of the
    same kind, ``decide`` is also handed their index until the Supervisor names the ones
    to read, once a run; those runs' records then ride every later ``decide``, as text."""
    baseline = run_in_process(target)  # spec default = the bar to beat
    if not baseline.succeeded or baseline.metrics is None:
        log.warning("agent loop: baseline failed (%s); aborting", baseline.error)
        stopped_because = (tuning_stop() if tuning_stop else None) or "baseline_failed"
        return RunResult(baseline=baseline, history=[], best=None, stopped_because=stopped_because)

    metric = baseline.metrics.primary
    run_id = memory.start_run(target.name, baseline)
    if run_record is not None:
        memory.describe_run(run_id, run_record)
    evals.begin(judge, baseline, memory, run_id)
    earlier = memory.earlier_runs(target.name, exclude=run_id)
    earlier_index = earlier_runs_index(earlier, run_record, target.name) if earlier else ""
    earlier_read = ""
    if operating is not None:
        operating.at(run_id)
    vision = _vision_refs(baseline, target) if family == "vision" else None
    current_run: list[Experiment] = []
    best: Experiment | None = None
    seen_digests: set[str] = set()  # sha256 of EVERY submission so far, for the no-op gate
    started_at = perf_counter()
    stopped_because = "exhausted"
    iteration = 0
    wants_research = False  # the supervisor's ask, carried to the next iteration
    research_calls = 0
    last_findings: Findings | None = None
    wants_inspect = False  # the same ask, for a free look at the data
    inspect_calls = 0
    last_inspection = ""  # facts persist once printed — re-reading them is free
    last_look = ""  # and so does what the Eval Builder measured
    misses, code_asked = 0, False  # tries in a row without a new best; the one look code asks for
    last_brief = ""  # the plan the supervisor had when it asked to look first
    put_back: set[str] = set()  # the hints that the session before this one broke with
    coder: CodingAgent | None = None
    done = 0
    bars: _TypedBars | None = None
    if controller is not None and judge is not None:

        def _move_the_best(new: Experiment | None) -> None:
            nonlocal best, misses
            best, misses = new, 0
            if isinstance(terminator, Composite | Patience):
                terminator.restart()
            if on_best_moved is None:
                return
            try:
                on_best_moved(best=new, baseline=baseline, run_id=run_id)
            except Exception:  # a deliverable hook must never kill the run
                log.warning("agent loop: on_best_moved hook failed", exc_info=True)

        def _left() -> int | None:
            if isinstance(terminator, Composite | MaxIterations):
                return terminator.left(done)
            return None

        bars = _TypedBars(
            judge,
            current_run,
            baseline,
            memory=memory,
            run_id=run_id,
            best=lambda: best,
            move_the_best=_move_the_best,
            left=_left,
            read_words=read_words,
            paired=getattr(target, "paired_scores", None),
        )
    if controller is not None:
        # Q&A is scoped to THIS run: current_run is appended in place below, so
        # the closure always sees exactly the experiments the user is watching —
        # never a prior run's iteration 3 answering for this run's iteration 3.
        controller.interpreter = _make_interpreter(
            controller=controller,
            supervisor=supervisor,
            experiments=current_run,
            baseline=baseline,
            data_summary=data_summary,
            wall=wall,
            tuning=tuning_top_up,
            bars=bars,
        )

        def _snapshot() -> RunResult:
            # The hard quit renders the summary from whatever has FINISHED at
            # this instant; the loop itself may still be blocked inside a cell.
            return RunResult(
                baseline=baseline,
                history=list(current_run),
                best=best,
                stopped_because="stopped-by-user",
                run_id=run_id,
            )

        controller.snapshot = _snapshot
        if vision is not None:
            # Image runs only: the two layer classes open on what the user typed, and
            # the note has to carry the mark the harness read out of it. The reader sees
            # this run's experiments, so the reply can say an ask opens nothing.
            def _read_ask(text: str) -> tuple[str, str]:
                return vl.ask_note(text, current_run, vl.recipe_of(best))

            controller.note_reader = _read_ask

    # The terminator first weighs the spend after an experiment: a budget the baseline
    # left short of one ends the run here, before any session is started, unless the
    # user at the terminal raises it.
    if tuning_check is not None and (spend_stop := tuning_check()) is not None:
        try:
            raised = _more_tuning(spend_stop, controller, tuning_top_up)
        except KeyboardInterrupt:
            raised, spend_stop = False, "interrupted"
        if not raised:
            if controller is not None:
                if controller.abort_requested:
                    spend_stop = "stopped-by-user"
                _read_no_more(controller)
            memory.finish_run(run_id, spend_stop)
            return RunResult(
                baseline=baseline, history=[], best=None, stopped_because=spend_stop, run_id=run_id
            )

    try:
        ends, over = controller is not None and controller.abort_requested, None
        if before_the_first_try is not None and not ends:
            began = perf_counter()
            over = before_the_first_try()
            if judge is not None:
                evals.keep_for_later(judge, memory, run_id)
            # Like the baseline's, its time is none of the working time that --until counts.
            started_at += perf_counter() - began
        if over is not None:
            stopped_because = over
        while over is None:
            iteration += 1
            if operating is not None:
                operating.iteration(iteration)
            guidance: list[str] = []
            rules: tuple[str, ...] = ()
            if controller is not None:
                controller.status = "between experiments"
                controller.checkpoint(None)
                if controller.abort_requested:
                    stopped_because = "stopped-by-user"
                    break
                guidance = controller.take_brief_notes()
                rules = controller.rules
            if switcher is not None:
                # A line typed since can have moved the best to a try of another pair.
                switcher.follow(best)
            outcome: AttemptOutcome
            broke = False
            before = best
            last_experiment: Experiment | None = None
            planned = switcher.next(best, iteration) if switcher is not None else None
            if planned is not None:
                assert switcher is not None
                best, outcome, last_experiment = _switch_iteration(
                    switcher,
                    planned,
                    best=best,
                    baseline=baseline,
                    iteration=iteration,
                    target=target,
                    wall=wall,
                    memory=memory,
                    run_id=run_id,
                    guidance=guidance,
                    controller=controller,
                    on_experiment=on_experiment,
                    current_run=current_run,
                    operating=operating,
                    judge=judge,
                )
            else:
                try:
                    # Only pass the interactive kwargs when there is something to say, so
                    # a controller-less run calls decide exactly as before.
                    extra: dict[str, Any] = {}
                    asked_first = False
                    if found := _found(judge, family):
                        extra["found"] = found
                    elif by_names := _judged_by_names(judge):
                        extra["judged"] = by_names
                    if guidance:
                        extra["user_guidance"] = "; ".join(guidance)
                    if rules:
                        extra["standing_rules"] = rules
                    # Iteration 1 always researches: with no history there is nothing for
                    # the supervisor to base a want_research judgement on. After that it
                    # is the supervisor's ask, bounded by the run cap.
                    if (
                        researcher is not None
                        and (iteration == 1 or wants_research)
                        and (research_calls < max_research_calls)
                    ):
                        research_calls, asked_first = research_calls + 1, True
                        tried = (
                            vl.tried_components(current_run)
                            if vision is not None
                            else run_ledger(
                                _seen_history(memory, target.name, current_run, switcher, run_id)
                            ).tried_components
                        )
                        asks: dict[str, Any] = {}
                        # What a search is written from can go out in it.
                        if known := _found(judge, family, typed=False):
                            known += f"\n{_LOOKED}{last_look}" if last_look else ""
                            tried = tried or tuple(e.candidate.description for e in current_run)
                            if last_findings is not None:
                                asks["searched"] = last_findings.queries
                                asks["ideas"] = every_idea(
                                    last_findings, current_run, metric, best, baseline
                                )
                            if question := supervisor.ask_researcher(
                                profile=data_summary,
                                found=known,
                                tried=tried,
                                ideas=asks.get("ideas", ""),
                            ):
                                log.info("the Supervisor asks the Researcher: %s", question)
                                asks |= {"asked": question, "known": known}
                        findings = researcher.research(profile=data_summary, tried=tried, **asks)
                        wants_research = False
                        last_findings = (
                            last_findings.merge(findings) if last_findings is not None else findings
                        )
                        _keep_research(memory, run_id, last_findings)
                        if findings:
                            extra["research"] = findings.render()
                        if findings or findings.papers_seen:
                            log.info(
                                "agent loop: researched %d papers -> %d suggestions",
                                findings.papers_seen,
                                len(findings.suggestions),
                            )
                        else:
                            asked = findings.queries
                            log.info(
                                "agent loop: researched 0 papers: %s, so this try goes on without",
                                "no source gave one" if asked else "the model wrote no search",
                            )
                    # A small model never asks, so code asks once where no try helps.
                    looker = look_again if found else None
                    stuck = looker is not None and misses >= _STUCK and not code_asked
                    if (wants_inspect or stuck) and inspect_calls < max_inspect_calls:
                        inspect_calls, asked_first = inspect_calls + 1, True
                        by_code, wants_inspect = not wants_inspect, False
                        if looker is not None and judge is not None:
                            code_asked = code_asked or by_code
                            since = best.iteration if best is not None else 0
                            question = (
                                stuck_question([e for e in current_run if e.iteration > since])
                                if by_code
                                else last_step_question(last_brief)
                            )
                            # A second look leaves out what the first one tested, so both stand.
                            measured = _looked_again(looker, question, judge).splitlines()
                            last_look = "\n".join(dict.fromkeys([*last_look.splitlines(), *measured]))
                        else:
                            observed = make_coder().inspect(
                                dataset=dataset,
                                brief=last_brief,
                                experiment_id=f"inspect-{inspect_calls:02d}",
                            )
                            if observed:
                                last_inspection = observed
                                log.info(
                                    "agent loop: inspected the data -> %d facts (unscored)",
                                    len(observed.splitlines()),
                                )
                    # What was typed while the question, the search or the look went counts for
                    # this try, and a stop typed then ends the run here.
                    if found and controller is not None and asked_first:
                        controller.checkpoint(None)
                        # One Ctrl-C lets the first try bank its floor, a typed stop does not.
                        if controller.abort_requested and (iteration > 1 or controller.quit_now):
                            stopped_because = "stopped-by-user"
                            break
                        guidance += controller.take_brief_notes()
                        rules = controller.rules
                        if guidance:
                            extra["user_guidance"] = "; ".join(guidance)
                        if rules:
                            extra["standing_rules"] = rules
                        extra["found"] = _found(judge, family) or found
                    if family in _KEEPS_IDEAS and iteration > 1 and last_findings:
                        # What a later search brought stands in the list, with what became of it.
                        extra.pop("research", None)
                        extra["ideas"] = (
                            ideas_so_far(last_findings, current_run, metric, best, baseline)
                            if family == "tabular"
                            else ideas_in_view(last_findings)
                        )
                    if last_inspection:
                        extra["inspection"] = last_inspection
                    if last_look:
                        extra["looked"] = last_look
                    if vision is not None:
                        extra["this_run"] = list(current_run)
                        if last_findings:
                            extra["known_findings"] = last_findings.render()
                    elif family == "prompt":
                        extra["this_run"] = list(current_run)
                    if earlier_index:
                        extra["earlier_runs"] = earlier_index
                    if earlier_read:
                        extra["earlier_learnings"] = earlier_read
                    # Memory already holds every recorded experiment (line below records each
                    # one) — adding current_run would feed this run's experiments in twice.
                    decide = partial(
                        supervisor.decide,
                        data_summary=data_summary,
                        baseline=baseline,
                        history=_seen_history(memory, target.name, current_run, switcher, run_id),
                        # the loop's ACTUAL carried best — the brief's "so far:" slot is
                        # grounded on this so it describes the code the coder receives,
                        # never a cross-run best the coder does not hold.
                        carried_best=best,
                    )
                    within_the_wall = partial(
                        _decide_within_the_wall,
                        decide,
                        extra,
                        guidance,
                        wall=wall,
                        researcher=researcher,
                        controller=controller,
                        profile=data_summary,
                        this_run=current_run,
                        max_rounds=max_budget_rounds,
                        iteration=iteration,
                        keep=partial(_keep_research, memory, run_id),
                    )
                    decision, budget_rounds, last_findings = within_the_wall(findings=last_findings)
                    if earlier_index and decision.read_runs:
                        log.info("agent loop: %s", _runs_read(earlier, decision.read_runs))
                        earlier_read = earlier_runs_read(
                            earlier, decision.read_runs, family, run_record
                        )
                        earlier_index = ""
                        del extra["earlier_runs"]
                        if earlier_read:
                            extra["earlier_learnings"] = earlier_read
                        decision, budget_rounds, last_findings = within_the_wall(
                            findings=last_findings
                        )
                    if controller is not None:
                        rules = controller.rules
                    # The budget this brief was judged under, read after the last decide. A
                    # budget typed while the session runs holds from the NEXT brief, as the
                    # reply promised.
                    briefed_budget = wall.budget if wall is not None else None
                    wants_research = decision.want_research
                    wants_inspect = decision.want_inspect
                    last_brief = decision.brief
                except SupervisorError as exc:
                    if exc.findings is not None:
                        last_findings = exc.findings
                    log.warning("agent loop: iteration %d supervisor failed: %s", iteration, exc)
                    memory.record_proposer_failure(run_id, iteration, "supervisor", str(exc))
                    if silent is not None and silent():
                        stopped_because = NO_ANSWER
                        break
                    outcome = "proposer_error"
                    if controller is not None:  # the drained steers must survive the retry
                        for note in guidance:
                            controller.requeue_brief_note(note)
                else:
                    if decision.stop:
                        stopped_because = decision.stopped_because
                        break
                    if controller is not None:
                        controller.emit(
                            "brief", iteration=iteration, title=decision.title, brief=decision.brief
                        )
                    # carry the best working code forward
                    start_code, start_output = (
                        (_own_code(best), None)
                        if vision is not None
                        else _to_start_from(best, family)
                    )
                    start_score = (
                        best.result.metrics.primary_value
                        if best is not None
                        and best.result is not None
                        and best.result.metrics is not None
                        else None
                    )
                    filed_as = (switcher.at.memory_name or None) if switcher is not None else None
                    try:
                        coder = make_coder()
                        experiment, preds_digest, broke = _run_experiment(
                            coder,
                            dataset,
                            decision,
                            iteration,
                            target.name,
                            start_code,
                            start_score,
                            starting_output=start_output,
                            seen_digests=frozenset(seen_digests),
                            findings=last_findings,
                            vision=vision,
                            best=best,
                            thrown_out=_bars(judge),
                        )
                    except Exception as exc:  # one bad experiment must not kill the run
                        # e.g. the LLM backend timing out after retries, or a kernel dying.
                        # Record it and let the terminator (patience) decide, like a failed cell.
                        log.warning("agent loop: iteration %d coder failed: %s", iteration, exc)
                        memory.record_proposer_failure(run_id, iteration, "coder", str(exc))
                        outcome = "proposer_error"
                        broke = True
                        _close_kernel(coder)
                    else:
                        if preds_digest and preds_digest in seen_digests:
                            # Byte-identical to an earlier submission: stamp it so the
                            # supervisor's history shows a re-run, not a fresh result.
                            experiment.candidate.changes["duplicate_submission"] = True
                            log.info(
                                "agent loop: iteration %d submission duplicates an earlier experiment",
                                iteration,
                            )
                        elif preds_digest:
                            seen_digests.add(preds_digest)
                        # Audit trail: which human words shaped this experiment (the
                        # same post-hoc stamp pattern as duplicate_submission above).
                        if guidance:
                            experiment.candidate.changes["user_guidance"] = "; ".join(guidance)
                        if rules:
                            experiment.candidate.changes["user_rules"] = list(rules)
                        if budget_rounds:
                            experiment.candidate.changes["research_rounds"] = budget_rounds
                        if switcher is not None:
                            switcher.mark_session(experiment)
                        _hold_against_the_wall(experiment, wall, iteration, briefed_budget)
                        evals.hold(judge, experiment)
                        # Before the others read it: a typed stop ends the run from this list.
                        current_run.append(experiment)
                        # Before a table has a best, a try is held against the base.
                        table = vision is None and not target.name.startswith("prompt")
                        held = best.result if best is not None else baseline if table else None
                        experiment, stopped = _read_by_the_others(
                            experiment, decision.brief, held, iteration, summarizer, critic
                        )
                        current_run[-1] = experiment
                        last_experiment = experiment
                        before = best
                        best, outcome = _settle(
                            experiment,
                            title=decision.title,
                            won=None,
                            best=best,
                            baseline=baseline,
                            paired=getattr(target, "paired_scores", None),
                            memory=memory,
                            run_id=run_id,
                            filed_as=filed_as,
                            iteration=iteration,
                            controller=controller,
                            on_experiment=on_experiment,
                            operating=operating,
                        )
                        if best is experiment:
                            evals.say_who_paid(judge, before, experiment)
                        evals.say_what_it_gets_wrong(judge, experiment)
                        if stopped:
                            raise KeyboardInterrupt
                        _add_more_scores(coder, experiment, memory, run_id)
            if switcher is not None and planned is None:
                switcher.after_session(
                    last_experiment,
                    outcome,
                    best=best,
                    baseline=baseline,
                    paired=getattr(target, "paired_scores", None),
                )

            misses = 0 if outcome == "improved" else misses + 1
            paused_total = controller.paused_seconds_total if controller is not None else 0.0
            state = LoopState(
                iteration=iteration,
                baseline=baseline,
                best=best,
                last_experiment=last_experiment,
                last_attempt_outcome=outcome,
                # The --until deadline measures WORKING time: paused time (accrued at
                # any checkpoint, including inside a coding session) is subtracted.
                elapsed_seconds=max(0.0, perf_counter() - started_at - paused_total),
            )
            # The user's stop outranks the terminator's label: a stop typed during
            # the session must read "stopped-by-user", not whatever patience or the
            # deadline happens to conclude from the wound-down iteration.
            if controller is not None and controller.abort_requested:
                stopped_because = "stopped-by-user"
                break
            reason = terminator.update_and_check(state)
            # Only a run the tuning budget alone stops asks for more: one that patience
            # or the iteration cap ends here too would stop after the answer anyway.
            alone = not any(r and r != reason for r in getattr(terminator, "last_reasons", ()))
            if reason is not None and alone and _more_tuning(reason, controller, tuning_top_up):
                reason = None
            if controller is not None and controller.abort_requested:
                stopped_because = "stopped-by-user"
                break
            done = iteration
            if reason is not None and controller is not None and bars is not None:
                # What was typed after the last cell still counts, and a run that only its
                # patience ends goes on where that moved the best.
                was, patient = best, alone and reason == "patience"
                controller.give_back(bars.read_the_last(controller, patient=patient))
                if patient and best is not was:
                    reason = None
                    controller.last_words.clear()
            if reason is not None:
                stopped_because = reason
                if broke and guidance and controller is not None:
                    hint = "; ".join(map(vl.as_typed, guidance))
                    controller.say_last(_HINT_TOO_LATE.format(hint=hint))
                break
            again = [note for note in guidance if broke and note not in put_back]
            gone = [note for note in guidance if broke and note in put_back]
            put_back = {*again}
            if controller is not None:
                for note in again:
                    controller.requeue_brief_note(note)
                for line, notes in ((_HINT_AGAIN, again), (_HINT_DROPPED, gone)):
                    if notes:
                        controller.reply(line.format(hint="; ".join(map(vl.as_typed, notes))))
            if bars is not None and controller is not None and controller.input_open:
                if last_experiment is not None and best is last_experiment:
                    evals.say_how_to_refuse(judge, before, best)
                elif last_experiment is not None and _beats(last_experiment, best, baseline):
                    evals.say_how_to_let_in(judge, last_experiment, bars.winner)

    except KeyboardInterrupt:
        # Ctrl-C: keep what the run already earned. Memory still gets finalized and the
        # best-so-far notebook is already on disk (on_experiment saves per iteration), so
        # an interrupt exits like a short run, not a stack trace.
        log.warning(
            "agent loop: interrupted; finalizing with %d kept experiment(s)", len(current_run)
        )
        stopped_because = "interrupted"
    finally:
        _close_kernel(coder)

    if controller is not None:
        _read_no_more(controller, bars)
    memory.finish_run(run_id, stopped_because)
    return RunResult(
        baseline=baseline,
        history=current_run,
        best=best,
        stopped_because=stopped_because,
        run_id=run_id,
    )


def _found(judge: Judge | None, family: str, *, typed: bool = True) -> str:
    """What the Eval Builder found, for the agents of a table run, "" on any other run and where
    no evals judge the tries. Written anew for each try: a typed line can change the evals.
    ``typed``: with what the owner said in their own words."""
    if judge is None or family != "tabular":
        return ""
    return _in_words(partial(eval_builder.told, judge.evals, judge.look, typed=typed))


def _judged_by_names(judge: Judge | None) -> str:
    """The same for the Supervisor of a prompt or a photo run, where no row is answered yet."""
    if judge is None or not judge.look.by_names:
        return ""
    return _in_words(partial(eval_builder.told_by_names, judge.evals, judge.look))


def _bars(judge: Judge | None) -> str:
    """What throws a try out, "" on a run whose tries are held to no bar."""
    if judge is None or not judge.evals.bars:
        return ""
    return _in_words(partial(eval_builder.bars_told, judge.evals, judge.look))


def _in_words(made: Callable[[], str]) -> str:
    try:
        return made()
    except Exception as exc:  # what an agent is told must never cost the try
        log.warning("agent loop: the agents are not told how tries are judged (%s)", exc)
        return ""


def _looked_again(
    look_again: Callable[[str, Evals, Look], str], question: str, judge: Judge
) -> str:
    """What the Eval Builder measured for a question of the Supervisor, "" where that is
    nothing. A look that fails costs no try."""
    try:
        measured = look_again(question, judge.evals, judge.look)
    except Exception as exc:
        log.warning("agent loop: the Eval Builder did not look again (%s)", exc)
        return ""
    lines = measured.splitlines()
    # Only the line of a weak group ends with its figures.
    weak, many = sum(line.endswith(")") for line in lines), len(lines)
    groups = f"{many} group{'' if many == 1 else 's'} measured"
    log.info("agent loop: the Eval Builder looked again: %s, %s weak", groups, weak or "none")
    return measured


def _keep_research(memory: Memory, run_id: str, findings: Findings) -> None:
    """Leave the run's searches and ideas in memory. Nothing in a run reads them there."""
    keep = getattr(memory, "keep_research", None)
    if keep is None:
        return
    try:
        keep(run_id, findings.kept())
    except Exception as exc:  # a record for later must never cost the run
        log.warning("agent loop: the ideas are not kept in memory (%s)", exc)


def _runs_read(earlier: Sequence[EarlierRun], asked: Sequence[str]) -> str:
    """Which earlier runs the Supervisor chose to read, and any id it named that no earlier
    run has."""
    read = ", ".join(run.run_id[:8] for run in earlier_runs_chosen(earlier, asked))
    line = f"the supervisor read earlier runs {read}" if read else "the supervisor read none"
    unknown = [a for a in asked if not any(run.run_id.startswith(a) for run in earlier)]
    return line + (f"; {', '.join(unknown)} matched no earlier run" if unknown else "")


def _seen_history(
    memory: Memory,
    name: str,
    current_run: list[Experiment],
    switcher: Switcher | None,
    run_id: str,
) -> list[Experiment]:
    """What the Supervisor and the Researcher read: this run's experiments alone, in
    order. An earlier run in the same db ran on other data, so nothing that compares or
    refuses ever reads it. With a switcher, the run's own list, since memory files each
    experiment under its own pair's model."""
    if switcher is None:
        return memory.history(name, run_id)
    return list(current_run)


def _settle(
    experiment: Experiment,
    *,
    title: str,
    won: bool | None,
    best: Experiment | None,
    baseline: ExperimentResult,
    paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None] | None,
    memory: Memory,
    run_id: str,
    filed_as: str | None,
    iteration: int,
    controller: RunController | None,
    on_experiment: Callable[..., None] | None,
    operating: OperatingTally | None = None,
) -> tuple[Experiment | None, AttemptOutcome]:
    """What every finished experiment goes through, a session or a switch: its
    ``cost_usd`` set to what the harness's calls in this iteration cost, recorded in
    memory (under ``filed_as`` where the run asked another pair's model), weighed against
    the best, said, and handed to the hook. ``won`` is a switch's own verdict; None weighs
    a session: it beats the best, or is the first to reach a number the user typed, the
    Critic did not reject it, neither the wall nor a bar stopped it and it is no prompt
    fallback. Returns the best and the outcome."""
    if operating is not None and experiment.result is not None:
        experiment.result = experiment.result.model_copy(
            update={"cost_usd": operating.usd(iteration)}
        )
    assert baseline.metrics is not None
    # Before the record: a later run reads the pairing back to replay which pass won.
    _stamp_pairing(experiment, best, baseline, paired)
    if filed_as is None:
        memory.record(run_id, experiment)
    else:
        memory.record(run_id, experiment, target_name=filed_as)
    result = experiment.result
    assert result is not None
    if result.succeeded and result.metrics is not None:
        log.info(
            "agent loop: iteration %d %r -> %s",
            iteration,
            title,
            equals(result.metrics.primary, result.metrics.primary_value),
        )
    else:
        log.info("agent loop: iteration %d %r -> failed (%s)", iteration, title, result.error)
    changes = experiment.candidate.changes
    if won is None:
        won = STAMP not in changes and _beats(experiment, best, baseline, paired)
    outcome: AttemptOutcome = "improved" if won else "no_improvement"
    if won:
        best = experiment
    if controller is not None:
        controller.emit(
            "score",
            iteration=iteration,
            score=(result.metrics.primary_value if result.metrics is not None else None),
            metric=(result.metrics.primary if result.metrics is not None else None),
            error=result.error,
            is_best=(best is experiment),
            thrown_out=STAMP in changes,
        )
    if on_experiment is not None:
        try:
            on_experiment(
                experiment=experiment,
                baseline=baseline,
                is_best=(best is experiment),
                run_id=run_id,
            )
        except Exception:  # a deliverable hook must never kill the run
            log.warning("agent loop: on_experiment hook failed", exc_info=True)
    return best, outcome


def _close_kernel(coder: CodingAgent | None) -> None:
    """Close the kernel that a session keeps for its last question, where that never came."""
    with contextlib.suppress(Exception):
        getattr(coder, "close", lambda: None)()


def _add_more_scores(
    coder: CodingAgent, experiment: Experiment, memory: Memory, run_id: str
) -> None:
    """The scores that read probabilities. They decide nothing and are asked for last, once the
    try is on every record: a stop that comes meanwhile costs these scores alone."""
    ask = getattr(coder, "more_scores", None)
    if ask is None or experiment.result is None:
        return
    try:
        result = ask(experiment.result)
        if result is not experiment.result:
            experiment.result = result
            memory.rewrite(run_id, experiment)
    except Exception:
        log.debug("agent loop: no more scores", exc_info=True)


def _beats(
    experiment: Experiment,
    best: Experiment | None,
    baseline: ExperimentResult,
    paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None]
    | None = None,
) -> bool:
    """Whether a finished try takes the place of the best, for all but the run's bars."""
    result, changes = experiment.result, experiment.candidate.changes
    if result is None or not result.succeeded or baseline.metrics is None:
        return False
    return (
        (
            _improves(result, best, baseline, baseline.metrics.direction, paired)
            or (best is None and REACHED in changes)
        )
        and not was_rejected(experiment)
        and "over_budget" not in changes
        and not prompt_floor(experiment)
    )


def _switch_iteration(
    switcher: Switcher,
    planned: Planned,
    *,
    best: Experiment | None,
    baseline: ExperimentResult,
    iteration: int,
    target: BenchmarkTarget,
    wall: Wall | None,
    memory: Memory,
    run_id: str,
    guidance: list[str],
    controller: RunController | None,
    on_experiment: Callable[..., None] | None,
    current_run: list[Experiment],
    operating: OperatingTally | None = None,
    judge: Judge | None = None,
) -> tuple[Experiment | None, AttemptOutcome, Experiment]:
    """One iteration that asks the best prompt at another pair: no Supervisor, Coder,
    Critic or Summarizer. The steers drained for it wait for the next brief."""
    if controller is not None:
        for note in guidance:
            controller.requeue_brief_note(note)
        controller.emit(
            "brief",
            iteration=iteration,
            title=f"switch to {planned.pair.name}",
            brief=f"the best prompt so far, unchanged, asked at {planned.pair.name}",
        )
    log.info("agent loop: iteration %d asks the best prompt at %s", iteration, planned.pair.name)
    paired = getattr(target, "paired_scores", None)
    experiment, won = switcher.attempt(
        planned,
        best=best,
        baseline=baseline,
        iteration=iteration,
        target_name=target.name,
        paired=paired,
        stamp=partial(
            _stamped,
            wall=wall,
            iteration=iteration,
            budget=wall.budget if wall is not None else None,
            judge=judge,
        ),
    )
    current_run.append(experiment)
    best, outcome = _settle(
        experiment,
        title=experiment.candidate.description,
        won=won,
        best=best,
        baseline=baseline,
        paired=paired,
        memory=memory,
        run_id=run_id,
        filed_as=planned.pair.memory_name or None,
        iteration=iteration,
        controller=controller,
        on_experiment=on_experiment,
        operating=operating,
    )
    return best, outcome, experiment


def _stamped(
    experiment: Experiment,
    *,
    wall: Wall | None,
    iteration: int,
    budget: float | None,
    judge: Judge | None = None,
) -> bool:
    _hold_against_the_wall(experiment, wall, iteration, budget)
    evals.hold(judge, experiment)
    changes = experiment.candidate.changes
    return "over_budget" in changes or STAMP in changes


# To a question that waits for a yes. Read on, they would go to the coder as a wish.
_NO_IN_OTHER_WORDS = {"nope", "nah", "no thanks", "never mind", "no never mind", "cancel"}
_NO_IN_OTHER_WORDS |= {"forget it", "no forget it", "not now", "leave it", "no leave it"}
_NO_IN_OTHER_WORDS |= {"no thank you", "don't", "dont", "no don't", "no dont", "do not"}


@dataclass
class _TypedBars:
    """The bars and groups typed while the run goes. They judge every finished try again, with
    no training, so the best can move. A line that code can read counts at once; what a model
    read in free words waits for a yes."""

    judge: Judge
    # The loop's own list, which grows.
    tries: list[Experiment]
    baseline: ExperimentResult
    memory: Memory
    run_id: str
    best: Callable[[], Experiment | None]
    move_the_best: Callable[[Experiment | None], None]
    # How many tries may still come, None where nothing counts them.
    left: Callable[[], int | None]
    read_words: Callable[[str, Evals, Look], Reading] | None = None
    # Two passes on the records both got an answer for, None where neither left some out.
    paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None] | None = None
    waits: Evals | None = None
    # Whether the lines read now were typed before the question about ``waits`` was there.
    early: bool = False
    # Why the last free words changed nothing, as far as the model that read them said.
    unread: str = ""

    def read(self, text: str, goes_on: Callable[[], bool] = lambda: True) -> str | None:
        """The reply to a line about how tries are judged, None for any other line. ``goes_on``:
        whether the run does, once the line has moved what it moves."""
        word = " ".join(text.replace(",", " ").split()).strip(" .!").lower()
        if self.waits is not None and word in {"yes", "y", "no", "n", *_NO_IN_OTHER_WORDS}:
            if self.early:
                return f"Your {word} came before that question, so it does not count. yes or no:"
            asked, self.waits = self.waits, None
            return f"Done. {self._take(asked, goes_on)}" if word[0] == "y" else "Nothing changed."
        if self.waits is not None and evals.nearly_yes(text):
            return "To do it, type: yes"
        new = self.judge.read(text)
        if not isinstance(new, Evals):
            return new
        if refused := self._cannot(new):
            return refused
        undone = bool(self.judge.before) and new is self.judge.before[-1]
        what = self._in_words(new).rstrip(".")
        let_go = self._let_go(what)
        said = [f"Done: {what}." if what else "Done.", self._take(new, goes_on), let_go]
        back = "" if undone or not goes_on() else "(undo takes it back)"
        return " ".join(filter(None, [*said, back]))

    def understand(self, text: str) -> str | None:
        """What a model reads in free words and what that would move, for a yes to follow. None
        where it finds no change in them."""
        self.unread = ""
        if self.read_words is None:
            return None
        found = self.read_words(text, self.judge.evals, self.judge.look)
        self.unread = found.said
        new = self.judge.stays(found.evals) if found.evals is not None else None
        if not isinstance(new, Evals):
            return new
        if refused := self._cannot(new):
            return refused
        other, judged = self.judge.again(new, self.tries)
        best = self.best(), self._best_of(judged)
        moves = evals.what_moves(self.tries, judged, best, other.base, would=True)
        what = self._in_words(new).rstrip(".")
        said = [f"I read that as: {what}.", moves, self._let_go(what), "yes or no:"]
        self.waits, self.early = new, True
        return " ".join(filter(None, said))

    def _let_go(self, what: str) -> str:
        """The change that waited for a yes, where the change ``what`` takes its place."""
        waited = "" if self.waits is None else self._in_words(self.waits).rstrip(".")
        same = not waited or waited == what
        return "" if same else f"The change before it was not done: {waited}."

    def read_the_last(self, controller: RunController, *, patient: bool = False) -> list[str]:
        """Answer the lines about how tries are judged that came after the last safe point. The
        others, unread. ``patient``: the run goes on where the best moves, as one does that only
        its patience ends."""
        self.early, was, at = False, self.best(), 0
        lines = controller.unread()
        read = partial(self.read, goes_on=lambda: patient and self.best() is not was)
        while at < len(lines):
            at += not _answered(read, lines, at, controller, controller.say_last)
        return lines

    def winner(self, line: str) -> Experiment | None:
        """The try that would be the best, were this line typed now."""
        new = self.judge.read(line)
        if not isinstance(new, Evals):
            return None
        return self._best_of(self.judge.again(new, self.tries)[1])

    def not_done(self) -> str:
        """For the end of the run: the change that still waits for a yes, "" where none does."""
        if self.waits is None:
            return ""
        each = evals.for_later(self.judge.evals, self.waits, self.judge.look)
        these = "it" if len(each) == 1 else "these, one at a time,"
        lines = "   then: ".join(each)
        head = f"Not done, for no yes came. At your next run, type {these} before you say yes"
        return f"{head}: {lines}"

    def _in_words(self, new: Evals) -> str:
        return evals.read_as(self.judge.evals, new, self.judge.look, spelled=True)

    def _cannot(self, new: Evals) -> str:
        if self.judge.holds or {*new.bars} == {*self.judge.evals.bars}:
            return ""
        return f"The answers of {self.judge.base} were not kept, so no bar can hold a try here."

    def _best_of(self, judged: Sequence[Experiment]) -> Experiment | None:
        best = best_of_run(judged, self.baseline, self.paired)
        return next((one for one in self.tries if best is not None and one.id == best.id), None)

    def _take(self, new: Evals, goes_on: Callable[[], bool]) -> str:
        """Judge the run by these evals from here on, and say what moved."""
        same = {*new.bars} == {*self.judge.evals.bars}
        more = len(new.groups) > len(self.judge.evals.groups)
        other, judged = self.judge.again(new, self.tries)
        was, best = self.best(), self._best_of(judged)
        said = evals.what_moves(self.tries, judged, (was, best), other.base)
        moved = self.judge.take(other, self.tries, judged)
        self.waits = None
        if best is not was:
            self.move_the_best(best)
        evals.write_again(self.memory, self.run_id, moved)
        evals.keep_for_later(self.judge, self.memory, self.run_id)
        if same:
            return "That decides nothing; the table at the end shows it." if more else ""
        if self.tries:
            said = f"Every try was judged again. {said}"
        if not goes_on():
            return f"{said} That was the last try." if self.tries else said
        if left := self.left():
            said += f" Up to {left} more {'try' if left == 1 else 'tries'} can come."
        return said


def _read_no_more(controller: RunController, bars: _TypedBars | None = None) -> None:
    """At the end of the run: answer what was typed and nobody read, and read nothing more."""
    with contextlib.suppress(KeyboardInterrupt):
        if bars is not None:
            bars.read_the_last(controller)
    with contextlib.suppress(KeyboardInterrupt):
        ended_at_once = controller.over
        controller.close()
        if bars is not None and not ended_at_once and (said := bars.not_done()):
            controller.say_last(said)


def _answered(
    read: Callable[[str], str | None],
    lines: list[str],
    at: int,
    controller: RunController,
    say: Callable[[str], None],
) -> bool:
    """Whether ``read`` has a reply to one of the typed lines. It is said, and the line is out
    of the list."""
    said = None
    try:
        with controller.moving() as goes:
            said = _guarded(read, lines[at]) if goes else None
            if said is not None:
                del lines[at]
    finally:
        # A Ctrl-C kept until here goes on now, and what the line moved has moved.
        if said is not None:
            say(said)
    return said is not None


def _guarded(read: Callable[[str], str | None], text: str) -> str | None:
    """The reply to a typed line, or None where reading it failed: it then goes on as any
    other line does."""
    try:
        return read(text)
    except Exception:
        log.warning("agent loop: a typed line could not be read by code", exc_info=True)
        return None


def _make_interpreter(
    *,
    controller: RunController,
    supervisor: Supervisor,
    experiments: list[Experiment],
    baseline: ExperimentResult,
    data_summary: str,
    wall: Wall | None = None,
    tuning: TuningTopUp | None = None,
    bars: _TypedBars | None = None,
) -> Callable[[list[str], bool], None]:
    """The plain-English message interpreter the controller calls at boundaries.

    The Supervisor labels each line's intent (it is the role that knows the run);
    THIS closure executes the routing deterministically. ``experiments`` is the
    loop's live current-run list (appended in place), so Q&A always answers about
    THIS run. Duck-typed lookups keep old fakes and the frozen spec path working:
    a supervisor without ``route_message`` just means every line is a steer."""
    route = getattr(supervisor, "route_message", None)
    answer = getattr(supervisor, "answer", None)

    def by_code(text: str) -> str | None:
        if tuning is not None and (raised := tuning.read(text)) is not None:
            return raised
        if wall is not None and (moved := _move_the_wall(text, wall)) is not None:
            # Only the user moves the wall, and this is how: the new budget holds
            # from the next brief on, and nothing already recorded is re-judged.
            return moved
        return None if bars is None else bars.read(text)

    def interpret(batch: list[str], live_session: bool) -> None:
        if bars is None:
            return take_in(batch, live_session)
        bars.early, was = False, _bars(bars.judge)
        try:
            take_in(batch, live_session)
        finally:
            # The brief of the session at work holds the old line on what throws a try out.
            if live_session and (now := _bars(bars.judge)) != was:
                now = now or "Nothing throws a try out any more."
                controller.add_session_note(f"{_BARS_NOW}{now}", whole=True)

    def take_in(batch: list[str], live_session: bool) -> None:
        while batch and not controller.over:
            if not (_answered(by_code, batch, 0, controller, controller.reply) or controller.over):
                hand_on(batch, live_session)
                del batch[0]

    def hand_on(batch: list[str], live_session: bool) -> None:
        """The first line, to whom it is for as the Supervisor says."""
        text, kind = batch[0], "steer_now"
        if callable(route):
            offers = {"evals": True} if bars is not None and bars.read_words else {}
            try:
                kind = route(text, live_session=live_session, **offers)
            except Exception:  # classification degrades, never crashes
                log.warning("agent loop: route_message failed; treating as a steer", exc_info=True)
        if kind == "evals" and bars is not None:
            if (said := _guarded(bars.understand, text)) is not None:
                tell(said)
                # Typed while the model read: before the question, like the rest of these.
                controller.take_lines(batch)
                return
            if text.rstrip().endswith("?"):
                kind = "question"
            else:
                why = bars.unread or "I found no bar and no group in that."
                tell(f"{why} It goes on as a hint.")
        if kind == "question":
            if callable(answer):
                try:
                    live = (
                        render_live_cells(controller.live_cells) if controller.live_cells else None
                    )
                    reply = answer(
                        text,
                        history=experiments,
                        baseline=baseline,
                        data_summary=data_summary,
                        live_session=live,
                    )
                except Exception as exc:
                    reply = f"(could not answer: {exc})"
            else:
                reply = "(questions are not supported on this run)"
            tell(reply)
        elif kind == "rule":
            controller.add_rule(text)
            if live_session:
                controller.add_session_note(text)
            tell(
                "standing rule added. Every brief and every coding session from here on "
                "carries it."
            )
        elif kind == "steer_later":
            controller.add_brief_note(text)
            tell("noted for the NEXT experiment's brief")
        else:  # steer_now, or any fallback: the least-destructive route
            controller.add_brief_note(text)
            if live_session:
                controller.add_session_note(text)
                tell(
                    "delivering to the running session at its next cell "
                    "(also visible when the next experiment is planned)"
                )
            else:
                tell("folding into the next experiment's brief")

    def tell(reply: str) -> None:
        # A model may have read for a while, and the end of the run stands on the screen then.
        if not controller.over:
            controller.reply(reply)

    return interpret


def _move_the_wall(text: str, wall: Wall) -> str | None:
    """What a typed budget line does to the wall, and the reply; None for any other line."""
    from iterate.schemas.serving import money

    if _NO_BUDGET_LINE.match(text):
        wall.budget = None
        wall.moves += 1
        return "the serving budget is lifted; from here on nothing is refused for its price"
    found = _BUDGET_LINE.match(text)
    if found is None:
        return None
    budget = float(found.group(1).replace(",", ""))
    if budget <= 0:
        return 'a budget is dollars a month above zero, e.g. "budget $80"; the wall is unchanged'
    wall.budget = budget
    wall.moves += 1
    return (
        f"serving budget is now {money(budget)} a month at {wall.requests_per_hour:,} requests "
        "an hour; it holds from the next brief on, and nothing already recorded is re-judged"
    )


def _decide_within_the_wall(
    decide: Callable[..., SupervisorDecision],
    extra: dict[str, Any],
    guidance: list[str],
    *,
    wall: Wall | None,
    researcher: Researcher | None,
    controller: RunController | None,
    profile: str,
    this_run: Sequence[Experiment],
    findings: Findings | None,
    max_rounds: int,
    iteration: int,
    keep: Callable[[Findings], None] | None = None,
) -> tuple[SupervisorDecision, int, Findings | None]:
    """Decide, and when the serving budget has emptied the line, go back and forth with
    the Researcher inside this one iteration. Each round hands it the networks the wall
    refused under this budget as ruled out, never a price; a round that names a model
    not among them re-decides. After ``max_rounds`` rounds with nothing new, an
    interactive run waits, clocks suspended, for the user to move the wall or stop, and
    a run with no one to ask keeps the over-budget stop. ``extra`` and ``guidance`` take
    what the rounds and the wait added, in place. Returns the decision, the rounds since
    the wall last moved, and the findings the run now holds, which ``keep`` was handed. No
    iteration, no patience and no proposer failure is spent here."""
    rounds = 0
    while True:
        try:
            decision = decide(**extra)
        except SupervisorError as exc:
            exc.findings = findings
            raise
        if wall is None or not (decision.stop and decision.stopped_because == "over_budget"):
            return decision, rounds, findings
        fresh: list[str] = []
        while researcher is not None and rounds < max_rounds and not fresh:
            if controller is not None and controller.abort_requested:
                return replace(decision, stopped_because="stopped-by-user"), rounds, findings
            ruled_out = wall.ruled_out()
            log.info(
                "agent loop: iteration %d: the serving budget emptied the line; asking the "
                "Researcher for models not among %s",
                iteration,
                ", ".join(ruled_out) or "the ones already refused",
            )
            found = researcher.research(
                profile=profile,
                tried=vl.tried_components(this_run),
                ruled_out=ruled_out,
                round=rounds + 2,
                tried_models=vl.tried_models(this_run),
            )
            rounds += 1
            fresh = vl.new_models(found.render(), ruled_out, vl.tried_models(this_run))
            log.info(
                "agent loop: researched %d papers -> %d suggestions, new models: %s",
                found.papers_seen,
                len(found.suggestions),
                ", ".join(fresh) or "none",
            )
            if fresh:
                findings = findings.merge(found) if findings is not None else found
                if keep is not None:
                    keep(findings)
                # The Supervisor cuts the literature block short, so it gets this round
                # alone; the ladder reads the whole set uncut.
                extra["research"] = found.render()
                extra["known_findings"] = findings.render()
        if fresh:
            if controller is not None and controller.abort_requested:
                return replace(decision, stopped_because="stopped-by-user"), rounds, findings
            continue
        if controller is None or not controller.input_open:
            log.info(
                "agent loop: iteration %d: nothing fits the serving budget and no one is "
                "at the terminal to move it; stopping",
                iteration,
            )
            return decision, rounds, findings
        before = wall.moves
        controller.wait_until(_wall_moved(wall, before), ask=_over_budget_ask(wall, rounds))
        if controller.abort_requested:
            return replace(decision, stopped_because="stopped-by-user"), rounds, findings
        if wall.moves == before:
            # The input closed while the run waited, and no one is left to move the wall.
            return decision, rounds, findings
        guidance.extend(controller.take_brief_notes())
        if guidance:
            extra["user_guidance"] = "; ".join(guidance)
        if controller.rules:
            extra["standing_rules"] = controller.rules
        rounds = 0


def _more_tuning(
    reason: str, controller: RunController | None, top_up: TuningTopUp | None
) -> bool:
    """Whether the user raised the tuning budget the run just ran out of, so it goes on
    from where it is. Only an interactive run asks; it waits, clocks suspended, for a
    typed "tuning $N" or a stop. A provider's spend limit is never waited on."""
    from iterate.core.prompt_runtime import TuningBudgetSpent

    if reason != TuningBudgetSpent.code or top_up is None:
        return False
    if controller is None or not controller.input_open:
        log.info("agent loop: the tuning budget ran out and no one is at the terminal; stopping")
        return False
    while True:
        before = top_up.moves
        controller.wait_until(
            partial(_raised, top_up, before),
            ask=top_up.ask(),
            status="waiting for a tuning budget",
        )
        if controller.abort_requested or top_up.moves == before:
            return False
        # A raise that still cannot pay for another experiment asks again, with the
        # new shortfall, rather than start a session that cannot submit.
        still = top_up.short() if top_up.short is not None else None
        if still is None:
            return True
        if still != TuningBudgetSpent.code:
            return False


def _raised(top_up: TuningTopUp, since: int) -> bool:
    return top_up.moves != since


def _wall_moved(wall: Wall, since: int) -> Callable[[], bool]:
    return lambda: wall.moves != since


def _over_budget_ask(wall: Wall, rounds: int) -> str:
    """The one paragraph an interactive run says when nothing fits the serving budget and
    it waits: what the wall refused under this budget, cheapest first and unpriced last,
    rounded to the dollar as the heading and the summary round; how far the Researcher
    got; and the three ways on. It carries no markup of its own."""
    from iterate.schemas.serving import money

    shut: dict[str, float | None] = {}
    for refused in wall.refused:
        if refused.budget == wall.budget:
            shut.setdefault(refused.what, refused.usd_per_month)
    cheapest = sorted(shut.items(), key=lambda item: _sortable(item[1]))
    listed = "; ".join(
        f"{what} (${usd:,.0f})" if _sortable(usd) != math.inf else f"{what} (not priced)"
        for what, usd in cheapest[:_ASK_SHOWN]
    )
    if len(cheapest) > _ASK_SHOWN:
        listed += f"; and {len(cheapest) - _ASK_SHOWN} more"
    where = f"{wall.requests_per_hour:,} requests an hour"
    if wall.budget is not None:
        where = f"{money(wall.budget)} a month at {where}"
    asked = (
        "No other models were looked for."
        if rounds == 0
        else "The Researcher was asked "
        + {1: "once more", 2: "twice more"}.get(rounds, f"{rounds} more times")
        + ", and nothing it named fits."
    )
    return (
        f"over the serving budget ({where}){': ' + listed if listed else ''}. {asked} "
        'Type "budget $N" to raise it, "no budget" to lift it, or "stop" to end the run; '
        "the clocks are suspended while this waits."
    )


def _sortable(usd: float | None) -> float:
    # A price the Pricer could not make, or could not finish, must not crash the run at
    # the one moment it waits on a person; it is listed last, as not priced.
    return usd if usd is not None and math.isfinite(usd) else math.inf


def _hold_against_the_wall(
    experiment: Experiment, wall: Wall | None, iteration: int, budget: float | None
) -> None:
    """Price the finished experiment from what it actually did, against the budget it was
    briefed under, and stamp it when that cannot cover it. The stamp is what keeps it
    from ever becoming the best; a network the table cannot price is left alone."""
    if wall is None:
        return
    priced = wall.stamp(experiment, budget=budget)
    if priced is not None:
        from iterate.schemas.serving import money

        log.info(
            "agent loop: iteration %d costs about $%.0f a month to serve on %s, over the %s "
            "a month serving budget; it cannot be the winner",
            iteration,
            priced.usd_per_month or 0.0,
            priced.host,
            money(budget) if budget is not None else "the wall's",
        )


def _sanitize_unmeasured_digest(experiment: Experiment, brief: str) -> Experiment:
    """Strip digest claims the machine verdict contradicts. Two live failure modes:
    a session that never executed its lever fabricated an 'implied weighting' win;
    a byte-duplicate submission's Findings claimed a settled optimization as the
    session's own win. Nothing RAISED a score in either case — so a duplicate keeps
    no what_helped at all, and an unexecuted lever keeps no claims naming it. The
    what_hurt channel (the valuable measured losses) survives untouched."""
    if experiment.digest is None:
        return experiment
    changes = experiment.candidate.changes
    if changes.get("duplicate_submission"):
        kept: list[str] = []
    elif changes.get("lever_unmeasured"):
        markers = [m for m in lever_markers_for_brief(brief) if isinstance(m, str)]
        if not markers:
            return experiment
        kept = [
            item
            for item in experiment.digest.what_helped
            if not any(m in item.lower() for m in markers)
        ]
    else:
        return experiment
    if len(kept) == len(experiment.digest.what_helped):
        return experiment
    log.info("agent loop: dropped what-helped claims contradicted by the machine verdict")
    return experiment.model_copy(
        update={"digest": experiment.digest.model_copy(update={"what_helped": kept})}
    )


def _read_by_the_others(
    experiment: Experiment,
    brief: str,
    held: ExperimentResult | None,
    iteration: int,
    summarizer: Summarizer | None,
    critic: Critic | None,
) -> tuple[Experiment, bool]:
    """A finished try with the Summarizer's digest and the Critic's verdict, and whether the
    user stopped the run meanwhile. The try is scored by then, so such a stop costs what was
    not read yet and never the try. ``held``: the result it is held against."""
    stopped = False
    try:
        if summarizer is not None:
            experiment = _digest(summarizer, experiment, iteration)
        experiment = _sanitize_unmeasured_digest(experiment, brief)
        if critic is not None:
            kept = held.metrics if held is not None else None
            bar = kept.primary_value if kept is not None else None
            stamp_verdict(experiment, critic.review(experiment, previous_best=bar))
    except KeyboardInterrupt:
        stopped = True
        if critic is not None:
            log.warning(
                "agent loop: iteration %d is done and kept, though the Critic had not read it "
                "when the run was stopped",
                iteration,
            )
    return experiment, stopped


def _digest(summarizer: Summarizer, experiment: Experiment, iteration: int) -> Experiment:
    """Attach the Summarizer's digest to the experiment. Never raises: a digest is
    a nice-to-have for the next Supervisor, not worth failing a recorded run over."""
    try:
        digest = summarizer.summarize(experiment)
    except Exception:  # the Summarizer already guards internally; this is belt-and-braces
        log.warning("agent loop: iteration %d summarizer failed", iteration, exc_info=True)
        return experiment
    return experiment.model_copy(update={"digest": digest})


def _vision_refs(baseline: ExperimentResult, target: Any) -> dict[str, Any]:
    """What an image run measures its tries against: the recipe the host's own baseline
    scored, and the image size the session decodes at."""
    raw = baseline.artifacts.get("recipe.json") or "{}"
    try:
        scored = json.loads(raw)
    except ValueError:
        scored = {}
    base = {k: v for k, v in scored.items() if k not in ("epochs_planned", "epochs_run")}
    meta = json.loads(target.meta_json()) if hasattr(target, "meta_json") else {}
    return {"baseline": base, "default_size": meta.get("image_size")}


def _own_code(best: Experiment | None) -> str | None:
    """The best's cells up to its submission when that submission was the agent's own
    model, the only way back to it. A fit() best travels as its recipe instead, so no
    session spends a fit rebuilding what the harness already holds. A cell that failed or was
    stopped is left out, but for the lines that count."""
    if best is None or "model" not in vl.recipe_of(best):
        return None
    from iterate.core.critic import vision_submit_code

    cells = best.candidate.changes.get("cells")
    if not isinstance(cells, list):
        return None
    return vision_submit_code(dossier.cells_that_ran(best))


def _winning_code(best: Experiment | None) -> str | None:
    """The working code to seed the next experiment from: the SUCCESSFUL agent cells
    of the best session so far, concatenated in order. Sessions now build in stages
    (PREPARE -> MODEL -> SUBMIT), so no single cell is self-contained — the pipeline
    lives across cells, and re-running the successful ones in order reproduces it.
    Cells that failed, were stopped at the time limit or ended Python are dropped, so a
    fixed-after-failure step doesn't carry the broken attempt forward. The lines of one that
    the answers rest on are part of the pipeline. A "fallback" cell (the
    harness's floor submit) is kept: when a session's submission came from the fallback,
    that cell IS the pipeline that produced the recorded score — it is self-contained and
    runs last, so appending it keeps the carried code reproducing what was actually scored."""
    return dossier.code_that_ran(best) if best is not None else None


def _to_start_from(best: Experiment | None, family: str) -> tuple[str | None, str | None]:
    """The best's code for the next session to start from. On a table the models that lost to it
    on the way are left out, for a session builds the first one it reads, and what the cell with
    its validation score printed goes with it: what a session measures itself can be held against
    that alone."""
    if best is not None and family == "tabular":
        try:
            return dossier.to_build_on(best)
        except Exception:  # code that cannot be read goes on whole
            log.debug("agent loop: the best's code is handed on whole", exc_info=True)
    return _winning_code(best), None


def _run_experiment(
    coder: CodingAgent,
    dataset: TabularDataset,
    decision: SupervisorDecision,
    iteration: int,
    target_name: str,
    starting_code: str | None,
    starting_score: float | None,
    *,
    starting_output: str | None = None,
    seen_digests: frozenset[str] = frozenset(),
    findings: Findings | None = None,
    vision: dict[str, Any] | None = None,
    best: Experiment | None = None,
    thrown_out: str = "",
) -> tuple[Experiment, str | None, bool]:
    """Run one briefed session; returns the experiment, the sha256 of its submitted
    predictions (for later sessions' identical-submission gate) and whether the model
    stopped answering before it was done. ``thrown_out``: what throws a try out, for the
    Coder. It stands behind the brief and not in it, because a stored brief is read back as
    the try's move."""
    from iterate.core import codegen
    from iterate.core.coder import lever_executed

    markers = (
        () if vision is not None else lever_markers_for_brief(decision.brief, starting_code)
    )
    extra: dict[str, Any] = {}
    gate: Callable[[list[Any]], bool] | None = None
    started_from: dict[str, Any] | None = None
    if vision is not None:
        # What the run carried in, for the gate and the prompt, and separately the
        # recipe the kernel's fit() may depart from: an own-model win is the carried
        # best for both, but it is not a recipe, so incumbent.json takes its session's
        # last fit instead.
        carried = vl.recipe_of(best) or vision["baseline"]
        incumbent = vl.fit_recipe_of(best) or vision["baseline"]
        started_from = incumbent
        lever = vl.lever_class(decision.brief) or ""

        def gate(cells: list[Any]) -> bool:
            return vl.change_ran(decision.brief, cells, carried)

        extra = {
            "starting_files": {codegen.INCUMBENT_JSON: json.dumps(incumbent).encode()},
            "starting_recipe": carried,
            "lever_gate": gate,
            "lever_name": lever,
        }
    if starting_output is not None:
        extra["starting_output"] = starting_output
    if decision.earlier_tries:
        extra["earlier_tries"] = decision.earlier_tries
    if hasattr(coder, "more_scores"):
        extra["more_later"] = True
    coding = coder.run(
        dataset=dataset,
        brief=f"{decision.brief}\n{thrown_out}" if thrown_out else decision.brief,
        experiment_id=f"iter-{iteration:02d}",
        starting_code=starting_code,
        starting_score=starting_score,
        brief_markers=markers,
        seen_digests=seen_digests,
        **extra,
    )
    cells = [
        {
            "code": c.code,
            "stdout": c.stdout,
            "error": c.error,
            "source": c.source,
            "outputs": c.outputs,
            "thinking": c.thinking,
            "timed_out": c.timed_out,
            "ended": c.ended,
            "counts": c.counts,
            "half_done": c.counts == c.stood > 0,
        }
        for c in coding.cells
    ]
    # The code fingerprint includes fallback cells: when the submission came from the
    # harness floor, the score-bearing pipeline must be what the lever ledger, the
    # technique scoreboard, and the grounded brief attribute — not the dead-end agent
    # cells alone. Agent cells stay too (errored or not): they are what was TRIED.
    code = (
        "\n\n".join(c.code for c in coding.cells if c.source in ("agent", "fallback"))
        or "# (no code)"
    )
    changes: dict[str, object] = {"code": code, "cells": cells}
    if vision is not None and gate is not None:
        # The recipe the kernel was handed, kept so the delivered notebook can hand the
        # same one to its own Run All: the kernel's folder is gone by then.
        changes["started_from"] = started_from
        agent_cells = [c for c in cells if c["source"] == "agent"]
        carried = vl.recipe_of(best) or vision["baseline"]
        if (recipe := vl.submitted(agent_cells)) is not None:
            changes["recipe"] = recipe
        changes["levers_moved"] = vl.moved_levers(agent_cells, carried)
        if not gate(agent_cells):
            changes["lever_unmeasured"] = True
    elif markers and not lever_executed(coding.cells, markers, starting_code):
        # The commissioned lever never ran successfully — the score is the carried
        # pipeline's, not the lever's, and the supervisor must not credit it.
        changes["lever_unmeasured"] = True
    if findings is not None and vision is None and not target_name.startswith("prompt"):
        ideas = [s.technique for s in findings.suggestions]
        if took := ideas_taken(ideas, decision.title, decision.brief):
            changes["ideas"] = took
        citations = cited(findings, took)
    else:
        citations = credited(findings, its_move(decision.brief), networks=vision is not None)
    candidate = Candidate(
        description=decision.title,
        changes=changes,
        rationale=decision.brief,
        # "researcher" only when the brief actually took up a suggestion. A
        # research pass that the supervisor read and ignored leaves the candidate
        # a plain proposer candidate, because claiming otherwise would put a
        # citation on work no paper informed.
        source="researcher" if citations else "proposer",
        citations=citations,
    )
    experiment = Experiment(
        candidate=candidate,
        target=target_name,
        hypothesis=decision.brief,
        status="completed" if coding.result.succeeded else "failed",
        iteration=iteration,
        result=coding.result,
        started_at=_now(),
        finished_at=_now(),
    )
    # link the result back to this experiment's id
    linked = coding.result.model_copy(update={"experiment_id": experiment.id})
    experiment = experiment.model_copy(update={"result": linked})
    return experiment, coding.predictions_sha256, coding.broke


__all__ = ["run_supervised"]
