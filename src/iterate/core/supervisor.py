"""The Supervisor — the strategist that briefs the coding agent across experiments.

It reads the full run history (what was tried, the components used, the scores),
COMPRESSES it into a short summary, and hands the coding agent a brief for the next
experiment: 1-2 lines of "what's been learned so far" plus a specific strategy to
try. Its model has no say in when the run ends: patience, the iteration cap, --until,
the budgets and the user decide that.

For now the Supervisor is a single LLM that does this via its own tool
(`plan_next`); the summarization work is a natural candidate to graduate into a
dedicated Summarizer agent later — the tool boundary is the future agent boundary.
The coding agent never sees raw history; it only sees the Supervisor's brief, which
is what keeps each experiment's context tight and lifts a weaker coder.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from iterate.core import codegen, ledger
from iterate.core import vision_levers as vl
from iterate.core.evals import REACHED, STAMP
from iterate.core.scoring import direction, equals, metric_guidance, threshold_free
from iterate.prompts import PROMPTS
from iterate.schemas.llm import Message, ToolSpec
from iterate.schemas.serving import money

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from iterate.core.memory import EarlierRun, RunRecord
    from iterate.core.serving import Wall
    from iterate.llm.base import LLMClient
    from iterate.schemas.experiment import Experiment, ExperimentResult


class SupervisorError(RuntimeError):
    """The supervisor failed to return a usable plan after retries."""

    # The findings a budget round gathered before the decide that failed, so the loop
    # keeps them for the next iteration.
    findings: Any = None


log = logging.getLogger(__name__)

_PROMPTS = PROMPTS["supervisor"]
_HISTORY_LIMIT = 12  # most recent experiments shown
# On an experiment the loop weighed on the records both it and the best so far got
# answers for: [its score, the best's], over those records.
COMPARED_ON_COMMON = "compared_on_common_records"


@dataclass(frozen=True)
class SupervisorDecision:
    """What to do next: run the experiment ``brief`` describes, or stop for a reason the
    harness names in ``stopped_because``."""

    # Only the harness sets it, and never from the model's reply: the model's plan_next
    # has no stop field, and a "stop" it sends anyway is not read.
    stop: bool
    title: str  # short label for the leaderboard
    brief: str  # the instruction handed to the coding agent (summary + strategy)
    # Asks are fields on the one structured emit, never tools the supervisor
    # drives. The harness runs the Researcher, or an unscored inspect session,
    # before the next decide(); neither records a score or spends patience.
    want_research: bool = False
    want_inspect: bool = False
    # Set by the harness, never read from the model's reply, and on every stop:
    # "over_budget" when the serving budget took every open entry off the line and no
    # model was asked, "stopped-by-user" when the user stopped the run while the loop
    # dealt with that empty line.
    stopped_because: str = ""
    # The earlier runs the model asked to read, by the ids the index shows. A reply that
    # names some is returned before any guard: the loop reads them and asks again.
    read_runs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.stop and not self.stopped_because:
            raise ValueError("a stop names the harness's reason in stopped_because")


def _build_tool(family: str = "tabular", *, read_runs: bool = False) -> ToolSpec:
    spec = _plan_tool(family)
    if read_runs:
        spec.parameters["properties"]["read_runs"] = {
            "type": "array",
            "items": {"type": "string"},
            "description": _PROMPTS["read_runs_field"],
        }
    return spec


def _plan_tool(family: str) -> ToolSpec:
    if family == "vision":
        tool = _PROMPTS["vision_tool"]
        fields = tool["fields"]
        return ToolSpec(
            name=tool["name"],
            description=tool["description"],
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": fields["title"]},
                    "brief": {"type": "string", "description": fields["brief"]},
                    "want_research": {"type": "boolean", "description": fields["want_research"]},
                },
                "required": ["brief"],
            },
        )
    tool = _PROMPTS["tool"]
    fields = tool["fields"]
    return ToolSpec(
        name=tool["name"],
        description=tool["description"],
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": fields["title"]},
                "brief": {"type": "string", "description": fields["brief"]},
                "want_research": {
                    "type": "boolean",
                    "description": fields["want_research"],
                },
                "want_inspect": {
                    "type": "boolean",
                    "description": fields["want_inspect"],
                },
            },
            "required": ["brief"],
        },
    )


PLAN_NEXT = _build_tool()


class Supervisor:
    """Briefs the coding agent for the next experiment from run history."""

    def __init__(
        self,
        client: LLMClient,
        *,
        metric: str,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        max_retries: int = 1,
        # Which ladder to walk. The tabular one is not the prompt one with words
        # swapped: on the first live prompt run it read a column of comment text as
        # a high-cardinality categorical and briefed one-hot encoding.
        family: str = "tabular",
        # Whether the target has more than two classes. A threshold lever is a
        # measured no-op there whatever the metric, which the metric alone cannot
        # tell us.
        multiclass: bool = False,
        # An image run's own facts. A number run cannot take a class-only lever such
        # as label smoothing, and a lever that changes the size needs the size it
        # would change and the width the images carry.
        task: str = "classification",
        image_size: int | None = None,
        image_width: int | None = None,
        # The class count, None for a number. A layer stack that ends in a final layer
        # as wide as this one is refused before it is briefed: fit() adds the final
        # layer itself, so the experiment would die on a RecipeError.
        outputs: int | None = None,
        # The serving budget as a wall, shared with the loop. On an image run every
        # entry on the ready line is priced before the brief and the ones over the
        # budget come off it; a brief naming one anyway is refused, and a line it
        # empties is a stop the loop acts on, with no model call. With no budget on
        # the wall the messages are the ones a run without a wall sends.
        wall: Wall | None = None,
    ) -> None:
        self._client = client
        self._metric = metric
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._family = family
        self._multiclass = multiclass
        self._task = task
        self._image_size = image_size
        self._image_width = image_width
        self._outputs = outputs
        self._wall = wall
        self._tool = _build_tool(family)

    def decide(
        self,
        *,
        data_summary: str,
        baseline: ExperimentResult,
        history: list[Experiment],
        carried_best: Experiment | None = None,
        user_guidance: str | None = None,
        standing_rules: Sequence[str] = (),
        research: str = "",
        inspection: str = "",
        known_findings: str = "",
        this_run: Sequence[Experiment] | None = None,
        earlier_runs: str = "",
        earlier_learnings: str = "",
    ) -> SupervisorDecision:
        """Plan the next experiment. ``carried_best`` is the loop's CURRENT best —
        the experiment whose code the coder will actually receive as its starting
        point — so the grounded "so far:" slot describes exactly that pipeline and
        never a cross-run best the coder does not hold.

        ``user_guidance`` (a one-shot steer the human typed mid-run) and
        ``standing_rules`` (instructions that hold for every remaining experiment)
        enter as ONE lean appended message; the guards below judge the decision
        AFTER the model has read them, so guidance can steer a brief but can never
        re-commission banked work. On an image run the steer is ALSO a recorded fact
        the lever ladder reads: it can add an entry, with its words as the reason, and
        every guard then runs on that entry like any other. A standing rule is not
        passed, because "never build from scratch" is a ban and reading it as a fact
        would open the lever it forbids.

        ``this_run`` is the experiments of THIS run alone, as the loop holds them; a lever
        is opened and closed on numbers this run actually produced.

        ``earlier_runs`` is the index of the runs this memory db holds from before this
        one, on their own data. While it is given the tool takes ``read_runs``, and a
        reply naming some is returned at once, unjudged, for the loop to read them and
        ask again with ``earlier_learnings``: their full records. Both are text for the
        model only; no guard, dead end or scoreboard reads an earlier run."""
        if baseline.metrics is None:
            raise SupervisorError("baseline has no metrics")
        vision = self._family == "vision"
        run_history = list(this_run) if this_run is not None else history
        wall = (
            self._wall
            if vision and self._wall is not None and self._wall.budget is not None
            else None
        )
        ready = (
            vl.ready(
                run_history,
                carried_best,
                task=self._task,
                direction=direction(self._metric),
                findings=known_findings or research,
                asks=user_guidance or "",
                median_width=self._image_width,
                default_size=self._image_size,
                outputs=self._outputs,
                ruled_out=wall.ruled_out() if wall is not None else (),
                per_model=wall is not None,
            )
            if vision
            else []
        )
        # The wall, before the brief: what each entry would train is priced, the entries
        # over the budget go under their own heading, and the line keeps its own order.
        # The incumbent is the recipe the best scored, own model included, the same one
        # the ladder sizes its entries from.
        incumbent = vl.recipe_of(carried_best)
        over: list[tuple[vl.Ready, float | None]] = []
        if wall is not None:
            ready, over = vl.split_by_budget(ready, incumbent, self._image_size, wall.price_recipe)
            floor = int(incumbent.get("image_size") or self._image_size or 64)
            for entry, usd in over:
                recipe = vl.entry_recipe(entry, incumbent, self._image_size)
                wall.record_refusal(
                    entry.move,
                    usd,
                    "off the line",
                    network=vl.recipe_network(recipe) if vl.at_its_floor(recipe, floor) else "",
                )
            # A model the findings name that the wall ruled out earlier is left off the line
            # by the ladder itself, so an empty line can be all refusals of an earlier brief.
            shut = {
                vl.model_name({"model": n}) for n in vl.models_named(known_findings or research)
            } & set(wall.ruled_out())
            if not ready and (over or shut):
                # Only the user moves the budget, and a model asked to brief off an empty
                # line briefs around the wall: the loop takes it from here.
                log.info(
                    "supervisor: the serving budget left nothing on the line (%d over it, "
                    "%d ruled out earlier)",
                    len(over),
                    len(shut),
                )
                return SupervisorDecision(
                    stop=True,
                    title="over the serving budget",
                    brief="",
                    stopped_because="over_budget",
                )
        ready_line = vl.ready_line(ready) if vision else ""
        messages = _build_messages(
            data_summary=data_summary,
            metric=self._metric,
            direction=direction(self._metric),
            score=baseline.metrics.primary_value,
            history=history,
            family=self._family,
            ready_line=ready_line,
            run_history=run_history,
            budget_block=self._over_budget_block(over),
        )
        guidance = _guidance_message(user_guidance, standing_rules)
        if guidance is not None:
            messages.append(Message(role="user", content=guidance))
        if research.strip():
            # One lean block, capped like guidance is. Findings are already one line
            # per suggestion; the cap is the backstop that keeps a research pass from
            # becoming the dense-context failure the EDA ledger was.
            messages.append(
                Message(
                    role="user",
                    content=_PROMPTS["research_prefix"]
                    + _word_cut(research.strip(), _RESEARCH_CHARS),
                )
            )
        if inspection.strip():
            messages.append(
                Message(
                    role="user",
                    content=_PROMPTS["inspection_prefix"]
                    + _word_cut(inspection.strip(), _INSPECTION_CHARS),
                )
            )
        for prefix, block in (
            ("earlier_runs_prefix", earlier_runs),
            ("earlier_learnings_prefix", earlier_learnings),
        ):
            if block.strip():
                messages.append(
                    Message(role="user", content=_PROMPTS[prefix] + "\n" + block.strip())
                )
        offers_reads = bool(earlier_runs.strip())
        tool = _build_tool(self._family, read_runs=True) if offers_reads else self._tool
        detail = ""
        dead_lever_nudged = False
        rebrief_nudged = False
        dup_class_nudged = False
        banked_nudged = False
        lost_nudged = False
        lint_nudged = False
        vision_nudged = False
        for attempt in range(self._max_retries + 1):
            last_attempt = attempt == self._max_retries
            try:
                response = self._client.chat(
                    messages,
                    tools=[tool],
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
            except Exception as exc:  # the backend is an I/O boundary; never fatal here
                # A backend reject (e.g. groq's tool_use_failed when a weak model emits a
                # boolean as the string "false") must NOT crash the whole run: nudge a
                # well-formed retry, and if it never lands, fall through to a graceful
                # SupervisorError that the agent loop records as a proposer failure.
                detail = f"backend error: {type(exc).__name__}: {exc}"
                messages.append(Message(role="user", content=_PROMPTS["tool_error_nudge"]))
                continue
            call = next((c for c in response.tool_calls if c.name == PLAN_NEXT.name), None)
            if call is not None:
                decision = _to_decision(call.arguments, read_runs=offers_reads)
                if decision.read_runs:
                    return decision
                if not history and not vision:
                    return decision  # experiment 1 has no so-far slot to ground
                # Guards, in order. One corrective retry per violation; a second
                # violation, or a spent budget, gets a deterministic fallback brief
                # from an untried lever class rather than the violation.
                violation: tuple[str, str, bool] | None = None  # (log reason, nudge, seen)
                prompt_run = self._family.startswith("prompt")
                if prompt_run:
                    dead_reason = _prompt_dead_lever_reason(
                        decision.brief,
                        run_history,
                        carried_best,
                        baseline_score=baseline.metrics.primary_value,
                        metric=self._metric,
                    )
                else:
                    dead_reason = (
                        None
                        if vision
                        else dead_lever_reason(
                            decision.brief, self._metric, multiclass=self._multiclass
                        )
                    )
                if vision:
                    violation = _vision_violation(
                        decision,
                        run_history,
                        carried_best,
                        ready,
                        task=self._task,
                        metric=self._metric,
                        seen=vision_nudged,
                        ready_text=ready_line,
                        wall=self._wall,
                        incumbent=incumbent,
                        default_size=self._image_size,
                    )
                    vision_nudged = vision_nudged or violation is not None
                elif dead_reason and prompt_run:
                    violation = (
                        f"dead lever this run: {dead_reason}",
                        _PROMPTS["prompt_dead_lever_nudge"].format(reason=dead_reason),
                        dead_lever_nudged,
                    )
                    dead_lever_nudged = True
                elif dead_reason:
                    violation = (
                        f"dead lever for this metric — {dead_reason}",
                        _PROMPTS["dead_lever_nudge"].format(reason=dead_reason),
                        dead_lever_nudged,
                    )
                    dead_lever_nudged = True
                elif _is_baseline_rebrief(decision.title, decision.brief):
                    violation = (
                        f"baseline re-brief ({decision.title!r})",
                        _PROMPTS[
                            "prompt_baseline_rebrief_nudge"
                            if self._family == "prompt"
                            else "baseline_rebrief_nudge"
                        ],
                        rebrief_nudged,
                    )
                    rebrief_nudged = True
                elif _rebriefs_a_just_duplicated_class(decision.brief, history):
                    violation = (
                        f"re-brief of the just-duplicated class ({decision.title!r})",
                        _PROMPTS["duplicate_class_rebrief_nudge"],
                        dup_class_nudged,
                    )
                    dup_class_nudged = True
                elif banked_reason := _recommissions_banked_work(decision.brief, carried_best):
                    violation = (
                        f"banked-work re-brief — {banked_reason}",
                        _PROMPTS["banked_rebrief_nudge"].format(reason=banked_reason),
                        banked_nudged,
                    )
                    banked_nudged = True
                elif not self._family.startswith("prompt") and (
                    lost_reason := _recommissions_a_measured_lost_technique(
                        decision.brief, history, carried_best
                    )
                ):
                    violation = (
                        f"measured-lost re-brief — {lost_reason}",
                        _PROMPTS["banked_rebrief_nudge"].format(reason=lost_reason),
                        lost_nudged,
                    )
                    lost_nudged = True
                elif lint_reason := _move_lint(
                    decision.brief,
                    baseline_score=baseline.metrics.primary_value,
                    carried=carried_best,
                ):
                    violation = (
                        f"ill-formed move — {lint_reason}",
                        _PROMPTS["move_lint_nudge"].format(reason=lint_reason),
                        lint_nudged,
                    )
                    lint_nudged = True
                wants_research = decision.want_research
                if violation is not None:
                    if seen_or_last := (violation[2] or last_attempt):
                        if vision:
                            fallback = vl.fallback_move(ready)
                        elif self._family == "prompt" or (prompt_run and dead_reason):
                            fallback = _prompt_fallback_move(history)
                        else:
                            fallback = _fallback_move(history, self._metric)
                    else:
                        fallback = None
                    reason, nudge, _ = violation
                    if fallback is not None:
                        title, move = fallback
                        log.info(
                            "supervisor: %s persisted; falling back to an untried lever (%s)",
                            reason,
                            title,
                        )
                        decision = SupervisorDecision(stop=False, title=title, brief=move)
                    elif not seen_or_last:
                        log.info("supervisor: rejected a %s", reason)
                        messages.append(Message(role="user", content=nudge))
                        continue
                    elif vision and reason.startswith("brief over the serving budget:"):
                        # Nothing affordable is on the line to fall back to, and the wall
                        # never lets an over-budget brief through: the attempts run out
                        # into a proposer failure, and patience decides the run.
                        detail = f"over-budget brief refused: {reason}"
                        log.info("supervisor: %s persisted; %s", reason, detail)
                        messages.append(Message(role="user", content=nudge))
                        continue
                    elif (
                        vision
                        and self._wall is not None
                        and self._wall.budget is not None
                        and vl.lever_class(decision.brief) == "own-model"
                    ):
                        # Under a budget an own model with no loadable name has no price,
                        # and the research path below would train it anyway.
                        detail = f"own-model brief with no price refused: {reason}"
                        log.info("supervisor: %s persisted; %s", reason, detail)
                        messages.append(Message(role="user", content=nudge))
                        continue
                    elif vision and (refused := _layer_stack_refused(decision.brief, ready)):
                        # The layer classes are the two that train an arbitrary network,
                        # so a persisted layer brief is never accepted: the attempts run
                        # out into a proposer failure and the next iteration researches.
                        detail = f"layer brief refused: {refused}"
                        log.info("supervisor: %s persisted; %s", reason, detail)
                        messages.append(Message(role="user", content=nudge))
                        continue
                    elif vision:
                        # Nothing this run's numbers open, and the model will not brief
                        # inside the guards: accepting its retry would switch the
                        # evidence gate off for the rest of the run, so ask for papers.
                        log.info(
                            "supervisor: %s persisted with no lever ready; researching", reason
                        )
                        wants_research = True
                    # else: no untried class remains — accept the model's brief.
                return SupervisorDecision(
                    stop=False,
                    title=decision.title,
                    brief=_grounded_brief(
                        decision.brief,
                        metric=self._metric,
                        baseline_score=baseline.metrics.primary_value,
                        carried=carried_best,
                        dead_ends="" if vision else _dead_ends(history, carried_best),
                        family=self._family,
                    ),
                    # Tabular and prompt runs keep reading the asks from a first decision
                    # only, as they did before images arrived.
                    want_research=wants_research if vision else False,
                )
            detail = "model replied without calling plan_next"
            messages.append(Message(role="user", content=_PROMPTS["retry_nudge"]))
        raise SupervisorError(f"no plan after {self._max_retries + 1} attempt(s): {detail}")

    def _over_budget_block(self, over: Sequence[tuple[vl.Ready, float | None]]) -> str:
        """The heading under the ready line: each entry the budget shut, with its price or
        "not priced", and the one sentence on what the budget is and is not. Empty when
        nothing is over it, so a run without a wall sends the bytes it sent before the
        wall existed."""
        if not over or self._wall is None or self._wall.budget is None:
            return ""
        entries = "; ".join(f"{r.lever}: {r.move} ({_monthly(usd)})" for r, usd in over)
        block = str(
            _PROMPTS["over_budget_block"].format(
                budget=money(self._wall.budget),
                rate=f"{self._wall.requests_per_hour:,}",
                entries=entries,
            )
        )
        if any(usd is None for _, usd in over):
            block += " " + str(_PROMPTS["over_budget_unpriced_note"])
        return block

    def route_message(self, text: str, *, live_session: bool, evals: bool = False) -> str:
        """Classify ONE line the human typed mid-run: ``question`` | ``steer_now``
        | ``steer_later`` | ``rule``, and ``evals`` where the run holds its tries to bars.
        The harness executes the routing; this only
        labels intent. Never raises — the safest default is a steer for the work
        in front of us (plus next-brief visibility, applied by the caller)."""
        kinds = (*_ROUTE_KINDS, "evals") if evals else _ROUTE_KINDS
        fifth = "\n" + _PROMPTS["route_evals"] if evals else ""
        nudge = _PROMPTS["route_retry_nudge"].format(
            kinds=f"{', '.join(kinds[:-1])}, or {kinds[-1]}"
        )
        situation = (
            "An experiment session is RUNNING right now."
            if live_session
            else "The loop is BETWEEN experiments right now."
        )
        messages = [
            Message(role="system", content=_PROMPTS["route_system"].format(evals=fifth)),
            # Concatenation, not str.format — the user's text may contain braces.
            Message(role="user", content=situation + "\n\nThe message:\n" + text.strip()),
        ]
        for _ in range(2):
            try:
                response = self._client.chat(
                    messages,
                    tools=[_build_route_tool(kinds)],
                    temperature=0.0,
                    max_tokens=256,
                )
            except Exception as exc:  # never let a chat line hurt the run
                log.warning("supervisor: route_message backend error: %s", exc)
                return "steer_now"
            call = next((c for c in response.tool_calls if c.name == ROUTE_MESSAGE.name), None)
            if call is not None:
                kind = str(call.arguments.get("kind") or "").strip().lower()
                if kind in kinds:
                    return kind
            messages.append(Message(role="user", content=nudge))
        log.info("supervisor: route_message unusable after retry; defaulting to a steer")
        return "steer_now"

    def answer(
        self,
        question: str,
        *,
        history: list[Experiment],
        baseline: ExperimentResult,
        data_summary: str = "",
        live_session: str | None = None,
    ) -> str:
        """Answer a user question from the recorded run: the dataset profile,
        the code-composed experiment index, the RUNNING session's cells so far
        (an in-flight experiment is not in Memory yet, and questions asked
        mid-run are usually about the work on screen), plus at most two
        ``read_notebook`` fetches (backed by Memory's stored cells and digests —
        the agent never re-parses .ipynb files). Degrades to a plain
        could-not-answer, never raises, and none of this context ever enters
        ``plan_next``."""
        base = (
            f"{baseline.metrics.primary_value:.4f}" if baseline.metrics is not None else "unknown"
        )
        parts = [
            "Question from the human watching the run:\n" + question.strip(),
            f"Baseline ({self._metric}, our own eval): {base}",
        ]
        if data_summary.strip():
            parts.append("Dataset profile (established facts):\n" + data_summary.strip())
        parts.append(
            "Experiment index (finished experiments):\n" + _experiment_index(history, baseline)
        )
        if live_session:
            parts.append(
                "Experiment RUNNING RIGHT NOW (unfinished, not in the index — its cells so far):\n"
                + live_session
            )
        messages = [
            Message(role="system", content=_PROMPTS["qa_system"].format(metric=self._metric)),
            Message(role="user", content="\n\n".join(parts)),
        ]
        reads = 0
        for _ in range(4):
            try:
                response = self._client.chat(
                    messages,
                    tools=[READ_NOTEBOOK],
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
            except Exception as exc:
                log.warning("supervisor: answer backend error: %s", exc)
                return f"(could not answer: backend error: {type(exc).__name__})"
            call = next((c for c in response.tool_calls if c.name == READ_NOTEBOOK.name), None)
            if call is not None and reads < 2:
                reads += 1
                messages.append(Message(role="assistant", tool_calls=[call]))
                messages.append(
                    Message(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content=_render_experiment(history, call.arguments.get("iteration")),
                    )
                )
                continue
            if response.content and response.content.strip():
                return response.content.strip()
            if call is not None:  # tool budget spent but the model keeps reading
                messages.append(Message(role="assistant", tool_calls=[call]))
                messages.append(
                    Message(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content="(tool budget spent — answer now in plain text)",
                    )
                )
            else:
                messages.append(Message(role="user", content=_PROMPTS["qa_answer_nudge"]))
        return "(no answer — the model did not produce one)"


_ROUTE_KINDS = ("question", "steer_now", "steer_later", "rule")
# The controller clips each note to 200 chars and each rule to 90 BEFORE they
# arrive here; these ceilings only bound the joined lines (3 notes / 3 rules)
# so what the user was acked is exactly what the model sees — never a re-cut.
_GUIDANCE_CHARS = 620
_RULE_CHARS = 90
# Research findings are one line per suggestion (max 3), so this caps a pass at
# roughly the size of a standing-rules block rather than a page of prose.
_RESEARCH_CHARS = 420
_INSPECTION_CHARS = 700  # facts are terser than prose, and this is the point of the step
_RULES_SHOWN = 3


def _build_route_tool(kinds: Sequence[str]) -> ToolSpec:
    tool = _PROMPTS["route_tool"]
    kind = tool["fields"]["kind"].format(kinds=" | ".join(kinds))
    return ToolSpec(
        name=tool["name"],
        description=tool["description"],
        parameters={
            "type": "object",
            "properties": {"kind": {"type": "string", "description": kind}},
            "required": ["kind"],
        },
    )


def _build_qa_tool() -> ToolSpec:
    tool = _PROMPTS["qa_tool"]
    return ToolSpec(
        name=tool["name"],
        description=tool["description"],
        parameters={
            "type": "object",
            "properties": {
                "iteration": {"type": "integer", "description": tool["fields"]["iteration"]}
            },
            "required": ["iteration"],
        },
    )


ROUTE_MESSAGE = _build_route_tool(_ROUTE_KINDS)
READ_NOTEBOOK = _build_qa_tool()


def _guidance_message(guidance: str | None, rules: Sequence[str]) -> str | None:
    """The human's steer + standing rules as ONE lean appended message. Built by
    concatenation (user text may contain braces) and hard-capped — dense added
    context is what regressed the weak model in the EDA-ledger incident."""
    parts: list[str] = []
    if guidance and guidance.strip():
        parts.append(_PROMPTS["guidance_prefix"] + _word_cut(guidance.strip(), _GUIDANCE_CHARS))
    kept = [r.strip() for r in rules if r.strip()][-_RULES_SHOWN:]
    if kept:
        parts.append(_PROMPTS["rules_prefix"] + "; ".join(_word_cut(r, _RULE_CHARS) for r in kept))
    return "\n".join(parts) or None


_QA_CELL_CODE_CHARS = 700
_QA_CELL_OUTPUT_CHARS = 300
_QA_RENDER_CHARS = 5000


def _thrown_out(exp: Experiment, *, earlier: bool = False) -> str:
    """The mark of a try that broke a bar, or "". A score the Critic rejected is no real one,
    so it gets none. ``earlier``: a try of an earlier run, whose bars this run may not have."""
    changes = exp.candidate.changes
    if (broke := changes.get(STAMP)) is None or changes.get("critic_rejected"):
        return ""
    lost = "it could not win in that run" if earlier else "never the winner"
    return f" [thrown out, it {broke}: a real score, but {lost}]"


def _rejected(exp: Experiment) -> str:
    """The mark of a score the Critic rejected, or ""."""
    if not (reason := exp.candidate.changes.get("critic_rejected")):
        return ""
    return f" [REJECTED, {reason} — this number is not a result]"


def _too_dear(exp: Experiment) -> str:
    """The mark of a real score the user cannot afford to serve, or "". Worded for the run that
    recorded it and for a later run reading it back from memory."""
    if not (over := exp.candidate.changes.get("over_budget")):
        return ""
    return (
        f" [over the serving budget at ${float(over):,.0f} a month: a real "
        "score, but never the winner]"
    )


def _experiment_index(history: list[Experiment], baseline: ExperimentResult | None = None) -> str:
    """One line per recorded experiment — code-composed, so the Q&A turn starts
    from facts (real scores, real flags), not recall."""
    if not history:
        return "(no experiments recorded yet)"
    lines, best = [], best_of_run(history, baseline)
    for exp in history:
        score = _holdout_score(exp)
        shown = f"{score:.4f}" if score is not None else "FAILED"
        flags = []
        if exp.candidate.changes.get("duplicate_submission"):
            flags.append("duplicate submission")
        if exp.candidate.changes.get("lever_unmeasured"):
            flags.append("lever unmeasured")
        if exp is best:
            flags.append("the best so far")
        note = f" ({', '.join(flags)})" if flags else ""
        note += (_rejected(exp) or _too_dear(exp)) + _thrown_out(exp)
        if reached := exp.candidate.changes.get(REACHED):
            lost = any(map(exp.candidate.changes.get, ("critic_rejected", "over_budget", STAMP)))
            wins = "" if lost else ", so it beats the baseline whatever it scores"
            note += f" [it {reached}{wins}]"
        lines.append(f"iter {exp.iteration}: {exp.candidate.description!r} -> {shown}{note}")
    if best is None:
        lines.append("None of them is kept as better than the baseline so far.")
    return "\n".join(lines)


def render_live_cells(cells: Sequence[object]) -> str:
    """The in-flight session's cells as capped Q&A text (duck-typed: the coder's
    ``Cell`` objects, shared live by reference through the controller). Newest
    cells survive truncation — a mid-run question is about the recent work."""
    parts: list[str] = []
    for i, cell in enumerate(cells, start=1):
        code = str(getattr(cell, "code", ""))[:_QA_CELL_CODE_CHARS]
        parts.append(f"--- cell {i} ({getattr(cell, 'source', 'agent')}) ---\n{code}")
        error = getattr(cell, "error", None)
        stdout = str(getattr(cell, "stdout", "") or "").strip()
        if error:
            parts.append(f"ERROR: {str(error)[:_QA_CELL_OUTPUT_CHARS]}")
        elif stdout:
            parts.append(f"output: {stdout[-_QA_CELL_OUTPUT_CHARS:]}")
    rendered = "\n".join(parts)
    if len(rendered) > _QA_RENDER_CHARS:
        rendered = "...(older cells truncated)\n" + rendered[-_QA_RENDER_CHARS:]
    return rendered


def _render_experiment(history: list[Experiment], iteration: object) -> str:
    """One experiment's notebook record (cells + digest) as capped text — the
    ``read_notebook`` tool's result, served from Memory's stored cells."""
    try:
        n = int(iteration)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return "error: read_notebook needs an integer 'iteration' from the index"
    # Newest first: if a caller ever hands cross-run history, the current run's
    # iteration N must win over an older run's (iteration numbers restart at 1).
    exp = next((e for e in reversed(history) if e.iteration == n), None)
    if exp is None:
        return f"error: no experiment with iteration {n}; pick one from the index"
    parts = [
        f"iteration {n}: {exp.candidate.description}",
        f"brief: {exp.hypothesis or '(none)'}",
    ]
    if exp.digest is not None:
        d = exp.digest
        parts.append(
            "digest: helped="
            + ("; ".join(d.what_helped) or "-")
            + " | hurt="
            + ("; ".join(d.what_hurt) or "-")
            + " | takeaway="
            + (d.takeaway or "-")
        )
    cells = exp.candidate.changes.get("cells")
    if isinstance(cells, list):
        for i, cell in enumerate(cells, start=1):
            if not isinstance(cell, dict):
                continue
            code = str(cell.get("code") or "")[:_QA_CELL_CODE_CHARS]
            parts.append(f"--- cell {i} ({cell.get('source')}) ---\n{code}")
            error = cell.get("error")
            stdout = str(cell.get("stdout") or "").strip()
            if error:
                parts.append(f"ERROR: {str(error)[:_QA_CELL_OUTPUT_CHARS]}")
            elif stdout:
                parts.append(f"output: {stdout[-_QA_CELL_OUTPUT_CHARS:]}")
    rendered = "\n".join(parts)
    if len(rendered) > _QA_RENDER_CHARS:
        rendered = rendered[:_QA_RENDER_CHARS] + "\n...(truncated)"
    return rendered


_NEXT_SLOT = re.compile(r"\bnext\s*:", re.IGNORECASE)
# A leading so-far-style claim (through its first sentence end), for stripping when
# the model wrote no "next:" marker — the hallucination-prone part must not survive.
_SO_FAR_CLAIM = re.compile(r"(?is)^\s*so\s*far\s*:.*?(?:\.\s+|\n+|$)")
# The APPLIED decision threshold: a proba comparison against a literal or a
# variable, resolved from the final submit path only. The old any-line literal scan
# extracted a sweep value (0.4) instead of the banked threshold (0.2802) in a live
# run, and the corrupted fact poisoned every subsequent brief.
_THRESHOLD_LITERAL = re.compile(r">=?\s*(0?\.\d+)")
_THRESHOLD_VARIABLE = re.compile(r">=?\s*([A-Za-z_]\w*)")


def _grounded_brief(
    llm_brief: str,
    *,
    metric: str,
    baseline_score: float,
    carried: Experiment | None,
    dead_ends: str = "",
    family: str = "tabular",
) -> str:
    """The brief with its "so far:" slot composed by CODE from the loop's real state.

    Live runs showed the supervisor hallucinating the so-far facts — scores that
    never happened on the holdout, techniques absent from the carried code — which
    steered the coder against a false model of the run. So the facts come from the
    record, and the LLM contributes only the "next:" move. Anything it wrote before
    "next:" is discarded; if it wrote no marker at all, a leading so-far-style claim
    is stripped before the rest is wrapped as the move. ``dead_ends`` (one compact
    code-composed sentence) trails the brief so the CODER inherits which ideas
    already failed — without it, sessions re-probed the same pet feature in 8 of 10
    notebooks."""
    match = _NEXT_SLOT.search(llm_brief)
    if match:
        move = llm_brief[match.start() :].strip()
    else:
        cleaned = _SO_FAR_CLAIM.sub("", llm_brief, count=1).strip()
        move = f"next: {cleaned or llm_brief.strip()}"
    tail = f" {dead_ends}" if dead_ends else ""
    slot = (
        _vision_so_far(metric, baseline_score, carried)
        if family == "vision"
        else _so_far(metric, baseline_score, carried)
    )
    return f"{slot} {move}{tail}"


def _vision_so_far(metric: str, baseline_score: float, carried: Experiment | None) -> str:
    """The recipe the coder's session starts from, in words. An image session rebuilds
    nothing: fit() already holds the carried best, so the slot names it instead of
    describing code."""
    if carried is None or carried.result is None or carried.result.metrics is None:
        return (
            f"so far: baseline {equals(metric, baseline_score)}, a small CNN trained from zero, "
            "is the bar to beat; no carried best yet."
        )
    recipe = vl.describe(vl.recipe_of(carried))
    note = f" (recipe: {recipe})" if recipe else ""
    return (
        f"so far: best {equals(metric, carried.result.metrics.primary_value)} via "
        f"'{_word_cut(carried.candidate.description.strip(), 60)}'{note}."
    )


def _layer_stack_refused(brief: str, ready: Sequence[vl.Ready]) -> str:
    """Why a layer brief may not run: the two layer classes train whatever network the
    move names, so the stack has to be one an entry on the line opened. A class with no
    entry, and an entry that carries no stack, are both "nothing to copy" — the guard
    stays on, or the run trains a network no fact and no ask chose."""
    lever = vl.lever_class(brief)
    if lever is None or lever not in vl.LAYER_LEVERS:
        return ""
    opens = sorted({r.stack for r in ready if r.lever == lever and r.stack})
    if not opens:
        return f"no fact on the line names a stack for {lever}"
    stack = vl.proposed_value(lever, vl.change_clause(brief))
    if stack not in opens:
        return (
            f"the {lever} move trains {stack}, and the line opens "
            f"{' or '.join(opens)}; copy one of them exactly"
        )
    return ""


def _monthly(usd: float | None) -> str:
    return "not priced" if usd is None else f"${usd:,.0f} a month"


def _vision_violation(
    decision: SupervisorDecision,
    history: Sequence[Experiment],
    carried: Experiment | None,
    ready: Sequence[vl.Ready],
    *,
    task: str,
    metric: str,
    seen: bool,
    ready_text: str | None = None,
    wall: Wall | None = None,
    incumbent: Mapping[str, Any] | None = None,
    default_size: int | None = None,
) -> tuple[str, str, bool] | None:
    """The image guards, in order. Every one but "not ready" runs whether or not a lever
    is open: with nothing ready, an unguarded retry is what turns the gate off. The price
    gate runs before "not ready", because an entry the budget took off the line was
    opened by this run's numbers, and the nudge has to say which wall it hit."""
    named = vl.classes_named(decision.brief)
    if ready_text is None:
        ready_text = vl.ready_line(ready)
    if len(named) >= 2:
        reason = f"the move names two lever classes ({' and '.join(named[:2])}); brief exactly ONE"
        return (
            f"ill-formed move — {reason}",
            _PROMPTS["move_lint_nudge"].format(reason=reason),
            seen,
        )
    if not named:
        return (
            f"no lever class ({decision.title!r})",
            _PROMPTS["vision_no_class_nudge"].format(ready=ready_text),
            seen,
        )
    lever = named[0]
    if no_value := vl.missing_value(decision.brief):
        return (
            f"no value — {no_value}",
            _PROMPTS["vision_no_value_nudge"].format(reason=no_value, ready=ready_text),
            seen,
        )
    if (
        task == "regression"
        and lever == "regularisation"
        and "smooth" in _move_text(decision.brief)
    ):
        return (
            "dead lever — label smoothing on a number",
            _PROMPTS["vision_dead_lever_nudge"].format(ready=ready_text),
            seen,
        )
    if wall is not None and wall.budget is not None:
        recipe = vl.brief_recipe(decision.brief, incumbent or {}, default_size)
        priced = wall.price_recipe(recipe)
        usd = priced.usd_per_month
        # Under a budget an own model with no price is not affordable by default: a name
        # outside timm's table can cost many times the budget to serve.
        unsized = usd is None and lever == "own-model"
        if unsized or (usd is not None and not priced.fits):
            change = vl.change_clause(decision.brief)
            floor = int((incumbent or {}).get("image_size") or default_size or 64)
            network = vl.recipe_network(recipe) if vl.at_its_floor(recipe, floor) else ""
            if usd is None:
                reason = (
                    f"the serving cost of {network or change} cannot be priced, and under the "
                    f"{money(wall.budget)} a month serving budget an own model with no price "
                    "is off the line"
                )
            else:
                reason = (
                    f"{change} costs about ${usd:,.0f} a month to serve at "
                    f"{wall.requests_per_hour:,} requests an hour, above the "
                    f"{money(wall.budget)} a month serving budget"
                )
            wall.record_refusal(change, usd, "brief refused", network=network)
            # The model may brief any entry left on the line, an invented one included;
            # only the harness's own fallback skips those.
            nudge = (
                _PROMPTS["vision_over_budget_nudge"].format(
                    reason=reason, first=vl.entry_text(ready[0]), ready=ready_text
                )
                if ready
                else _PROMPTS["vision_over_budget_empty_line_nudge"].format(
                    reason=reason, ready=ready_text
                )
            )
            return (f"brief over the serving budget: {reason}", nudge, seen)
    entries = [r for r in ready if r.lever == lever]
    # A layer class is refused even when nothing is ready at all: any stack passes every
    # other guard, so with an empty line the run would train a network nothing opened.
    if not entries and (ready or lever in vl.LAYER_LEVERS):
        return (
            f"lever not ready — {lever}",
            _PROMPTS["vision_not_ready_nudge"].format(lever=lever, ready=ready_text),
            seen,
        )
    if wrong_stack := _layer_stack_refused(decision.brief, ready):
        return (
            f"stack not the entry's — {lever}",
            _PROMPTS["vision_no_value_nudge"].format(reason=wrong_stack, ready=ready_text),
            seen,
        )
    if spent := vl.banked(decision.brief, carried) or vl.measured_lost(
        decision.brief, history, carried, direction(metric)
    ):
        return (
            f"banked-work re-brief — {spent}",
            _PROMPTS["banked_rebrief_nudge"].format(reason=spent),
            seen,
        )
    return None


def _so_far(metric: str, baseline_score: float, carried: Experiment | None) -> str:
    """One compact factual sentence about the pipeline the coder actually inherits.

    Grounded on the loop's carried best — the same experiment whose code becomes the
    coder's BEST APPROACH block — never on a cross-run or worse-than-baseline score,
    so the brief and the starting code can never contradict each other. Kept lean on
    purpose: an earlier, denser status line regressed the weak local model."""
    if carried is None or carried.result is None or carried.result.metrics is None:
        return (
            f"so far: baseline {equals(metric, baseline_score)} is the bar to beat; "
            "no carried best yet."
        )
    code = carried.candidate.changes.get("code")
    parts: list[str] = []
    if isinstance(code, str):
        config = _carried_config(code)
        used = [c for c in _submit_components(code) if not config or c not in config][:3]
        if used:
            parts.append("used: " + ", ".join(used))
        if config:
            # The EXACT banked config — without it the supervisor re-briefed levers
            # already embodied in the best (class_weight already set, a grid already
            # searched, a threshold already banked): 4 of 5 residual duplicates.
            parts.append("final model: " + config)
        threshold = _carried_threshold(code)
        if threshold:
            parts.append(f"decision threshold {threshold} already applied")
        grid = _searched_grid(code)
        if grid:
            parts.append(f"already grid-searched: {grid}")
    note = f" ({'; '.join(parts)})" if parts else ""
    return (
        f"so far: best {equals(metric, carried.result.metrics.primary_value)} via "
        f"'{_word_cut(carried.candidate.description.strip(), 60)}'{note}."
    )


_FINAL_ESTIMATOR = re.compile(r"([A-Z]\w*(?:Classifier|Regressor))\s*\(([^()]*)\)")
_GRID_LITERAL = re.compile(r"param_grid\s*=\s*\{([^}]*)\}", re.DOTALL)


_PREDICT_VAR = re.compile(r"(\w+)\s*\.\s*predict(?:_proba)?\s*\(")


def _carried_config(code: str) -> str | None:
    """The banked configuration the next brief must not re-search: the estimator
    that actually produced the final submission, with its explicit arguments.

    Resolved from the submit path, not the last constructor in the text — a live
    run's last-match extraction picked a probe's plain constructor while the banked
    model had class_weight='balanced', and the corrupted fact let the brief
    re-commission the already-applied lever (the coder even noted 'already using
    class_weight=balanced' and executed anyway). Method: find the model variable in
    the LAST predict call, take that variable's last constructor assignment; fall
    back to the last constructor when the variable cannot be resolved."""
    matches = list(_FINAL_ESTIMATOR.finditer(code))
    if not matches:
        return None
    chosen = matches[-1]
    predict_vars = _PREDICT_VAR.findall(code)
    if predict_vars:
        var = predict_vars[-1]
        assign = re.compile(rf"^\s*{re.escape(var)}\s*=")
        for match in reversed(matches):
            line_start = code.rfind("\n", 0, match.start()) + 1
            if assign.match(code[line_start : match.start()]):
                chosen = match
                break
    name, args = chosen.group(1), re.sub(r"\s+", " ", chosen.group(2).strip())
    if len(args) > 90:
        args = _word_cut(args, 90)
    return f"{name}({args})"


def _searched_grid(code: str) -> str | None:
    """The hyperparameter names of a grid already searched in the carried code, so
    the supervisor does not brief the same search again (observed: the exact
    lr x depth grid re-run twice)."""
    match = _GRID_LITERAL.search(code)
    if not match:
        return None
    keys = re.findall(r"['\"](\w+)['\"]\s*:", match.group(1))
    return "/".join(keys[:4]) if keys else None


def _word_cut(text: str, limit: int) -> str:
    """Truncate at a word boundary — mid-word chops shipped visibly broken lines
    into the deliverables' Hypothesis cells. An unbalanced open parenthesis is
    dropped whole (a clipped mid-parenthetical shipped in three briefs)."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    if cut.count("(") > cut.count(")") and "(" in cut:
        cut = cut[: cut.rfind("(")].rstrip()
    return cut


_DEAD_ENDS_LIMIT = 3
_DEAD_END_ITEM_CHARS = 90
# Generic ML-report words that carry no identity — kept out of the grouping key so
# "PowerTransformer application: no change" and "PowerTransformer on numerics: hurt"
# read as the SAME dead idea.
_DEAD_END_STOPWORDS = frozenset(
    [
        "score",
        "feature",
        "features",
        "improvement",
        "change",
        "model",
        "added",
        "adding",
        "caused",
        "likely",
        "without",
        "measurable",
        "decreased",
        "lowered",
        "applied",
        "application",
        "threshold",
    ]
)
_DEAD_END_TOKEN = re.compile(r"[a-z_]{5,}")


def _idea_tokens(text: str) -> frozenset[str]:
    # split camelCase and snake_case into atomic words, so "tenure_monthly
    # interaction" groups with "Interaction feature (tenure * MonthlyCharges)"
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text).replace("_", " ").lower()
    return frozenset(t for t in _DEAD_END_TOKEN.findall(spaced) if t not in _DEAD_END_STOPWORDS)


# Phrasings that claim an API or parameter DOES NOT EXIST — when the run's own
# executed code used that parameter successfully, the claim is a hallucination and
# must not enter the dead-ends channel (live: "HGB lacks class_weight" banked while
# the prior session printed a successful class_weight fit).
_FALSE_API_CLAIM = (
    "lacks",
    "does not have",
    "doesn't have",
    "no such",
    "not supported",
    "does not accept",
    "doesn't accept",
    "does not support",
    "doesn't support",
)


def _holdout_score(exp: Experiment) -> float | None:
    if exp.result is None or not exp.result.succeeded or exp.result.metrics is None:
        return None
    return exp.result.metrics.primary_value


def _best_holdout(
    history: list[Experiment], best: Experiment | None = None
) -> tuple[float, str] | None:
    """(best holdout score, direction) across the run, or None if nothing scored. The
    loop's own best when it is given: a prompt pass that left records out has a score
    over fewer records, which the loop weighed on the records both got answers for. A try
    that broke a bar is no best to weigh another by."""
    if best is not None and (score := _holdout_score(best)) is not None:
        assert best.result is not None
        assert best.result.metrics is not None
        return score, best.result.metrics.direction
    kept = [e for e in history if STAMP not in e.candidate.changes]
    scores = [s for s in map(_holdout_score, kept) if s is not None]
    if not scores:
        return None
    metrics = next(
        e.result.metrics for e in history if e.result is not None and e.result.metrics is not None
    )
    assert metrics is not None
    if metrics.direction == "minimize":
        return min(scores), "minimize"
    return max(scores), "maximize"


def _executed_ok_corpus(history: list[Experiment]) -> str:
    """All successfully executed agent-cell code across the run, lowercased."""
    parts: list[str] = []
    for exp in history:
        cells = exp.candidate.changes.get("cells")
        if not isinstance(cells, list):
            continue
        parts.extend(
            str(cell.get("code") or "")
            for cell in cells
            if isinstance(cell, dict) and cell.get("source") == "agent" and not cell.get("error")
        )
    return "\n".join(parts).lower()


def _dead_ends(history: list[Experiment], best: Experiment | None = None) -> str:
    """One compact sentence naming ideas already tried and rejected, composed from
    the digests' what_hurt across the run — the failure knowledge that otherwise
    never reaches the coder (only the supervisor reads digests). Deliberately lean
    (one line, {limit} items): an earlier, denser additive block regressed the weak
    model.

    Ranked by RECURRENCE, not recency: a live run recorded the coder's pet dead
    idea early, but so many distinct one-off failures followed that a most-recent
    window evicted it — and the re-probing resumed the moment it left the list.
    The ideas that keep failing are exactly the ones that must stick, so variant
    phrasings are grouped by shared distinctive tokens and groups ranked by how
    often they recur (latest phrasing shown)."""
    texts: dict[frozenset[str], list[str]] = {}  # group -> phrasings, in order
    counts: dict[frozenset[str], int] = {}  # group -> total occurrences
    last_seen: dict[frozenset[str], int] = {}  # group -> occurrence index, for ties
    seen = 0
    executed_ok = _executed_ok_corpus(history)
    settled = _best_holdout(history, best)
    for exp in history:
        # A leak is the reason before any bar: nothing about that score is real.
        leaked = exp.candidate.changes.get("critic_rejected")
        broke = None if leaked else exp.candidate.changes.get(STAMP)
        if exp.digest is None and not broke:
            continue
        entries = list(exp.digest.what_hurt) if exp.digest is not None else []
        helped = list(exp.digest.what_helped) if exp.digest is not None else []
        # Settled results: a "helped" claim from an experiment that LOST on the
        # holdout is a val-vs-holdout mirage, and it invited a re-commission in a
        # live run (a GB swap sold as 0.6593 that had stamped 0.6180). It enters
        # the same do-NOT-retry channel, labeled with the real stamp.
        score, reason = _holdout_score(exp), ""
        if broke:
            # Lost whatever it scored, so its idea is named even where no digest has it,
            # but not one that never ran.
            reason = f"thrown out, it {broke}"
            named = exp.candidate.description.removeprefix(_UNTRIED)
            helped = helped or ([] if _never_ran(exp) else [named])
        elif settled is not None and score is not None and exp is not best:
            best_score, sense = settled
            if score > best_score if sense == "minimize" else score < best_score:
                reason = f"its holdout was {score:.4f}, not the best"
        if reason:
            # cut the CLAIM, never the settled reason — a capped cut applied to
            # the whole entry shipped "settled: its;" mid-sentence in a brief
            entries.extend(
                f"{_word_cut(claim.strip(), _DEAD_END_ITEM_CHARS)} — settled: {reason}"
                for claim in helped
            )
        for hurt in entries:
            # settled entries are pre-cut with their suffix protected; cap the rest
            text = (
                hurt.strip()
                if " — settled:" in hurt
                else _word_cut(hurt.strip(), _DEAD_END_ITEM_CHARS)
            )
            if not text:
                continue
            low = text.lower()
            if any(claim in low for claim in _FALSE_API_CLAIM) and any(
                token in executed_ok for token in _SNAKE_PARAM.findall(low)
            ):
                continue  # hallucinated "X does not exist" while the run used X
            seen += 1
            tokens = _idea_tokens(text)
            idea, cut, _ = text.partition(" — settled:")
            if broke and cut:
                # A bar's words stand in the line of every try it threw out, and name no idea.
                tokens = _idea_tokens(idea) or frozenset([idea.lower()])
            key = next((k for k in texts if len(k & tokens) >= 2), None)
            if key is None:
                key = tokens
                texts[key] = []
            counts[key] = counts.get(key, 0) + 1
            last_seen[key] = seen
            if text.lower() not in (t.lower() for t in texts[key]):
                texts[key].append(text)
    if not texts:
        return ""
    ranked = sorted(texts, key=lambda k: (-counts[k], -last_seen[k]))
    picks = [texts[k][-1] for k in ranked[:_DEAD_ENDS_LIMIT]]  # latest phrasing per idea
    return "Known dead ends this run (do NOT retry): " + "; ".join(picks) + "."


_IDENT = re.compile(r"[A-Za-z_]\w*")
_ASSIGN_TARGET = re.compile(r"\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*=[^=]")
_FIT_MUTATION = re.compile(r"\s*([A-Za-z_]\w*)\s*\.\s*fit\b")


def submit_path_code(code: str, *, from_write: bool = False) -> str:
    """A backward slice of the carried code from its LAST predictions write: only
    lines that assign (or fit) something the submission transitively depends on.
    The whole-code component list credited null probes to the banked pipeline in a
    live run (PowerTransformer, measured a no-op and excluded from the submission,
    still showed in the 'used:' facts and steered the next brief). With from_write
    the slice starts only at a to_csv line and the file name's words do not seed it,
    so a closing print or a probe's `predictions` variable cannot start it; with no
    such line it is empty."""
    lines = code.splitlines()
    write_idx = next(
        (
            i
            for i in range(len(lines) - 1, -1, -1)
            if "predictions.csv" in lines[i] and (not from_write or "to_csv" in lines[i])
        ),
        None,
    )
    if write_idx is None:
        return "" if from_write else code
    anchor = lines[write_idx]
    needed = set(_IDENT.findall(anchor.replace("predictions.csv", "") if from_write else anchor))
    sliced = [lines[write_idx]]
    for i in range(write_idx - 1, -1, -1):
        line = lines[i]
        if not line.strip() or line.strip().startswith("#"):
            continue
        target = _ASSIGN_TARGET.match(line)
        fitted = _FIT_MUTATION.match(line)
        if (target and target.group(1) in needed) or (fitted and fitted.group(1) in needed):
            needed |= set(_IDENT.findall(line))
            sliced.append(line)
    return "\n".join(reversed(sliced))


def _submit_components(code: str) -> list[str]:
    """The components the final submission actually uses; whole-code fallback when
    the slice is unparseable (multi-line statements defeat line slicing)."""
    components = codegen.components_used(submit_path_code(code))
    return components if components else codegen.components_used(code)


def _held_by_best(code: str) -> str:
    """What the best's final submission uses, lower-cased: its estimator with its
    arguments, and the classes on the lines its predictions file is written from,
    when that slice parses. Never the whole-code fallback, which would credit a
    probe the submission does not use."""
    used = codegen.components_used(submit_path_code(code, from_write=True))
    return _neutralize_hgb(" ".join([_carried_config(code) or "", *used]).lower())


_PROBA_ASSIGN = re.compile(r"^\s*(\w+)\s*=.*predict_proba")


def _carried_threshold(code: str) -> str | None:
    """The decision threshold the winning code APPLIES, or None when it cannot be
    resolved with certainty — a wrong fact is worse than no fact (a live run's
    briefs carried '0.4 already applied' extracted from sweep code while the banked
    threshold was 0.2802). Resolution: take the LAST comparison against
    predict_proba output — same-line, or via a variable the coder assigned from
    predict_proba first (the split idiom `probs_h = model.predict_proba(..)` then
    `(probs_h > 0.4)` hid the banked threshold from the same-line-only check and
    disarmed the re-tune guard in a live run). A literal is the answer; a variable
    is followed to its last literal assignment; anything else resolves to None."""
    lines = code.splitlines()
    proba_vars = {m.group(1).lower() for line in lines if (m := _PROBA_ASSIGN.match(line))}
    for line in reversed(lines):
        low = line.lower()
        if ">" not in low:
            continue
        if "proba" not in low and not any(
            re.search(rf"\b{re.escape(v)}\b", low) for v in proba_vars
        ):
            continue
        literal = _THRESHOLD_LITERAL.search(low)
        if literal:
            return literal.group(1)
        variable = _THRESHOLD_VARIABLE.search(low)
        if variable:
            assign = re.compile(rf"^\s*{re.escape(variable.group(1))}\s*=\s*(0?\.\d+)\s*(?:#.*)?$")
            for earlier in reversed(lines):
                match = assign.match(earlier.lower())
                if match:
                    return match.group(1)
        return None  # the LAST proba comparison decides; do not scan further back
    return None


def _coerce_bool(value: Any) -> bool:
    """A weak model often emits a boolean field as the STRING "false"/"true" rather than
    a JSON boolean. `bool("false")` is True, so coerce textual booleans by meaning, not
    truthiness."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _to_decision(args: dict[str, Any], *, read_runs: bool = False) -> SupervisorDecision:
    # A "stop" the model still sends (habit, or a reply recorded before the field went) is
    # never read: only the harness ends a run, so a reply without a brief is malformed.
    brief = str(args.get("brief") or "").strip()
    title = str(args.get("title") or "").strip() or (brief[:60] or "experiment")
    asked = _run_ids(args.get("read_runs")) if read_runs else ()
    if not brief and not asked:
        raise SupervisorError("plan_next returned no brief")
    return SupervisorDecision(
        stop=False,
        title=title,
        brief=brief,
        want_research=_coerce_bool(args.get("want_research")),
        want_inspect=_coerce_bool(args.get("want_inspect")),
        read_runs=asked,
    )


_RUN_ID = re.compile(r"[0-9a-f]{4,32}")


def _run_ids(value: Any) -> tuple[str, ...]:
    """The run ids a reply named, from a list or from a weak model's one string of them,
    each read word by word, so "run abcd1234" copied from the index is an ask; a word
    that cannot be a run id, such as "none", is not one."""
    items = value if isinstance(value, list) else [value]
    words = " ".join(str(item or "") for item in items).replace(",", " ").split()
    return tuple(t for word in words if _RUN_ID.fullmatch(t := word.strip("'\"[](){}.;:").lower()))


def _build_messages(
    *,
    data_summary: str,
    metric: str,
    direction: str,
    score: float,
    history: list[Experiment],
    family: str = "tabular",
    ready_line: str = "",
    run_history: Sequence[Experiment] | None = None,
    budget_block: str = "",
) -> list[Message]:
    prompt_family = family.startswith("prompt")
    # A scoring run and a classification run are both prompt runs, and their rungs
    # do not transfer: "define the hard case" names an edge between two answers, and
    # a number has no answers to sit between.
    key = {
        "prompt_scoring": "prompt_scoring_system",
        "prompt": "prompt_system",
        "vision": "vision_system",
    }.get(family, "system")
    system = _PROMPTS[key].format(
        metric=metric, direction=direction, metric_note=metric_guidance(metric)
    )
    if history:
        recent = history[-_HISTORY_LIMIT:]
        lines = _format_history(recent, metric, family)
        # The ledger scans the FULL history, not the display window. Tabular only:
        # its levers are matched on sklearn identifiers, which a prompt cell never
        # contains.
        if family == "vision":
            blocks: tuple[str, ...] = (
                vl.ledger_line(list(run_history) if run_history is not None else history),
                ready_line,
                budget_block,
            )
        elif prompt_family:
            blocks = (_technique_table(recent, metric),)
        else:
            blocks = (_technique_table(recent, metric), _lever_ledger(history))
        extras = "".join(block + "\n\n" for block in blocks if block)
        history_section = _PROMPTS["history_header"] + "\n" + "\n".join(lines) + "\n\n" + extras
    else:
        history_section = "No experiments yet — brief the first one.\n\n"
        for block in (ready_line, budget_block):
            if block:
                history_section += block + "\n\n"
    if family == "vision":
        user_key = "vision_user_template"
    else:
        user_key = "prompt_user_template" if prompt_family else "user_template"
    user = _PROMPTS[user_key].format(
        data_summary=data_summary,
        metric=metric,
        score=f"{score:.4f}",
        direction=direction,
        history_section=history_section,
    )
    return [Message(role="system", content=system), Message(role="user", content=user)]


_FLOAT = re.compile(r"\d+\.\d+")


def _validation_trail(exp: Experiment) -> str:
    """The within-session validation scores an experiment printed, in order — the
    knowledge that otherwise dies with the session (every IMPROVE attempt that lost,
    and how far a FAILED session actually got before it died). Scans stdout lines
    that look like a validation/score print and takes the last float on each (the
    metric value usually trails labels like 'Validation F1 score:')."""
    cells = exp.candidate.changes.get("cells")
    if not isinstance(cells, list):
        return ""
    seen: list[str] = []
    for cell in cells:
        stdout = cell.get("stdout") if isinstance(cell, dict) else None
        for line in (stdout or "").splitlines():
            low = line.lower()
            if line.startswith(("FIT ", "MODEL ", "SUBMITTED ")):
                continue  # the harness's own payloads; the fit line already reads them
            if "val" not in low and "score" not in low:
                continue
            floats = _FLOAT.findall(line)
            if floats and (not seen or seen[-1] != floats[-1]):
                seen.append(floats[-1])
    if len(seen) < 2:  # one value adds nothing beyond the final score
        return ""
    return f" (val tries: {' -> '.join(seen[-6:])})"


# A move that RE-TUNES the threshold (a tuning word within reach of "threshold"),
# as opposed to one that merely KEEPS it as context ("grid-search depth, keeping
# the 0.28 threshold") — proximity-bounded to avoid the over-blocking failure mode.
_THRESHOLD_TUNING_MOVE = re.compile(
    r"(?:tun\w*|optimi\w*|refin\w*|sweep\w*|adjust\w*)\W{1,20}threshold"
    r"|threshold\W{1,20}(?:tun\w*|optimi\w*|refin\w*|sweep\w*|adjust\w*)"
)
_COLUMN_ASSIGN = re.compile(r"\[['\"](\w+)['\"]\]\s*=")
_SNAKE_PARAM = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")  # learning_rate, l2_regularization


def _recommissions_banked_work(brief: str, carried: Experiment | None) -> str | None:
    """The reason a brief re-commissions work the carried best already contains, or
    None when the move is genuinely new. Three deterministic checks, each from a
    live duplicate: class_weight briefed when the final model already sets it; the
    already-searched grid re-briefed with no new dimension; an engineered feature
    the carried pipeline already builds briefed as an addition."""
    if carried is None:
        return None
    code = carried.candidate.changes.get("code")
    if not isinstance(code, str):
        return None
    move = _move_text(brief)
    config = (_carried_config(code) or "").lower()
    if ("class_weight" in move or "balanced" in move) and "class_weight" in config:
        return "class_weight is already set in the carried best's final model"
    threshold = _carried_threshold(code)
    if (
        threshold
        and _THRESHOLD_TUNING_MOVE.search(move)
        and not any(m in move for m in ("class_weight", "scale_pos_weight", "smote", "resampl"))
    ):
        # A tuned threshold is already applied in the banked best — re-tuning it
        # deterministically re-produces the incumbent (two live iterations burned
        # on exactly this before the check existed).
        return (
            f"a tuned decision threshold ({threshold}) is already applied in the "
            "carried best; re-tuning it re-produces the incumbent — name a different "
            "technique"
        )
    grid = _searched_grid(code)
    if grid:
        # No lever-class-name requirement: live briefs labeled these moves with the
        # ladder rung ("refine-best:") instead of a class, sailing past a
        # class-gated check while literally naming the already-searched params.
        searched = set(grid.lower().split("/"))
        named = set(_SNAKE_PARAM.findall(move))
        re_searches_same_params = bool(named) and named <= searched
        vague_re_search = not named and ("hyperparamet" in move or "grid" in move)
        if re_searches_same_params or vague_re_search:
            return (
                f"a {grid} grid was already searched on the carried best; name a NEW "
                "search dimension or pull a different lever"
            )
    for column in _COLUMN_ASSIGN.findall(code):
        if len(column) >= 6 and column.lower() in move:
            return f"the engineered feature '{column}' already exists in the carried best"
    return None


def _move_text(brief: str) -> str:
    """The move part of a raw brief, lowercased — mirroring _grounded_brief: text
    after "next:", or the brief with any leading so-far claim stripped (the claim
    is discarded before the coder ever sees it, so guards must not judge it)."""
    match = _NEXT_SLOT.search(brief)
    if match:
        return brief[match.end() :].lower()
    return _SO_FAR_CLAIM.sub("", brief, count=1).strip().lower()


def _technique_mentions(text: str) -> str:
    """The move part of a brief where a marker mention means the TECHNIQUE itself:
    class tags and the dead-ends tail are removed. Without this the guard
    over-fired on every brief — 'imbalance-or-threshold' (the class name the prompt
    REQUIRES) and the so-far's 'decision threshold ... already applied' both
    contain the 'threshold' marker."""
    move = _neutralize_hgb(_move_text(text))
    move = move.split("known dead ends", 1)[0]
    for lever in _LEVER_MARKERS:
        move = move.replace(lever, " ")
    return move


def _recommissions_a_measured_lost_technique(
    brief: str, history: list[Experiment], carried: Experiment | None
) -> str | None:
    """The reason a move re-commissions a SPECIFIC technique already measured this
    run that did not beat the best, or None. Matched via the technique marker in
    both the move and a prior experiment's HYPOTHESIS (its brief) — hypothesis, not
    code, because every session's code contains the carried pipeline's markers.
    Only strictly-losing priors count: re-refining the winning technique stays
    legitimate, so a marker the best's own submission holds is skipped. A try that broke
    a bar lost whatever it scored, also while nothing has beaten the baseline: what it
    handed in is settled by that, and what its brief asked for only where that ran."""
    best = _holdout_score(carried) if carried is not None else None
    if best is None and not any(STAMP in exp.candidate.changes for exp in history):
        return None
    move = _technique_mentions(brief)
    best_code = carried.candidate.changes.get("code") if carried is not None else None
    held = _held_by_best(best_code) if isinstance(best_code, str) else ""
    for markers in _LEVER_MARKERS.values():
        for marker in markers:
            if marker not in move or marker in held:
                continue
            for exp in reversed(history):
                if exp is carried or exp.result is None or exp.result.metrics is None:
                    continue
                if not exp.result.succeeded:
                    continue
                # Match against the prior brief AND the prior session's SUBMITTED
                # final estimator: a lever pulled as unbriefed in-session drift
                # (live: a GB swap recorded only in Findings) is settled by its
                # holdout stamp just the same, and was invisible to a
                # hypothesis-only check.
                code = exp.candidate.changes.get("code")
                submitted = (
                    _neutralize_hgb((_carried_config(code) or "").lower())
                    if isinstance(code, str)
                    else ""
                )
                if marker in _technique_mentions(exp.hypothesis or "") or marker in submitted:
                    broke = exp.candidate.changes.get(STAMP)
                    if broke and (marker in submitted or not _never_ran(exp)):
                        return (
                            f"'{marker}' was already measured this run and thrown out: it {broke}; "
                            "pick a different technique"
                        )
                    score = exp.result.metrics.primary_value
                    minimize = exp.result.metrics.direction == "minimize"
                    if best is not None and ((score > best) if minimize else (score < best)):
                        return (
                            f"'{marker}' was already measured this run (holdout "
                            f"{score:.4f}, did not beat {best:.4f}); pick a different "
                            "technique"
                        )
    return None


_MOVE_FLOAT = re.compile(r"0?\.\d{2,4}")
_SCORE_CLAIM_CONTEXT = (
    "best",
    "previous",
    "achieved",
    "scored",
    "top-performing",
    "top performing",
    "winning",
)


def _move_lint(brief: str, *, baseline_score: float, carried: Experiment | None) -> str | None:
    """The reason a move is ill-formed, or None. Two deterministic checks from a
    live brief that steered a wasted iteration: (a) two lever classes fused into
    one move; (b) a score claimed as best/previous that is neither the banked best
    nor the baseline (a hallucinated or validation-split number)."""
    move = _move_text(brief)
    classes = [lever for lever in _LEVER_MARKERS if lever in move]
    if len(classes) >= 2:
        return f"the move names two lever classes ({' and '.join(classes[:2])}); brief exactly ONE"
    known = {round(baseline_score, 4)}
    if carried is not None and carried.result is not None and carried.result.metrics is not None:
        known.add(round(carried.result.metrics.primary_value, 4))
    for match in _MOVE_FLOAT.finditer(move):
        context = move[max(0, match.start() - 30) : match.start()]
        if not any(word in context for word in _SCORE_CLAIM_CONTEXT):
            continue
        value = round(float(match.group()), 4)
        if all(abs(value - k) > 0.0005 for k in known):
            return (
                f"the move claims a best/previous score ({match.group()}) that is neither "
                "the banked best nor the baseline"
            )
    return None


# One canonical, safe move per lever class — used ONLY when the model twice fails
# to produce a novel brief and the harness must compose one itself.
_CANONICAL_MOVES: dict[str, str] = {
    "categorical-encoding": "frequency-encode the highest-cardinality categorical column instead of one-hot",
    "imbalance-or-threshold": "train with class_weight='balanced' on the current best pipeline",
    "feature-selection": "drop the lowest-importance features via SelectFromModel and re-measure",
    "interactions-or-ratios": "add one ratio feature between the two strongest numeric columns",
    "hyperparameter-search": "grid-search learning_rate and max_depth on the current best model",
    "model-swap": "swap the estimator for XGBClassifier with defaults, same preprocessing",
    "ensembling": "soft-vote the current best model with a LogisticRegression on the same features",
    "numeric-transform": "quantile-transform the most skewed numeric column",
}


# Levers on the decision threshold, not the ranking: no-ops on a threshold-free
# metric.
_THRESHOLD_LEVERS = frozenset({"imbalance-or-threshold"})


def dead_lever_reason(brief: str, metric: str, *, multiclass: bool = False) -> str | None:
    """Why this brief commissions a lever that CANNOT move this metric, or None.

    A guard, not only a prompt note: the note alone did not stop the model.
    """
    move = _move_text(brief)
    if multiclass:
        # An argmax over classes has no single threshold, so the lever cannot move
        # the number by construction, whatever the metric.
        for lever in _THRESHOLD_LEVERS:
            if lever in move:
                return (
                    f"{lever} cannot move a MULTICLASS target: the prediction is an "
                    "argmax over classes, so there is no single decision threshold "
                    "to tune. Measured at exactly +0.0000 across the whole range"
                )
    if not threshold_free(metric):
        return None
    for lever in _THRESHOLD_LEVERS:
        if lever in move:
            return (
                f"{lever} cannot move {metric}: it is scored from ranked "
                "probabilities, so changing a decision threshold is measurably a "
                "no-op and class weighting is close to one"
            )
    return None


def canonical_moves(metric: str) -> dict[str, str]:
    """The fallback lever menu for this metric, with provable no-ops removed."""
    if not threshold_free(metric):
        return _CANONICAL_MOVES
    return {k: v for k, v in _CANONICAL_MOVES.items() if k not in _THRESHOLD_LEVERS}


def run_ledger(history: list[Experiment]) -> ledger.Ledger:
    """This run's tried/untried record. One definition of "already attempted",
    shared by the fallback move and anything downstream that needs it."""
    return ledger.build(
        history,
        lever_markers=_LEVER_MARKERS,
        lever_order=_CANONICAL_MOVES,
        normalize=_neutralize_hgb,
    )


# The prompt family's equivalent of _CANONICAL_MOVES, in ladder order. "Tried" is
# judged on brief titles: a prompt change leaves no sklearn identifier to match.
_PROMPT_MOVES: dict[str, str] = {
    "define-the-hard-case": (
        "name the one kind of input the misses cluster on and add a single sentence "
        "to the system message saying how to judge it"
    ),
    "few-shot": (
        "add 3 to 6 examples drawn from EXAMPLES, the training rows never measured, chosen "
        "to cover the confusions the mistakes revealed rather than the easy cases"
    ),
    "output-discipline": ("make the answer format unmistakable so no reply comes back unusable"),
    "decision-rule": (
        "state the rule the correct answers imply, as a rule, instead of describing the task"
    ),
    "role-framing": ("give the model a role that matches the judgement it is being asked to make"),
}


def _prompt_fallback_move(history: list[Experiment]) -> tuple[str, str] | None:
    """A prompt move never briefed this run, or None when they are all spent."""
    briefed = " ".join(f"{e.candidate.description} {e.hypothesis}".casefold() for e in history)
    for lever, move in _PROMPT_MOVES.items():
        if lever not in briefed:
            return f"untried move: {lever}", f"next: {lever}: {move}."
    return None


_PROMPT_CLASS = re.compile(r"\s*([a-z][a-z0-9]*(?:-[a-z0-9]+)*)\s*:")


def _prompt_class(brief: str) -> str | None:
    """The class a prompt brief names in its "next: <class>:" slot, or None. Read as
    written: a scoring run's ladder names classes _PROMPT_MOVES does not hold."""
    match = _PROMPT_CLASS.match(_move_text(brief))
    return match.group(1) if match else None


def _prompt_dead_lever_reason(
    brief: str,
    run: Sequence[Experiment],
    carried: Experiment | None,
    *,
    baseline_score: float,
    metric: str,
) -> str | None:
    """Why a prompt brief names the class of this run's last two sessions when neither
    beat the best, or None. Quiet while no session has beaten the baseline, as the
    lost-try guards of table and image runs are. A class that set the run's best is
    never refused, even after it was overtaken. A switch asks the best prompt at another
    pair and briefs nothing, so it is not a session, but one that won is the best the
    sessions after it face. A win is read as the loop weighed it: on the records both
    passes answered when the loop stamped them."""
    if carried is None or (best := _holdout_score(carried)) is None:
        return None
    lever = _prompt_class(brief)
    if lever is None or _prompt_class(carried.hypothesis) == lever:
        return None
    sessions = [e for e in run if not isinstance(e.candidate.changes.get("switch"), dict)]
    if len(sessions) < 2 or any(_prompt_class(e.hypothesis) != lever for e in sessions[-2:]):
        return None
    minimize = direction(metric) == "minimize"
    high = baseline_score
    for exp in run:
        score = _holdout_score(exp)
        changes = exp.candidate.changes
        if isinstance(switch := changes.get("switch"), dict):
            if switch.get("outcome") == "switched" and score is not None:
                high = score
            continue
        if score is None or any(map(changes.get, ("critic_rejected", "over_budget", STAMP))):
            continue
        new, bar = changes.get(COMPARED_ON_COMMON) or (score, high)
        if (new < bar) if minimize else (new > bar):
            if _prompt_class(exp.hypothesis) == lever:
                return None
            high = score

    def shown(exp: Experiment) -> str:
        score = _holdout_score(exp)
        return "failed" if score is None else f"{score:.4f}"

    return (
        f"'{lever}' lost twice running this run: {metric}{' = ' if ' ' in metric else ' '}"
        f"{shown(sessions[-2])} then "
        f"{shown(sessions[-1])}, and the best is {best:.4f}"
    )


_UNTRIED = "untried lever: "


def _fallback_move(history: list[Experiment], metric: str = "") -> tuple[str, str] | None:
    """A harness-composed (title, move) from the first lever class never tried this
    run, or None when every class is tried. The last resort after a guard fires
    twice: guaranteed novel by construction — and, since v0.4, guaranteed to be a
    lever that can actually move THIS metric."""
    moves = canonical_moves(metric)
    ledger_now = run_ledger(history)
    for lever in moves:
        if lever not in ledger_now.tried_levers:
            return f"{_UNTRIED}{lever}", f"next: {lever}: {moves[lever]}."
    return None


def _rebriefs_a_just_duplicated_class(brief: str, history: list[Experiment]) -> bool:
    """True when the brief names the SAME lever class as the immediately-previous
    experiment and that experiment's submission was a stamped duplicate — pushing
    the family that just no-opped again is how tail duplicates happen. Legitimate
    refinements are untouched: the guard needs the duplicate stamp, not merely a
    repeated class."""
    if not history:
        return False
    prev = history[-1]
    if not prev.candidate.changes.get("duplicate_submission"):
        return False
    prev_class = lever_class_for_brief(prev.hypothesis or "")
    new_class = lever_class_for_brief(brief)
    return prev_class is not None and prev_class == new_class


def _is_baseline_rebrief(title: str, brief: str) -> bool:
    """True when a brief reads as a plain baseline rebuild: baseline-flavored wording
    with NO lever class named. A lever brief that merely references the baseline
    score names its class, so it does not trip this."""
    text = f"{title} {brief}".lower()
    return "baseline" in text and not lever_markers_for_brief(brief)


def _was_floor_banked(exp: Experiment) -> bool:
    """True when this experiment's submission came from the harness fallback cell."""
    cells = exp.candidate.changes.get("cells")
    return isinstance(cells, list) and any(
        isinstance(c, dict) and c.get("source") == "fallback" for c in cells
    )


def _never_ran(exp: Experiment) -> bool:
    """Whether the score says nothing of the idea the brief asked for: its change never ran,
    or the session handed in nothing and the harness's fallback scored. A duplicate's did run."""
    return bool(exp.candidate.changes.get("lever_unmeasured")) or _was_floor_banked(exp)


def prompt_floor(exp: Experiment) -> bool:
    """A prompt session's fallback submission: the baseline's own answers, or the most
    common one for every row. Its score is no new prompt's, so it is never the best."""
    submitted = exp.result is not None and codegen.PROMPT_JSON in exp.result.artifacts
    return submitted and _was_floor_banked(exp)


def _switch_line(switch: dict[str, Any], metric: str) -> str:
    """A switch the loop tried, in one line: the prompt, the pair it was asked at, both
    scores on each pass it made, and whether the run went on there."""
    to, came = switch.get("to") or {}, switch.get("from") or {}
    whence = (
        f"the prompt from iteration {switch['prompt_from']}"
        if switch.get("prompt_from")
        else "the starting prompt"
    )
    line = f"- switch: {whence} asked at {to.get('name', '?')}"
    if (holdout := switch.get("holdout")) is not None:
        line += (
            f": {equals(metric, holdout[0], ' ')} on the holdout against {holdout[1]:.4f} at "
            f"{came.get('name', '?')}"
        )
    if (chunk := switch.get("chunk")) is not None:
        from iterate.core.switch import where_read

        where = where_read(str(switch.get("rows") or "the training rows"))
        line += f"; {chunk[0]:.4f} against {chunk[1]:.4f} on {where}"
    if switch.get("outcome") == "switched":
        return line + " -> switched, the run goes on there"
    return line + f" -> stayed ({switch.get('why') or 'it did not beat the best'})"


def _format_history(
    history: list[Experiment], metric: str, family: str = "tabular", *, earlier: bool = False
) -> list[str]:
    lines = []
    for exp in history:
        if isinstance(switch := exp.candidate.changes.get("switch"), dict):
            lines.append(_switch_line(switch, metric))
            continue
        desc = exp.candidate.description.strip()[:90]
        if isinstance(pair := exp.candidate.changes.get("pair"), dict) and pair.get("name"):
            desc += f" [at {pair['name']}]"
        code = exp.candidate.changes.get("code")
        used = ""
        # An image cell's components are 'AdamW' and 'Linear', which name no lever.
        if isinstance(code, str) and family != "vision":
            comps = codegen.components_used(code)
            if comps:
                used = f" [used: {', '.join(comps)}]"
        result = exp.result
        if result is not None and result.succeeded and result.metrics is not None:
            outcome = equals(metric, result.metrics.primary_value)
            if leaked := _rejected(exp):
                # NOT optional context. Without this the supervisor reads a leaked
                # 0.81 as the run's high-water mark and pushes that direction, so
                # omitting it would leave the scoreboard actively lying. Same
                # reasoning as the floor and duplicate markers below.
                outcome += leaked
            elif flagged := exp.candidate.changes.get("critic_flagged"):
                outcome += f" [{flagged}]"
            elif over := _too_dear(exp):
                # The loop never banked it, and the supervisor must not build on it as the best.
                outcome += over
            elif _was_floor_banked(exp):
                # The score came from the harness's fallback submit, not the lever —
                # the supervisor must not credit the lever for it.
                outcome += " [floor: harness fallback submission, the lever itself did not score]"
            elif exp.candidate.changes.get("duplicate_submission"):
                # Byte-identical to an earlier submission: a re-run, not a result.
                # Without this marker the scoreboard re-credits the lever and the
                # supervisor keeps orbiting it (observed: 4 wasted iterations/run).
                outcome += " [duplicate submission of an earlier experiment — no new information]"
            elif exp.candidate.changes.get("lever_unmeasured"):
                # The commissioned lever never executed successfully — the score
                # belongs to the carried pipeline, not the briefed idea.
                outcome += (
                    " [commissioned lever never executed — the score is the carried pipeline's]"
                )
            outcome += _thrown_out(exp, earlier=earlier)
            if reached := exp.candidate.changes.get(REACHED):
                outcome += f" [it {reached}]"
        elif result is not None and result.error:
            outcome = f"FAILED ({result.error.splitlines()[0][:60]})"
        else:
            outcome = "not run"
        lines.append(f"- {desc}{used} -> {outcome}{_validation_trail(exp)}")
        cells = exp.candidate.changes.get("cells")
        if family == "vision" and isinstance(cells, list) and (fit := vl.evidence(cells, metric)):
            lines.append(f"    fit: {fit}")
        # The Summarizer's digest is the cross-notebook knowledge: what the data
        # showed and what helped or hurt, so the supervisor can compound winners.
        if exp.digest is not None:
            for label, items in (
                ("data", exp.digest.data_insights),
                ("helped", exp.digest.what_helped),
                ("hurt", exp.digest.what_hurt),
            ):
                if items:
                    lines.append(f"    {label}: " + "; ".join(items[:4]))
            if exp.digest.takeaway:
                lines.append(f"    next-idea: {exp.digest.takeaway}")
    return lines


# Technique LEVER classes, each detected by deterministic code markers. The ledger
# built from these makes coverage explicit ("what is done and what is not") — run
# c7ddda92 left the imbalance lever untouched for 9 of 10 experiments while the
# supervisor orbited model swaps, because nothing surfaced the untried classes.
# Markers are matched case-insensitively against each experiment's full code.
_LEVER_MARKERS: dict[str, tuple[str, ...]] = {
    "categorical-encoding": ("onehotencoder", "targetencoder", "ordinalencoder", "get_dummies"),
    "numeric-transform": ("powertransformer", "quantiletransformer", "log1p", "np.log"),
    "imbalance-or-threshold": ("class_weight", "scale_pos_weight", "smote", "threshold"),
    "interactions-or-ratios": ("polynomialfeatures", "interaction", "ratio", "_per_"),
    "feature-selection": ("selectkbest", "selectfrommodel", "rfe(", "feature_importances"),
    "ensembling": (
        "votingclassifier",
        "stackingclassifier",
        "votingregressor",
        "stackingregressor",
    ),
    "hyperparameter-search": ("gridsearchcv", "randomizedsearchcv", "halvinggridsearchcv"),
    # Estimator identity: without this class every guard was blind to model swaps —
    # a run orbited GB/RF swaps re-stamping settled scores three times. The default
    # HGB family is deliberately absent (it is the baseline, not a swap); matching
    # text is neutralized via _neutralize_hgb so "gradientboosting" cannot match
    # inside "histgradientboosting".
    "model-swap": (
        "randomforest",
        "extratrees",
        "gradientboosting",
        "xgb",
        "lgbm",
        "lightgbm",
        "catboost",
        "logisticregression",
        "kneighbors",
    ),
}


def _neutralize_hgb(text: str) -> str:
    """Rewrite the default estimator's name so model-swap markers cannot match
    inside it ("gradientboosting" is a substring of "histgradientboosting")."""
    return text.replace("histgradientboosting", "hgb")


def lever_class_for_brief(brief: str) -> str | None:
    """The lever-class name a brief mentions, or None when it names no known class."""
    low = brief.lower()
    for lever in _LEVER_MARKERS:
        if lever in low:
            return lever
    return None


def lever_markers_for_brief(brief: str) -> tuple[str, ...]:
    """The deterministic code markers for the lever class a brief names, so the
    harness can verify the briefed change actually appears in the coder's executed
    code (live runs briefed class_weight three times; the string never reached a
    single cell). Empty when the brief names no known class — the gate stays off."""
    lever = lever_class_for_brief(brief)
    return _LEVER_MARKERS[lever] if lever else ()


def _lever_ledger(history: list[Experiment]) -> str:
    """One explicit done/not-done line across the technique lever classes, scanned
    from every experiment's code (full history, not just the display window). The
    supervisor should pull from the NOT-yet-tried side instead of re-orbiting the
    tried side."""
    if not history:
        return ""
    # Shares the run ledger's computation, but keeps its OWN ordering: this line is
    # display order (`_LEVER_MARKERS`), while the ledger's `untried_levers` is
    # fallback-priority order (`_CANONICAL_MOVES`). Same keys, different orders, on
    # purpose — so the shared piece is the tried SET, never the sequence.
    tried = run_ledger(history).tried_levers
    tried_s = ", ".join(lv for lv in _LEVER_MARKERS if lv in tried) or "none"
    untried_s = ", ".join(lv for lv in _LEVER_MARKERS if lv not in tried) or "none"
    return f"Levers tried: {tried_s} | Levers NOT yet tried: {untried_s}"


def _technique_table(history: list[Experiment], metric: str) -> str:
    """Best score reached whenever each technique appeared, aggregated across all
    digests, so the pattern 'this technique tends to score well' is explicit rather
    than left for the model to infer from scattered lines."""
    minimize = direction(metric) == "minimize"
    best: dict[str, float] = {}
    seen: dict[str, int] = {}
    for exp in history:
        if exp.digest is None or exp.digest.score is None:
            continue
        changes = exp.candidate.changes
        if (
            changes.get("duplicate_submission")
            or changes.get("lever_unmeasured")
            or changes.get("critic_rejected")
            or changes.get(STAMP)
            or _was_floor_banked(exp)
        ):
            # A stamped experiment's score belongs to the incumbent (or the harness
            # floor), not its techniques — crediting them re-invited the settled
            # lever in a live run.
            continue
        score = exp.digest.score
        for tech in exp.digest.techniques:
            seen[tech] = seen.get(tech, 0) + 1
            if tech not in best or (score < best[tech] if minimize else score > best[tech]):
                best[tech] = score
    if not best:
        return ""
    ranked = sorted(best.items(), key=lambda kv: kv[1] if minimize else -kv[1])
    cells = [f"{t} {best[t]:.4f} (x{seen[t]})" for t, _ in ranked]
    return f"Technique scoreboard (best {metric} when each appeared): " + " | ".join(cells)


_EARLIER_SHOWN = 10
_EARLIER_READ = 3
# A record read rides every decide after, beside this run's own history: three stay
# well inside Ollama's 16,384-token context, whose overflow drops the system prompt.
_EARLIER_RECORD_CHARS = 4000
_DIGEST_LINES = ("    data:", "    helped:", "    hurt:", "    fit:")


def best_of_run(
    experiments: Sequence[Experiment], baseline: ExperimentResult | None = None
) -> Experiment | None:
    """The best of ONE run, on that run's own metric and data, replayed in order as its
    loop chose it: a switch the run took, or a scored try it could keep (never one the
    Critic rejected, the serving budget stamped or a bar threw out, nor a prompt fallback)
    that beat the best so far, else ``baseline``, on the records both got answers for where
    the loop stamped that pairing, or was the first to reach a number the user typed. None
    when nothing did."""
    best: Experiment | None = None
    for exp in experiments:
        changes = exp.candidate.changes
        new = _holdout_score(exp)
        if new is None or changes.get("critic_rejected") or "over_budget" in changes:
            continue
        if STAMP in changes or prompt_floor(exp):
            continue
        if isinstance(switch := changes.get("switch"), dict):
            if switch.get("outcome") == "switched":
                best = exp
            continue
        against = best.result if best is not None else baseline
        if against is None or against.metrics is None:
            best = exp
            continue
        bar = against.metrics.primary_value
        if isinstance(pair := changes.get(COMPARED_ON_COMMON), list) and len(pair) == 2:
            new, bar = pair
        assert exp.result is not None
        assert exp.result.metrics is not None
        lower = exp.result.metrics.direction == "minimize"
        won = new == new and bar == bar and (new < bar if lower else new > bar)
        if won or (best is None and REACHED in changes):
            best = exp
    return best


def earlier_runs_index(runs: Sequence[EarlierRun], this: RunRecord | None, name: str) -> str:
    """One line per earlier run, newest first: its date and data, its rows beside this
    run's, its target and metric, its best score marked as measured on its own data and
    what won it, how many experiments it ran, whether it trained on this run's rows, and
    the columns this run adds or drops. Nothing more of a run is read until the
    Supervisor names it."""
    lines = [_earlier_line(run, this, name) for run in runs[:_EARLIER_SHOWN]]
    if len(runs) > _EARLIER_SHOWN:
        lines.append(f"- and {len(runs) - _EARLIER_SHOWN} older runs, not listed")
    return "\n".join(lines)


def earlier_runs_read(runs: Sequence[EarlierRun], asked: Sequence[str], family: str) -> str:
    """The record of each earlier run the Supervisor named by the id the index shows, at
    most three: its data, its baseline, what won and how, and what it tried with every
    score and digest, all marked as measured on that run's data. A record longer than
    `_EARLIER_RECORD_CHARS` keeps each try's line and next idea, then the lines alone."""
    return "\n\n".join(_earlier_record(run, family) for run in earlier_runs_chosen(runs, asked))


def earlier_runs_chosen(runs: Sequence[EarlierRun], asked: Sequence[str]) -> list[EarlierRun]:
    """The earlier runs a reply named by the ids the index shows, at most three."""
    wanted = [a.lower() for a in asked if len(a) >= 4]
    return [run for run in runs if any(run.run_id.startswith(a) for a in wanted)][:_EARLIER_READ]


def _earlier_line(run: EarlierRun, this: RunRecord | None, name: str) -> str:
    head = f"- run {run.run_id[:8]}, {run.started_at:%Y-%m-%d}"
    if run.target_name != name:
        head += f" ({run.target_name})"
    ran = len(run.experiments)
    line = (
        f"{head}: {_earlier_data(run.record, this)}; "
        f"{_earlier_outcome(run, _earlier_metric(run))}; "
        f"{ran} experiment{'' if ran == 1 else 's'}"
    )
    if run.record is not None and this is not None:
        same = run.record.fingerprint == this.fingerprint
        line += "; same training rows as this run" if same else "; other training rows"
        then, now = run.record.columns, this.columns
        gained = [c for c in now if c not in then]
        lost = [c for c in then if c not in now]
        for verb, names in (("adds", gained), ("drops", lost)):
            if names:
                said = f"{len(names)} column{'s' if len(names) > 1 else ''}"
                more = f" and {len(names) - 3} more" if len(names) > 3 else ""
                line += f"; this run {verb} {said}: {', '.join(names[:3])}{more}"
    return line


def _earlier_record(run: EarlierRun, family: str) -> str:
    metric = _earlier_metric(run)
    base = run.baseline.metrics
    lines = [
        f"run {run.run_id[:8]}, {run.started_at:%Y-%m-%d}: {_earlier_data(run.record)}; its "
        "scores were measured on that run's data and are not comparable with this run's.",
        f"its baseline: {equals(metric, base.primary_value)}" if base else "its baseline: no score",
        _earlier_winner(run, metric, family),
    ]
    tried = _format_history(list(run.experiments[-_HISTORY_LIMIT:]), metric, family, earlier=True)
    for dropped in ((), _DIGEST_LINES, (*_DIGEST_LINES, "    next-idea:")):
        kept = [line for line in tried if not line.startswith(dropped)]
        text = "\n".join([*lines, *(["what it tried:", *kept] if kept else [])])
        if len(text) <= _EARLIER_RECORD_CHARS:
            return text
    return _word_cut(text, _EARLIER_RECORD_CHARS)


def _earlier_data(record: RunRecord | None, this: RunRecord | None = None) -> str:
    if record is None:
        return "recorded before this version, so its data is unknown"
    beside = f" (this run {this.rows:,})" if this is not None else ""
    return (
        f"{record.data_file}, {record.rows:,} train rows{beside}, target {record.target}, "
        f"{record.metric} ({record.direction})"
    )


def _earlier_metric(run: EarlierRun) -> str:
    if run.record is not None:
        return run.record.metric
    return run.baseline.metrics.primary if run.baseline.metrics is not None else "score"


def _earlier_won(run: EarlierRun) -> Experiment | None:
    """That run's best when it beat that run's baseline: both measured on its data."""
    return best_of_run(run.experiments, run.baseline)


def _earlier_score(won: Experiment, metric: str) -> str:
    score = _holdout_score(won)
    return f"{metric}, no score" if score is None else equals(metric, score, " ")


def _earlier_outcome(run: EarlierRun, metric: str) -> str:
    won = _earlier_won(run)
    if won is not None:
        return (
            f"best {_earlier_score(won, metric)} on that run's data, by "
            f"'{_word_cut(won.candidate.description.strip(), 60)}'"
        )
    if run.baseline.metrics is not None:
        base = equals(metric, run.baseline.metrics.primary_value, " ")
        return f"{_nothing_won(run)}, {base} on that run's data"
    return "nothing scored"


def _nothing_won(run: EarlierRun) -> str:
    if any(STAMP in exp.candidate.changes for exp in run.experiments):
        return "no try that broke no bar beat its baseline"
    return "nothing beat its baseline"


def _earlier_winner(run: EarlierRun, metric: str, family: str) -> str:
    won = _earlier_won(run)
    if won is None:
        return f"what won: {_nothing_won(run)}"
    return (
        f"what won: '{won.candidate.description.strip()}', "
        f"{_earlier_score(won, metric)}{_winning_recipe(won, family)}"
    )


def _winning_recipe(won: Experiment, family: str) -> str:
    """What an earlier winner was, in a few words: an image run's recipe, a prompt run's
    system message, a table run's final model and the classes its submission used."""
    changes = won.candidate.changes
    if family == "vision":
        recipe = vl.describe(vl.recipe_of(won))
        return f" (recipe: {recipe})" if recipe else ""
    if family.startswith("prompt"):
        raw = won.result.artifacts.get(codegen.PROMPT_JSON) if won.result is not None else None
        try:
            system = str(json.loads(raw or "{}").get("system") or "")
        except (ValueError, AttributeError):
            system = ""
        return f" (system message: {_word_cut(' '.join(system.split()), 300)})" if system else ""
    code = changes.get("code")
    if not isinstance(code, str):
        model = changes.get("model")
        return f" (model: {model})" if isinstance(model, str) else ""
    parts = []
    if config := _carried_config(code):
        parts.append(f"final model: {config}")
    if used := _submit_components(code)[:4]:
        parts.append("used: " + ", ".join(used))
    return f" ({'; '.join(parts)})" if parts else ""


__all__ = [
    "COMPARED_ON_COMMON",
    "PLAN_NEXT",
    "Supervisor",
    "SupervisorDecision",
    "SupervisorError",
    "best_of_run",
    "earlier_runs_chosen",
    "earlier_runs_index",
    "earlier_runs_read",
    "lever_markers_for_brief",
]
