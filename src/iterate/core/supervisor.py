"""The Supervisor — the strategist that briefs the coding agent across experiments.

It reads the full run history (what was tried, the components used, the scores),
COMPRESSES it into a short summary, and hands the coding agent a brief for the next
experiment: 1-2 lines of "what's been learned so far" plus a specific strategy to
try. Its model has no say in when the run ends: patience, the iteration cap, --until,
the budgets and the user decide that.

For now the Supervisor is a single LLM that does this via its own tool
(`plan_next`); the summarization work is a natural candidate to graduate into a
dedicated Summarizer agent later — the tool boundary is the future agent boundary.
The coding agent never sees raw history: it gets the Supervisor's brief and, on a table,
one line on each earlier try. That is what keeps each experiment's context tight and lifts
a weaker coder.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from iterate.core import codegen, dossier, ledger
from iterate.core import vision_levers as vl
from iterate.core.evals import REACHED, STAMP
from iterate.core.researcher import standing_in, taken_up
from iterate.core.scoring import (
    REGRESSION_METRICS,
    direction,
    equals,
    metric_guidance,
    split_name,
    threshold_free,
)
from iterate.prompts import PROMPTS
from iterate.schemas.llm import Message, ToolSpec
from iterate.schemas.serving import money

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from iterate.core.memory import EarlierRun, RunRecord
    from iterate.core.researcher import Findings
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
_FAILURE_CHARS = 200  # the cause stands at the end of the line that says a session was lost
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
    # Set by the harness, for the coding agent: one line for each earlier try of this run, in
    # place of the dead ends in the brief. "" on the first one, and where the family is not on.
    earlier_tries: str = ""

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
        found: str = "",
        judged: str = "",
        research: str = "",
        ideas: str = "",
        inspection: str = "",
        looked: str = "",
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
        would open the lever it forbids. The orders the harness gives itself on a table
        and on a prompt keep to the rules too.

        ``this_run`` is the experiments of THIS run alone, as the loop holds them; a lever
        is opened and closed on numbers this run actually produced.

        ``found`` is how a table run's tries are judged and where its base fails, as the Eval
        Builder left it. With it an ask for a search or for a look at the data counts at every
        decision. Without it one counts only while no try is on record, but for the search of
        an image run. ``judged`` is what throws a try out on a prompt or an image run, and what
        the person typed of the labels.

        ``research`` is what a search just found, ``ideas`` the ones of every search of this
        run with what became of each (``ideas_so_far``). ``inspection`` is what a look at the
        data by the Coder printed, ``looked`` what one by the Eval Builder measured.

        ``earlier_runs`` is the index of the runs this memory db holds from before this
        one, on their own data. While it is given the tool takes ``read_runs``, and a
        reply naming some is returned at once, unjudged, for the loop to read them and
        ask again with ``earlier_learnings``: their full records. Both are text for the
        model only; no guard, dead end or scoreboard reads an earlier run."""
        from iterate.core.earlier_tries import earlier_tries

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
        if found:
            messages.append(Message(role="user", content=_PROMPTS["found_prefix"] + found))
        if judged:
            messages.append(Message(role="user", content=_PROMPTS["judged_prefix"] + judged))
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
        if ideas:
            on_a_prompt = self._family.startswith("prompt")
            prefix = _PROMPTS["prompt_ideas_prefix" if on_a_prompt else "ideas_prefix"]
            messages.append(Message(role="user", content=prefix + ideas))
        if inspection.strip():
            messages.append(
                Message(
                    role="user",
                    content=_PROMPTS["inspection_prefix"]
                    + _word_cut(inspection.strip(), _INSPECTION_CHARS),
                )
            )
        if looked:
            messages.append(Message(role="user", content=_PROMPTS["looked_prefix"] + looked))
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
        own_orders = canonical_moves(self._metric, labels=self._outputs, data_summary=data_summary)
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
            planned = call.arguments if call is not None else {}
            cut = response.finish_reason in ("length", "max_tokens")
            if call is None and not cut:
                planned = _written_out(response.content or "", read_runs=offers_reads)
            if call is not None or planned:
                decision = _to_decision(planned, read_runs=offers_reads)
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
                    weights = {k: v for k, v in own_orders.items() if k in _THRESHOLD_LEVERS}
                    left = _fallback_move(history, moves=weights, rules=standing_rules)
                    kind = "" if threshold_free(self._metric) else "weigh_" if left else "other_"
                    violation = (
                        f"dead lever for this metric — {dead_reason}",
                        _PROMPTS[f"{kind}dead_lever_nudge"].format(reason=dead_reason),
                        dead_lever_nudged,
                    )
                    dead_lever_nudged = True
                elif any(_holdout_score(exp) is not None for exp in history) and (
                    _is_baseline_rebrief(decision.title, decision.brief, prompt=prompt_run)
                ):
                    violation = (
                        f"baseline re-brief ({decision.title!r})",
                        _PROMPTS[
                            f"{self._family}_baseline_rebrief_nudge"
                            if prompt_run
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
                elif banked_reason := (
                    _recommissions_banked_work(decision.brief, carried_best)
                    or _drops_what_is_gone(decision.brief, data_summary, history, carried_best)
                ):
                    violation = (
                        f"banked-work re-brief — {banked_reason}",
                        _PROMPTS[
                            "banked_rebrief_nudge" if carried_best else "nothing_banked_rebrief_nudge"
                        ].format(reason=banked_reason),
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
                    told=f"{found}\n{judged}\n{ideas}\n{looked}",
                ):
                    violation = (
                        f"ill-formed move — {lint_reason}",
                        _PROMPTS["move_lint_nudge"].format(reason=lint_reason),
                        lint_nudged,
                    )
                    lint_nudged = True
                wants_research, wants_inspect = decision.want_research, decision.want_inspect
                if violation is not None:
                    if seen_or_last := (violation[2] or last_attempt):
                        if vision:
                            fallback = vl.fallback_move(ready)
                        elif prompt_run:
                            fallback = _prompt_fallback_move(history, self._family, standing_rules)
                        else:
                            fallback = _fallback_move(
                                history,
                                moves=own_orders,
                                rules=standing_rules,
                                wide=_has_a_wide_column(data_summary),
                            )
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
                    else:
                        log.info(
                            "supervisor: %s persisted; nothing is left to order in its place, so "
                            "that plan runs all the same",
                            reason,
                        )
                tried = earlier_tries(run_history, carried_best, baseline, self._family)
                return SupervisorDecision(
                    stop=False,
                    title=decision.title,
                    brief=_grounded_brief(
                        decision.brief,
                        metric=self._metric,
                        baseline_score=baseline.metrics.primary_value,
                        carried=carried_best,
                        dead_ends="" if vision or tried else _dead_ends(history, carried_best),
                        family=self._family,
                    ),
                    earlier_tries=tried,
                    want_research=wants_research and bool(vision or found),
                    want_inspect=wants_inspect and bool(found),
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

    def ask_researcher(
        self, *, profile: str, found: str, tried: Sequence[str] = (), ideas: str = ""
    ) -> str:
        """What the Researcher should look for on this data, asked in a call of its own, so that
        the planning prompt stays as it is. ``ideas``: on a later search, those of the earlier
        ones and what became of each. "" where no question came of it: the search then goes out
        without one."""
        so_far = _PROMPTS["ask_nothing_tried"]
        if tried:
            so_far = _PROMPTS["ask_tried"].format(tried=", ".join(tried))
        if ideas:
            found += _PROMPTS["ask_ideas"].format(ideas=ideas)
        messages = [
            Message(role="system", content=_PROMPTS["ask_system"].format(tried=so_far)),
            Message(
                role="user",
                content=_PROMPTS["ask_user"].format(profile=profile.strip(), found=found),
            ),
        ]
        for _ in range(2):
            try:
                response = self._client.chat(
                    messages,
                    tools=[ASK_RESEARCHER],
                    temperature=_ASK_TEMPERATURE,
                    max_tokens=self._max_tokens,
                )
            except Exception as exc:  # a question that fails costs the run nothing
                log.warning("supervisor: no question for the Researcher (%s)", exc)
                return ""
            for call in response.tool_calls:
                said = " ".join(str(call.arguments.get("question") or "").split())
                if call.name == ASK_RESEARCHER.name and said:
                    return _whole_sentences(said, _QUESTION_CHARS)
            messages.append(Message(role="user", content=_PROMPTS["ask_retry_nudge"]))
        log.info("supervisor: no question for the Researcher; the search goes out without one")
        return ""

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
# The question goes by the Supervisor's own client, at the heat the Researcher works at.
_QUESTION_CHARS, _ASK_TEMPERATURE = 700, 0.3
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


def _build_ask_tool() -> ToolSpec:
    tool = _PROMPTS["ask_tool"]
    question = {"type": "string", "description": tool["fields"]["question"]}
    return ToolSpec(
        name=tool["name"],
        description=tool["description"],
        parameters={
            "type": "object",
            "properties": {"question": question},
            "required": ["question"],
        },
    )


ROUTE_MESSAGE = _build_route_tool(_ROUTE_KINDS)
READ_NOTEBOOK = _build_qa_tool()
ASK_RESEARCHER = _build_ask_tool()


# The room of the list of ideas; the most letters of an idea that a try took up; and the least
# that still tell which one it is.
_IDEAS_CHARS, _IDEA_TRIED, _IDEA_LEAST = 700, 90, 30
_NOT_TRIED = "not tried yet"
# How an idea's line begins where nothing of it is left to try.
_DONE = ("tried in", "stands in the code of")


def ideas_so_far(
    findings: Findings,
    tries: Sequence[Experiment],
    metric: str,
    best: Experiment | None,
    baseline: ExperimentResult | None = None,
) -> str:
    """The ideas of this run's searches with what became of each, the untried ones first, or
    "" where none of those is left. Read off the tries every time, so a bar typed later or a
    score the Critic rejects changes the line by itself."""
    rows = _what_became_of_each(findings, tries, metric, best, baseline)
    left = any(not became.startswith(_DONE) for _, became in rows)
    return _in_lines(rows) if left else ""


def ideas_in_view(findings: Findings) -> str:
    """The ideas of a prompt run's search, whole where there is room, with no word on what became
    of them: no rule on words tells which ones a prompt took up."""
    return _in_lines([(idea, "") for idea in _whole(s.technique for s in findings.suggestions)])


def every_idea(
    findings: Findings,
    tries: Sequence[Experiment],
    metric: str,
    best: Experiment | None,
    baseline: ExperimentResult | None = None,
) -> str:
    """The same list for the Researcher that searches again, also where nothing is untried."""
    return _in_lines(_what_became_of_each(findings, tries, metric, best, baseline))


def _what_became_of_each(
    findings: Findings,
    tries: Sequence[Experiment],
    metric: str,
    best: Experiment | None,
    baseline: ExperimentResult | None,
) -> list[tuple[str, str]]:
    """Each idea and what became of it, the ones no try ran first. A switch of the model or a
    setting asks the best prompt again, so it is a try of no idea. An idea that nobody ordered
    can stand in the code a try's answers rest on: a session weighs the classes by itself."""
    ideas = _whole(s.technique for s in findings.suggestions)
    own = [e for e in tries if not isinstance(e.candidate.changes.get("switch"), dict)]
    took = {e.id: _sent_for(e, ideas) for e in own}
    has = {
        e.id: standing_in(
            ideas,
            codegen.behind_the_answers(code) or submit_path_code(code, from_write=True),
            tuned=bool(_carried_threshold(code)),
        )
        for e in own
        if _holdout_score(e) is not None and (code := dossier.code_that_ran(e))
    }
    led = {e.id for n, e in enumerate(tries, 1) if best_of_run(tries[:n], baseline) is e}
    rows = {}
    for idea in ideas:
        became = _what_became([e for e in own if idea in took[e.id]], metric, best, led)
        if became == _NOT_TRIED:
            holds = [e for e in own if idea in has.get(e.id, ())]
            became = _what_became(holds, metric, best, led, ordered=False)
        rows[idea] = became
    return sorted(rows.items(), key=lambda row: row[1].startswith(_DONE))


def _whole(ideas: Iterable[object]) -> list[str]:
    """Each idea once, as one line without its full stop."""
    return list(dict.fromkeys(" ".join(str(idea).split()).rstrip(" .") for idea in ideas))


def _sent_for(exp: Experiment, ideas: Sequence[str]) -> set[str]:
    """The ideas a try was sent for: those it took up when it ran, and of all that are known now
    the ones it is a try of. A later search can bring one that stands nearer to its move, and
    that takes nothing from the first."""
    then = _whole(exp.candidate.changes.get("ideas") or ())
    return {*then, *ideas_taken(ideas, exp.candidate.description, exp.hypothesis)}


def _what_became(
    took: Sequence[Experiment],
    metric: str,
    best: Experiment | None,
    led: Collection[str],
    *,
    ordered: bool = True,
) -> str:
    """How the try ended that took an idea up: of several one that ran it to a score, the best
    try before the others, one with answers of its own before one that handed in earlier ones,
    and a later one before an earlier. ``led``: the ids of the tries that were the best when they
    finished, for the best of now can be built on one. ``ordered``: whether the try was sent for
    the idea, or only has it in its code."""
    if not took:
        return _NOT_TRIED

    def tells(e: Experiment) -> tuple[bool, bool, bool, bool, int]:
        own = not e.candidate.changes.get("duplicate_submission")
        return not _never_ran(e), _holdout_score(e) is not None, e is best, own, e.iteration

    exp = max(took, key=tells)
    if ordered and _never_ran(exp):
        why = "it handed nothing in" if _was_floor_banked(exp) else "no cell was seen to make it"
        return f"asked for in try {exp.iteration}, but {why}"
    changes = exp.candidate.changes
    tried = f"{'tried in' if ordered else 'stands in the code of'} try {exp.iteration}"
    if (score := _holdout_score(exp)) is None:
        return f"{tried}, it failed"
    if changes.get("critic_rejected"):
        return f"{tried}, the Critic rejected its score"
    if ordered and changes.get("duplicate_submission"):
        return f"{tried}, which handed in an earlier try's answers again"
    end = "the best then, beaten since" if exp.id in led else "not the best"
    end = "the best so far" if exp is best else end
    if changes.get("over_budget"):
        end = "over the serving budget"
    elif STAMP in changes:
        end = "thrown out by a bar"
    return f"{tried}, {equals(metric, score, ' = ')}, {end}"


def _whole_sentences(text: str, limit: int) -> str:
    """A text cut behind the last sentence that fits, or at a word where that would leave less
    than half of the room: the question can stand in the sentence that is too long."""
    if len(text) <= limit:
        return text
    ends = [m.end() for m in re.finditer(r"[.?!](?=\s)", text) if limit // 2 <= m.end() <= limit]
    return text[: ends[-1]] if ends else _word_cut(text, limit)


def _dotted(text: str, limit: int) -> str:
    """A text cut at a word, with dots where something is missing."""
    cut = _word_cut(text, limit)
    return cut if cut == text else f"{cut} ..."


def _in_lines(rows: Sequence[tuple[str, str]]) -> str:
    """A line for each idea. One that nobody tried stands whole where there is room, for its
    last words can be the step itself; else all are cut at the same length, so that a long one
    leaves the others their place. The last ones go where even that does not fit."""

    def line(idea: str, end: str, most: int) -> str:
        said = _dotted(idea, min(most, _IDEA_TRIED) if end.startswith(_DONE) else most)
        return f"- {said}: {end}" if end else f"- {said}"

    for many in range(len(rows), 0, -1):
        for most in range(_IDEAS_CHARS, _IDEA_LEAST - 1, -1):
            text = "\n".join(line(idea, end, most) for idea, end in rows[:many])
            if len(text) <= _IDEAS_CHARS:
                return text
    return ""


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


def _stopped(cell: Mapping[str, Any]) -> str:
    """How a cell was stopped before its end, in the words the Summarizer reads, or ""."""
    if cell.get("ended"):
        return "STOPPED: Python itself ended before this cell was done"
    if cell.get("timed_out"):
        return "STOPPED: this cell ran past the time limit for one cell"
    return ""


def _qa_cell(n: int, cell: Mapping[str, Any]) -> str:
    """One cell as a typed question reads it: its code, the error it broke with or what it
    printed, and how it was stopped."""
    code = str(cell.get("code") or "")[:_QA_CELL_CODE_CHARS]
    parts = [f"--- cell {n} ({cell.get('source', 'agent')}) ---\n{code}"]
    stdout = str(cell.get("stdout") or "").strip()
    if error := cell.get("error"):
        parts.append(f"ERROR: {str(error)[:_QA_CELL_OUTPUT_CHARS]}")
    elif stdout:
        parts.append(f"output: {stdout[-_QA_CELL_OUTPUT_CHARS:]}")
    if stopped := _stopped(cell):
        parts.append(stopped)
    return "\n".join(parts)


def render_live_cells(cells: Sequence[object]) -> str:
    """The in-flight session's cells as capped Q&A text (duck-typed: the coder's
    ``Cell`` objects, shared live by reference through the controller). Newest
    cells survive truncation — a mid-run question is about the recent work."""
    read = ("source", "code", "stdout", "error", "timed_out", "ended")
    rendered = "\n".join(
        _qa_cell(i, {k: getattr(cell, k) for k in read if hasattr(cell, k)})
        for i, cell in enumerate(cells, start=1)
    )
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
    # As in the history: a try that was rejected or thrown out helped nothing.
    lost = _rejected(exp) or _thrown_out(exp)
    parts = [
        f"iteration {n}: {exp.candidate.description}{lost}",
        f"brief: {exp.hypothesis or '(none)'}",
    ]
    if exp.digest is not None:
        d = exp.digest
        parts.append(
            "digest: helped="
            + (("" if lost else "; ".join(d.what_helped)) or "-")
            + " | hurt="
            + ("; ".join(d.what_hurt) or "-")
            + " | takeaway="
            + (("" if lost else d.takeaway) or "-")
        )
    kept = exp.candidate.changes.get("cells")
    cells = [c for c in kept if isinstance(c, dict)] if isinstance(kept, list) else []
    parts += [_qa_cell(i, cell) for i, cell in enumerate(cells, start=1)]
    rendered = "\n".join(parts)
    if len(rendered) > _QA_RENDER_CHARS:
        # Most records are cut, and a search that was killed often stands behind the cut.
        stops = [f"cell {i} {said}" for i, c in enumerate(cells, start=1) if (said := _stopped(c))]
        rendered = "\n".join([rendered[:_QA_RENDER_CHARS], "...(truncated)", *stops])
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
    code = dossier.code_that_ran(carried)
    parts: list[str] = []
    if code is not None:
        config = _carried_config(code)
        used = [c for c in _submit_components(code) if not config or c not in config][:3]
        if used:
            parts.append("used: " + ", ".join(used))
        if config:
            # The EXACT banked config — without it the supervisor re-briefed levers
            # already embodied in the best (class_weight already set, a grid already
            # searched, a threshold already banked): 4 of 5 residual duplicates.
            parts.append("final model: " + _named_model(config))
        threshold = _carried_threshold(code)
        if threshold == _TUNED:
            parts.append("a tuned decision threshold is already applied")
        elif threshold:
            parts.append(f"decision threshold {threshold} already applied")
        grid = _finished_grid(carried)
        if grid:
            parts.append(f"already grid-searched: {grid}")
    note = f" ({'; '.join(parts)})" if parts else ""
    return (
        f"so far: best {equals(metric, carried.result.metrics.primary_value)} via "
        f"'{_word_cut(carried.candidate.description.strip(), 60)}'{note}."
    )


_FINAL_ESTIMATOR = re.compile(r"([A-Z]\w*(?:Classifier|Regressor))\s*\(([^()]*)\)")
_GRID_LITERAL = re.compile(r"param_grid\w*\s*=\s*\{([^}]*)\}", re.DOTALL)


_PREDICT_VAR = re.compile(r"(\w+)\s*\.\s*predict(?:_proba)?\s*\(")


def _carried_config(code: str) -> str | None:
    """The model that wrote the best's answers with its arguments, which the next brief must not
    order again. Where the code does not say, it is the last constructor in front of the last
    ask, or the last one of all."""
    if made := codegen.final_model(code):
        return made
    code = codegen.behind_the_answers(code) or code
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
    args = re.sub(r"\s+", " ", chosen.group(2).strip())
    return f"{chosen.group(1)}({args})"


# ", with the settings its search found" and ", then IsotonicRegression" behind a model's call.
_BEHIND_ITS_CALL = re.compile(r"(?<=\))(?:, (?:with|then) [\w ]+)+$")


def _named_model(config: str) -> str:
    """The final model as a brief names it, dots where its arguments are too many. Of two that it
    can be, each has its own."""

    def short(call: str) -> str:
        said = _BEHIND_ITS_CALL.search(call)
        behind = said[0] if said else ""
        name, bracket, args = call.removesuffix(behind).partition("(")
        if bracket and len(args) > 91:
            args = f"{_word_cut(args, 90).rstrip(' ,')}, ...)"
        return f"{name}{bracket}{args}{behind}"

    return " or ".join(map(short, config.split(" or ")))


_SEARCH_NAME = re.compile(r"(\w+)\s*=\s*\w*SearchCV\(")
_READS_A_SEARCH = re.compile(r"(\w+)\.(?:fit\(|best_|predict|cv_results_)")
# Not where a line only writes it down: "param_grid = {...}".
_USES_A_GRID = re.compile(r"param_grid\w*\b(?!\s*=)|[(,]\s*param_grid\w*\s*=")


def _finished_grid(exp: Experiment) -> str | None:
    """The grid a try searched to the end, read from its whole code where it keeps no cell. A
    search that failed or was stopped found nothing, so it can be ordered again."""
    cells, code = (exp.candidate.changes.get(key) for key in ("cells", "code"))
    if not isinstance(cells, list) or not cells:
        return _searched_grid(str(code or ""))
    ran: list[str] = []
    on_a_grid: dict[str, bool] = {}  # by the name a search is kept under
    searched = False
    for stored in map(dossier.as_it_ran, cells):
        cell = str(stored.get("code") or "")
        done = not (stored.get("error") or stored.get("timed_out"))
        uses = _USES_A_GRID.search(cell) is not None
        if done:
            ran.append(cell)
            _, search, behind = cell.partition("SearchCV(")
            fitted = uses and (not search or ".fit(" in behind)
            read = any(on_a_grid.get(name) for name in _READS_A_SEARCH.findall(cell))
            searched = searched or fitted or read
        for name in _SEARCH_NAME.findall(cell):
            # A cell that was cut may have left the name with the search before it.
            on_a_grid[name] = uses and (done or name not in on_a_grid)
    return _searched_grid("\n".join([*ran, str(code or "")])) if searched else None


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


_DEAD_ENDS = "Known dead ends"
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


# An error by its name (never a score's, MeanSquaredError), or a wrong or missing argument, with
# no more between the two words than Python or a quoted name puts there.
_CODE_ERROR = re.compile(
    r"\b(?!\w*(?:Squared|Absolute|Percentage))[A-Z]\w*Errors?\b"
    r"|(?i:\b(?:missing|unexpected|unsupported|invalid|incorrect|wrong)\s+"
    r"(?:(?:\d+|an?|the|required|positional|keyword(?:-only)?|['\"`][^'\"`]*['\"`])\s+)*"
    r"(?:argument|parameter)s?\b|\barguments? error\b)"
)
_GIVES_A_SCORE = re.compile(r"\d\d\.\d|\.\d\d|\d\s*->\s*\d")
_SAYS_NONE = re.compile(r"none\b(?! of)", re.IGNORECASE)


def crashed_never_measured(note: str) -> bool:
    """Whether a digest's note tells of a crash in the code and not of a result: it names a
    Python error, or a wrong or missing argument, and gives no score. The bare word "failed"
    is not enough, since it can also mean that the idea did not help."""
    return bool(_CODE_ERROR.search(note)) and not _GIVES_A_SCORE.search(note)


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
    # A switch that won is the best with another try's prompt: what helped that try is no loss.
    switch = best.candidate.changes.get("switch") if best is not None else None
    wrote_the_best = switch.get("prompt_from") if isinstance(switch, dict) else None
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
        if reason and exp.iteration != wrote_the_best:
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
            if _SAYS_NONE.match(text) or (not cut and crashed_never_measured(hurt)):
                continue  # it counts for its idea, but it is no loss to show
            if text.lower() not in (t.lower() for t in texts[key]):
                texts[key].append(text)
    texts = {key: said for key, said in texts.items() if said}
    if not texts:
        return ""
    ranked = sorted(texts, key=lambda k: (-counts[k], -last_seen[k]))
    picks = [texts[k][-1] for k in ranked[:_DEAD_ENDS_LIMIT]]  # latest phrasing per idea
    return f"{_DEAD_ENDS} this run (do NOT retry): " + "; ".join(picks) + "."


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
    no statement is seen to write it."""
    for part in (codegen.behind_the_answers(code), submit_path_code(code)):
        if components := codegen.components_used(part):
            return components
    return codegen.components_used(code)


_LIBRARY_FUNCTION = re.compile(r"\b(?:np|pd)\.\w+")


def _held_by_best(code: str) -> str:
    """What the best's final submission uses, lower-cased: its estimator with its
    arguments, and on the lines its predictions file is written from the numpy and
    pandas functions, and the classes when that slice parses. Never the whole-code
    fallback, which would credit a probe the submission does not use."""
    path = submit_path_code(code, from_write=True)
    used = [*codegen.components_used(path), *_LIBRARY_FUNCTION.findall(path)]
    return _neutralize_hgb(" ".join([_carried_config(code) or "", *used]).lower())


_PROBA_ASSIGN = re.compile(r"^\s*(\w+)\s*=.*predict_proba")
# A threshold the code found while it ran, so no line of it holds the number.
_TUNED = "tuned"


def _own_cut(code: str) -> tuple[str, set[str]]:
    """The last line behind the answers that cuts a probability, "" without one, and the names
    that hold one there, the average of two models' among them."""
    lines = (codegen.behind_the_answers(code) or "").lower().splitlines()
    write = next((line for line in reversed(lines) if "to_csv" in line), "")
    held: set[str] = set()
    cut = ""
    for line in lines:
        if "proba" not in line and held.isdisjoint(_IDENT.findall(line)):
            continue
        made = _ASSIGN_TARGET.match(line)
        if re.search(r">=?\s*[\w.]", line):
            if line == write or (made and made.group(1) in _IDENT.findall(write)):
                cut = line
        elif made:
            held.add(made.group(1))
    return cut, held


def _carried_threshold(code: str) -> str | None:
    """The decision threshold the winning code APPLIES, or None when it cannot be
    resolved with certainty — a wrong fact is worse than no fact (a live run's
    briefs carried '0.4 already applied' extracted from sweep code while the banked
    threshold was 0.2802). Resolution: take the LAST comparison against
    predict_proba output — same-line, or via a variable the coder assigned from
    predict_proba first (the split idiom `probs_h = model.predict_proba(..)` then
    `(probs_h > 0.4)` hid the banked threshold from the same-line-only check and
    disarmed the re-tune guard in a live run). A literal is the answer; a variable
    is followed to its last literal assignment, or is ``_TUNED`` when anything else
    sets it after that, since the literal is then only where a search began; anything
    else resolves to None. The lines the answers are written from come first. Answers from
    ``predict()`` apply a threshold only where they name it: one that was found and
    printed is still to be applied."""
    handed_in = submit_path_code(code, from_write=True).lower()
    predicts = ".predict(" in handed_in
    lines = code.splitlines()
    proba_vars = {m.group(1).lower() for line in lines if (m := _PROBA_ASSIGN.match(line))}
    own, held = ("", set[str]()) if predicts else _own_cut(code)
    proba_vars |= held
    for line in (*reversed(handed_in.splitlines()), *reversed(lines)):
        low = line.lower()
        if ">" not in low:
            continue
        if "proba" not in low and not any(
            re.search(rf"\b{re.escape(v)}\b", low) for v in proba_vars
        ):
            continue
        literal = _THRESHOLD_LITERAL.search(low)
        variable = _THRESHOLD_VARIABLE.search(low)
        name = variable.group(1) if variable and not literal else ""
        if predicts and low not in handed_in and not (
            name and re.search(rf"\b{name}\b", handed_in)
        ):
            continue
        if literal:
            return _set_by_hand(literal.group(1))
        if name:
            assign = re.compile(rf"^\s*{name}\s*=\s*(0?\.\d+)\s*(?:#.*)?$")
            set_anew = re.compile(rf"(?:^|[:;])\s*(?:\w+\s*,\s*)*{name}\s*(?:,\s*\w+\s*)*=")
            searched = False
            for earlier in reversed(lines):
                match = assign.match(earlier.lower())
                if match:
                    return _TUNED if searched else _set_by_hand(match.group(1))
                searched = searched or set_anew.search(earlier.lower()) is not None
            return _TUNED if searched and line == own else None
        return None  # the LAST proba comparison decides; do not scan further back
    return None


def _set_by_hand(cutoff: str) -> str | None:
    """The threshold as it is written, or None for 0.5, which is where predict() cuts."""
    return None if float(cutoff) == 0.5 else cutoff


def _coerce_bool(value: Any) -> bool:
    """A weak model often emits a boolean field as the STRING "false"/"true" rather than
    a JSON boolean. `bool("false")` is True, so coerce textual booleans by meaning, not
    truthiness."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _name_of(brief: str) -> str:
    """A name for a plan that came without one: its first words, or the lever it pulls where
    they are cut short before the step it orders. They mostly say what it keeps, or why."""
    move = _NEXT_SLOT.split(brief, maxsplit=1)[-1].strip()
    cut, lever = _word_cut(move, 60), lever_class_for_brief(brief)
    ordered = re.match(rf"[^:]+:\s*(?!keep\b)(?:{_ORDERS})\b", move, re.IGNORECASE)
    return cut if cut == move or ordered or lever is None else lever


def _to_decision(args: dict[str, Any], *, read_runs: bool = False) -> SupervisorDecision:
    # A "stop" the model still sends (habit, or a reply recorded before the field went) is
    # never read: only the harness ends a run, so a reply without a brief is malformed.
    brief = str(args.get("brief") or "").strip()
    title = str(args.get("title") or "").strip()
    title = title or _name_of(brief) or "experiment"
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


# A quote ends a field of a call that a model wrote out only where the call goes on or ends behind
# it: "keep the best model's encoding".
_CLOSES = (
    r"(?=\s*(?:,\s*['\"]?\w+['\"]?\s*[=:]"
    r"|,?\s*(?:[}\]]|\)(?!\s*[,.;]|[ \t]+(?-i:[a-z])))|,?\s*$))"
)


def _quoted(quote: str) -> str:
    """A text in these quotes. A setting with quotes of its own, class_weight="balanced", is one
    piece of it."""
    setting = rf"\b\w+\s*=\s*{quote}[^{quote}\n]*{quote}"
    return rf"{quote}(?:{setting}|(?!{setting})[^\\]|\\.)*?{quote}{_CLOSES}"


# brief="...", "title": '...', want_research=false, read_runs=["5fd3a1c2"].
_FIELD = re.compile(
    r"\b(brief|title|want_inspect|want_research|read_runs)['\"]?\s*[=:]\s*"
    rf"(\"\"\"(?:[^\\]|\\.)*?\"\"\"|'''(?:[^\\]|\\.)*?'''|{_quoted(chr(34))}|{_quoted(chr(39))}"
    r"|\[[^\]]*\]|true\b|false\b)",
    re.IGNORECASE | re.DOTALL,
)
_ESCAPED = re.compile(r"\\(u[0-9a-fA-F]{4}|.)", re.DOTALL)
_BREAKS = {"n": "\n", "t": "\t"}


def _unquoted(value: str) -> str:
    quote = next((q for q in ('"""', "'''", '"', "'") if value.startswith(q)), "")
    if not quote:
        return value

    def plain(sign: re.Match[str]) -> str:
        said = sign[1]
        return chr(int(said[1:], 16)) if len(said) > 1 else _BREAKS.get(said, said)

    return _ESCAPED.sub(plain, value[len(quote) : -len(quote)])


_LEVER_SLOT = re.compile(r"\s*[\w/(), -]{3,70}:")


def _written_out(text: str, *, read_runs: bool = False) -> dict[str, Any]:
    """The plan of a reply that wrote it out in place of calling the tool: as that call, or as
    the brief alone. Empty for any other text, such as a thought on what could come next.
    ``read_runs``: whether it may ask for the records of earlier runs in place of a brief."""
    said = re.sub(r"^\s*```\w*\s*|```\s*$", "", text).strip()
    if re.match(r"plan_next\s*\(|\{", said):
        fields: dict[str, Any] = {k.lower(): _unquoted(v) for k, v in _FIELD.findall(said)}
        if _ends_early(fields.get("brief", "")):
            fields = {}
        for plan in (_as_json(said), fields):
            if plan.get("brief") or (read_runs and _run_ids(plan.get("read_runs"))):
                return plan
        return {}
    opens = _NEXT_SLOT.match(said) or (_SO_FAR_CLAIM.match(said) and _NEXT_SLOT.search(said))
    # A plan names its lever there: "next: ensembling: ...". A question or a thought does not.
    return {"brief": said} if opens and _LEVER_SLOT.match(said, opens.end()) else {}


def _ends_early(brief: str) -> bool:
    """Whether a brief was read only up to a quote inside it: a bracket or a quote stays open."""
    return brief.count('"') % 2 == 1 or any(brief.count(a) > brief.count(b) for a, b in _PAIRS)


_PAIRS = (("(", ")"), ("[", "]"), ("{", "}"))


def _as_json(said: str) -> dict[str, Any]:
    """The fields of a call written as JSON, whole or under what stands around its arguments."""
    around = ("function", "plan_next", "arguments", "parameters", "input")
    try:
        plan = json.loads(said, strict=False)
        while isinstance(plan, dict):
            inside = [plan[k] for k in around if isinstance(plan.get(k), dict | str)]
            deeper = next((x for x in inside if isinstance(x, dict) or x.lstrip()[:1] == "{"), None)
            if deeper is None:
                return plan
            plan = json.loads(deeper, strict=False) if isinstance(deeper, str) else deeper
    except ValueError:
        pass
    return {}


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
            blocks = (
                _technique_table(recent, metric, handed_in=True),
                _lever_ledger(history, metric, wide=_has_a_wide_column(data_summary)),
            )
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




def _validation_trail(exp: Experiment, family: str) -> str:
    """The within-session validation scores the Critic reads too, in order — the
    knowledge that otherwise dies with the session (every IMPROVE attempt that lost,
    and how far a FAILED session actually got before it died)."""
    scores = dossier.build(exp).val_trail
    # One value adds nothing beyond the final score, but where a prompt session's checked
    # score stands alone.
    if len(scores) < 2 and not family.startswith("prompt"):
        return ""
    trail = " -> ".join(f"{score:.4f}" for score in scores)
    return f" (val tries: {trail})" if trail else ""


# A move that RE-TUNES the threshold (a tuning word within reach of "threshold"),
# as opposed to one that merely KEEPS it as context ("grid-search depth, keeping
# the 0.28 threshold") — proximity-bounded to avoid the over-blocking failure mode.
# "tuned" says what the best has, and "instead of tuning" is no order either.
_THRESHOLD_TUNING_MOVE = re.compile(
    r"(?<!instead of )(?<!rather than )(?<!not )(?<!without )(?<![\w-])(?:re-?|fine-)?"
    r"(?:tun|optimi|refin|sweep|adjust)\w*\b(?<!ed)\W{1,20}"
    r"(?:(?:the|a|its|decision|classification|probability)\W{1,5}){0,3}threshold"
    r"|threshold\W{1,20}(?:tun|optimi|refin|sweep|adjust)\w*\b(?<!ed)"
)
# The same order on its own lever, where nothing says to tune: "use a tuned threshold", "a cutoff
# that maximizes f1". Another number for it is a new step.
_THE_BEST_CUTOFF = re.compile(
    r"\b(?:adjusted|best|optimal|optimi[sz]ed|refined|swept|tuned)"
    r"(?: (?:classification|decision|f1|probability))* (?:threshold|cut-?off)|\btunedthreshold"
    r"|(?:threshold|cut-?off)(?:[^.;:,]|\.(?=\d)){0,60}"
    r"\b(?:best|highest|maximi[sz]\w*|optimal|tuned)\b"
)
# One threshold for each group of rows, or one for a model that is trained in another way. The
# splits and seeds of a check are no groups of rows, and "the last try was a duplicate" orders none.
_GROUP = (
    r"(?!the\b|(?:of (?:the |these )?(?:\w+ )?)?"
    r"(?:bootstrap|candidate|cv|fold|random|repeat|sample|seed|split|step|threshold|cut-?off))"
)
_ANOTHER_CUTOFF = re.compile(
    r"calibrat|focal|resampl|(?:over|under)sampl|sample_weight|smote|\b1:1\b"
    r"|(?<!\ba )(?<!\bthe )(?<!\bno )(?<!\bany )\bduplicat(?:e|ing) "
    r"(?!(?:the )?(?:best|last|prev|same|submi|result|answer|tr[iy]))"
    r"|(?<!\bno )(?<!\bany )\bduplicated (?:[\w-]+ ){0,2}(?:rows|samples|examples|records)\b"
    r"|\b(?:own|separate) (?:\w+ ){0,2}(?:threshold|cut-?off|model)"
    rf"|\bper[ -]{_GROUP}\w+ (?:threshold|cut-?off)"
    r"|(?:(?:threshold|cut-?off)s?(?: \w+){0,3} (?:per|for (?:each|every))|(?:^|[:;,]) ?for (?:each"
    rf"|every)) {_GROUP}(?!value(?! of))"
)
# Picked on all the training rows, and not on the one validation split.
_OUT_OF_FOLD = re.compile(r"out[-_ ]of[-_ ]fold|\boof|cross_val_predict")
# Weighting the classes: neither "imbalanced" nor the score balanced_accuracy asks for it, nor a
# class such as BalancedRandomForestClassifier, nor "1:4 instead of balanced".
_SETS_WEIGHTS = re.compile(
    r"class_weight|(?<!im)(?<!instead of )(?<!rather than )balanced(?![a-z]|[ _-]accuracy)"
)
# Code that weighs them: class_weight="balanced", or the same in a dict of settings.
_HAS_WEIGHTS = re.compile(r"class_weight['\"]?\s*[=:]\s*(?!none\b)")
_COLUMN_ASSIGN = re.compile(r"\[['\"](\w+)['\"]\]\s*=(?!=)")
_SNAKE_PARAM = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")  # learning_rate, l2_regularization
# One setting: HistGradientBoosting has max_iter where the other boosters have n_estimators.
_ROUNDS = {"max_iter", "n_estimators"}
# What a move says stays as it is, up to the change it orders.
_STAYS = re.compile(
    r"""
    \bbest\s\w+\suses\b                                           # "the best model uses a; ..."
      (?: (?!\s(?:but|then|so|add|use)\s) [^;:.\n] | \.(?=\w) )* (?=;)
    | \b(?:keep|retain|preserv|maintain)\w*\b
      (?! \s(?!(?:existing|everything|remaining)\b)[\w-]+ing\s )  # "keep tuning a" is an order
      (?: \((?:[^()]|\([^()]*\))*\) | [^();,:.\n] | \.(?=\d) )*?  # "(one-hot, lr 0.05)" whole
      (?= [;,:\n] | \.(?!\d) | $
        | \sand\s(?!(?:the\s)?\d)                                 # "and 0.35 threshold" stays
        | \s(?:but|then|so|while|with|plus|by|except)\s
        | \s(?:add|use|adding|applying|swapping|training|tuning|using)\s
        | \s[+\u2014\u2013-]\s (?!                                # "the a + b pipeline" stays
            (?: (?!\b(?:an?|the|in|on|of|to|for|as)\b) [^();,.] )* \b(?:pipeline|model|setup)\b )
      )
    """,
    re.VERBOSE,
)
# The clause that says what is so already. A second plan opens with the reason it was sent back
# for: "class_weight is already set, so ...".
_IN_CLAUSE = (
    r"(?:(?!\s(?:so|but|then|and|as|since|because|that|which|where|while)\s)"
    r"(?:\([^()]*\)|[^.;:,\n()]|\.(?=\d)))*"
)
_ALREADY = re.compile(rf"{_IN_CLAUSE}(?<!\bthe )(?<!\ban )(?<!\bits )\balready\b{_IN_CLAUSE}")
# Two names a move joins into one new feature: "a * b", "a-to-b", "a per b", "the ratio of a to
# b", "an a to b ratio", "an a and b interaction", "divide a by b". Where the words can also
# say something else ("add a to the best pipeline"), the second one is no article.
_NAME = r"(?!(?:the|an?|another|its|your|our|one)\b)(\w+)"
_JOINED = tuple(
    re.compile(pattern)
    for pattern in (
        r"(\w+)\s*(?:[*/\u00d7]|-(?:to|per|x)-|\b(?:x|per|times|(?:divided|multiplied) by)\b)"
        rf"\s*(?={_NAME})",
        r"\bratio of (\w+) (?:to|over) (?:(?:the|an?|its) )?(\w+)",
        r"\b(?:ratio|product|interaction|difference) (?:of|between) (\w+) (?:and|with) "
        r"(?:(?:the|an?|its) )?(\w+)",
        rf"(\w+) (?:to|over) {_NAME} ratio\b",
        rf"(\w+) (?:and|with|by) {_NAME} (?:ratio|product|interaction|difference)\b",
        rf"\b(?:divid|multipl|combin)\w* (\w+) (?:by|and|with) {_NAME}",
    )
)


def _without_facts(move: str) -> str:
    """The move without what it says is so already."""
    return _ALREADY.sub(" ", move) if "already" in move else move


def _ordered(move: str) -> str:
    """The move without what it says it keeps, or is so already."""
    return _STAYS.sub(" ", _without_facts(move))


def _rebriefed_column(column: str, move: str, code: str) -> str | None:
    """Which column of the best a move that names this one asks for again, or None. A feature
    the move makes from this column and another is a new one, unless the best makes a column
    from the two already."""
    text = re.sub(r"['\"`]", "", move.replace(column.lower(), "THIS"))
    text = re.sub(r"_(per|x|times|to)_", r" \1 ", text)
    text = re.sub(r"_(ratio|interaction)\b", r" \1", text)
    pairs = [m.groups() for pattern in _JOINED for m in pattern.finditer(text)]
    others = {a if b == "THIS" else b for a, b in pairs if "THIS" in (a, b)}
    if not others:
        return column
    for made in _NEW_COLUMN.finditer(code):
        sides = set(_COLUMN.findall(made.group(3).lower()))
        if column.lower() in sides and sides & others:
            return made.group(2)
    return None


def _recommissions_banked_work(brief: str, carried: Experiment | None) -> str | None:
    """The reason a brief re-commissions work the carried best already contains, or
    None when the move is genuinely new. Three deterministic checks, each from a
    live duplicate: class_weight briefed when the final model already sets it; the
    already-searched grid re-briefed with no new dimension; an engineered feature
    the carried pipeline already builds briefed as an addition. Each judges a brief on its
    own lever or on none. What the brief keeps is not judged, nor a column it makes a new
    feature from."""
    code = dossier.code_that_ran(carried) if carried is not None else None
    if carried is None or code is None:
        return None
    said = _move_text(brief)
    move = _ordered(said)
    lever = lever_class_for_brief(brief)
    weighs = lever in (None, "imbalance-or-threshold")
    config = (_carried_config(code) or "").lower()
    threshold = _carried_threshold(code)
    if _OUT_OF_FOLD.search(move) and not _OUT_OF_FOLD.search(code.lower()):
        # Other rows give another number. All of the session is read, for it can have found its
        # own out of fold and typed it.
        threshold = None
    cuts = _THRESHOLD_TUNING_MOVE.search(move) or (
        lever in _THRESHOLD_LEVERS
        and not _WEIGHTS_MOVE.search(move)
        and _THE_BEST_CUTOFF.search(move)
    )
    # A vote or a blend is told by its classes alone, so the settings of its parts are read too.
    config += "\n" + codegen.final_settings(code).lower()
    has_weights = weighs and _HAS_WEIGHTS.search(config)
    if has_weights and _SETS_WEIGHTS.search(move) and (threshold or not cuts):
        return "class_weight is already set in the carried best's final model"
    if (
        weighs
        and threshold
        and cuts
        and not _ANOTHER_CUTOFF.search(move)
        and not any(m in move for m in ("class_weight", "scale_pos_weight", "smote", "resampl"))
    ):
        # A tuned threshold is already applied in the banked best — re-tuning it
        # deterministically re-produces the incumbent (two live iterations burned
        # on exactly this before the check existed).
        number = "" if threshold == _TUNED else f" ({threshold})"
        return (
            f"a tuned decision threshold{number} is already applied in the "
            "carried best; re-tuning it re-produces the incumbent — name a different "
            "technique"
        )
    grid = _finished_grid(carried)
    if grid and lever in (None, "hyperparameter-search"):
        # A brief with no lever class is judged too: live briefs labeled these moves with
        # the ladder rung ("refine-best:") instead of a class, sailing past a
        # class-gated check while literally naming the already-searched params.
        searched = set(grid.lower().split("/"))
        if searched & _ROUNDS:
            searched |= _ROUNDS

        def searches_again(text: str) -> bool:
            named = set(_SNAKE_PARAM.findall(text))
            return named <= searched if named else "hyperparamet" in text or "grid" in text

        # The order alone can look vague where the brief is not: "keep max_bins=32 and raise
        # the rounds" names no parameter of its own.
        if searches_again(said) and searches_again(move):
            return (
                f"a {grid} grid was already searched on the carried best; name a NEW "
                "search dimension or pull a different lever"
            )
    handed_on = _handed_on(carried) if lever in (None, "interactions-or-ratios") else ""
    for column in _COLUMN_ASSIGN.findall(handed_on):
        if len(column) >= 6 and column.lower() in move:
            again = _rebriefed_column(column, move, handed_on)
            if again is not None:
                return f"the engineered feature '{again}' already exists in the carried best"
    return None


def _handed_on(best: Experiment) -> str:
    """The code of a try as the next session is given it."""
    try:
        return dossier.to_build_on(best)[0] or ""
    except Exception:  # code that cannot be read goes on whole
        return dossier.code_that_ran(best) or ""


_NUMERIC = re.compile(r"^Numeric: (.+)\.$", re.MULTILINE)
# What a move leaves out, up to its reason or the next order.
_LEAVES_OUT = re.compile(
    r"\b(?:drop|remove|exclude|discard|leave out)\b(.*?)"
    r"(?=[.;:](?:\s|$)|$|\s(?:as|because|for|from|in order|since|so|to|which)\s)"
)
# A choice of columns by a measure, which can leave out more than the ones it names.
_BY_A_MEASURE = re.compile(r"importance|\bk ?best|kbest|frommodel|\brfe|variance|\btop[ -]\w+")
_CLAUSE = re.compile(r"[.;:,](?:\s|$)|\s(?:but|so|then)\s")
# The words that such an order can hold beside the columns' names.
_A_COLUMN = re.compile(
    r"\([^)]*\)|\b(?:the|this|these|it|them|both|two|three|and|columns?|features?|identifiers?|ids?"
    r"|numeric|categorical|raw|noise|noisy|entirely|completely|low-signal)\b|\W"
)


def _drops_what_is_gone(
    brief: str, data_summary: str, history: list[Experiment], carried: Experiment | None
) -> str | None:
    """The reason a brief that only leaves out columns names none that is still in, or None: in
    the best, or while nothing has beaten the baseline in the best-scored try. The next session
    starts from nothing then, and can only make that try's answers again. Read off the code its
    answers rest on, by the columns' names."""
    said = _move_text(brief)
    move = _ordered(said)
    if lever_class_for_brief(brief) != "feature-selection" or _ANOTHER_ORDER.search(move):
        return None
    numeric, words = _NUMERIC.search(data_summary), _CARDINALITIES.search(data_summary)
    columns = numeric[1].split(", ") if numeric else []
    columns += [each.rpartition("=")[0] for each in (words[1].split(", ") if words else [])]
    names = {c: rf"(?<!\w){re.escape(c.lower())}(?!\w)" for c in columns}
    named = [c for c, name in names.items() if re.search(name, move)]
    built_on = carried or best_of_run([e for e in history if not _was_floor_banked(e)])
    left_out = _LEAVES_OUT.findall(move)
    if not named or not left_out or built_on is None:
        return None
    # Read in what it keeps too: "keep the top 8". Behind the column's name it is the reason.
    them = "|".join([r"^\W*its?\b", *(names[column] for column in named)])
    if any(_BY_A_MEASURE.search(re.split(them, each)[0]) for each in _CLAUSE.split(said)):
        return None
    # An order that names anything else asks for more than these columns.
    if any(_A_COLUMN.sub("", re.sub("|".join(names.values()), "", each)) for each in left_out):
        return None
    code = _handed_on(built_on)
    if len(set(_ASKED.findall(code))) > 1:
        return None  # one model of a blend can go without a column that another has
    its_model = _neutralize_hgb((codegen.final_model(code) or "").lower())
    swapped = [*map(re.escape, _LEVER_MARKERS["model-swap"]), _BY_HAND["model-swap"].pattern]
    if carried is None and re.search("|".join(swapped), its_model):
        return None  # without a best the next session starts with the baseline's model
    for column in named:
        name = rf"['\"]{re.escape(column)}['\"]"
        # Named once more, it is still in: in another list, or in a number made of it.
        still = re.sub(
            rf"!= ?{name}|not in ?[\[({{][^\])}}\n]*{name}[^\])}}\n]*|\.remove\({name}\)"
            rf"|\.drop\((?:columns ?= ?)?\[?[^\])\n]*{name}[^\])\n]*",
            "",
            code,
        )
        if still == code or re.search(name, still):
            return None
    whose = "the carried best" if carried is not None else f"iteration {built_on.iteration}"
    return (
        f"{' and '.join(named)} {'is' if len(named) == 1 else 'are'} already left out in {whose}, "
        "so this only makes its answers again; name a different technique"
    )


def _move_text(brief: str) -> str:
    """The move part of a brief, lowercased, as _grounded_brief takes it: text after
    "next:", or the brief with any leading so-far claim stripped (the claim is discarded
    before the coder ever sees it, so guards must not judge it). The dead ends behind it, in
    the harness's words or the model's own, are no part of it."""
    match = _NEXT_SLOT.search(brief)
    move = brief[match.end() :] if match else _SO_FAR_CLAIM.sub("", brief, count=1).strip()
    return move.lower().partition(_DEAD_ENDS.lower())[0]


# The facts code puts before the move. The best one's title stands in them, and it can hold a
# "next:" of its own.
_FACTS = re.compile(r"\s*so far:.*?\.\s+(?=next\s*:)", re.IGNORECASE | re.DOTALL)


def _without_the_facts(brief: str) -> str:
    facts = _FACTS.match(brief)
    return brief[facts.end() :] if facts else brief


# A move that keeps several parts: "keep the log target with encoded names, parsed sizes, and the
# one-hot columns, then ...". A further part opens with an article or with what was done to it.
_KEPT_PART = (
    r"(?:\([^()]*\)|[^();:,.\n]|\.(?=\w))*?"
    r"(?=[;:,\n]|\.(?!\w)|$|\s(?:and|but|then|so|by|with|plus)\s)"
)
_KEEPS_ALL = re.compile(
    r"\b(?:keep|retain|preserv|maintain)\w*\s"
    rf"(?!(?!(?:existing|everything|remaining)\b)[\w-]+ing\s){_KEPT_PART}"
    r"(?:(?:,(?:\sand)?|\s(?:and|with|plus))\s"
    r"(?!(?:the|its) (?:(?:only|one|new|single) (?:(?:\w+ ){0,2}is|(?:\w+ )?(?:change|move|order"
    r"|step))|change)\b|(?:added|embed|feed|need|seed)\b)"
    rf"(?:the|its|all|current|existing|[\w/-]+ed)\b{_KEPT_PART})+"
)


# What a move rules out and its reason, each up to the order behind it: "no gain is left in it, so
# fit ...", "instead of one-hot use ...", "hypothesis: ... change: ...".
_ORDERS = (
    "add|apply|average|blend|build|calibrate|choose|combine|compute|create|drop|encode|fit|impute"
    "|keep|lower|move|optimi[sz]e|oversample|parse|pick|raise|remove|replace|run|search|set|stack"
    "|swap|sweep|switch|take|target-encode|train|try|tune|use|weigh|weight the|wrap"
)
# Beside leaving out columns: another change, or another try to change.
_ANOTHER_ORDER = re.compile(
    rf"\b(?:(?!(?:drop|keep|remove)\b)(?:{_ORDERS})|bring|iteration|log|prune|put|restore|select)\b"
)
_ASKED = re.compile(r"(\w+)\.predict(?:_proba)?\(")
_RULED_OUT = re.compile(
    rf"\bno\b(?:(?!\s(?:so|but|then|and (?:{_ORDERS}))\b)[^.;:,])*"
    rf"(?:(?:,\s(?!(?:so|but|then|{_ORDERS})\b)[\w/-]+(?:\s[\w/-]+){{0,2}})*"
    rf",?\sor\b(?!\s(?:{_ORDERS})\b)[^.;:,]*)?"
    rf"|\b(?:instead of|rather than)\s[^\s.;:,]+(?:(?!\s(?:{_ORDERS})\b)[^.;:,])*"
    r"|\b(?:not|without)\b[^.;:,]*"
    r"|\bleav(?:e|ing)\b[^.;:,]*\b(?:alone|as (?:it is|they are|is)|unchanged|untouched)\b"
    r"|\b(?:reason|(?:the )?hypothesis)(?: is\b|:)(?:(?!\b(?:change|move|order|step):).)*",
    re.DOTALL,
)
# In front of any order the first comma ends what a move goes without: "no gain is left in it,
# LightGBM next". Behind one it is a list, up to the next order: "fit the default model, no class
# weights, threshold tuning and target encoding yet". An idea that is wrongly read as ruled out
# stays in view, one that is wrongly read as ordered is gone.
_FIRST_ORDER = re.compile(rf"\b(?:baseline|{_ORDERS})\b")
_LISTED = rf"(?:(?!\s(?:so|but|then|and (?:{_ORDERS}))\b)[^.;:,])*"
_NONE_OF = re.compile(rf"\b(?:no|without)\b{_LISTED}")
_GOES_WITHOUT = re.compile(
    rf"\b(?:no|without)\b{_LISTED}"
    rf"(?:,(?!\s(?:and\s)?(?:so|but|then|just|only|{_ORDERS})\b){_LISTED})*"
)


def its_move(brief: str) -> str:
    """What a stored brief orders, in small letters: the Supervisor's own move, without what
    code wrote around it, the names of the lever classes, all that it says it keeps or goes
    without, and its reason."""
    move = _ordered(_KEEPS_ALL.sub(" ", _technique_mentions(_without_the_facts(brief))))
    if first := _FIRST_ORDER.search(move):
        move = move[: first.end()] + _GOES_WITHOUT.sub(" ", move[first.end() :])
    return _RULED_OUT.sub(" ", move)


_PLAIN_FIRST = re.compile(r"\W*baseline\s*:")


def ideas_taken(ideas: Sequence[str], title: str, brief: str) -> list[str]:
    """The ideas of the papers that a table's try was sent for, none where it is the plain first
    model. The title names the one step of its try, where a brief can speak of one that the best
    has already."""
    if _PLAIN_FIRST.match(_move_text(_without_the_facts(brief))):
        return []
    lever = lever_class_for_brief(brief)
    by_title = taken_up(ideas, its_move(title), lever=lever)
    return by_title or taken_up(ideas, its_move(brief), lever=lever)


def last_step_question(brief: str) -> str:
    """The question to the Eval Builder of a Supervisor that asked for a look with this brief."""
    move = _NEXT_SLOT.sub("", _without_the_facts(brief), count=1).split("Known dead ends", 1)[0]
    return str(_PROMPTS["last_step_question"].format(move=" ".join(move.split()).rstrip(".")))


def stuck_question(tries: Sequence[Experiment]) -> str:
    """Code's own question to the Eval Builder, where the tries since the best did not help."""
    titles = (_word_cut(" ".join(t.candidate.description.split()), 60) for t in tries[-2:])
    return str(_PROMPTS["stuck_question"].format(tries="; ".join(titles) or "none finished"))


def _technique_mentions(text: str) -> str:
    """The move part of a brief where a marker mention means the TECHNIQUE itself:
    class tags are removed, what the move says is so already, and words that only end like
    "ratio" (configuration). Without this the guard over-fired on every brief:
    'imbalance-or-threshold' (the class name the prompt REQUIRES) and the so-far's
    'decision threshold ... already applied' both contain the 'threshold' marker."""
    move = _without_facts(_neutralize_hgb(_move_text(text)).replace("ration", " "))
    for lever in _LEVER_MARKERS:
        move = move.replace(lever, " ")
    return move


def _asked_for(brief: str) -> str:
    """The techniques a brief asks for, not those it goes without, "no threshold change". In
    front of its first order a comma ends them: "no missing values, a RandomForest next"."""
    move = _technique_mentions(brief)
    bare = _NONE_OF.sub(lambda said: " " * len(said.group()), move)
    at = first.end() if (first := _FIRST_ORDER.search(bare)) else len(move)
    return bare[:at] + _GOES_WITHOUT.sub(" ", move[at:])


def _recommissions_a_measured_lost_technique(
    brief: str, history: list[Experiment], carried: Experiment | None
) -> str | None:
    """The reason a move re-commissions a SPECIFIC technique already measured this
    run that did not beat the best, or None. Matched via the technique marker in
    both the move and a prior experiment's HYPOTHESIS (its brief) — hypothesis, not
    code, because every session's code contains the carried pipeline's markers.
    Only strictly-losing priors count: re-refining the winning technique stays
    legitimate, so a marker the best's own submission holds is skipped, and so is one
    the best's code has where a brief, the move or the prior's, only keeps it. What a
    try handed in is settled by its score, and what its brief asked for only where that
    ran. A try that broke a bar lost whatever it scored, also while nothing has beaten
    the baseline. A brief on one lever is not judged by a word of another, but for a
    model that a try on that same lever lost with."""
    best = _holdout_score(carried) if carried is not None else None
    if best is None and not any(STAMP in exp.candidate.changes for exp in history):
        return None
    move = _asked_for(brief)
    best_code = dossier.code_that_ran(carried) if carried is not None else None
    held = _held_by_best(best_code) if best_code is not None else ""
    in_best = _neutralize_hgb(best_code.lower()) if best_code is not None else ""
    ordered = lever_class_for_brief(brief)
    for lever, markers in _LEVER_MARKERS.items():
        for marker in markers:
            # An estimator a brief keeps has to be the one the best hands in: held has it.
            read = _ordered if marker in in_best and lever != "model-swap" else str
            if marker not in read(move) or marker in held:
                continue
            for exp in reversed(history):
                if exp is carried or exp.result is None or exp.result.metrics is None:
                    continue
                if not exp.result.succeeded:
                    continue
                if ordered not in (None, lever) and (
                    lever not in _MODEL_LEVERS
                    or lever_class_for_brief(exp.hypothesis or "") != ordered
                ):
                    continue
                # Match against the prior brief AND the prior session's SUBMITTED
                # final estimator: a lever pulled as unbriefed in-session drift
                # (live: a GB swap recorded only in Findings) is settled by its
                # holdout stamp just the same, and was invisible to a
                # hypothesis-only check.
                code = exp.candidate.changes.get("code")
                config = (_carried_config(code) or "") if isinstance(code, str) else ""
                # A forest inside a vote that lost was never measured alone, nor the step behind
                # a model, and of two that it can have been nobody knows which was.
                alone = "" if " or " in config else re.split(r" of |, then ", config)[0]
                submitted = _neutralize_hgb(alone.lower())
                asked = "" if _never_ran(exp) else read(_asked_for(exp.hypothesis or ""))
                if marker in asked or marker in submitted:
                    if broke := exp.candidate.changes.get(STAMP):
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


_MOVE_FLOAT = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)?\.\d{2,}")
# "keep the best features and 0.35 threshold": that number is a cutoff, not a score.
_CUTOFF_BEFORE = re.compile(r"(?:threshold|cutoff)(?: of| at| to)?[ =(]*$")
_CUTOFF_AFTER = re.compile(r"\s(?:decision |probability )?(?:threshold|cutoff)")
_SCORE_CLAIM_CONTEXT = (
    "best",
    "previous",
    "achieved",
    "scored",
    "top-performing",
    "top performing",
    "winning",
)


def _quotes(number: str, percent: bool, score: float, least: float = 0.0) -> bool:
    """Whether a number in a brief is this score, rounded to the decimals written or within
    ``least``: "83.24%" is 83.24 or 0.8324. The pattern reads no minus sign, and an r2 can be
    below 0."""
    said, digits = float(number.replace(",", "")), len(number.split(".")[1])
    read = [(said, digits)] + [(said / 100, digits + 2)] * percent
    return any(abs(n - abs(score)) <= max(least, 0.5 * 10**-d) + 1e-9 for n, d in read)


# What says that a number was measured inside a session, a prompt run's SAMPLE among it.
_ON_VALIDATION = re.compile(r"\b(?:val(?:idation)?|sample)(?![a-z])")
_SENTENCE_ENDS = re.compile(r"(?<=[.;:?!])\s")


def _move_lint(
    brief: str, *, baseline_score: float, carried: Experiment | None, told: str = ""
) -> str | None:
    """The reason a move is ill-formed, or None. Two deterministic checks from a
    live brief that steered a wasted iteration: (a) two lever classes fused into
    one move; (b) a score claimed as best/previous that is neither the banked best
    nor the baseline, rounded to as many decimals as were written (a hallucinated or
    validation-split number). A number the move calls a validation score passes where it
    is one of the best's own, and one that stands in what the Supervisor was ``told`` of the
    ideas and by the Eval Builder is quoted and not made up."""
    move = _move_text(brief)
    classes = _levers_ordered(move)
    if len(classes) >= 2:
        return f"the move names two lever classes ({' and '.join(classes[:2])}); brief exactly ONE"
    known = {round(baseline_score, 4)}
    known |= {float(number.replace(",", "")) for number in _MOVE_FLOAT.findall(told)}
    if carried is not None and carried.result is not None and carried.result.metrics is not None:
        known.add(round(carried.result.metrics.primary_value, 4))
    trail = dossier.build(carried).val_trail if carried is not None else []
    for match in _MOVE_FLOAT.finditer(move):
        context = move[max(0, match.start() - 30) : match.start()]
        if not any(word in context for word in _SCORE_CLAIM_CONTEXT):
            continue
        if _CUTOFF_BEFORE.search(context) or _CUTOFF_AFTER.match(move, match.end()):
            continue
        said = match.group(), move.startswith("%", match.end())
        # "validation MAE drops below the current best of 177.66"
        sentence = _SENTENCE_ENDS.split(move[: match.start()])[-1]
        before = max(context, sentence, key=len)
        measured = _ON_VALIDATION.search(before + move[match.end() : match.end() + 16])
        if measured and any(_quotes(*said, score) for score in trail):
            continue
        if not any(_quotes(*said, score, 0.0005) for score in known):
            return (
                f"the move claims a best/previous score ({match.group()}) that is neither "
                "the banked best nor the baseline"
            )
    return None


# One canonical, safe move per lever class — used ONLY when the model twice fails
# to produce a novel brief and the harness must compose one itself.
_CANONICAL_MOVES: dict[str, str] = {
    "categorical-encoding": (
        "frequency-encode the highest-cardinality categorical column whose values repeat "
        "instead of one-hot"
    ),
    "imbalance-or-threshold": "train with class_weight='balanced' on the current best pipeline",
    "feature-selection": (
        "drop the features whose permutation_importance on at most 1,000 rows of the validation "
        "split is not above zero, and re-measure"
    ),
    "interactions-or-ratios": "add one ratio feature between the two strongest numeric columns",
    "hyperparameter-search": "grid-search learning_rate and max_depth on the current best model",
    "model-swap": "swap the estimator for XGBClassifier with defaults, same preprocessing",
    "ensembling": "soft-vote the current best model with a LogisticRegression on the same features",
    "numeric-transform": "quantile-transform the most skewed numeric column",
}
# The two of them that only labels can take, in words for a number.
_NUMBER_MOVES: dict[str, str] = {
    "model-swap": "swap the estimator for XGBRegressor with defaults, same preprocessing",
    "ensembling": (
        "average the current best model with a Ridge in a VotingRegressor on the same features"
    ),
}


# Levers on the decision threshold, not the ranking: no-ops on a threshold-free
# metric.
_THRESHOLD_LEVERS = frozenset({"imbalance-or-threshold"})


def _dead_levers(metric: str) -> frozenset[str]:
    """The lever classes that cannot help this score: class weights and a cutoff on a number
    and on a score read from probabilities."""
    if metric in REGRESSION_METRICS or threshold_free(metric):
        return _THRESHOLD_LEVERS
    return frozenset()


def _weights_cost(metric: str) -> bool:
    """Whether class weights work against this score. Accuracy counts every row alike, as micro
    and weighted averages about do. Precision counts the false alarms that weights add on a rare
    label. A threshold gains next to nothing there, or precision for nearly all of the finds."""
    name = split_name(metric)[0]
    alike = name == "accuracy" or name.endswith(("_micro", "_weighted"))
    return alike or name.startswith("precision")


_BALANCE = re.compile(r"^Class balance: (.+)\.$", re.MULTILINE)
_SHARE = re.compile(r": (\d+)%(?=, |$)")


def _even_labels(data_summary: str, labels: int | None) -> bool:
    """Whether the labels are about equally common, each within a tenth of an even share, so
    that weights change next to nothing. The data summary names the six most common of them;
    ``labels`` is how many there are."""
    line = _BALANCE.search(data_summary)
    shares = [float(share) for share in _SHARE.findall(line.group(1))] if line else []
    if not shares:
        return False
    if (unseen := (labels or 0) - len(shares)) > 0:
        shares.append((100 - sum(shares)) / unseen)
    even = 100 / max(labels or 0, len(shares))
    return all(0.9 * even <= share <= 1.1 * even for share in shares)


# The two halves of that lever, in the words of a move.
_CUTOFF_MOVE = re.compile(r"threshold|cut-?off")
_WEIGHTS_MOVE = re.compile(r"weigh|(?<!im)balanced|smote|(?:over|under|re)-?sampl")
# Weights end a clause too: "class_weight='balanced' at the usual threshold" asks for them.
_CLAUSE_ENDS = re.compile(
    rf"[;:,\n]|\.(?!\d)|\s(?:so|and|then|but|with)\s|{_WEIGHTS_MOVE.pattern}"
)
_ASKS_FOR = re.compile(
    r"(?<!validation )(?<!training )"
    r"\b(?:tun|optimi|refin|sweep|adjust|search|set|pick|choos|lower|rais|appl|us[ei])\w*\b(?<!ed)"
)
_RULES_OUT = re.compile(r"\b(?:no|not|never|cannot|without|instead of|rather than)\b|n't\b")


def _orders_a_cutoff(move: str) -> bool:
    """Whether a move orders a decision threshold: it asks for one, or names one and weighs
    nothing. One it rules out ("instead of tuning a threshold") is no order."""
    weighs = _WEIGHTS_MOVE.search(move) is not None
    for cutoff in _CUTOFF_MOVE.finditer(move):
        clause = _CLAUSE_ENDS.split(move[: cutoff.start()])[-1]
        if not _RULES_OUT.search(clause) and (not weighs or _ASKS_FOR.search(clause)):
            return True
    return False


def dead_lever_reason(brief: str, metric: str, *, multiclass: bool = False) -> str | None:
    """Why this brief commissions a lever that CANNOT move this metric, or None.

    A guard, not only a prompt note: the note alone did not stop the model.
    """
    lever = lever_class_for_brief(brief)
    if lever not in _THRESHOLD_LEVERS:
        return None
    if metric in REGRESSION_METRICS:
        return (
            f"{lever} cannot move {metric}: the answer is a number, so there are no labels "
            "to weigh and no decision threshold to tune"
        )
    if threshold_free(metric):
        return (
            f"{lever} cannot move {metric}: it is scored from ranked "
            "probabilities, so changing a decision threshold is measurably a "
            "no-op and class weighting is close to one"
        )
    if multiclass and _orders_a_cutoff(_ordered(_move_text(brief).replace(lever, ""))):
        return (
            "with three labels or more the answer is the likeliest label, so there is no "
            "single decision threshold to tune"
        )
    return None


_COLUMNS = re.compile(r"^Features \(\d+\): (\d+) numeric, (\d+) categorical\.", re.MULTILINE)


def canonical_moves(
    metric: str, *, labels: int | None = None, data_summary: str = ""
) -> dict[str, str]:
    """The fallback lever menu for this score and this data. The levers that cannot help are
    left out, and so are the ones the data holds no column for. A number gets its own words
    where a move is one for labels."""
    moves = _CANONICAL_MOVES | (_NUMBER_MOVES if metric in REGRESSION_METRICS else {})
    dead = set(_dead_levers(metric))
    if _weights_cost(metric) or _even_labels(data_summary, labels):
        dead |= _THRESHOLD_LEVERS
    if columns := _COLUMNS.search(data_summary):
        numeric, categorical = map(int, columns.groups())
        dead |= {"categorical-encoding"} if not categorical else set()
        dead |= {"numeric-transform"} if not numeric else set()
        dead |= {"interactions-or-ratios"} if numeric < 2 else set()
    return {k: v for k, v in moves.items() if k not in dead}


_CARDINALITIES = re.compile(r"^Categorical \(cardinality\): (.+)\.$", re.MULTILINE)
_TRAIN_ROWS = re.compile(r"^Rows: (\d+) train", re.MULTILINE)
_MANY_VALUES = 30  # one-hot makes as many thin columns of them


def _has_a_wide_column(data_summary: str) -> bool:
    """Whether a column of words holds so many values that one-hot is no answer to it. Where they
    hardly repeat it is an id, a text or a number read as text, and no encoder helps."""
    found, rows = _CARDINALITIES.search(data_summary), _TRAIN_ROWS.search(data_summary)
    each = [int(values) for values in re.findall(r"=(\d+)(?=, |$)", found[1])] if found else []
    most = int(rows[1]) / 2 if rows else math.inf
    return any(_MANY_VALUES < values <= most for values in each)


def run_ledger(history: list[Experiment], *, wide: bool = False) -> ledger.Ledger:
    """This run's tried/untried record. One definition of "already attempted",
    shared by the fallback move and anything downstream that needs it. A lever a try was sent
    for is tried where its change ran, too: a blend or a ratio written by hand has no name a
    marker knows. ``wide``: the table has a column of many values, and the one-hot that every
    session starts with is then no try of another encoding."""
    encoders = _LEVER_MARKERS["categorical-encoding"]
    anew = tuple(name for name in encoders if name not in ("onehotencoder", "get_dummies"))
    read = ledger.build(
        history,
        lever_markers=_LEVER_MARKERS | {"categorical-encoding": anew if wide else encoders},
        lever_order=_CANONICAL_MOVES,
        normalize=_as_matched,
    )
    sent = {
        lever
        for exp in history
        if not _never_ran(exp)
        and dossier.code_that_ran(exp)
        and (lever := lever_class_for_brief(exp.hypothesis or ""))
    }
    return replace(
        read,
        tried_levers=read.tried_levers | sent,
        untried_levers=tuple(lever for lever in read.untried_levers if lever not in sent),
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
# The menu where the answer is a number: the rungs of the scoring ladder by their names, in
# its order. Which way the errors lean has to be read first, so that rung is not here.
_SCORING_MOVES: dict[str, str] = {
    "describe-the-scale": (
        "say in the system message what the lowest, the middle and the highest score mean in "
        "words, so the model does not invent a scale of its own"
    ),
    "anchor-with-examples": (
        "add 3 to 6 worked examples drawn from EXAMPLES, the training rows never measured, chosen "
        "to span the range rather than cluster in the middle"
    ),
    "fix-the-compression": (
        "ask the model to use the whole range and commit to extremes when they are warranted"
    ),
}


# How a typed rule names the library or the step of an order the harness gives itself, by the
# order's lever.
_IN_A_RULE: dict[str, re.Pattern[str]] = {
    lever: re.compile(words)
    for lever, words in {
        "categorical-encoding": r"(?<!hot[ -])(?<!target[ -])encod|frequenc|categor",
        "imbalance-or-threshold": r"weigh|balanc",
        "feature-selection": (
            r"drop|remov|select|prun|permut|\bkeep\b.*\b(?:all|every)\b.*(?:feature|column)"
        ),
        "interactions-or-ratios": (
            r"\bratio|interact|engineer|divid|multipl"
            r"|(?:new|add|creat|more|extra)\w*\W.*(?:feature|column)"
        ),
        "hyperparameter-search": (
            r"grid|search|sweep|tun(?:e|ing)\b(?!.*threshold)|hyper-?param|learning.rate"
            r"|depth|deeper"
        ),
        "model-swap": (
            r"xgb|swap|(?<!cat)boost"
            r"|(?:new|other|different|chang|switch)\w*\W.*(?:model|estimator|librar)"
        ),
        "ensembling": r"ensembl|\bvot(?:e|ing)|averag|blend|stack|combin|logistic|ridge|linear",
        "numeric-transform": r"transform|quantil|\bscal(?:e|ing)",
        "define-the-hard-case": r"hard.case",
        "few-shot": r"few.?shot|example",
        "output-discipline": r"output|format",
        "decision-rule": r"\brules?\b",
        "role-framing": r"\brole|persona|expert",
        "describe-the-scale": r"\bscale",
        "anchor-with-examples": r"anchor|example",
        "fix-the-compression": r"\brange|extreme",
    }.items()
}
# "keep the encoding" forbids a new one, "keep trying encodings" does not.
_BANS = re.compile(
    r"\b(?:never|no|not|cannot|cant|dont|without|avoid|skip|stop|exclude|ban|forbidden|leave"
    r"|keep(?!\s+\w+ing\b))\b|n['\u2019]t\b"
)
# "use only linear models", "stick to lightgbm": the swap the harness orders is to XGBoost.
_HOLDS = re.compile(r"\b(?:only|always|stick|stay|keep|nothing but)\b")
_ANOTHER_MODEL = re.compile(
    r"linear|logistic|forest|light ?gbm|lgbm|catboost|sklearn|scikit|ridge|lasso|hist ?gradient|hgb"
    r"|decision ?tree|\bsv[mcr]\b|\bknn\b|neural|\bmlp"
)


def _banned(lever: str, rules: Sequence[str]) -> bool:
    """Whether a rule the person typed forbids the step the harness would order for this lever:
    it names the step, and says never, no, not or without, or to keep it as it is. A rule that
    holds the run to another model forbids the swap."""
    names, lines = _IN_A_RULE[lever], [rule.lower() for rule in rules]
    holds = lever == "model-swap" and any(
        _HOLDS.search(line) and _ANOTHER_MODEL.search(line) for line in lines
    )
    return holds or any(_BANS.search(line) and names.search(line) for line in lines)


def _prompt_fallback_move(
    history: list[Experiment], family: str = "prompt", rules: Sequence[str] = ()
) -> tuple[str, str] | None:
    """A prompt move never briefed this run and that no typed rule forbids, or None when they
    are all spent."""
    briefed = " ".join(f"{e.candidate.description} {e.hypothesis}".casefold() for e in history)
    for lever, move in (_SCORING_MOVES if family == "prompt_scoring" else _PROMPT_MOVES).items():
        if lever not in briefed and not _banned(lever, rules):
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


def _fallback_move(
    history: list[Experiment],
    metric: str = "",
    *,
    moves: Mapping[str, str] | None = None,
    rules: Sequence[str] = (),
    wide: bool = False,
) -> tuple[str, str] | None:
    """A harness-composed (title, move) from the first lever class never tried this
    run, or None when every class is tried. The last resort after a guard fires
    twice: guaranteed novel by construction — and, since v0.4, guaranteed to be a
    lever that can actually move THIS metric. ``moves`` is the menu for the run's data
    where it is known. Each order is given once a run, also where its try left no marker
    in the code, and none that a typed rule forbids."""
    menu = canonical_moves(metric) if moves is None else moves
    tried = run_ledger(history, wide=wide).tried_levers
    given = {exp.candidate.description for exp in history}
    for lever, move in menu.items():
        title = f"{_UNTRIED}{lever}"
        if lever not in tried and title not in given and not _banned(lever, rules):
            return title, f"next: {lever}: {move}."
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


_RUNG_CHARS = 40  # more before the first colon is a sentence, not the name of a rung


def _is_baseline_rebrief(title: str, brief: str, *, prompt: bool = False) -> bool:
    """True when a brief reads as a plain baseline rebuild: baseline-flavored wording
    with NO lever class named. A brief that merely references the baseline names its
    class, or under a title of its own a step ("repair: the baseline failed on ..."), so it
    does not trip this. On a prompt run the classes are the rungs of its ladder, with hyphens or
    without, and only the first one, read-the-mistakes or read-the-errors, starts over."""
    if "baseline" not in f"{title} {brief}".lower():
        return False
    if not prompt and lever_class_for_brief(brief) is not None:
        return False
    rung, colon, _ = _move_text(brief).partition(":")
    named = bool(colon) and len(rung) <= _RUNG_CHARS
    if not prompt and "baseline" in title.lower():
        return True
    first = prompt and rung.lstrip().startswith(("read-", "read "))
    return not named or "baseline" in rung or first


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
        return line + " -> switched, the run went on there"
    return line + f" -> stayed ({switch.get('why') or 'it did not beat the best'})"


def _not_its_own(exp: Experiment) -> str:
    """The mark on a score that says nothing of the lever its try was briefed on, or ""."""
    if _was_floor_banked(exp):
        # The score came from the harness's fallback submit, not the lever —
        # the supervisor must not credit the lever for it.
        return " [floor: harness fallback submission, the lever itself did not score]"
    if exp.candidate.changes.get("duplicate_submission"):
        # Byte-identical to an earlier submission: a re-run, not a result.
        # Without this marker the scoreboard re-credits the lever and the
        # supervisor keeps orbiting it (observed: 4 wasted iterations/run).
        return " [duplicate submission of an earlier experiment — no new information]"
    if exp.candidate.changes.get("lever_unmeasured"):
        if "levers_moved" in exp.candidate.changes:
            # An image run holds the recipe of each fit, so it knows.
            return " [commissioned lever never executed — the score is the carried pipeline's]"
        # A table's check goes by names, and these answers are no earlier try's.
        return " [no cell was seen to make the change asked for: the score may say nothing of it]"
    return ""


def _format_history(
    history: list[Experiment], metric: str, family: str = "tabular", *, earlier: bool = False
) -> list[str]:
    lines = []
    for exp in history:
        if isinstance(switch := exp.candidate.changes.get("switch"), dict):
            out = _thrown_out(exp, earlier=earlier) if switch.get("outcome") == "switched" else ""
            lines.append(_switch_line(switch, metric) + out)
            continue
        desc = exp.candidate.description.strip()[:90]
        if isinstance(pair := exp.candidate.changes.get("pair"), dict) and pair.get("name"):
            desc += f" [at {pair['name']}]"
        code = dossier.code_that_ran(exp)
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
            else:
                if flagged := exp.candidate.changes.get("critic_flagged"):
                    outcome += f" [{flagged}]"
                # The loop never banked one over the budget, and the supervisor must not build
                # on it as the best.
                outcome += _too_dear(exp) + _not_its_own(exp)
            outcome += _thrown_out(exp, earlier=earlier)
            if reached := exp.candidate.changes.get(REACHED):
                outcome += f" [it {reached}]"
        elif result is not None and result.error:
            outcome = f"FAILED ({result.error.splitlines()[0][:_FAILURE_CHARS]})"
        else:
            outcome = "not run"
        lines.append(f"- {desc}{used} -> {outcome}{_validation_trail(exp, family)}")
        cells = exp.candidate.changes.get("cells")
        if family == "vision" and isinstance(cells, list) and (fit := vl.evidence(cells, metric)):
            lines.append(f"    fit: {fit}")
        # The Summarizer's digest is the cross-notebook knowledge: what the data
        # showed and what helped or hurt, so the supervisor can compound winners. A try
        # that was rejected or thrown out left none.
        if exp.digest is not None:
            lost = _rejected(exp) or (not earlier and _thrown_out(exp))
            for label, items in (
                ("data", exp.digest.data_insights),
                ("helped", [] if lost else exp.digest.what_helped),
                ("hurt", exp.digest.what_hurt),
            ):
                if items:
                    lines.append(f"    {label}: " + "; ".join(items[:4]))
            if exp.digest.takeaway and not lost:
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
    "feature-selection": (
        "selectkbest",
        "selectfrommodel",
        "rfe(",
        "feature_importances",
        "permutation_importance",
    ),
    "ensembling": (
        "votingclassifier",
        "stackingclassifier",
        "votingregressor",
        "stackingregressor",
    ),
    "hyperparameter-search": (
        "gridsearchcv",
        "randomizedsearchcv",
        "halvinggridsearchcv",
        "parametergrid",
        "parametersampler",
    ),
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

# The levers whose markers are models, which a brief on any other lever can be about too: a vote
# with a LogisticRegression, a search of a RandomForest's settings.
_MODEL_LEVERS = ("model-swap", "ensembling")


# The same levers as an agent writes them by hand, where no name of a library gives them away.
# Only for whether a briefed change ran, and generous there: a change that ran and is called
# missing costs the agent its turn and tells the supervisor something untrue.
_BY_HAND: dict[str, re.Pattern[str]] = {
    lever: re.compile(pattern, re.MULTILINE)
    for lever, pattern in {
        "categorical-encoding": r"\.map\(|factorize\(|\.cat\.codes|countencoder|catboostencoder",
        "numeric-transform": (
            r"np\.(?:sqrt|cbrt|clip|arcsinh|digitize)\b|kbins|splinetransformer|pd\.q?cut\("
        ),
        "imbalance-or-threshold": (
            r"sample_weight|resample\(|cut-?off|prob\w*(?:\[:, ?1\])? ?>=? ?[\w.]"
        ),
        # A name or a column on both sides of the sign, so no weight and no percentage.
        "interactions-or-ratios": (
            r"^(?!print).*(?:\b\w*[a-z_]\w*|[\])]) ?[*/] ?\(?[a-z_]|astype\(str\) ?\+|\] ?- ?\w+\["
        ),
        "feature-selection": (
            r"\.drop\(|^del \w+\[|\bif \w+ (?:not in|!=) ?[^\n]*\]|importances|mutual_info"
            r"|variancethreshold|selectpercentile|rfecv"
            # "xa[selected_cols]", "xa_cat[keep]" and "x.loc[:, mask]", by the names of the choice
            r"|\[(?::, ?)?(?:sel|top|\w*(?:chosen|filtered|important|keep|kept|pruned|reduced"
            r"|select))\w*\]|\[:, ?mask\w*\]"
            # "xa_small = xa[feats]", but not the split of the columns by kind or a choice of rows
            r"|^(x\w*) ?= ?(?!\1\[)x\w*\[(?!num|cat|idx|mask|rows?\b|(?:tr|va|val|te|train|test)"
            r"(?:_?idx)?\b)[a-z]\w*\]$"
        ),
        "ensembling": (
            r"bagging|blend|(?<!sklearn\.)ensembl|np\.(?:mean|average)\([^\n]*axis|\.mean\(axis"
            r"|\d ?\* ?\w+[^\n]*\+ ?(?:0?\.\d|\(1 ?-)|\([^\n]*\+[^\n]*\) ?/ ?\d"
            # "w * p + (1 - w) * q" and the other way round, but no smoothed mean of a column
            r"|^(?![^\n]*(?:count|mean|prior|smooth))[^\n]*(?:\w ?\* ?\w+[^\n]*\+ ?"
            r"\(1(?:\.0?)? ?- ?\w+\) ?\*|\(1(?:\.0?)? ?- ?\w+\) ?\*[^\n]*\+ ?\w+ ?\*)"
            # "0.5 * (p + q)", "a.predict(x) + b.predict(x)", "sum(m.predict(x) for m in models)"
            r"|\d ?\* ?\(\w+ ?\+ ?\w+\)"
            r"|\.predict\w*\((?:[^\n()]|\([^\n()]*\))*\)(?:\[[^\]\n]*\])? ?"
            r"(?:\+ ?(?:[\d.]+ ?\*|\(?[a-z_])|for )"
            r"|\+= ?(?:[\w.]+ ?\* ?)?\w+\.predict\w*\("
            # A model fitted on the answers of others, or their answers side by side.
            r"|^meta\w*(?: ?= ?\w+\([^\n]*\))?\.fit\(|\.fit\(\w*(?:oof|pred|prob)"
            r"|np\.(?:c_|column_stack|hstack|vstack)[\[( ]+(?:p\d|p_|\w*(?:oof|pred|prob))\w*, ?\w"
            r"|dataframe\(\{[^}\n]*: ?(?P<stem>oof|pred|prob)\w*[_\d]\w*,[^}\n]*: ?(?P=stem)\w*[_\d]"
        ),
        # A loop one of whose variables is a setting of what is fitted in it, but not the seed.
        "hyperparameter-search": (
            r"optuna|^for (?:(?! in )[^\n])*?\b(\w+)\b[^\n]* in [^\n]*:(?:[^\n]*\n){0,12}?[^\n]*"
            r"(?:(?:^|[(,] ?)\w+(?<!random_state)(?<!columns)(?<!index)=|\*\*"
            r"|\b(?:\w*(?:param|config|cfg|kwarg|setting)\w*"
            r"|(?!best|df|info|log|out|rec|res|row|score|seen|stat|summ|tab|x)\w+)"
            r"\[['\"](?!random_state|seed)(?:\w{4,}|c|eta|l[12r])['\"]\] ?= ?"
            r"|\{\*\*\w+,[^\n]*['\"](?!random_state|seed)\w+['\"] ?: ?)\1\b"
        ),
        "model-swap": (
            r"\bsv[rc]\(|mlp(?:classifier|regressor)|\b(?:ridge|lasso|elasticnet)\w*\(|gaussiannb"
            r"|decisiontree|adaboost|sgd(?:classifier|regressor)|lineardiscriminant"
        ),
    }.items()
}


def _neutralize_hgb(text: str) -> str:
    """Rewrite the default estimator's name so model-swap markers cannot match
    inside it ("gradientboosting" is a substring of "histgradientboosting")."""
    return text.replace("histgradientboosting", "hgb")


_NEW_COLUMN = re.compile(r"\[(['\"])([^'\"\]]+)\1\]\s*=(?!=)(.*)")
_COLUMN = re.compile(r"\[['\"]([^'\"\]]+)['\"]\]")


def _joins_columns(line: str) -> bool:
    """Whether a line of code makes a new column by multiplying or dividing two others."""
    made = _NEW_COLUMN.search(line)
    value = made.group(3) if made is not None else ""
    for sign in re.finditer(r"[*/]", value):
        left = set(_COLUMN.findall(value, 0, sign.start()))
        right = set(_COLUMN.findall(value, sign.end()))
        if left and right and len(left | right) > 1:
            return True
    return False


# A comment, and an import but for one under another name, which hides the class it is of.
_SAYS_NOTHING = re.compile(r"#|(?:from|import)\b(?!.* as )")


def _as_matched(code: str) -> str:
    """A try's lowercased code as the lever markers read it: no comment line, no line that only
    imports a name, no word that only ends like "ratio" (iteration, configuration), and
    "interaction" beside a column made by hand from two others, which holds no marker."""
    lines = [ln for raw in code.splitlines() if (ln := raw.strip()) and not _SAYS_NOTHING.match(ln)]
    text = _neutralize_hgb("\n".join(lines)).replace("ration", " ")
    return text + (" interaction" if any(map(_joins_columns, lines)) else "")


# What a move says of a lever, as its reason: "imbalance-or-threshold cannot move mae, so ...".
# "model-swap is untried, so ..." orders it.
_SAID_OF = (
    r" (?:already|brought|can(?:no|')t|did|does|gave|had|leaves|lost|was"
    r"|(?:is|has) (?:a (?:dead|no-op)|already|been|closed|dead|done|exhausted|lost|no"
    r"|not(?! (?:been )?(?:pulled|touched|tried))|off|out|ruled|settled|shut|spent))\b"
    r"(?![^,;:.]*\b(?:left|never|next|ready|untried|worth|yet)\b)"
)


def _levers_ordered(move: str) -> list[str]:
    """The lever classes a move names, the first one first, but none it only says something of."""
    named = {lever: re.search(f"{lever}(?!{_SAID_OF})", move) for lever in _LEVER_MARKERS}
    at = {lever: found.start() for lever, found in named.items() if found is not None}
    return sorted(at, key=at.__getitem__)


def lever_class_for_brief(brief: str) -> str | None:
    """The lever class that a brief's move names, the first of several, or None where it names
    no known one. What the brief says of the best so far, its title too, is no move."""
    return next(iter(_levers_ordered(_move_text(brief))), None)


# Code that weighs the labels, or draws their rows anew.
_WEIGHS = re.compile(
    r"(?:class|pos|sample)_weight|is_unbalance|['\"]balanced(?:_subsample)?['\"]|smote"
    r"|(?:over|under|re)_?sampl"
)
# What gives a setting its value: "max_depth=4", "'max_depth': [3, 4]".
_A_VALUE = r"['\"]? ?[=:] ?[\[(]?\d[\w.]*"
# The levers an order to parse a text stands under, each with the words of an order for something
# else there: "one ratio, parsed from ScreenResolution".
_PARSE_LEVERS = {
    "numeric-transform": r"(?!)",
    "interactions-or-ratios": r"\b(?:divid|interact|ratio)",
    "categorical-encoding": r"encod|one-hot",
}
# An order to make numbers of a text, "parse Ram to its GB value", and code that does.
_PARSES = re.compile(r"\b(?:convert|extract|pars)\w*|\bsplit\b[^.;:,]* into\b")
_PARSED = re.compile(r"\.str\.(?!(?:len|lower|strip|upper)\()\w+\(|\bre\.\w+\(|to_numeric\(")


def lever_markers_for_brief(
    brief: str, best_code: str | None = None
) -> tuple[str | re.Pattern[str], ...]:
    """The deterministic code markers for the lever class a brief names, its names and how
    it looks written by hand, so the harness can verify the briefed change actually appears
    in the coder's executed code (live runs briefed class_weight three times; the string
    never reached a single cell). A setting that the brief of a search names counts too,
    where a cell gives it a value it does not have in ``best_code``, which the session
    starts from, and so does a value it names where a cell gives it in quotes,
    loss='absolute_error'. Empty when the brief names no known class — the gate stays off."""
    lever = lever_class_for_brief(brief)
    if lever is None:
        return ()
    move = _ordered(_move_text(brief).replace(lever, " "))
    # The Coder is told the first few, so what the brief itself names goes first.
    names = sorted(_LEVER_MARKERS[lever], key=lambda name: name not in _neutralize_hgb(move))
    marks: tuple[str | re.Pattern[str], ...] = (*names, _BY_HAND[lever])
    if lever in _THRESHOLD_LEVERS and _SETS_WEIGHTS.search(move) and not _orders_a_cutoff(move):
        # The other half of that lever is another change: a cutoff weighs nothing.
        return ("class_weight", _WEIGHS)
    other = _PARSE_LEVERS.get(lever)
    if other and _PARSES.search(said := its_move(brief)) and not re.search(other, said):
        return (*marks, _PARSED)
    named = {*_SNAKE_PARAM.findall(move)} - {"random_state", "n_jobs"}
    if lever != "hyperparameter-search" or not named:
        return marks
    words = "|".join(sorted(named))
    settings = (
        rf"(?:\b(?:{words}){_A_VALUE}"
        rf"|(?:criterion|loss|objective)['\"]? ?[=:] ?(?:\[[^\]\n]*)?['\"](?:{words})['\"])"
    )
    had = {re.escape(m.group()) for m in re.finditer(settings, (best_code or "").lower())}
    kept = rf"(?!(?:{'|'.join(sorted(had))})(?![\w.]))" if had else ""
    return (*marks, re.compile(kept + settings))


def _lever_ledger(history: list[Experiment], metric: str = "", *, wide: bool = False) -> str:
    """One explicit done/not-done line across the technique lever classes, scanned
    from every experiment's code (full history, not just the display window). The
    supervisor should pull from the NOT-yet-tried side instead of re-orbiting the
    tried side, so that side never names a lever that cannot help this score."""
    if not history:
        return ""
    # Shares the run ledger's computation, but keeps its OWN ordering: this line is
    # display order (`_LEVER_MARKERS`), while the ledger's `untried_levers` is
    # fallback-priority order (`_CANONICAL_MOVES`). Same keys, different orders, on
    # purpose — so the shared piece is the tried SET, never the sequence.
    tried = run_ledger(history, wide=wide).tried_levers
    closed = tried | _dead_levers(metric)
    tried_s = ", ".join(lv for lv in _LEVER_MARKERS if lv in tried) or "none"
    untried_s = ", ".join(lv for lv in _LEVER_MARKERS if lv not in closed) or "none"
    return f"Levers tried: {tried_s} | Levers NOT yet tried: {untried_s}"


def _technique_table(history: list[Experiment], metric: str, *, handed_in: bool = False) -> str:
    """Best score reached whenever each technique appeared, aggregated across all
    digests, so the pattern 'this technique tends to score well' is explicit rather
    than left for the model to infer from scattered lines. ``handed_in``: a try's score is
    credited only to what its answers rest on, for a session on a table names what lost too."""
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
        behind = codegen.behind_the_answers(dossier.code_that_ran(exp) or "") if handed_in else ""
        for tech in codegen.components_used(behind) or exp.digest.techniques:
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
    experiments: Sequence[Experiment],
    baseline: ExperimentResult | None = None,
    paired: Callable[[ExperimentResult, ExperimentResult], tuple[float, float] | None]
    | None = None,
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
        switch = changes.get("switch")
        if isinstance(switch, dict) and switch.get("outcome") != "switched":
            continue
        against = best.result if best is not None else baseline
        if against is None or against.metrics is None:
            best = exp
            continue
        bar = against.metrics.primary_value
        assert exp.result is not None
        if paired is not None:
            # The best it was stamped against may be out by now.
            new, bar = paired(exp.result, against) or (new, bar)
        elif isinstance(pair := changes.get(COMPARED_ON_COMMON), list) and len(pair) == 2:
            new, bar = pair
        assert exp.result.metrics is not None
        lower = exp.result.metrics.direction == "minimize"
        won = new == new and bar == bar and (new < bar if lower else new > bar)
        # A switch the run took can have tied, for it serves for less then. A try that a typed
        # line let in again can stand above it.
        if won or (switch and new == bar) or (best is None and REACHED in changes):
            best = exp
    return best


def earlier_runs_index(runs: Sequence[EarlierRun], this: RunRecord | None, name: str) -> str:
    """One line per earlier run, newest first: its date and data, its rows beside this
    run's, its target and metric, its best score marked as measured on its own data and
    what won it, how many experiments it ran, whether it trained on this run's rows, and
    the columns this run adds or drops. Nothing more of a run is read until the
    Supervisor names it."""
    lines = [_earlier_line(_no_words(run, this), this, name) for run in runs[:_EARLIER_SHOWN]]
    if len(runs) > _EARLIER_SHOWN:
        lines.append(f"- and {len(runs) - _EARLIER_SHOWN} older runs, not listed")
    return _unnamed("\n".join(lines), runs, this)


_NOT_TOLD = "a try whose words are not told"


def _no_words(run: EarlierRun, this: RunRecord | None) -> EarlierRun:
    """The run without the words of its agents, where they saw the column that this run is split
    by or nobody knows what they saw: any of them can quote a patient, who can be in the holdout
    now. The label that a score is of can be one too."""
    by = None if this is None else this.split_by
    if not by or (run.record and by not in (*run.record.columns, run.record.target)):
        return run
    tries = []
    for exp in run.experiments:
        its = exp.candidate.model_copy(update={"description": _NOT_TOLD})
        tries.append(exp.model_copy(update={"candidate": its}))
    record, baseline, metrics = run.record, run.baseline, run.baseline.metrics
    if record is not None and record.target == by:
        record = replace(record, metric=record.metric.partition(" of ")[0])
    if record is None and metrics is not None:
        name = metrics.primary.partition(" of ")[0]
        bare = {"primary": name, "values": {name: metrics.primary_value}}
        metrics = metrics.model_copy(update=bare)
        baseline = baseline.model_copy(update={"metrics": metrics})
    return replace(run, record=record, baseline=baseline, experiments=tuple(tries))


def _unnamed(text: str, runs: Sequence[EarlierRun], this: RunRecord | None) -> str:
    """What earlier runs left, without the names of the columns that this run leaves out and the
    names made from them, such as gender_Male and log_tenure: no agent may learn of them."""
    out = (this.dropped or ()) if this is not None else ()
    spelled = []
    # A name with no letter in it tells nothing, and scores hold it.
    for name in sorted((x for x in out if re.search(r"[^\W\d_]", x)), key=len, reverse=True):
        words = re.findall(r"[^\W_]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name))
        spelled += [re.escape(name), r"[\W_]*".join(words)]
    if this is None or not spelled:
        return text
    # A name can end at a sign, at a digit, and where small letters turn into capitals.
    turn = r"(?-i:(?<=[a-z])(?=[A-Z]))"
    made = (
        rf"(?<!\w)\w*?(?:(?<![^\W_])|(?<=\d)(?=\D)|{turn})(?:{'|'.join(spelled)})"
        rf"(?:(?:e?s)?(?![^\W_])|(?<=\D)(?=\d)|{turn})\w*"
    )
    # A column that stays, the id of a run and the name of its score can look like one.
    known = [*this.columns, this.target, this.metric]
    known += [name for run in runs for name in (run.run_id[:8], _earlier_metric(run))]
    stays = "|".join(re.escape(x) for x in known if re.search(made, x, re.I)) or "(?!)"
    either = re.compile(rf"(?<!\w)(?-i:(?P<stays>{stays}))(?!\w)|{made}", re.I)
    return either.sub(lambda its: its["stays"] or "a left-out column", text)


def earlier_runs_read(
    runs: Sequence[EarlierRun], asked: Sequence[str], family: str, this: RunRecord | None = None
) -> str:
    """The record of each earlier run the Supervisor named by the id the index shows, at
    most three: its data, its baseline, what won and how, and what it tried with every
    score and digest, all marked as measured on that run's data. A record longer than
    `_EARLIER_RECORD_CHARS` keeps each try's line and next idea, then the lines alone."""
    chosen = earlier_runs_chosen(runs, asked)
    read = "\n\n".join(_earlier_record(_no_words(run, this), family) for run in chosen)
    return _unnamed(read, runs, this)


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
        then, now = run.record.columns, this.columns
        gained = [c for c in now if c not in then]
        # What the user left out is counted and not named, for no agent may learn of it.
        out = [c for c in then if c not in now and c in (this.dropped or ())]
        lost = [c for c in then if c not in now and c not in out]
        # The fingerprint is one of the rows with their columns.
        alike = (
            run.record.data_file,
            run.record.rows,
            run.record.holdout_rows,
            run.record.split_by or "",
        ) == (this.data_file, this.rows, this.holdout_rows, this.split_by or "")
        if run.record.fingerprint == this.fingerprint:
            line += "; same training rows as this run"
        elif alike and {*then} != {*now}:
            line += "; as many rows of the same file, with other columns"
        else:
            line += "; other training rows"
        if out:
            line += f"; this run leaves {len(out)} of its columns out"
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
    told = [exp for exp in run.experiments if exp.candidate.description != _NOT_TOLD]
    tried = _format_history(told[-_HISTORY_LIMIT:], metric, family, earlier=True)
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
    config = _carried_config(code)
    if config and won.candidate.description == _NOT_TOLD:
        # An argument can quote a patient, and behind it the line can be of two models.
        config = "" if " or " in config else re.split(r"[(,]", config)[0]
    if config:
        parts.append(f"final model: {_named_model(config)}")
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
    "every_idea",
    "ideas_so_far",
    "ideas_taken",
    "its_move",
    "last_step_question",
    "lever_markers_for_brief",
    "stuck_question",
]
