"""The Critic: can this experiment's score be believed?

Runs after scoring and before a result banks as best. A leak (a verifiable defect
in the submitted code) VETOES banking; a mirage (a statistical suspicion about the
gain) only FLAGS. It can never unseal the holdout, overturn a deterministic guard,
or promote an experiment that did not improve. It never raises; a failed review
accepts the experiment.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from iterate.core import codegen, dossier
from iterate.core.scoring import direction as metric_direction
from iterate.core.supervisor import submit_path_code
from iterate.prompts import PROMPTS
from iterate.schemas.llm import Message, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iterate.llm.base import LLMClient
    from iterate.schemas.experiment import Experiment

log = logging.getLogger(__name__)

_PROMPTS = PROMPTS["critic"]
_CODE_CAP = 6000
_REASON_CAP = 240
# The stamp key. Joins `duplicate_submission` and `lever_unmeasured`, which the
# supervisor's technique table already excludes from crediting their techniques —
# so a vetoed experiment stops teaching a false lesson with no new prompt context.
REJECTED = "critic_rejected"
FLAGGED = "critic_flagged"


@dataclass(frozen=True)
class Verdict:
    """One review. ``leak`` vetoes banking; ``mirage`` only annotates."""

    leak: bool = False
    mirage: bool = False
    reason: str = ""

    @property
    def rejected(self) -> bool:
        """Whether this experiment must not bank as the run's best."""
        return self.leak

    @property
    def clean(self) -> bool:
        return not self.leak and not self.mirage

    def render(self) -> str:
        if self.leak:
            return f"leak: {self.reason}" if self.reason else "leak"
        if self.mirage:
            return f"suspicious gain: {self.reason}" if self.reason else "suspicious gain"
        return ""


def _build_tool(metric: str = "") -> ToolSpec:
    spec = _PROMPTS["tool"]
    fields = spec["fields"]
    try:
        side = _PROMPTS["mirage_side"][metric_direction(metric)]
    except ValueError:
        side = _PROMPTS["mirage_side"]["maximize"]
    return ToolSpec(
        name=spec["name"],
        description=spec["description"],
        parameters={
            "type": "object",
            "properties": {
                "leak": {"type": "boolean", "description": fields["leak"]},
                "mirage": {"type": "boolean", "description": fields["mirage"].format(side=side)},
                "reason": {"type": "string", "description": fields["reason"]},
            },
            "required": ["leak", "mirage"],
        },
    )


REVIEW_EXPERIMENT = _build_tool()


def _coerce_bool(value: Any) -> bool:
    """Weak models emit booleans as the STRINGS "true"/"false", and bool("false")
    is True. The supervisor hit this live on a groq backend; the same coercion
    applies here because the same models drive both."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


class Critic:
    """Reviews a finished experiment for leakage and for luck."""

    def __init__(
        self,
        client: LLMClient,
        *,
        metric: str,
        family: str = "tabular",
        direction: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> None:
        self._client = client
        self._metric = metric
        self._family = family
        self._direction = direction
        self._tool = _build_tool(metric)
        self._temperature = temperature
        self._max_tokens = max_tokens

    def review(self, experiment: Experiment, *, previous_best: float | None = None) -> Verdict:
        """Review one finished experiment. Never raises: a failed review returns a
        clean verdict, because a flaky call must not cost a real result."""
        result = experiment.result
        if result is None or not result.succeeded or result.metrics is None:
            # A failed experiment has no score to disbelieve.
            return Verdict()
        code = experiment.candidate.changes.get("code")
        if not isinstance(code, str) or not code.strip():
            return Verdict()
        cells = experiment.candidate.changes.get("cells")
        if self._family == "vision" and isinstance(cells, list):
            submitted_code = vision_submit_code(cells)
        elif self._family == "tabular":
            submitted_code = _behind_its_answers(experiment, code)
        else:
            submitted_code = submit_path_code(code)

        record = dossier.build(experiment)
        holdout = result.metrics.primary_value
        try:
            args = self._call(
                score=f"{holdout:.4f}" + (_PROMPTS["fallback_score"] if record.fallback else ""),
                previous_best=("none" if previous_best is None else f"{previous_best:.4f}"),
                val_trail=(" -> ".join(f"{v:.4f}" for v in record.val_trail) or "none printed"),
                comparison=(
                    _PROMPTS["fallback_comparison"]
                    if record.fallback
                    else _compare(holdout, record.val_trail, self._metric)
                ),
                code=_tail(submitted_code, _CODE_CAP),
            )
        except Exception as exc:
            log.info("critic: review failed (%s: %s)", type(exc).__name__, exc)
            return Verdict()
        if args is None:
            return Verdict()

        leak = _coerce_bool(args.get("leak"))
        mirage = _coerce_bool(args.get("mirage"))
        if self._family == "tabular" and previous_best is not None:
            # A file handed in again gained nothing, and neither did a try that lost.
            lower = self._direction == "minimize"
            mirage = mirage and (holdout < previous_best if lower else holdout > previous_best)
        reason = str(args.get("reason") or "").strip()[:_REASON_CAP]
        if leak or mirage:
            log.info(
                "critic: %s (%s)",
                "LEAK" if leak else "suspicious gain",
                reason or "no reason given",
            )
        return Verdict(leak=leak, mirage=mirage, reason=reason)

    def _call(self, **fields: str) -> dict[str, Any] | None:
        messages = [
            Message(
                role="system",
                content=_PROMPTS[
                    {"prompt": "prompt_system", "vision": "vision_system"}.get(
                        self._family, "system"
                    )
                ].format(metric=self._metric, direction=self._direction),
            ),
            Message(
                role="user",
                # Concatenated field-by-field rather than one .format over the code:
                # generated code contains braces and would break str.format.
                content=_fill(_PROMPTS["user_template"], {"metric": self._metric, **fields}),
            ),
        ]
        for attempt in range(2):
            response = self._client.chat(
                messages,
                tools=[self._tool],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
            call = next((c for c in response.tool_calls if c.name == self._tool.name), None)
            if call is not None:
                return dict(call.arguments)
            if attempt == 0:
                messages = [*messages, Message(role="user", content=_PROMPTS["retry_nudge"])]
        return None


_SUBMITS = re.compile(r"\bsubmit(?:_probabilities|_numbers)?\s*\(")


def vision_submit_code(cells: Sequence[Any]) -> str:
    """The agent cells up to the last one that submitted: what can have shaped the
    predictions. An image session writes them through a helper, so there is no file
    write to slice back from. An errored cell is kept, because every statement before
    its failing line still ran and every name it bound is still in the namespace."""
    agent = [c for c in cells if isinstance(c, dict) and c.get("source") == "agent"]
    last = max(
        (
            i
            for i, c in enumerate(agent)
            if not c.get("error") and _SUBMITS.search(str(c.get("code") or ""))
        ),
        default=len(agent) - 1,
    )
    return "\n\n".join(str(c.get("code") or "") for c in agent[: last + 1])


def _fill(template: str, fields: dict[str, str]) -> str:
    """Substitute placeholders one at a time rather than with str.format.

    The submitted code is one of the fields and routinely contains dict literals,
    so a single .format over the template would raise on the braces. A loop rather
    than a chain of .replace calls because a chain silently no-ops when a new field
    is added and its call is missed — which is exactly what happened when the
    host comparison was introduced.
    """
    for key, value in fields.items():
        template = template.replace("{" + key + "}", value)
    return template


def _compare(holdout: float, val_trail: list[float], metric: str) -> str:
    """The val-versus-holdout verdict, computed here with the direction applied.

    The mirage signal is "holdout better than validation", and whether a NUMBER is
    better depends on the metric's direction. Asked to work that out from raw
    figures, gemma4:12b called 59.29-vs-56.69 a lucky split on an RMSE run — it
    applied maximize reasoning to a minimize metric, exactly the confusion the
    registry exists to prevent everywhere else. So the harness states the fact and
    the model only judges whether the gap is suspicious.
    """
    if not val_trail:
        return "no validation scores were printed, so no comparison is possible"
    best_val = min(val_trail) if metric_direction(metric) == "minimize" else max(val_trail)
    gap = abs(holdout - best_val)
    better = holdout < best_val if metric_direction(metric) == "minimize" else holdout > best_val
    verdict = "BETTER than" if better else "worse than or equal to"
    return (
        f"the holdout score ({holdout:.4f}) is {verdict} the best validation score "
        f"({best_val:.4f}), a gap of {gap:.4f}. Only a holdout BETTER than "
        "validation is evidence of a mirage; a worse holdout is just a worse model."
    )


def _behind_its_answers(experiment: Experiment, code: str) -> str:
    """The code that the answers of a table's try rest on. By lines only where it cannot be
    read: a closing print names their file too, and a check that reads it back."""
    ran = dossier.code_that_ran(experiment) or ""
    by_lines = submit_path_code(code, from_write=True) or submit_path_code(code)
    return codegen.behind_the_answers(ran) or by_lines


def _tail(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "...(truncated)\n" + text[-limit:]


def stamp(experiment: Experiment, verdict: Verdict) -> None:
    """Record the verdict on the candidate, using the same `changes` convention as
    `duplicate_submission` and `lever_unmeasured`.

    Deliberately not a new field on the supervisor's prompt: the technique table
    already skips stamped experiments when crediting techniques, so a vetoed
    experiment stops teaching its lesson without a single extra line of context.
    """
    if verdict.leak:
        experiment.candidate.changes[REJECTED] = verdict.render()
    elif verdict.mirage:
        experiment.candidate.changes[FLAGGED] = verdict.render()


def was_rejected(experiment: Experiment) -> bool:
    return bool(experiment.candidate.changes.get(REJECTED))


__all__ = ["FLAGGED", "REJECTED", "Critic", "Verdict", "stamp", "was_rejected"]
