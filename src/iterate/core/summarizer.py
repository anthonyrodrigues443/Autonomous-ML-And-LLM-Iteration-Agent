"""The Summarizer: distills ONE finished session into an `ExperimentDigest`.

A deterministic skeleton is filled in by code and the LLM adds the insight fields.
If the call fails the skeleton is returned alone, so a digest failure never kills
the run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from iterate.core import dossier
from iterate.core.scoring import direction as metric_direction
from iterate.prompts import PROMPTS
from iterate.schemas.experiment import ExperimentDigest
from iterate.schemas.llm import Message, ToolSpec

if TYPE_CHECKING:
    from iterate.llm.base import LLMClient
    from iterate.schemas.experiment import Experiment

_PROMPTS = PROMPTS["summarizer"]
_CELL_OUTPUT_TAIL = 600  # per-cell stdout shown to the summarizer
_SESSION_CAP = 16000  # total session text handed to the summarizer (one bounded call)


def _words(metric: str) -> dict[str, str]:
    """What the digest calls a gain and a loss on this metric; a higher-is-better
    metric's words when the metric is unknown."""
    try:
        side = metric_direction(metric)
    except ValueError:
        side = "maximize"
    return {key: str(value) for key, value in _PROMPTS["words"][side].items()}


def _build_tool(metric: str = "") -> ToolSpec:
    tool = _PROMPTS["tool"]
    fields = {key: str(text).format(**_words(metric)) for key, text in tool["fields"].items()}
    str_list = {"type": "array", "items": {"type": "string"}}
    return ToolSpec(
        name=tool["name"],
        description=tool["description"],
        parameters={
            "type": "object",
            "properties": {
                "data_insights": {**str_list, "description": fields["data_insights"]},
                "what_helped": {**str_list, "description": fields["what_helped"]},
                "what_hurt": {**str_list, "description": fields["what_hurt"]},
                "takeaway": {"type": "string", "description": fields["takeaway"]},
            },
            "required": ["takeaway"],
        },
    )


SUMMARIZE = _build_tool()


class Summarizer:
    """Turns one finished `Experiment` into an `ExperimentDigest` (never raises)."""

    def __init__(
        self,
        client: LLMClient,
        *,
        metric: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        max_retries: int = 1,
    ) -> None:
        self._client = client
        self._metric = metric
        self._tool = _build_tool(metric)
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries

    def summarize(self, experiment: Experiment) -> ExperimentDigest:
        record = dossier.build(experiment)
        skeleton = _skeleton(record)
        session = _render_session(experiment)
        if not session:
            return skeleton  # nothing to read (e.g. a pre-run crash): skeleton only
        messages = _build_messages(
            metric=self._metric,
            description=experiment.candidate.description,
            score=skeleton.score,
            fallback=record.fallback,
            techniques=skeleton.techniques,
            val_trail=skeleton.val_trail,
            session=session,
        )
        for _ in range(self._max_retries + 1):
            try:
                response = self._client.chat(
                    messages,
                    tools=[self._tool],
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
            except Exception:  # an LLM/backend failure must not cost the run a digest
                return skeleton
            call = next((c for c in response.tool_calls if c.name == self._tool.name), None)
            if call is not None:
                return _merge(skeleton, call.arguments)
            messages.append(Message(role="user", content=_PROMPTS["retry_nudge"]))
        return skeleton  # the model never called the tool; skeleton is still useful


def _skeleton(record: dossier.Dossier) -> ExperimentDigest:
    """The deterministic part: techniques actually instantiated, the score, and the
    within-session validation trail. Always correct, no LLM.

    Read off the dossier rather than recomputed here, so there is exactly one
    definition of what a session can be observed to have done. This stays the pure
    fallback: the insight fields are empty here even when the Summarizer authors
    the dossier, because a fallback runs precisely when the LLM could not be
    trusted to have run at all.
    """
    return ExperimentDigest(
        techniques=record.techniques,
        score=record.score,
        val_trail=" -> ".join(f"{v:.4f}" for v in record.val_trail),
    )


def _render_session(experiment: Experiment) -> str:
    """The agent cells (code + a tail of what they printed + any error), capped so
    the summarizer is one bounded call no matter how long the session ran."""
    cells = experiment.candidate.changes.get("cells")
    if not isinstance(cells, list):
        return ""
    parts: list[str] = []
    for i, cell in enumerate(c for c in cells if isinstance(c, dict) and c.get("source") == "agent"):
        code = (cell.get("code") or "").strip()
        block = [f"# cell {i + 1}", code]
        out = (cell.get("stdout") or "").strip()
        if out:
            block.append("# output: " + _tail(out, _CELL_OUTPUT_TAIL))
        if cell.get("ended"):
            block.append("# STOPPED: Python itself ended before this cell was done")
        elif cell.get("timed_out"):
            block.append("# STOPPED: this cell ran past the time limit for one cell")
        elif err := dossier.error_line(cell.get("error") or ""):
            block.append("# ERROR: " + err)
        parts.append("\n".join(block))
    return _tail("\n\n".join(parts), _SESSION_CAP)


def _tail(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "...(truncated)\n" + text[-limit:]


def _merge(skeleton: ExperimentDigest, args: dict[str, Any]) -> ExperimentDigest:
    def _strs(key: str) -> list[str]:
        v = args.get(key)
        return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []

    helped, hurt = _strs("what_helped"), _strs("what_hurt")
    takeaway = str(args.get("takeaway") or "").strip()
    if not takeaway:  # the takeaway must never be empty — synthesize one from the evidence
        if helped:
            takeaway = f"Push further on what helped: {helped[0]}."
        elif skeleton.score is not None:
            takeaway = f"Refine the best approach so far (scored {skeleton.score:.4f}) with one new feature."
        else:
            takeaway = "Repair the failure and secure a valid baseline submission."
    return skeleton.model_copy(
        update={
            "data_insights": _strs("data_insights"),
            "what_helped": helped,
            "what_hurt": hurt,
            "takeaway": takeaway,
        }
    )


def _build_messages(
    *,
    metric: str,
    description: str,
    score: float | None,
    fallback: bool,
    techniques: list[str],
    val_trail: str,
    session: str,
) -> list[Message]:
    system = _PROMPTS["system"].format(metric=metric, **_words(metric))
    scored = "FAILED (no valid predictions)" if score is None else f"{score:.4f}"
    user = _PROMPTS["user_template"].format(
        metric=metric,
        description=description,
        score=scored + (_PROMPTS["fallback_score"] if fallback else ""),
        techniques=", ".join(techniques) or "(none detected)",
        val_trail=val_trail or "(none printed)",
        session=session,
    )
    return [Message(role="system", content=system), Message(role="user", content=user)]


__all__ = ["SUMMARIZE", "Summarizer"]
