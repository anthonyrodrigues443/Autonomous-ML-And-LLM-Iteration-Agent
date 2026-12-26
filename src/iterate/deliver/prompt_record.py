"""`prompts.yaml`: the deliverable of a prompt run, written by the harness and
never by the agent. `best: true` respects the Critic and the serving budget: a
version rejected for a proven leak, or stamped over the budget, still appears with
its reason or its price, and is never marked best. A version the harness's floor
banked says `kind: fallback` and is never marked best while another version can be;
a duplicate submission names the earlier version it repeats in `duplicate_of`, and
that version is marked in its place where it can be.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import yaml

from iterate.core import codegen
from iterate.core.critic import REJECTED
from iterate.core.evals import STAMP
from iterate.core.prompting import Prompt
from iterate.core.supervisor import _was_floor_banked

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from iterate.deliver.leaderboard import Board
    from iterate.schemas.experiment import Experiment

PROMPTS_YAML = "prompts.yaml"

_HEADER = (
    "Every prompt this run tried, in order, with the score it reached on the sealed\n"
    "holdout. The one marked best is the one to put into production.\n"
    "\n"
    "{input} in a user_template is replaced with the record's input columns.\n"
    "{column_name} is replaced with that one column.\n"
)


_ABOVE = ("version", "kind", "score")

# Every key a version can have: how the file is known again when a run is given it back.
VERSION_KEYS = frozenset(
    {
        *("version", "kind", "score", "metrics", "by_label_shows", "by_label", "changed"),
        *("system", "user_template", "pair", "records", "serving", "rejected", "over_budget"),
        *(STAMP, "duplicate_of", "best"),
    }
)


class _Line(dict[str, Any]):
    """A mapping that dumps on one line, so a version's scores stay short."""


def _represent_line(dumper: yaml.Dumper, data: _Line) -> yaml.MappingNode:
    return dumper.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=True)


yaml.add_representer(_Line, _represent_line, Dumper=yaml.SafeDumper)


def _lines(saved: dict[str, Any]) -> dict[str, Any]:
    """``Board.saved_row`` with each label's scores on one line."""
    out: dict[str, Any] = {"metrics": _Line(saved["metrics"])}
    if shows := saved.get("by_label_shows"):
        out["by_label_shows"] = shows
    if by_label := saved.get("by_label"):
        out["by_label"] = {name: _Line(scores) for name, scores in by_label.items()}
    return out


class _Block(str):
    """A string that dumps as a YAML block scalar, so prompts stay readable."""


def _represent_block(dumper: yaml.Dumper, data: _Block) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style="|")


yaml.add_representer(_Block, _represent_block, Dumper=yaml.SafeDumper)


def _submitted_prompt(experiment: Experiment) -> Prompt | None:
    """The prompt the session actually submitted, read from its own artifact.

    Taken from `prompt.json`, which `submit()` writes in the same call that writes
    the predictions — so the prompt recorded here is provably the prompt that
    produced the score recorded next to it.
    """
    result = experiment.result
    if result is None:
        return None
    raw = result.artifacts.get(codegen.PROMPT_JSON)
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return Prompt.from_dict(payload) if isinstance(payload, dict) else None


def _score_of(experiment: Experiment) -> float | None:
    result = experiment.result
    if result is None or result.metrics is None:
        return None
    return result.metrics.primary_value


def _rejection(experiment: Experiment) -> str:
    return str(experiment.candidate.changes.get(REJECTED) or "")


def _over_budget(experiment: Experiment) -> str:
    over = experiment.candidate.changes.get("over_budget")
    if over is None:
        return ""
    return f"costs about ${float(over):,.0f} a month to serve, over the serving budget"


_FALLBACK = "fallback"


def _eligible(entry: dict[str, Any]) -> bool:
    return (
        entry.get("score") is not None
        and not entry.get("rejected")
        and not entry.get("over_budget")
        and not entry.get(STAMP)
    )


def _best_index(entries: list[dict[str, Any]], direction: str) -> int | None:
    """The best score among the versions that can be best, a fallback only where no
    other version can be. A tie goes to the earlier version, so a duplicate never
    outranks the version it repeats."""
    scored = [(index, entry["score"]) for index, entry in enumerate(entries) if _eligible(entry)]
    if not scored:
        return None
    real = [pair for pair in scored if entries[pair[0]].get("kind") != _FALLBACK]
    picker = max if direction == "maximize" else min
    return picker(real or scored, key=lambda pair: pair[1])[0]


def _real_best(
    best: int | None, entries: list[dict[str, Any]], repeats: dict[int, int], direction: str
) -> int | None:
    """The loop's best, or in its place where that is a duplicate or a fallback: the
    version a duplicate repeats, where that one can be best, and for a fallback the
    first version that can be best and holds the prompt the floor submitted (the one
    the winner's re-score and serving price read), else the best by score."""
    if best is None:
        return None
    if (repeated := repeats.get(best)) is not None and _eligible(entries[repeated]):
        best = repeated
    if entries[best].get("kind") != _FALLBACK:
        return best
    held = (entries[best]["system"], entries[best]["user_template"])
    same = (
        index
        for index, entry in enumerate(entries)
        if entry.get("kind") != _FALLBACK
        and _eligible(entry)
        and (entry["system"], entry["user_template"]) == held
    )
    return next(same, _best_index(entries, direction))


# The loop's own verdict, when it is given: its best experiment, or None for the
# baseline. It weighed two passes on the records both got answers for, which their
# stored scores, each over its own records, cannot.
_BY_SCORES: Any = object()


def build(
    *,
    task: str,
    metric: str,
    direction: str,
    model_under_test: str,
    baseline_prompt: Prompt,
    baseline_score: float | None,
    history: Sequence[Experiment],
    final_score: dict[str, Any] | None = None,
    serving: dict[str, Any] | None = None,
    loop_best: Any = _BY_SCORES,
    baseline_records: int | None = None,
    tuning: dict[str, Any] | None = None,
    call: dict[str, Any] | None = None,
    screen: dict[str, Any] | None = None,
    baseline_serving: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    baseline_pair: str | None = None,
    switches: dict[str, Any] | None = None,
    leaders: Board | None = None,
) -> str:
    """Render the whole record. Pure, so it is testable without a run.

    `final_score` is the winner re-measured on the WHOLE holdout after the search
    ended, given only with `--loop-holdout`. The per-version scores are on the holdout
    each candidate was judged on, the whole holdout by default. When it is present it
    leads the file, because a slice is the right basis for choosing between candidates
    and the wrong basis for quoting one. `serving` is the winner's
    serving profile, what it costs a month to run at the request rate, with its basis.
    `tuning` is what the run spent calling the model under test, never the harness.
    `call` is the settings every call to it was sent with (`CallSettings.as_dict()`).
    `screen` is how a run that picked its model chose it: the leaderboard of the models
    it screened and the ones it left out. `baseline_serving` is what the starting prompt
    costs to serve on the model under test, kept on v0 whether or not a prompt beat it.
    `settings` is how a settings search chose the setting `call` holds: every setting it
    tried, its scores, spend and serving price, and the ones it left out and why.
    Where the loop may switch between (model, setting) pairs, `baseline_pair` names the
    pair v0 was measured at, every version names its own (`pair:`, and `kind: switch`
    for a switch, the best prompt asked at another pair), `model_under_test` and `call`
    are the pair the run ended at, and `switches` lists every switch tried.
    """
    entries: list[dict[str, Any]] = [
        {
            "version": "v0",
            "kind": "baseline",
            "score": baseline_score,
            "changed": "the starting prompt, measured like any other candidate",
            "system": _Block(baseline_prompt.system),
            "user_template": _Block(baseline_prompt.user_template),
        }
    ]
    if baseline_records is not None:
        entries[0]["records"] = baseline_records
    if baseline_serving is not None:
        entries[0]["serving"] = dict(baseline_serving)
    if baseline_pair is not None:
        entries[0]["pair"] = baseline_pair
    position_of: dict[int, int] = {}
    first_with_answers: dict[str, int] = {}
    repeats: dict[int, int] = {}

    for position, experiment in enumerate(history, start=1):
        prompt = _submitted_prompt(experiment)
        if prompt is None:
            continue
        rejected = _rejection(experiment)
        over = _over_budget(experiment)
        entry: dict[str, Any] = {"version": f"v{position}"}
        changes = experiment.candidate.changes
        if isinstance(changes.get("switch"), dict):
            entry["kind"] = "switch"
        elif _was_floor_banked(experiment):
            entry["kind"] = _FALLBACK
        entry.update(
            {
                "score": _score_of(experiment),
                "changed": experiment.candidate.description,
                "system": _Block(prompt.system),
                "user_template": _Block(prompt.user_template),
            }
        )
        if isinstance(pair := changes.get("pair"), dict) and pair.get("name"):
            entry["pair"] = str(pair["name"])
        metrics = experiment.result.metrics if experiment.result is not None else None
        if metrics is not None and metrics.n_samples is not None:
            entry["records"] = metrics.n_samples
        if rejected:
            entry["rejected"] = rejected
        if over:
            entry["over_budget"] = over
        if failed := changes.get(STAMP):
            entry[STAMP] = str(failed)
        result = experiment.result
        answers = result.artifacts.get(codegen.ANSWERS_JSON) if result is not None else None
        if changes.get("duplicate_submission"):
            repeated = first_with_answers.get(answers) if answers else None
            if repeated is None:
                entry["duplicate_of"] = "an earlier submission"
            else:
                entry["duplicate_of"] = entries[repeated]["version"]
                repeats[len(entries)] = repeated
        if answers:
            first_with_answers.setdefault(answers, len(entries))
        position_of[id(experiment)] = len(entries)
        entries.append(entry)

    if loop_best is _BY_SCORES:
        best = _best_index(entries, direction)
    elif loop_best is None:
        best = 0 if baseline_score is not None else None
    else:
        best = _real_best(position_of.get(id(loop_best)), entries, repeats, direction)
    for index, entry in enumerate(entries):
        entry["best"] = index == best
    if leaders is not None:
        for entry in entries:
            row = leaders.rows[int(entry["version"][1:])]
            if row.values:
                # Above the prompt text; every try's label scores are in the csv files.
                rest = {k: entry.pop(k) for k in list(entry) if k not in _ABOVE}
                labels = entry["version"] == "v0" or rest["best"]
                entry.update(_lines(leaders.saved_row(row, labels=labels)) | rest)

    document: dict[str, Any] = {
        "task": task,
        "metric": metric,
        "direction": direction,
        "model_under_test": model_under_test,
    }
    if call is not None:
        document["call"] = dict(call)
    if final_score is not None:
        document["best_score_on_full_holdout"] = round(float(final_score["score"]), 4)
        document["full_holdout_records"] = int(final_score["n"])
        if scores := final_score.get("scores"):
            document["full_holdout"] = _lines(scores)
        document["note"] = (
            "Per-version scores below are on the smaller slice every candidate was "
            "ranked against, each over the records its pass got answers for. "
            "best_score_on_full_holdout above is the winner measured on the whole "
            "holdout, over full_holdout_records of its records, and is the number to "
            "quote. The best is the loop's own: a pass the provider left records out of "
            "was weighed against the best so far on the records both got answers for."
        )
    if serving is not None:
        document["serving"] = serving
    if tuning is not None:
        document["tuning"] = tuning
    if screen is not None:
        document["screen"] = screen
    if settings is not None:
        document["settings"] = settings
    if switches is not None:
        document["switches"] = switches
    document["versions"] = entries
    body = str(yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=100))
    return "".join(f"# {line}\n" for line in _HEADER.splitlines()) + "\n" + body


def write(run_dir: Path, **kwargs: Any) -> Path:
    """Write `prompts.yaml` into a run directory and return its path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / PROMPTS_YAML
    path.write_text(build(**kwargs), encoding="utf-8")
    return path


__all__ = ["PROMPTS_YAML", "VERSION_KEYS", "build", "write"]
