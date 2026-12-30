"""One line for each earlier try of a run, for the next Coder: what it was asked for, the best
score before it and its own, how it ended, what it measured and which calls crashed. Code
writes every line. An idea has its name from the digest, and only scores that a cell printed."""

from __future__ import annotations

import contextlib
import json
import re
from typing import TYPE_CHECKING, Any

from iterate.core import codegen, dossier
from iterate.core import vision_levers as vl
from iterate.core.evals import REACHED, STAMP
from iterate.core.scoring import split_name
from iterate.core.supervisor import (
    _NEXT_SLOT,
    COMPARED_ON_COMMON,
    _holdout_score,
    _idea_tokens,
    _was_floor_banked,
    best_of_run,
    its_move,
)
from iterate.core.switch import prompt_of

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iterate.core.prompting import Prompt
    from iterate.schemas.experiment import Experiment, ExperimentResult

# The families whose Coder reads the lines, in place of the dead ends in its brief.
ON = frozenset({"tabular", "prompt", "prompt_scoring", "vision"})
ROOM = 800  # characters for all the lines
TRIES = 10
IDEAS = 3  # a try, at most
_TITLE, _REASON, _IDEA = 45, 160, 110

# What the harness put before a title.
_LABEL = re.compile(r"^(?:untried (?:lever|move)|evidence|next): ")
_NUMBER = re.compile(r"\d+\.\d+")
# A score, or more of them with what joins them: "0.55 -> 0.58", "0.6231 vs 0.6280".
_SCORES = re.compile(r"(?<![\w.=-])\d+\.\d+(?:\s*(?:->|→|to|vs\.?|versus)\s*\d+\.\d+)*")
_BRACKETS = r"\((?:[^()]|\([^()]*\))*\)"
_NO_CHANGE = re.compile(r"(?i)\bno (?:\w+ )?(?:change|improvement|gain|effect)|unchanged|remained")
# Before a number that is no score of the idea a sentence tells of.
_MIDWAY = re.compile(r"(?i)\b(?:the|an?|at|(?:threshold|cutoff)(?: of| to)?)\W*$")
_A_SCORE = re.compile(r"(?i)(?<!\w)(?:f1|precision|recall|accuracy|auc|r2|rmse|mae)(?!\w)")
_BAD_CALL = re.compile(r"TypeError: (([A-Z]\w+)\.(\w+)\(\) .*)")
_ARROW = re.compile(r"^-+> *\d+ (.*)$", re.MULTILINE)
_STOPPED_AT = re.compile(r"^-+> *(\d+) ", re.MULTILINE)
# A comment, and an import but for one under another name, which hides the class it is of.
_NOT_CODE = re.compile(r"#.*|^\s*(?:from|import)\b(?!.* as ).*$", re.MULTILINE)
_NAMES = re.compile(r"\b[A-Z]\w*[a-z][A-Z]\w*|\w+_\w+|(?<=')\w+(?=')")


def earlier_tries(
    history: Sequence[Experiment],
    best: Experiment | None,
    baseline: ExperimentResult,
    family: str,
) -> str:
    """The best try first, then the newest; "" before the first one, and for a family that is
    not in ``ON``. A try keeps its result. What it measured is added in turns while there is
    room, whole or not at all."""
    if family not in ON:
        return ""
    # The cells of a switch are copies of the try's whose prompt it asked.
    order = [n for n, exp in enumerate(history) if "switch" not in exp.candidate.changes]
    order.sort(key=lambda n: (not _is_the_best(history[n], best), -n))
    run = "\n".join(map(_ran, history))
    lines: list[str] = []
    found: list[list[str]] = []
    told: set[object] = set()
    reasons: dict[str, int] = {}
    for n in order[:TRIES]:
        exp, before = history[n], best_of_run(history[:n], baseline)
        led = best_of_run(history[: n + 1], baseline) is exp
        title = _LABEL.sub("", exp.candidate.description)
        if family == "vision":
            network, *ideas = _photo_try(exp)
            title = network or title
        elif family.startswith("prompt"):
            ideas = _prompt(exp, _starting_prompt(history), prompt_of(before))
            lost = _measured(exp, helped=False)
            ideas += [idea for idea in lost if not _on_a_part(exp, idea)][:IDEAS]
        else:
            ideas = _table_try(exp, best, run, told, led=led)
        ended = how_it_ended(exp, best, led=led, by_score=_by_score(exp, before, baseline))
        why = str(exp.candidate.changes.get("critic_rejected") or exp.candidate.changes.get(STAMP))
        if ended.startswith("thrown out") and (same := reasons.setdefault(why, n)) != n:
            ended = f"thrown out for the same reason as try {history[same].iteration}"
        ended += ", the change asked for was not seen" if never_ran(exp) else ""
        scores = _scores(exp, before, baseline)
        lines.append(f"- try {exp.iteration} ({_cut(title, _TITLE)}): {scores}{ended}")
        found.append(ideas)
    while len(_text(lines, len(order))) > ROOM:
        lines.pop()
    heads = list(lines)
    for turn in range(max(map(len, found), default=0)):
        for at, ideas in enumerate(found[: len(lines)]):
            was = lines[at]
            if turn < len(ideas):
                lines[at] += (". " if was == heads[at] else "; ") + ideas[turn]
            if len(_text(lines, len(order))) > ROOM:
                lines[at] = was
    return _text(lines, len(order))


def _text(lines: Sequence[str], tries: int) -> str:
    older = tries - len(lines)
    rest = [f"- and {older} older, not the best"] if older else []
    return "\n".join(line if line.endswith("...") else f"{line}." for line in (*lines, *rest))


def _by_score(exp: Experiment, before: Experiment | None, baseline: ExperimentResult) -> bool:
    """Whether a try led by its score alone, and not for a number the user typed."""
    marks = {k: v for k, v in exp.candidate.changes.items() if k != REACHED}
    unmarked = exp.candidate.model_copy(update={"changes": marks})
    alone = exp.model_copy(update={"candidate": unmarked})
    return best_of_run([*([before] if before else []), alone], baseline) is alone


def how_it_ended(
    exp: Experiment,
    best: Experiment | None = None,
    *,
    led: bool | None = None,
    by_score: bool = False,
) -> str:
    """How a try ended, in a few words. ``best`` is the run's best now, ``led`` whether the try
    was the best when it finished, None where that is not asked, and ``by_score`` whether its
    score alone made it that."""
    changes = exp.candidate.changes
    if _holdout_score(exp) is None:
        why = (exp.result.error if exp.result is not None else None) or ""
        why = why.removeprefix("code-gen contract: ").removeprefix("not scored: ")
        return f"no score, {_cut(dossier.error_line(why), _REASON)}" if why else "no score"
    if _was_floor_banked(exp):
        first = "the best so far, " if best is not None and exp.id == best.id else ""
        return f"{first}the harness's own fallback, the try handed nothing in"
    if leak := changes.get("critic_rejected"):
        ended = f"thrown out, {_cut(str(leak), _REASON)}"
    elif broke := changes.get(STAMP):
        ended = f"thrown out, it {_cut(str(broke), _REASON)}"
    elif over := changes.get("over_budget"):
        ended = f"over the serving budget at ${float(str(over)):,.0f} a month"
    elif best is not None and exp.id == best.id:
        ended = "the best so far"
    elif _is_the_best(exp, best):
        ended = "its prompt is the best one, asked with another model or setting since"
    elif changes.get("duplicate_submission"):
        ended = "it handed in an earlier try's answers again"
    else:
        ended = "not the best" if led is None else "beaten since" if led else "not better"
    if led and not by_score and (reached := changes.get(REACHED)):
        why = "because it" if ended == "the best so far" else "it led because it"
        ended += f", {why} {_cut(str(reached), _REASON)}"
    return ended


def _is_the_best(exp: Experiment, best: Experiment | None) -> bool:
    """Whether a try is the best, or wrote the prompt of a best that is a switch."""
    if best is None:
        return False
    switch = best.candidate.changes.get("switch")
    wrote = switch.get("prompt_from") if isinstance(switch, dict) else None
    return exp.id == best.id or exp.iteration == wrote


def _scores(exp: Experiment, before: Experiment | None, baseline: ExperimentResult) -> str:
    """The best score before a try and its own, as the loop weighed them."""
    own = _holdout_score(exp)
    bar = _holdout_score(before) if before is not None else None
    if bar is None and baseline.metrics is not None:
        bar = baseline.metrics.primary_value
    if isinstance(pair := exp.candidate.changes.get(COMPARED_ON_COMMON), list) and len(pair) == 2:
        own, bar = pair
    return "" if own is None or bar is None else f"{bar:.4f} -> {own:.4f}, "


def never_ran(exp: Experiment) -> bool:
    """Whether the change a try was asked for never ran. The loop marks a try in whose code it
    finds none of a few names, and the same change can be made without them. So the mark
    counts where neither a name the brief orders nor an idea the try measured speaks against
    it. A name that it only keeps, or the score's own, says nothing."""
    if not exp.candidate.changes.get("lever_unmeasured"):
        return False
    move, ran = _NEXT_SLOT.split(exp.hypothesis)[-1].partition("Known dead ends")[0], _ran(exp)
    ordered = its_move(exp.hypothesis)
    metric = exp.result.metrics.primary if exp.result and exp.result.metrics else ""
    score = split_name(metric)[0] if metric else "?"
    for name in _NAMES.findall(move):
        if name in metric or score in name or not re.search(rf"\b{name.lower()}\b", ordered):
            continue
        if re.search(rf"\b{name}\b", ran):
            return False
    return not any(_idea_tokens(move) & _idea_tokens(idea) for idea in _measured(exp))


def _cells(exp: Experiment) -> list[dict[str, Any]]:
    kept = exp.candidate.changes.get("cells")
    cells = kept if isinstance(kept, list) else []
    return [c for c in cells if isinstance(c, dict) and c.get("source") == "agent"]


def _worked(cell: dict[str, Any]) -> bool:
    return not (cell.get("error") or cell.get("timed_out"))


def _code(cell: dict[str, Any]) -> str:
    """The code of a cell without its comments and imports."""
    return _NOT_CODE.sub("", cell.get("code") or "")


def _ran(exp: Experiment) -> str:
    return "\n".join(map(_that_ran, _cells(exp)))


def _that_ran(cell: dict[str, Any]) -> str:
    """The code of a cell that ran. Of one that crashed: the lines that count, or where it had
    printed a number, those above the line it stopped at."""
    if _worked(cell := dossier.as_it_ran(cell)):
        return _code(cell)
    at = _STOPPED_AT.search(cell.get("error") or "")
    if at is None or not _NUMBER.search(cell.get("stdout") or ""):
        return ""
    return _code({"code": "\n".join((cell.get("code") or "").splitlines()[: int(at[1]) - 1])})


def _cut(text: str, limit: int) -> str:
    """A text on one line, cut at a word. The dots say that it was."""
    line = " ".join(text.split()).rstrip(".")
    if len(line) <= limit:
        return line
    return line[: limit - 4].rsplit(" ", 1)[0].rstrip(" ,;:") + " ..."


# ─── Tables ───────────────────────────────────────────────────────────────────────────────


def _table_try(
    exp: Experiment, best: Experiment | None, run: str, told: set[object], *, led: bool
) -> list[str]:
    """What a try measured, then the calls that crashed in it, without what a line above has
    ``told``. What helped is told of a try that lost, one that a bar threw out among them: the
    code of the best holds what helped it and the ones before it, and what a leak gained is no
    gain."""
    leaked = bool(exp.candidate.changes.get("critic_rejected"))
    asked, ideas = _idea_tokens(its_move(exp.hypothesis)), list[str]()
    measured = _measured(exp, helped=not led and not leaked, best=best)
    # What the change it was asked for did comes first: the rest is of steps around it.
    for idea in sorted(measured, key=lambda idea: not _idea_tokens(idea) & asked):
        if _key(idea) not in told and len(ideas) < IDEAS:
            ideas.append(idea)
            told.add(_key(idea))
    crashed = _crashes(exp, run, fixed=not _is_the_best(exp, best))
    ideas += [line for line in crashed if line not in told]
    told.update(crashed)
    return ideas


def _key(idea: str) -> object:
    """What two tries' words for one idea have in common: its scores, where they differ."""
    numbers = frozenset(_NUMBER.findall(idea))
    return numbers if len(numbers) > 1 else idea


def _measured(
    exp: Experiment, *, helped: bool = True, best: Experiment | None = None
) -> list[str]:
    """The digest's notes on what hurt, and on what helped, that the cells bear out. A loss with
    one score says that it is one, for beside the scores of the holdout it reads as a gain. What
    the cells of the ``best`` measured too is a step of its own code, and no idea of this try."""
    if exp.digest is None:
        return []
    cells, start = _cells(exp), dossier.build(exp).val_trail[:1]
    metrics = exp.result.metrics if exp.result is not None else None
    metric = metrics.primary if metrics is not None else ""
    # A note calls root_mean_squared_error RMSE.
    metric += " " + "".join(word[:1] for word in metric.split("_"))
    own = _cells(best) if best is not None and best.id != exp.id else []
    ideas = []
    for note in exp.digest.what_hurt:
        if idea := _idea(note, metric, cells, start):
            alone = len(_NUMBER.findall(_SCORES.findall(idea)[-1])) == 1
            ideas.append(f"{idea}, no gain" if alone else idea)
    for note in exp.digest.what_helped if helped else []:
        idea = _idea(note, metric, cells, start)
        if idea and not (own and _idea(note, metric, own, [])):
            ideas.append(idea)
    return ideas


def _idea(note: str, metric: str, cells: list[dict[str, Any]], start: list[float]) -> str:
    """A note cut to the idea and its scores: "NAME: 0.55 -> 0.58", or a sentence up to them. A
    long name is cut and keeps its scores.
    "" where it does not come down to that, speaks of another score than the run's, or where
    the cells do not bear it out."""
    name, _, rest = note.partition(": ")
    found = _SCORES.search(rest)
    # Plain words between the name and the score are left out: "no change (", "val F1".
    if found is not None and not re.search(r"(?<![A-Za-z])\d|[^\w\s(]", rest[: found.start()]):
        said, idea, behind = rest[: found.start()], f"{name}: {found[0]}", rest[found.end() :]
    elif (found := _SCORES.search(note)) is not None:
        name, idea, behind = note[: found.start()], note[: found.end()], note[found.end() :]
        said = ""
    if found is None or name.count("(") > name.count(")") or _MIDWAY.search(name + said):
        return ""
    if any(s.lower() not in metric for s in _A_SCORE.findall((said or name)[-25:] + behind[:12])):
        return ""
    numbers = _NUMBER.findall(found[0])
    if len(numbers) == 1:
        if re.match(r"[^;,]*?\d\.\d", re.sub(_BRACKETS, "", behind)):
            return ""  # the score behind it belongs to the idea too
        if _NO_CHANGE.search(said):
            idea, numbers = f"{idea} -> {numbers[0]}", numbers * 2
    if len(idea) > _IDEA:
        idea = re.sub(rf"\s*{_BRACKETS}", "", idea)
    idea = re.sub(r"\d+\.\d{5,}", lambda long: f"{float(long[0]):.4f}", " ".join(idea.split()))
    if len(idea) > _IDEA and (last := [*_SCORES.finditer(idea)]):
        front, scores = idea[: last[-1].start()].rstrip(" :"), idea[last[-1].start() :]
        idea = f"{_cut(front, _IDEA - len(scores) - 2)}: {scores}"
    apart = "v" in found[0]  # "0.6231 vs 0.6280" does not say which was measured first
    return idea if len(idea) <= _IDEA and _borne_out(name, numbers, cells, start, apart) else ""


def _borne_out(
    name: str, numbers: list[str], cells: list[dict[str, Any]], start: list[float], apart: bool
) -> bool:
    """Whether the cells printed every score, the last one not before the first, and scored both
    at a tuned threshold or neither. One score alone says something where the session did not
    begin with it, and the same score twice where two cells printed it."""
    at = [[n for n, cell in enumerate(cells) if _prints(cell, number)] for number in numbers]
    if not all(at):
        return False
    if len(numbers) == 1:
        return not any(_reads_as(value, numbers[0]) for value in start)
    if numbers[0] == numbers[-1]:
        return len(at[0]) > 1
    before = [n for n in at[0] if n <= at[-1][0]]
    tuned = _by_threshold(cells[at[-1][0]])
    unlike = tuned is not None and {_by_threshold(cells[n]) for n in before} == {not tuned}
    return apart or bool(before and (not unlike or re.search(r"(?i)thresh|cutoff", name)))


def _reads_as(value: float, number: str) -> bool:
    """Whether a printed value reads as this number, rounded or cut."""
    places = len(number.partition(".")[2])
    return f"{value:.{places}f}" == number or str(value).startswith(number)


def _prints(cell: dict[str, Any], number: str) -> bool:
    return any(_reads_as(float(n), number) for n in _NUMBER.findall(cell.get("stdout") or ""))


def _by_threshold(cell: dict[str, Any]) -> bool | None:
    """Whether a cell scored labels cut from probabilities; None where that is not plain."""
    code = cell.get("code") or ""
    cut, plain = "proba" in code, ".predict(" in code
    return cut if cut != plain else None


def _crashes(exp: Experiment, run: str, *, fixed: bool) -> list[str]:
    """A class called with a wrong or a missing argument, by the error's own words: how it ran
    later in the try, or that nothing in the run measured it. An error that names no class is
    left out, for what it stopped may have been fitted."""
    cells, told = _cells(exp), {}
    for at, cell in enumerate(cells):
        error = cell.get("error") or ""
        if not (bad := _BAD_CALL.search(dossier.error_line(error))):
            continue
        said, name, method = bad.groups()
        call = name
        if method != "__init__":
            line = _ARROW.search(error)
            held = re.search(rf"(\w+)\.{method}\(", line[1]) if line else None
            call = f"{held[1]}.{method}" if held else name
        later = "\n".join(map(_that_ran, cells[at + 1 :]))
        if ran := re.search(rf"\b{re.escape(call)}{_BRACKETS}", later):
            told[name] = f"crashed: {said}, then ran as {_cut(ran[0], 80)}" if fixed else ""
        elif not re.search(rf"\b{name}\b", run):
            told[name] = f"only crashed, never measured: {said}"
    return [line for line in told.values() if line]


# ─── Prompts and photos ───────────────────────────────────────────────────────────────────


def _board(exp: Experiment) -> list[dict[str, Any]]:
    """The prompts a session ranked. A row that a cell spoiled is left out."""
    kept = exp.result.artifacts.get(codegen.BOARD_JSONL) if exp.result is not None else None
    rows = []
    for line in (kept or "").splitlines():
        with contextlib.suppress(ValueError):
            rows.append(json.loads(line))
    kinds = {"system": str, "user_template": str, "n": int}
    return [
        row
        for row in rows
        if isinstance(row, dict) and all(isinstance(row.get(k), t) for k, t in kinds.items())
    ]


def _on_a_part(exp: Experiment, idea: str) -> bool:
    """Whether the last score of an idea is one of a prompt that the clock, the money or the
    provider let ask only a part of the sample: no other score there can be held against it. A
    few records without an answer make no part."""
    ranked = [
        row
        for row in _board(exp)
        if row.get("kind") == "rank" and isinstance(row.get("score"), float)
    ]
    whole = max((row["n"] for row in ranked), default=0)
    last = _NUMBER.findall(idea)[-1:]
    its = [row["n"] for row in ranked if last and _reads_as(row["score"], last[0])]
    return bool(its) and max(its) < 0.9 * whole


def _starting_prompt(history: Sequence[Experiment]) -> dict[str, Any] | None:
    rows = (row for exp in history for row in _board(exp))
    return next((row for row in rows if row.get("name") == "BASE"), None)


def _prompt(
    exp: Experiment, start: dict[str, Any] | None, best: Prompt | None = None
) -> list[str]:
    """The prompt a try handed in, by what it adds to the ``best`` before it where it is built on
    that one, else to the starting one, and its score on the most training rows it was asked on."""
    if (prompt := prompt_of(exp)) is None or start is None:
        return []
    text, first = (prompt.system, prompt.user_template), (start["system"], start["user_template"])
    if best is not None and _parts_at(text[0], best.system) > len(first[0]) + 40:
        said, first, added = [_beside(text[0], best.system)], (text[0], best.user_template), ""
    else:
        added, said = _cut(text[0].removeprefix(first[0]), 150), []
    if added:
        said.append(f'added "{added}"' if text[0].startswith(first[0]) else f'reads "{added}"')
    if text[1] != first[1]:
        said.append("changed the user template")
    own = [row for row in _board(exp) if (row["system"], row["user_template"]) == text]
    scored = [row for row in own if isinstance(row.get("score"), float)]
    most = max(scored, key=lambda row: row["n"], default=None)
    val = f", {most['score']:.4f} on {most['n']} training rows" if most else ""
    return [f"its prompt {' and '.join(said)}{val}" if said else "it handed in the starting prompt"]


def _parts_at(one: Sequence[str], other: Sequence[str]) -> int:
    """How many letters, or words, two texts begin with alike."""
    pairs = enumerate(zip(one, other, strict=False))
    return next((n for n, (a, b) in pairs if a != b), min(len(one), len(other)))


def _beside(new: str, best: str) -> str:
    """What a prompt changed in the best one before it, by the words between those that both
    begin and end with."""
    old, now = best.split(), new.split()
    at = _parts_at(old, now)
    back = min(_parts_at(old[::-1], now[::-1]), len(old) - at, len(now) - at)
    gone, came = (" ".join(words[at : len(words) - back]) for words in (old, now))
    if gone and came:
        return f'put "{_cut(came, 90)}" in place of "{_cut(gone, 60)}" in the best one before it'
    if came or gone:
        how = f'added to the best one before it "{_cut(came, 150)}"'
        return how if came else f'cut from the best one before it "{_cut(gone, 150)}"'
    return "is the best one before it"


_FIELDS = (
    *("backbone", "model", "image_size", "unfreeze", "epochs", "batch_size", "lr", "augment"),
    *("optimizer", "schedule", "label_smoothing", "weight_decay", "layers", "head"),
    *("head_init", "drop_stages", "seed"),
)

# What stands beside the settings in the line of an own network, and what its name says already.
_NO_SETTING = frozenset({"val", "val_accuracy", "val_r2", "seconds", "epochs_run", "epochs_planned"})
_IN_THE_NAME = frozenset({"model", "backbone", "image_size", "unfreeze", "epochs"})


def _photo_try(exp: Experiment) -> list[str]:
    """The network a try handed in, the rest of its recipe, its other fits by what was
    different, then a call that fit() refused. A setting two of its fits differ in is told of
    both, and own code can have any."""
    cells, kept = _cells(exp), _as_run(vl.recipe_of(exp))
    fits = [(_as_run(t.recipe), t.val) for t in vl.tries(cells) if t.val is not None]
    if not kept and fits:
        kept = fits[-1][0]
    own = [one for one in (kept, *(recipe for recipe, _ in fits)) if one.get("model")]
    fields = dict.fromkeys((*_FIELDS, *(k for one in own for k in one if k not in _NO_SETTING)))

    def moved(recipe: dict[str, Any]) -> list[str]:
        gone = kept if bool(recipe.get("model")) == bool(kept.get("model")) else {}
        other = (k for k in fields if (k in recipe or k in gone) and recipe.get(k) != kept.get(k))
        return [_setting(k, recipe[k]) if k in recipe else f"no {k}" for k in other]

    network, _, rest = vl.describe(kept).partition(", ")
    differ = {part.removeprefix("no ").partition(" ")[0] for one, _ in fits for part in moved(one)}
    for k in fields:
        named = k in _IN_THE_NAME or f", {k} " in f", {rest}"
        if kept.get(k) and not named and (k in differ or kept.get("model")):
            rest += f", {_setting(k, kept[k])}"
    told = [f"{rest}{_val(kept.get('val'))}"] if rest else []
    for recipe, val in fits:
        if (other := moved(recipe)) and (line := ", ".join(other) + _val(val)) not in told:
            told.append(line)
    refused = []
    for cell in cells:
        error = cell.get("error") or ""
        why = re.search(r"^RecipeError: (?!one epoch)(.*)", error, re.MULTILINE)
        at = _ARROW.search(error)
        if why and at and (call := re.search(rf"\bfit{_BRACKETS}", at[1])):
            refused.append(f"{call[0]} was refused: {_cut(why[1], 100)}")
    return [network, *told[:IDEAS], *refused]


def _as_run(recipe: dict[str, Any]) -> dict[str, Any]:
    """A recipe with the epochs that ran: a fit cut by the time budget keeps the number asked."""
    ran = recipe.get("epochs_run")
    return {**recipe, "epochs": ran or "under 1"} if isinstance(ran, int) else recipe


def _setting(name: str, value: object) -> str:
    return f"{name} {_cut(str(value), 40)}"


def _val(value: object) -> str:
    return f": val {value:.4f}" if isinstance(value, float) else ""


__all__ = ["ON", "earlier_tries", "how_it_ended", "never_ran"]
