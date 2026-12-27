"""What a person types at the pause in their own words, read by a model into the lines the
pause reads. Code reads each line back and holds it against what was typed."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, Any, NamedTuple

from iterate.core.evals import FEW, Evals, lines, read_line, why_not, without_counts
from iterate.core.groups import Test, as_numbers, on_one_line, plain
from iterate.core.profile import rounded
from iterate.core.scoring import ONE_LABEL, split_name
from iterate.core.weak_spots import FEWEST
from iterate.prompts import PROMPTS
from iterate.schemas.llm import Message

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import pandas as pd

    from iterate.core.evals import Group, Look
    from iterate.core.profile import Study

log = logging.getLogger(__name__)

_WORDS: dict[str, Any] = PROMPTS["eval_words"]
# As the Eval Builder reads them everywhere else.
_RARE: str = PROMPTS["eval_builder"]["rare_value"]
_RARE_LABEL: str = PROMPTS["eval_builder"]["rare_label"]
REPLIES = 3
TOKENS = 300
# What the screen puts before a label where it does not name the target.
_BEFORE_LABEL = "|".join(
    f"(?<={x} )" for x in (*(f"{score} of" for score in ONE_LABEL), "says", "saying", "calls")
)
# No line of a reply is read after these. A model that has lost its way writes one bad line
# after another, and on a large table each takes seconds.
MOST_REFUSED = 5


@dataclass(frozen=True)
class Reading:
    """What typed words came to."""

    # As the words change them, None where nothing changes.
    evals: Evals | None = None
    # For the person: the model's answer, what is so already, or why the words were not read.
    said: str = ""
    read: bool = True


class _Pause(NamedTuple):
    """A person's own words, and what they were looking at."""

    typed: str
    screen: Evals
    look: Look
    label: str


class _No(NamedTuple):
    """Why a line is not taken, for the model that wrote it and for the person who typed."""

    model: str
    person: str


def read(
    typed: str,
    evals: Evals,
    look: Look,
    *,
    columns: str,
    ask: Callable[[list[Message], int], str],
) -> Reading:
    """``columns``: what a model may know of each column. ``ask``: one guarded call of the
    Eval Builder, the talk and the most tokens of the reply."""
    pause = _Pause(typed, evals, look, _label(evals, look))
    shown = {"screen": screen(evals, look), "columns": columns, "typed": typed}
    talk = [
        Message(role="system", content=_system(look, pause.label)),
        Message(role="user", content=_WORDS["user_template"].format(**shown)),
    ]
    last = ""
    for _ in range(REPLIES):
        reply = ask([*talk], TOKENS)
        now = evals
        said: list[str] = []
        so_already: list[str] = []
        refused: list[_No] = []
        each = _lines(reply, look.target)
        for line in each:
            if (answer := _SAY.fullmatch(line)) is not None:
                said.append(answer["text"])
                continue
            taken = _taken(line, each, now, pause)
            if isinstance(taken, _No):
                refused.append(taken)
                if len(refused) == MOST_REFUSED:
                    break
            elif isinstance(taken, str):
                so_already.append(taken)
            else:
                now = taken
        if each and not refused:
            # A main score asked for again takes the worse mistake off the screen.
            if _judged(now) == _judged(evals) and now.mistake in ("", evals.mistake):
                return Reading(said=_joined([*said, *so_already]) or "That is so already.")
            return Reading(now, _joined(said))
        last = refused[0].person if refused else "The model gave no answer"
        why = _joined(no.model for no in refused) or _WORDS["no_reply"]
        talk += [Message(role="assistant", content=reply)] if reply.strip() else []
        talk.append(Message(role="user", content=_WORDS["not_taken"].format(why=why)))
    return Reading(said=_joined([last]), read=False)


def _joined(texts: Iterable[str]) -> str:
    """Each text once, one sentence after the other."""
    once = dict.fromkeys(texts)
    return " ".join(text if text.endswith((".", "!", "?", ":")) else f"{text}." for text in once)


def _judged(evals: Evals) -> tuple[object, ...]:
    """What the evals hold a try to, what they watch and what they take each label for."""
    return (
        evals.main,
        {(bar.on, bar.floor) for bar in evals.bars},
        {group.on for group in evals.groups},
        None if evals.notes is None else evals.notes.means,
        None if evals.aside is None else _judged(evals.aside),
    )


# ─── What the model reads ──────────────────────────────────────────────────


def screen(evals: Evals, look: Look) -> str:
    """What the pause shows, as plain text and without what no model may read: a count of the
    holdout, the largest value of the target, a text or a label that only a few rows have."""
    known = {_RARE_LABEL, *(label for label in look.labels if can_be_told(label, look))}
    # The longest first: one label can be the start of another.
    names = "|".join(map(re.escape, sorted({*look.labels, *known}, key=len, reverse=True)))
    label = re.compile(
        rf"(?:(?<={re.escape(look.target)} = )|{_BEFORE_LABEL})(?:{names})(?!\w)"
        rf"|(?<=; )(?:{names})(?= as: )|(?<= Type: )(?:{names})(?= means )"
    )
    out = []
    told = replace(look, study=study(look), least=FEWEST)
    for head, rows in lines(_told(evals, look), told):
        for n, row in enumerate(rows):
            text = row if isinstance(row, str) else "".join(row)
            if text.startswith("Too few holdout rows"):
                text = re.sub(
                    r"(?s)(?<=group: ).+(?=\. \d+ are needed)", lambda _: _too_few(look), text
                )
            text = re.sub(
                r"has [\d,]+ such rows? and \d+ are needed", "has too few such rows", text
            )
            text = re.sub(r", the largest is \S+?\.(?=\s|$)", ".", text)
            text = label.sub(lambda own: own[0] if own[0] in known else _RARE_LABEL, text)
            # An error can quote a cell.
            for error in filter(None, (look.unstudied, look.trouble)):
                text = text.replace(error, "an error")
            out.append(f"{'' if n else head:12}{text}")
    return "\n".join(out)


def can_be_told(label: str, look: Look) -> bool:
    """Whether a model may read the name of a label: it is judged, or enough rows have it. A
    rarer one can be a person's."""
    rows = look.shares.get(label, 0.0) * len(look.truth)
    return label in look.judged or bool(rows >= enough(look.dataset.train_features))


def _too_few(look: Look) -> str:
    """The labels that cannot be judged, without how many rows they have."""
    named = [f"{look.target} = {x}" for x in look.few if can_be_told(x, look)][-5:]
    rest = len(look.few) - len(named)
    if not named:
        return f"{rest} rare label{'s' * (rest > 1)}"
    return ", ".join(named) + (f" and {rest} more" if rest else "")


def study(look: Look) -> Study | None:
    """The study of the training rows as a model may read it."""
    if look.study is None:
        return None
    each = ((x if can_be_told(x, look) else _RARE_LABEL, share) for x, share in look.study.labels)
    if (spread := look.study.spread) is not None:
        middle, high, top = rounded(spread)
        spread = middle, high, top
    return replace(look.study, labels=tuple(each), spread=spread)


def _told(evals: Evals, look: Look) -> Evals:
    """The evals with their rules and labels as a model may read them."""

    def told(words: str, rule: str) -> str:
        return _without_rare(words or rule, rule, look)

    def named(label: str) -> str:
        return label if not label or can_be_told(label, look) else _RARE_LABEL

    groups = tuple(
        replace(group, label=named(group.label), words=told(group.words, group.rule))
        for group in evals.groups
    )
    bars = tuple(
        replace(bar, label=named(bar.label), words=told(bar.words, bar.group)) for bar in evals.bars
    )
    return replace(evals, groups=groups, bars=bars, aside=evals.aside and _told(evals.aside, look))


def _without_rare(said: str, rule: str, look: Look) -> str:
    """A text without the values of a rule that only a few rows have."""
    frame = look.dataset.train_features
    every, rare = set[str](), set[str]()
    for test in (test for way in look.rule(rule).ways for test in way) if rule else ():
        for value in test.values:
            if isinstance(value, str):
                forms = {value, on_one_line(value), json.dumps(value, ensure_ascii=False)[1:-1]}
            else:
                forms = {plain(value), plain(value, year=True)}
            if any(form in said for form in forms):
                every, rare = every | forms, rare if shared(test, value, frame) else rare | forms
    if not rare:
        return said
    # All at once and the longest first: one value can be a part of another.
    each = "|".join(map(re.escape, sorted(every, key=len, reverse=True)))
    whole = re.compile(rf"(?<!\w)(?<!\d[.,])(?:{each})(?!\w|[.,]\d)")
    return whole.sub(lambda found: _RARE if found[0] in rare else found[0], said)


def _label(evals: Evals, look: Look) -> str:
    """The label a line is about where the person names none."""
    if (label := split_name(evals.main)[1]) is not None and can_be_told(label, look):
        return label
    if look.pair is not None:
        return look.pair[0]
    known = [label for label in look.labels if can_be_told(label, look)]
    return (look.judged or known or ["LABEL"])[-1]


def _system(look: Look, label: str) -> str:
    kind = "number_" if look.numbers else ""
    scores = _WORDS[f"{kind}scores"].format(label=label)
    each = _WORDS["lines"] | (_WORDS["number_lines"] if look.numbers else {})
    reads = [f"{line:26}{does.format(scores=scores)}" for line, does in each.items() if does]
    who = _WORDS[f"{kind}who"].format(target=look.target, label=label)
    system: str = _WORDS["system"].format(lines="\n".join(reads), who=who, target=look.target)
    return system


def _for_a_model(said: str, line: str, look: Look) -> str:
    """What is said back to a line, without what no model may read: what only the holdout can
    tell, and a text that only a few rows have. Without the number it offers too, which nobody
    typed."""
    said = without_counts(on_one_line(said))
    said = said.partition(" You can ask for a number, such as: ")[0]
    if "most common" in line.lower():
        # Said back, "one of its 12 most common values" is a list of them.
        said = said.partition(" where ")[0]
    if said.startswith("That cannot be the main score") and "Some that can: " not in said:
        named, listed, _ = said.partition("; its labels are ")
        known = [str(x) for x in look.shares.index if can_be_told(x, look)][:10]
        return f"{named}{listed}{', '.join(known)}" if listed and known else named.split(":")[0]
    named, listed, _ = said.partition("; it has ")
    column = named.partition(" has no value ")[0]
    if not listed or column not in look.dataset.train_features:
        return said
    known = _shared(look.dataset.train_features[column])[:8]
    return f"{named}{listed}{', '.join(known)}" if known else named


def _example(look: Look) -> str:
    """A rule on this table, with no value that only a few rows have."""
    column = look.dataset.train_features.columns[-1]
    cells = look.dataset.train_features[column]
    middle = float(as_numbers(cells).mean())
    if isfinite(middle):
        return str(Test(str(column), ">", (float(f"{middle:.2g}"),)))
    known = _shared(cells)
    return str(Test(str(column), "==", (known[0],)) if known else Test(str(column), "is not empty"))


def _shared(cells: pd.Series) -> list[str]:
    """The texts of a column that a model may read, the most common first."""
    texts = cells.dropna().astype(str).str.strip()
    counts = texts[texts != ""].value_counts()
    return [*counts.index[counts >= enough(cells)]]


def enough(rows: pd.DataFrame | pd.Series) -> float:
    """How many rows have to share a value that a model may read."""
    return max(FEW, len(rows) / 100)


def shared(test: Test, value: str | float, rows: pd.DataFrame) -> bool:
    """Whether a model may read this value of a rule: the edge of a range, or a text or a number
    that enough rows have."""
    if test.op in ("<", "<=", ">", ">="):
        return True
    op = test.op if test.op in ("contains", "has word") else "=="
    its = replace(test, op=op, values=(value,))  # type: ignore[arg-type]
    return bool(its.mask(rows).sum() >= enough(rows))


# ─── What the model wrote ──────────────────────────────────────────────────

_FENCE = re.compile(r"^\s*```\w*\s*$", re.M)
# A label can be -1, so a dash with a digit right behind it is no bullet.
_BULLET = re.compile(r"^\s*(?:[-*\u2022]+(?!\d)|\d+[.)]\s)")
_SAY = re.compile(r"say\s*:\s*(?P<text>\S.*)", re.I)
_ONLY = re.compile(r"only\s+(?=watch\s)", re.I)
# qwen3:14b writes a bar in two lines.
_BAR_BELOW = re.compile(
    r"^(?P<lead>[^\w\n]*)watch\s+(?P<who>\S.*?)[ \t]*\n"
    r"[^\w\n]*(?:who\s+)?must\s+not\s+get\s+worse[^\w\n]*$",
    re.I | re.M,
)
_WHO_LAST = re.compile(
    r"(?:(?:who\s+)?must\s+not\s+get\s+worse\b\s*(?::|on\b|for\b)?"
    r"|(?:put\s+)?(?:a\s+|the\s+)?bar\s+on\b)\s*(?P<who>.+?)(?:\s+must\s+not\s+get\s+worse)?",
    re.I,
)
_HOLD = re.compile(r"(?:(?:the\s+)?rows\s+)?(?:where\s+)?(?P<rule>.+?)\s+must\s+not\s+.+", re.I)
_LEAST = re.compile(r"find\s+at\s+least\s+(\d+(?:\.\d+)?)\s*(?:%|(?:in|of|out\s+of)\s+(\d+))", re.I)
_BEFORE_WHO = re.compile(
    rf"(?:(?:only\s+)?watch|{_LEAST.pattern}\s+of|drop\s+the\s+bar\s+on)\s+", re.I
)
_NO_LABEL = re.compile(r"main(?:\s+score)?(?:\s+is\s|\s*[:=])\s*(f1|recall|precision)\W*", re.I)
# What `read_line` answers where a line asks for what is so already.
_SO_ALREADY = re.compile(
    r"It is on already|Every try is measured on |There is no bar on it|There is no group\.$"
)


def _lines(reply: str, target: str) -> list[str]:
    """The lines of a reply as the pause reads them, in the order they are to be taken."""
    whole = _BAR_BELOW.sub(r"\g<lead>\g<who> must not get worse", _FENCE.sub("", reply))
    written = whole.splitlines()
    each = [line for one in written if (line := _bare_line(one, target))]
    # What goes off the screen goes before what the same reply puts there.
    each.sort(key=lambda one: 0 if one.lower().startswith("drop") else 1 if _ONLY.match(one) else 2)
    # After the first "only watch" the others add to it.
    more = [n for n, line in enumerate(each) if _ONLY.match(line)][1:]
    return [_ONLY.sub("", line) if n in more else line for n, line in enumerate(each)]


def _bare_line(written: str, target: str) -> str:
    """A line without what a model puts around it, and with its parts in the pause's order."""
    line = _BULLET.sub("", written).strip(" \t*")
    # A quote mark at one end alone is that of a column.
    line = line.strip("`") if line[:1] == line[-1:] == "`" else line
    if _SAY.match(line) is None:
        # The examples a model reads have an arrow before the line.
        line = line.rpartition(" -> ")[2]
    if _SAY.match(line) is not None:
        return line
    if (bar := _WHO_LAST.fullmatch(line)) is not None:
        line = f"{bar['who']} must not get worse"
    return _label_first(line, target)


def _label_first(line: str, target: str) -> str:
    """A line whose rule holds a test on the target beside others, with that test before the
    rule, as the label the rule is about."""
    test = rf"(?<!\w){re.escape(target)}\s*==?\s*(?:\"[^\"]*\"|'[^']*'|\S+)"
    tests = re.findall(test, line, re.I)
    rule = re.sub(rf"\s+and\s+{test}|{test}\s+and\s+", "", line, flags=re.I)
    if len(tests) != 1 or rule == line or re.search(r"\s(?:where|or)\s", line, re.I):
        return line
    before = _BEFORE_WHO.match(rule)
    at = before.end() if before else 0
    return f"{rule[:at]}{tests[0]} where {rule[at:]}"


def _taken(line: str, each: Sequence[str], now: Evals, pause: _Pause) -> Evals | str | _No:
    """The evals as a line leaves them, what to tell the person where it changes nothing, or
    why it is not taken. ``each``: all the lines of its reply."""
    look = pause.look
    try:
        if (no := _not_typed(line, each, pause)) is not None:
            return no
        if look.pair is not None and (score := _NO_LABEL.fullmatch(line)) is not None:
            line = f"main is {score[1]} of {pause.label}"
        answer = read_line(line, now, look, pause.screen)
        because = "" if isinstance(answer, Evals | str) else why_not(line, pause.screen, look)
    except Exception:  # a model can write anything
        log.debug("eval_words: a line could not be read", exc_info=True)
        answer, because = None, ""
    if isinstance(answer, Evals):
        # A question states nothing: the line would stand as the person's own word.
        states = answer.notes != now.notes or answer.mistake not in ("", now.mistake)
        return line if states and pause.typed.rstrip().endswith("?") else answer
    if isinstance(answer, str):
        if _SO_ALREADY.match(answer) is not None:
            return answer
        bar = _HOLD.fullmatch(line)
        if bar is not None and answer.startswith("Of which label?"):
            whole = {"target": look.target, "label": pause.label, "rule": bar["rule"]}
            return _No(_WORDS["needs_label"].format(**whole), answer)
        return _No(_for_a_model(answer, line, look), answer)
    if (missing := re.match(r"no column (['\"])(.*?)\1;", because)) is not None:
        first = re.split(r"[\s=<>!)]", look.target, maxsplit=1)[0]
        if missing[2].lower() in (look.target.lower(), first.lower()):
            kind = "number_" if look.numbers else ""
            return _No(
                _WORDS[f"{kind}on_the_target"].format(target=look.target),
                f"No rule can use {look.target}, because it is what the models predict",
            )
    if because:
        return _No(_for_a_model(because, line, look), f"I could not find those rows: {because}")
    said = f"The model made this of it, which is no line here: {line[:60]}"
    return _No(_WORDS["no_line"].format(line=line[:60]), said)


# ─── Whether it is what they typed ─────────────────────────────────────────

_IN_LINE = re.compile(r"\bgroup\s+(\d+)\b", re.I)
_SOME = r"#?\d+(?:\s*(?:-|to\b)\s*#?\d+)?\b"
_GROUPS = re.compile(
    rf"\b(?:groups?|grps?)(?![a-z])\.?\s*{_SOME}"
    rf"|\b(?:drop|lose|no|number)\b\.?\s*{_SOME}(?!\s*(?:%|per\s?cent|pct|of\b|out\b|in\b))"
    rf"|^\s*{_SOME}(?=\s+(?:must|should|can|may|has|is)\b)"
)
_ALL_BUT = re.compile(r"\b(?:keep|only|but|except|others?|just|leave|rest)\b")
_WATCH = re.compile(
    r"\b(?:watch|(?:keep\s+)?(?:an\s+)?eye on|show me|track|look at|see how|let me see)\b"
)
_BAR = re.compile(
    r"wors|less|fewer|lose|losing|loos|drop|keep|hold|hurt|miss|as good|same|protect|least|bar\b"
    r"|tank|regress|slop|slip|suffer|must|never|not\b|dont|doesnt|cant|n't"
)
_BAR_GOES = re.compile(r"drop\s+(?:the\s+|all\s+)?bars?\b", re.I)
_OF_GROUPS = re.compile(
    r"\b(?:drop|clear|remove|take|lose|hide|delete|forget|no|(?:do not|don'?t)\s+need)\s+"
    r"(?:(?:off|out|all|the|both|those|these|other|any|my|two|of)\s+)*(?:\w+\s+){0,2}?"
    r"(?:groups?|grps?)\b(?:\s*#?\d+)?"
)
# What asks for something to go, or lets a model lose something.
_GOES = re.compile(
    r"\b(?:drop\w*|remov\w+|delet\w+|tak(?:e|ing)|off|away|without|no|not|never|los(?:e|ing)"
    r"|loos\w+|forget|skip|clear\w*|rid|mov(?:e|ing)|instead|stop\w*|ignor\w+|cancel\w*|kill"
    r"|allow\w*|fine|ok|okay|care|mind|matters?|relax\w*|may|can|could|even|worse|fewer|less"
    r"|free|swap|switch|replace|change|rather|but|except|scrap|undo|lift\w*"
    r"|dont|doesnt|cant|wont|isnt)\b|n't"
)
# A column can be called one of these, and in a sentence they are only words.
_PLAIN = re.compile(
    r"models?|base|groups?|bar|score|main|rows?|time|day|today|type|kind|people|number"
)
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)\s*(%|per\s?cent|pct)?")
_UNITS = ("", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_TENS = ("", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_IN_LETTERS = re.compile(
    rf"\b(?:({'|'.join(_TENS[1:])})(?:[\s-]({'|'.join(_UNITS[1:])}))?|({'|'.join(_UNITS[1:])}))\b"
)
_PARTS: dict[str, tuple[float, ...]] = {
    "half": (50,),
    "thirds?": (100 / 3, 200 / 3),
    "quarters?": (25, 75),
    r"every\w*|all|hundred": (100,),
}


def _not_typed(line: str, each: Sequence[str], pause: _Pause) -> _No | None:
    """What the person's own words hold against a line."""
    said = pause.typed.lower().replace("\u2019", "'")
    if (group := _IN_LINE.search(line)) is not None:
        number, many = int(group[1]), len(pause.screen.groups)
        if not 1 <= number <= many:
            those = "group 1" if many == 1 else f"1 to {many}"
            whole = {"number": number, "those": those, "rule": _example(pause.look)}
            person = f"There is no group {number} on the screen"
            return _No(_WORDS["no_such_group" if many else "no_groups"].format(**whole), person)
        its = pause.screen.groups[number - 1]
        if named := _groups_named(said):
            # After the first of a list the others stand there as mere numbers.
            alone = re.search(rf"(?<![\w.]){number}(?!\w|\.\d|\s*%)", said)
            if not (alone or any(number in some for some in named) or _ALL_BUT.search(said)):
                other = min(some.start for some in named)
                person = f"You named group {other}, and I read group {number}"
                return _No(_WORDS["other_group"].format(named=other, number=number), person)
        elif beside := _named_beside(its, line, each, said, pause):
            why, some = beside
            rule = _without_rare(its.rule, its.rule, pause.look)
            whole = {"number": number, "rule": rule, "named": ", ".join(some)}
            person = f"You named {', '.join(some)}, and group {number} is this: {its.shown}"
            return _No(_WORDS[why].format(**whole), person)
    if (floor := _LEAST.match(line)) is not None and not _names_the_share(said, floor):
        share = _LEAST.sub(lambda found: found[0].split("least", 1)[1].strip(), floor[0])
        person = f"I read that {share} must be found, and you did not name that share"
        return _No(_WORDS["no_number"], person)
    if _BAR_GOES.match(line) and _GOES.search(_OF_GROUPS.sub(" ", said)) is None:
        return _No(_WORDS["no_drop"], "I read that a bar goes, and you did not ask for that")
    watched = _WATCH.search(said) is not None and _BAR.search(_WATCH.sub("", said)) is None
    if watched and _HOLD.fullmatch(line) is not None:
        return _No(_WORDS["only_watch"], "You asked to see those rows, and I read a bar")
    return None


def _groups_named(said: str) -> list[range]:
    """The numbers of groups in the typed words: group 3, drop 2, groups 1 to 3."""
    each = [[int(n) for n in re.findall(r"\d+", found)] for found in _GROUPS.findall(said)]
    return [range(min(numbers), max(numbers) + 1) for numbers in each]


def _named_beside(
    its: Group, line: str, each: Sequence[str], said: str, pause: _Pause
) -> tuple[str, list[str]] | None:
    """What the typed words name instead of a group, behind the refusal it makes: some of the
    values in its list and not the others, or columns that no line of the reply is about."""
    look = pause.look
    tests = [test for way in look.rule(its.rule).ways for test in way]
    for test in tests:
        values = [str(value) for value in test.values if test.op == "in"]
        named = [value for value in values if _names(said, value)]
        # A yes or a no is a word of its own.
        if {*map(_bare, named)} - {"yes", "no"} and len(named) < len(values):
            return "holds_more", named
    # The groups to keep are named too where the others go.
    if line.lower().startswith("drop") and _ALL_BUT.search(said) is not None:
        return None
    its_own = [its.name, *(str(own) for test in tests for own in (test.column, *test.values))]
    if any(_names(said, own) for own in its_own):
        return None
    about = [one for one in each if not _SAY.match(one)]
    numbers = {int(n) for one in about for n in _IN_LINE.findall(one)}
    about += [group.rule for n, group in enumerate(pause.screen.groups, 1) if n in numbers]
    columns = [*map(str, look.dataset.train_features.columns), *[look.target] * look.numbers]
    known = [c for c in columns if len(_bare(c)) > 2 and not _PLAIN.fullmatch(_bare(c))]
    theirs = [c for c in known if _names(said, c) and not _names(" ".join(about), c)]
    return ("other_rows", theirs) if theirs else None


def _names(said: str, name: str) -> bool:
    """Whether the words hold a column or a value by its name."""
    return bool(_bare(name)) and f" {_bare(name)} " in f" {_bare(said)} "


def _bare(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def _names_the_share(said: str, floor: re.Match[str]) -> bool:
    """Whether the typed words name the share a line holds a try to: 80%, 0.8, 8 of 10, 2 in
    10 missed, half."""

    def digits(found: re.Match[str]) -> str:
        ten, more, one = (part or "" for part in found.groups())
        return str(10 * _TENS.index(ten) + _UNITS.index(more or one))

    words = _GROUPS.sub(" ", said)
    parts = (share for part, share in _PARTS.items() if re.search(rf"\b(?:{part})\b", words))
    shares = [share for each in parts for share in each]
    found = [(float(x), sign) for x, sign in _NUMBER.findall(_IN_LETTERS.sub(digits, words))]
    for x, sign in found:
        shares += [100 * x, 100 - 100 * x] if 0 < x < 1 else [x, 100 - x] if sign else [x]
        shares += [s for y, _ in found if x < y for s in (100 * x / y, 100 - 100 * x / y)]
    asked = 100 * float(floor[1]) / (float(floor[2] or 100) or 1)
    return any(abs(asked - share) <= 1 for share in shares)
