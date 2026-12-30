"""What a person types at the pause in their own words, read by a model into the lines the
pause reads. Code reads each line back and holds it against what was typed."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, Any, NamedTuple

from iterate.core.evals import (
    FEW,
    ONE_LABEL_HELD,
    Evals,
    lines,
    read_line,
    why_not,
    without_counts,
)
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
# So many labels get a line on what they stand for, none longer than this.
MOST_MEANT = 4
LONGEST_CODE = 20
_SAYS = "say: TEXT"
# Asks for a bar or a share, or names a group, beyond all doubt. People tell which mistake is
# worse with "not", "never" and "at least" too.
_A_WISH = re.compile(
    r"\b(?:not|never|cannot|\w+n['\u2019]?t)\s+(?:(?:get|do|go|perform)\s+(?:any\s+|much\s+)?worse\b"
    r"(?!\s+than\s+(?!(?:now|today|before|it|they)\b))"
    r"|be\s+(?:any\s+)?worse\s+than\s+(?:now|today|before|it\s+is|they\s+are)\b)"
    r"|\bgroups?\s*#?\d|\bdrop\s+(?:all\s+|the\s+|both\s+)*(?:bars?|groups?)\b"
    r"|^\W*(?:(?:please|also|only|just)\s+)*watch\s+(?!out\b)"
    r"|\b(?:find|catch)\s+at\s+least\b",
    re.I,
)
TOKENS = 300
# What the screen puts before a label where it does not name the target.
_BEFORE_LABEL = "|".join(
    f"(?<={x} )" for x in (*(f"{score} of" for score in ONE_LABEL), "says", "saying", "calls")
)
# No line of a reply is read after these. A model that has lost its way writes one bad line
# after another, and on a large table each takes seconds.
MOST_REFUSED = 5
# A longer line is none, and the time to read one grows with the square of its length.
LONGEST = 600


@dataclass(frozen=True)
class Reading:
    """What typed words came to."""

    # As the words change them, None where nothing changes.
    evals: Evals | None = None
    # For the person: the model's answer, what is so already, or why the words were not read.
    said: str = ""
    read: bool = True
    # Whether they tell which mistake is worse, or that both are as bad.
    on_a_mistake: bool = False


class _Pause(NamedTuple):
    """A person's own words, and what they were looking at."""

    typed: str
    screen: Evals
    look: Look
    label: str

    @property
    def said(self) -> str:
        """The words in small letters."""
        return self.typed.lower().replace("\u2019", "'")


class _No(NamedTuple):
    """Why a line is not taken, for the model that wrote it and for the person who typed."""

    model: str
    person: str


def about(typed: str, look: Look, ask: Callable[[list[Message], int], str]) -> str:
    """What typed words are, by the model's own word: a wish, a question, that one mistake is
    worse, that both are as bad, or what a label stands for. "" where nothing hangs on it: a
    wish in plain sight, or no label that could be meant. ``ask``: as for ``read``."""
    named = [*(look.pair or _known(look))]
    plain = typed.rstrip().endswith("?") or _A_WISH.search(typed) is not None
    if plain or look.numbers or not named:
        return ""
    *others, last = named if len(named) == len(look.shares) else [*named, "another"]
    labels = f"{', '.join(others)} or {last}" if others else last
    system = _WORDS["about"].format(target=look.target, labels=labels)
    talk = [Message(role="system", content=system), Message(role="user", content=typed)]
    said = _THOUGHT.sub("", ask(talk, TOKENS)).lower()
    word = re.search(r"wish|question|mistake|both|label", said)
    return "" if word is None else word[0]


def read(
    typed: str,
    evals: Evals,
    look: Look,
    *,
    columns: str,
    ask: Callable[[list[Message], int], str],
    labels: bool = False,
) -> Reading:
    """``columns``: what a model may know of each column. ``ask``: one guarded call of the
    Eval Builder, the talk and the most tokens of the reply. ``labels``: the words tell what a
    label stands for. Only then the model gets lines for that: with a longer list a small one
    reads any other wish less well."""
    pause = _Pause(typed, evals, look, _label(evals, look))
    more = _of_the_labels(look) if labels else {}
    shown = {"screen": screen(evals, look), "columns": columns, "typed": typed}
    talk = [
        Message(role="system", content=_system(look, pause.label, more)),
        Message(role="user", content=_WORDS["user_template"].format(**shown)),
    ]
    last = ""
    for _ in range(REPLIES):
        reply = ask([*talk], TOKENS)
        now = evals
        said: list[str] = []
        so_already: list[str] = []
        done: list[str] = []
        refused: list[_No] = []
        each = _lines(reply, look.target)
        for line in each:
            if (answer := _SAY.fullmatch(line)) is not None:
                if not more or (told := _told_as_an_answer(answer["text"], now, look)) is None:
                    said.append(answer["text"])
                    continue
                line = told
            taken = _taken(line, each, now, pause)
            if isinstance(taken, _No):
                refused.append(taken)
                if len(refused) == MOST_REFUSED:
                    break
            elif isinstance(taken, str):
                so_already.append(taken)
            else:
                now = taken
                done.append(line)
        if each and not refused:
            # A main score asked for again takes the worse mistake off the screen.
            if _judged(now) != _judged(evals) or now.mistake not in ("", evals.mistake):
                return Reading(now, _joined(said))
            if done:
                so_already.append(f"{_read_as(*done)} That is so already.")
            return Reading(said=_joined([*said, *so_already]))
        last = refused[0].person if refused else "The model gave no answer"
        why = _joined(no.model for no in refused) or _WORDS["no_reply"]
        talk += [Message(role="assistant", content=reply)] if reply.strip() else []
        talk.append(Message(role="user", content=_WORDS["not_taken"].format(why=why)))
    return Reading(said=_joined([last]), read=False)


def _read_as(*each: str) -> str:
    return f"I read that as: {_joined(each)}"


def _joined(texts: Iterable[str]) -> str:
    """Each text once, one sentence after the other."""
    once = dict.fromkeys(texts)
    return " ".join(text if text.endswith((".", "!", "?")) else f"{text}." for text in once)


def _judged(evals: Evals) -> tuple[object, ...]:
    """What the evals hold a try to, what they watch and what they take each label for."""
    return (
        evals.main,
        {(bar.on, bar.floor, bar.lenient) for bar in evals.bars},
        {group.on for group in evals.groups},
        None if evals.notes is None else {(m.label, m.words) for m in evals.notes.means},
        None if evals.aside is None else _judged(evals.aside),
    )


# ─── What the model reads ──────────────────────────────────────────────────


def screen(evals: Evals, look: Look) -> str:
    """What the pause shows, as plain text and without what no model may read: a count of the
    holdout or its one label, the largest value of the target, a text or a label that only a few
    rows have."""
    known = {_RARE_LABEL, *(label for label in look.labels if can_be_told(label, look))}
    # The longest first: one label can be the start of another.
    names = "|".join(map(re.escape, sorted({*look.labels, *known}, key=len, reverse=True)))
    label = re.compile(
        rf"(?:(?<={re.escape(look.target)} = )|{_BEFORE_LABEL})(?:{names})(?!\w)"
        rf"|(?<=; )(?:{names})(?= as: )|(?<= Type: )(?:{names})(?= means )"
    )
    out = []
    told = replace(look, study=study(look), least=FEWEST)
    for head, rows in lines(as_told(evals, look), told):
        for n, row in enumerate(rows):
            text = row if isinstance(row, str) else "".join(row)
            if text.startswith(ONE_LABEL_HELD):
                continue
            if text.startswith(("Too few holdout rows", "Too few holdout photos")):
                text = re.sub(
                    r"(?s)(?<=(?:group|a bar): ).+(?=\. \d+ are needed)",
                    lambda _: _too_few(look),
                    text,
                )
            text = re.sub(
                r"has [\d,]+ such (row|photo)s? and \d+ are needed", r"has too few such \1s", text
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


def as_told(evals: Evals, look: Look) -> Evals:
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
    aside = evals.aside and as_told(evals.aside, look)
    return replace(evals, groups=groups, bars=bars, aside=aside)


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
    must = None if evals.danger is None else evals.danger.label
    for label in (must, look.named):
        if label is not None and label in look.judged:
            return label
    known = [label for label in look.labels if can_be_told(label, look)]
    return (look.judged or known or ["LABEL"])[-1]


def _system(look: Look, label: str, more: dict[str, str]) -> str:
    kind = "number_" if look.numbers else ""
    named = "prompt_scores" if look.asked is not None and not look.numbers else f"{kind}scores"
    scores = _WORDS[named].format(label=label)
    every = _WORDS["lines"] | (_WORDS["number_lines"] if look.numbers else {})
    each = {line: does.format(scores=scores) for line, does in every.items() if does}
    # The line of an answer stays the last.
    answer = {_SAYS: each.pop(_SAYS)}
    each |= more | answer
    wide = max(26, max(map(len, each)) + 3)
    reads = [f"{line:{wide}}{does}" for line, does in each.items()]
    who = _WORDS[f"{kind}who"].format(target=look.target, label=label)
    system: str = _WORDS["system"].format(
        lines="\n".join(reads),
        who=who,
        target=look.target,
        more=f"\n{_WORDS['label_example']}" if more else "",
    )
    return system


def _known(look: Look) -> list[str]:
    """The labels that get a line on what they stand for. One that a line cannot begin with
    gets none: ``1. Yes`` begins like a list."""
    short = (x for x in map(str, look.shares.index) if len(x) <= LONGEST_CODE)
    each = (x for x in short if can_be_told(x, look) and "\n" not in x)
    begins = [x for x in each if _bare_line(line := f"{x} means so", look.target) == line]
    return sorted(begins[:MOST_MEANT])


def _of_the_labels(look: Look) -> dict[str, str]:
    """The lines on what a label stands for. The labels of the table stand in them, since a
    small model copies a placeholder."""
    does: str = _WORDS["means"]
    return {f"{x} means ...": does.format(target=look.target, label=x) for x in _known(look)}


def _told_as_an_answer(answer: str, now: Evals, look: Look) -> str | None:
    """The line in an answer that is one on what a label stands for: qwen3:14b writes ``say: 1
    means high earners``."""
    line = _bare_line(re.split(r"(?<=[.!])\s", answer, maxsplit=1)[0], look.target)
    if len(line) > LONGEST:
        return None
    try:
        got = read_line(line, now, look)
    except Exception:  # a model can write anything
        log.debug("eval_words: an answer could not be read", exc_info=True)
        return None
    return line if isinstance(got, Evals) and got.notes != now.notes else None


def _for_a_model(said: str, line: str, look: Look) -> str:
    """What is said back to a line, without what no model may read: what only the holdout can
    tell, and a text that only a few rows have. Without the number it offers too, which nobody
    typed."""
    if said.startswith("Finish the line"):
        # Its example has words that nobody said of this label.
        return str(_WORDS["no_words"].format(line=line))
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
# What a model thinks aloud before its lines. It can run out of room there.
_THOUGHT = re.compile(r"<think>.*?(?:</think>|\Z)|\A(?:(?!<think>).)*?</think>", re.S | re.I)
# A label can be -1, so a dash with a digit right behind it is no bullet.
_BULLET = re.compile(r"^\s*(?:[-*\u2022]+(?!\d)|\d+[.)]\s)")
_BEFORE_LINE = re.compile(r"^(?:lines?|answer|output|reply)(?:\s*\d*\s*:\s*|$)", re.I)
# A remark, or a sign that ends no line.
_BEHIND_LINE = re.compile(r"(?:\s+#.*|\s+\([^()]*\)|\s*[,;:])+$")
_DROP_MANY = re.compile(r"drop\s+groups?\s+(\d+(?:(?:\s*(?:,|&|\band\b))+\s*\d+)+)\W*", re.I)
_SAY = re.compile(r"say\s*:\s*(?P<text>\S.*)", re.I)
_ONLY = re.compile(r"only\s+(?=watch\s)", re.I)
# A small model copies the line with its dots, or up to them and then says the whole again.
_DOTS_LEFT = re.compile(r"(?<=\smeans\s)\s*(?:\.{2,}|\u2026)\s*(?=\w)", re.I)
_HEAD_TWICE = re.compile(r"^(?P<head>\S.*?)\s+means\s+(?P=head)\s+(?:means|is|are)\s+", re.I)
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
_HOLD = re.compile(r".+?\s+must\s+not\s+.+", re.I)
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
    bare = _FENCE.sub("", _THOUGHT.sub("", reply))
    written = _BAR_BELOW.sub(r"\g<lead>\g<who> must not get worse", bare).splitlines()
    each = [line for one in written if (line := _bare_line(one, target))]
    # The head over the lines is none of them.
    each = [line for line in each if not line.endswith(":")] or each
    each = [line for one in each for line in _one_by_one(one)]
    # What goes off the screen goes before what the same reply puts there.
    each.sort(key=lambda one: 0 if one.lower().startswith("drop") else 1 if _ONLY.match(one) else 2)
    # After the first "only watch" the others add to it.
    more = [n for n, line in enumerate(each) if _ONLY.match(line)][1:]
    return [_ONLY.sub("", line) if n in more else line for n, line in enumerate(each)]


def _one_by_one(line: str) -> list[str]:
    """A line for each group: gemma4:12b drops several in one."""
    if (many := _DROP_MANY.fullmatch(line)) is None:
        return [line]
    return [f"drop group {number}" for number in re.findall(r"\d+", many[1])]


def _bare_line(written: str, target: str) -> str:
    """A line without what a model puts around it, and with its parts in the pause's order."""
    line = _BEFORE_LINE.sub("", _BULLET.sub("", written).strip(" \t*"))
    # A quote mark at one end alone is that of a column.
    line = line.strip("`") if line[:1] == line[-1:] == "`" else line
    if line[:1] == line[-1:] and line[:1] in ("'", '"') and line.count(line[0]) == 2:
        line = line[1:-1]
    if _SAY.match(line) is None:
        # The examples a model reads have an arrow before the line.
        line = line.rpartition(" -> ")[2]
    if _SAY.match(line) is not None:
        return line
    if (bar := _WHO_LAST.fullmatch(line)) is not None:
        line = f"{bar['who']} must not get worse"
    line = _HEAD_TWICE.sub(r"\g<head> means ", _DOTS_LEFT.sub("", line))
    return _label_first(line, target)


def _label_first(line: str, target: str) -> str:
    """A line whose rule holds a test on the target beside others, with that test before the
    rule, as the label the rule is about."""
    test = rf"(?<!\w){re.escape(target)}\s*==?\s*(?:\"[^\"]*\"|'[^']*'|\S+)"
    tests = re.findall(test, line, re.I)
    rule = re.sub(rf"\s+and\s+{test}|{test}\s+and\s+", "", line, flags=re.I)
    if len(tests) != 1 or rule == line or re.search(r"\s(?:where|or)\s", line, re.I):
        return line
    return _with_label(rule, tests[0])


def _with_label(line: str, label: str) -> str:
    """A line with this label before its rule."""
    before = _BEFORE_WHO.match(line)
    at = before.end() if before else 0
    rule = re.sub(r"^(?:(?:the\s+)?rows\s+)?where\s+", "", line[at:], flags=re.I)
    return f"{line[:at]}{label} where {rule}"


def _taken(line: str, each: Sequence[str], now: Evals, pause: _Pause) -> Evals | str | _No:
    """The evals as a line leaves them, what to tell the person where it changes nothing, or
    why it is not taken. ``each``: all the lines of its reply."""
    look = pause.look
    said = f"The model made this of it, which is no line here: {line[:60]}"
    no_line = _No(_WORDS["no_line"].format(line=line[:60].rstrip(" :")), said)
    if len(line) > LONGEST:
        return no_line
    if _ONLY.match(line) and not _LESS.search(pause.said):
        line = _ONLY.sub("", line)
    try:
        if look.pair is not None and (score := _NO_LABEL.fullmatch(line)) is not None:
            line = f"main is {score[1]} of {pause.label}"
        answer = read_line(line, now, look, pause.screen)
        if isinstance(answer, str) and _SO_ALREADY.match(answer) is not None:
            return f"{_read_as(line)} {answer}"
        # What a label stands for can have any words in it.
        told = isinstance(answer, Evals) and replace(answer, notes=now.notes, by=now.by) == now
        if not told and (no := _not_typed(line, each, pause)) is not None:
            return no
        if not isinstance(answer, Evals) and (bare := _BEHIND_LINE.sub("", line)) != line:
            return _taken(bare, each, now, pause)
        because = "" if isinstance(answer, Evals | str) else why_not(line, pause.screen, look)
    except Exception:  # a model can write anything
        log.debug("eval_words: a line could not be read", exc_info=True)
        answer, because = None, ""
    if isinstance(answer, Evals):
        # A question states nothing: the line would stand as the person's own word.
        states = answer.notes != now.notes or answer.mistake not in ("", now.mistake)
        return line if states and pause.typed.rstrip().endswith("?") else answer
    if isinstance(answer, str):
        if answer.startswith("Of which label?"):
            return _No(_label_left_open(line, pause), answer)
        return _No(_for_a_model(answer, line, look), answer)
    if (missing := re.match(r"no column (['\"])(.*?)\1;", because)) is not None:
        first = re.split(r"[\s=<>!)]", look.target, maxsplit=1)[0]
        if missing[2].lower() in (look.target.lower(), first.lower()):
            kind = "number_" if look.numbers else ""
            return _No(
                _WORDS[f"{kind}on_the_target"].format(target=look.target),
                f"No rule can use {look.target}, because it is what the models predict",
            )
    if because and look.photos is not None:
        says = f"{because[0].upper()}{because[1:]}"
        return _No(says, says)
    if because:
        return _No(_for_a_model(because, line, look), f"I could not find those rows: {because}")
    return no_line


def _label_left_open(line: str, pause: _Pause) -> str:
    """What a line that needs a label is sent back with: its form, and the labels to pick from."""
    look, label = pause.look, pause.label
    others = [x for x in map(str, look.shares.index) if x != label and can_be_told(x, look)][:4]
    form = _with_label(line, f"{look.target} = LABEL")
    text: str = _WORDS["needs_label"]
    return text.format(line=form, label=label, labels=" or ".join((label, *others)))


# ─── Whether it is what they typed ─────────────────────────────────────────
#
# Only what the words rule out goes back to the model. What they leave open the person sees:
# they read what was taken, and `undo` takes it back.

_IN_LINE = re.compile(r"\bgroup\s+(\d+)\b", re.I)
_DROP_GROUP = re.compile(r"drop\s+group\s", re.I)
_DROP_ALL = re.compile(r"drop\s+(?:all\s+|the\s+)?groups\b", re.I)
_BAR_GOES = re.compile(r"drop\s+(?:the\s+|all\s+)?bars?\b", re.I)
_OUT = r"(?:drop|remove|delete|hide|clear|lose)"
_SOME = r"#?\d+(?:\s*(?:-|\bto\b)\s*#?\d+)?"
_MANY = rf"{_SOME}(?:\s*(?:,|&|\+|\band\b)\s*(?:and\s+)?(?:groups?\s+)?{_SOME})*"
# Numbers that can only be those of groups.
_BY_NUMBER = re.compile(
    rf"(?:\b(?:groups?|grps?|{_OUT})\.?\s*|^\s*(?={_MANY}\s+(?:must|should|can|may)\b))"
    rf"({_MANY})\b(?!\s*(?:%|per\s?cent|pct|of\b|out\b|in\b))"
)
# Groups that all go: drop 2 and 4.
_ALL_GO = re.compile(
    rf"(?<!not )(?<!n't )(?<!nt )(?<!never )\b{_OUT}\s+(?:groups?\s+)?"
    rf"((?:\d+\s*,\s*)*\d+\s*(?:&|\+|\band\b)\s*(?:groups?\s+)?\d+)\b"
)
_AWAY = re.compile(rf"\b(?:{_OUT}|go|goes|gone|out|off|away)\b")
# With one of these a group can be meant that is not named.
_OTHERS = re.compile(
    r"\b(?:keep|only|but|except|others?|just|leave|rest|first|last|both|all|every\w*)\b"
)
# Without one of these nobody asked for the other groups to go.
_LESS = re.compile(
    r"\b(?:groups?|grps?|all|every\w*|both|others?|rest|only|just|sole\w*|alone|single|nothing"
    r"|none|no|nobody|not|instead|rather|enough|less|fewer|simpl\w*|that'?s (?:it|all|that)"
    r"|lists?|screen|clear\w*|clean|empty|hide|drop|remove|delete|forget|replace|swap|switch"
    r"|focus|limit|narrow|concentrate|restrict|off|out|away|gone|nur|solo|seulement)\b"
)
_THE_LOT = re.compile(r"\b(?:groups|all|every\w*|both|each|th(?:em|ese|ose)|nothing|none|only)\b")
# Groups that go. No word of these asks for a bar to go.
_OF_GROUPS = re.compile(
    rf"\b(?:{_OUT}|take|forget|no)\s+(?:(?!bars?\b)\w+\s+){{0,3}}?(?:groups?|grps?)\b(?:\s*#?\d+)?"
)
# What speaks of a bar or of a score, lets a model lose something, or asks for something to go.
_OF_A_BAR = re.compile(
    r"\b(?:bars?|hold\w*|protect\w*|guard\w*|throw\w*|reject\w*|strict\w*|limits?|floor|rules?"
    r"|condition\w*|f1|scores?|recall|precision|accuracy|watch\w*|look|enough|count\w*|decid\w+"
    r"|matters?|care|mind|fine|ok|okay|allow\w*|free\w*|relax\w*|loosen\w*|releas\w*|lift\w*"
    r"|slide|give up|unbar|worse|fewer|less|los[ei]\w*|must|may|can|drop\w*|remov\w+|delet\w+"
    r"|clear\w*|cancel\w*|ignor\w+|stop\w*|forget|undo|rid|off|out|away|go|goes|gone|without|no"
    r"|not|never)\b|n't"
)
_BAR_STAYS = re.compile(r"\bbars? (?:stays?|remains?)\b|\b(?:keep|leave) (?:the |my |that )?bar\b")
_WANTS_A_BAR = re.compile(
    r"\b(?:put|move|set)\b.*\bbar\b|\bbar\b.*\b(?:put|move|set)\b|\bprotect\b"
)
# A column can be called one of these, and in a sentence they are only words.
_PLAIN = re.compile(
    r"models?|base|groups?|bar|score|main|rows?|time|day|today|type|kind|people|number"
)
# What stands behind a column that names rows, and not behind one named in passing.
_ITS_ROWS = (
    r"\s*(?:[<>=]|\d|\b(?:ones?|groups?|lines?|over|under|above|below|at|from|between|less|more"
    r"|must|should|can)\b)"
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
    "fifths?": (20, 80),
    "tenths?": (10, 90),
    r"every\w*|all|any(?:body|one)|single|hundred": (100,),
}
# So many may be missed: the share to find is the rest.
_MISSED = re.compile(r"\b(?:miss\w*|los[et]\w*|slip\w*|at most|more than)\b")


def _not_typed(line: str, each: Sequence[str], pause: _Pause) -> _No | None:
    """What the typed words rule out in a line. ``each``: all the lines of its reply."""
    said, many = pause.said, len(pause.screen.groups)
    about = [one for one in each if not _SAY.match(one)]
    gone = _in_lines([one for one in about if _DROP_GROUP.match(one)])
    drops = _DROP_GROUP.match(line) is not None
    every = _DROP_ALL.match(line) is not None or (drops and len(gone) == many > 1)
    if every and (named := _columns(about, pause)) and not _THE_LOT.search(said):
        person = f"I read that every group goes, and you named only {named}"
        return _No(_WORDS["no_group_goes"].format(named=named), person)
    if (found := _IN_LINE.search(line)) is not None:
        number = int(found[1])
        if no := _other_group(number, about, gone, pause):
            return no
        by_number = _numbers(_BY_NUMBER, pause)
        if not by_number and (no := _other_rows(number, about, drops, pause)):
            return no
        two = _numbers(_ALL_GO, pause)
        if drops and two - gone and two & gone:
            person = f"You named group {_and(two)}, and I read that only {_and(two & gone)} goes"
            return _No(_WORDS["each_group"].format(named=_and(two)), person)
    if (floor := _LEAST.match(line)) is not None and not _names_the_share(said, floor):
        share = _LEAST.sub(lambda found: found[0].split("least", 1)[1].strip(), floor[0])
        person = f"I read that {share} must be found, and you did not name that share"
        return _No(_WORDS["no_number"], person)
    asks = _OF_A_BAR.search(_OF_GROUPS.sub(" ", said))
    if _BAR_GOES.match(line) and (not asks or _BAR_STAYS.search(said)):
        return _No(_WORDS["no_drop"], "I read that a bar goes, and you did not ask for that")
    held = any(_HOLD.fullmatch(one) or _LEAST.match(one) for one in about)
    if line.lower().startswith("watch ") and not held and _WANTS_A_BAR.search(said):
        return _No(_WORDS["no_bar"], "You asked for a bar on some rows, and I read none")
    return None


def _in_lines(lines: Sequence[str]) -> set[int]:
    """The groups that these lines are about."""
    return {int(number) for line in lines for number in _IN_LINE.findall(line)}


def _numbers(which: re.Pattern[str], pause: _Pause) -> set[int]:
    """The groups in the typed words, by their numbers: 3, 2 and 4, 1 to 3."""
    screen, out = range(1, len(pause.screen.groups) + 1), set[int]()
    for found in which.findall(pause.said):
        for ends in re.findall(r"(\d+)(?:\s*(?:-|to)\s*#?(\d+))?", found):
            low, high = sorted(int(end or ends[0]) for end in ends)
            out |= {low, high, *(n for n in screen if low <= n <= high)}
    return out


def _and(numbers: set[int]) -> str:
    return " and ".join(map(str, sorted(numbers)))


def _other_group(number: int, about: Sequence[str], gone: set[int], pause: _Pause) -> _No | None:
    """A line on a group while none is on the one they named by its number. ``gone``: the groups
    that the reply drops."""
    many = len(pause.screen.groups)
    if not 1 <= number <= many:
        those = "group 1" if many == 1 else f"1 to {many}"
        person = f"There is no group {number} on the screen"
        if pause.look.photos is not None:
            target = pause.look.target
            return _No(_WORDS["no_groups_of_photos"].format(target=target), person)
        whole = {"number": number, "those": those, "rule": _example(pause.look)}
        return _No(_WORDS["no_such_group" if many else "no_groups"].format(**whole), person)
    typed = _numbers(_BY_NUMBER, pause)
    named = typed - _in_lines(about)
    alone = re.search(rf"(?<![\w.]){number}(?!\w|\.\d|\s*%)", pause.said)
    # Group 2 is enough: the others go.
    the_others = {*range(1, many + 1)} == named | gone and not _AWAY.search(pause.said)
    if not named or number in typed or alone or the_others or _OTHERS.search(pause.said):
        return None
    if _speaks_of(number, pause):
        return None
    person = f"You named group {_and(named)}, and I read group {number}"
    return _No(_WORDS["other_group"].format(named=_and(named), number=number), person)


def _other_rows(number: int, about: Sequence[str], drops: bool, pause: _Pause) -> _No | None:
    """A line on a group where they named other rows: some of the values in its list and not
    the others, or rows by a column that no line of the reply is about."""
    look, its = pause.look, pause.screen.groups[number - 1]
    if drops and _OTHERS.search(pause.said):
        return None
    why, named = "holds_more", ""
    for test in () if drops else _tests(its, look):
        values = [str(value) for value in test.values if test.op == "in"]
        # They say "with online security" for a yes in that column.
        yes = re.search(_spelled(test.column), pause.said)
        some = [v for v in values if _names(pause.said, v) or (yes and _bare(v) == "yes")]
        if {*map(_bare, some)} - {"yes", "no"} and len(some) < len(values):
            named = named or ", ".join(some)
    if not named and not _speaks_of(number, pause):
        named = _columns(about, pause, _ITS_ROWS)
        why = "nothing_to_drop" if drops else "other_rows"
        if named == look.target:
            why = "number_on_the_target"
    if not named:
        return None
    shown = replace(its, words=_without_rare(its.words or its.rule, its.rule, look))
    whole = {"number": number, "named": named, "target": look.target}
    whole |= {"who": shown.who(look.target), "rule": _without_rare(its.rule, its.rule, look)}
    person = f"You named {named}, and group {number} is this: {its.shown}"
    return _No(_WORDS[why].format(**whole), person)


def _columns(about: Sequence[str], pause: _Pause, behind: str = "") -> str:
    """The columns they name that no line of the reply is about, and a number to predict among
    them. ``behind``: what has to stand behind the name."""
    look, used = pause.look, _in_lines(about)
    rules = [group.rule for n, group in enumerate(pause.screen.groups, 1) if n in used]
    lines, named = " ".join([*about, *rules]).lower(), list[str]()
    for column in [*map(str, look.dataset.train_features.columns), *[look.target] * look.numbers]:
        its = _spelled(column)
        theirs = re.search(its + behind, pause.said) and not _PLAIN.fullmatch(_bare(column))
        if theirs and re.search(its, lines) is None:
            named.append(column)
    return ", ".join(named)


def _spelled(column: str) -> str:
    """A pattern for a column as people type it: MonthlyCharges, monthly charges."""
    words = _bare(re.sub(r"([a-z])([A-Z])", r"\1 \2", column)).split()
    its = r"[\W_]*".join(words)
    return rf"(?<!\w){its}(?!\w)" if words else r"(?!)"


def _tests(its: Group, look: Look) -> list[Test]:
    return [test for way in look.rule(its.rule).ways for test in way]


def _speaks_of(number: int, pause: _Pause) -> bool:
    """Whether they name a group by its name, its column, a longer part of that, or a value."""
    its = pause.screen.groups[number - 1]
    own = [its.name]
    for test in _tests(its, pause.look):
        if re.search(_spelled(test.column), pause.said):
            return True
        parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", test.column)
        own += [part for part in _bare(parts).split() if len(part) > 4]
        values = [f"{v:.15g}" if isinstance(v, float) else str(v) for v in test.values]
        own += [value for value in values if _bare(value) not in ("yes", "no", "0", "1")]
    # One or many of them.
    said, *each = (re.sub(r"(?<=\w\w\w)s\b", "", _bare(text)) for text in (pause.said, *own))
    return any(_names(said, one) for one in each)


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

    words = re.sub(r"\b(?:groups?|grps?)\.?\s*#?\d+", " ", said)
    parts = (share for part, share in _PARTS.items() if re.search(rf"\b(?:{part})\b", words))
    shares = [share for each in parts for share in each]
    missed = _MISSED.search(words) is not None
    found = [(float(x), sign) for x, sign in _NUMBER.findall(_IN_LETTERS.sub(digits, words))]
    for x, sign in found:
        shares += [100 * x, 100 - 100 * x] if 0 < x < 1 else [x, 100 - x] if sign or missed else [x]
        shares += [s for y, _ in found if x < y for s in (100 * x / y, 100 - 100 * x / y)]
    asked = 100 * float(floor[1]) / (float(floor[2] or 100) or 1)
    return any(abs(asked - share) <= 1 for share in shares)
