"""The Eval Builder: the agent that decides, before the first try, how every try of a run is
judged. It says what the labels stand for, which of two mistakes costs the owner more, which
groups of rows are watched and what to call them. Code measures what it names, makes the main
score out of the worse mistake and refuses what cannot be right. On a prompt run and a photo run
no model has answered yet, so there it goes by the task or the folder and the names of the
labels: of three or more it says which one must not be missed, and it watches no group. Where
nobody named the column to predict it picks one first, by the names and the kinds of the columns
alone."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import threading
import time
from collections import Counter
from dataclasses import replace
from difflib import get_close_matches
from functools import cached_property
from itertools import pairwise, product
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from iterate.core import eval_words, groups, profile, weak_spots
from iterate.core.evals import (
    A_CODE,
    FEW,
    MOST_GROUPS,
    Danger,
    Group,
    Meaning,
    Notes,
    by_agent,
    mistake_as_said,
    to_say,
    too_many,
    with_danger,
    with_mistake,
)
from iterate.core.groups import NoValueError, Rule, RuleError, Test, on_one_line
from iterate.core.prompt_runtime import _TURNED_DOWN, _said
from iterate.core.scoring import direction, split_name
from iterate.core.weak_spots import FEWEST, LARGEST, SMALLEST
from iterate.llm.ollama_client import unreadable_tool_call
from iterate.prompts import PROMPTS
from iterate.schemas.llm import ChatResponse, Message, ToolCall, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    import pandas as pd

    from iterate.core.columns import Column
    from iterate.core.evals import By, Evals, Look, Mistake
    from iterate.core.profile import Study
    from iterate.core.weak_spots import First, Spot
    from iterate.llm.base import LLMClient

log = logging.getLogger(__name__)

_WORDS: dict[str, Any] = PROMPTS["eval_builder"]

# The seconds of a job, of its look with the tools, and of a call. A local model may have to
# load for the first call of all.
JOB_SECONDS, LOOK_SECONDS = 180.0, 60.0
CALL_SECONDS, FIRST_SECONDS = 90.0, 150.0
# How often the wait for a reply looks at the clock.
TICK = 0.02
# The calls up to the end of the look, and the answers to a question that wants lines.
CALLS, ANSWERS = 12, 3
# The letters of a whole talk, of a tool's answer or a reply, of a column's line and of a step.
TALK, ANSWER, LINE, STEP = 40_000, 3_000, 400, 90
# The letters of a text the model writes for the screen, the words of a name, and how many
# refused lines it is told of.
SAID, NAME, REFUSED = 200, 15, 5
# The letters of what a look brings back while the run goes, and of the study in the data
# summary, how many columns and pairs that names, and how many values of a column a line spells.
ANSWERED, TOLD, SPELLED = 700, 8, 3
COLUMNS = 40
# The weak groups on the list, each with its worst part behind it.
LISTED = 7
MOST_LABELS = 6
# With more labels nobody is asked which one must not be missed.
MOST_ASKED = 40
# Two groups that share this part of their rows are one and the same.
SAME = 0.7
# The part of the mistakes in code's own groups that the agent's have to hold.
COVER = 0.9
# A name that is none of the columns has to be this much like one of them to be taken for it.
ALIKE = 0.9

_LETTERS = "ABCDEF"
# A key by its own shape, or by the word before it, which may stay.
_KEY = re.compile(
    r"\b(?:sk|pk|rk|gsk|xai|hf)[-_][-\w*]{6,}|\bAIza[-\w]{8,}"
    r"|\bAKIA\w{12,}|((?:\b|_)(?:(?:api[-_ ]?key|passw(?:or)?d|pwd|secret)\b[\"']?(?: provided)?"
    r"\s*[=:]\s*|token\b[\"']?\s*[=:]\s*(?!\d+\b)|pass=))\S+"
    r"|\b(?:basic|bearer)\b[\s:]+\S+|\b(?=\w*\d)(?=\w*[a-z])\w{24,}\b",
    re.I,
)
# What a screen or a file cannot take: signs that move the cursor or turn the direction of a
# line, marks nobody sees, half of an emoji.
_NO_SIGN = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b\u200e\u200f\u2028-\u202e\u2060-\u2069\ufeff"
    r"\ud800-\udfff]"
)
_ONE_ROW = re.compile(r"(?im)^[^\w\n]*one row is[^\w\n]*(.+)$")
_USE = re.compile(r"(?im)^[^\w\n]*they use it to[^\w\n]*(.+)$")
_WORSE = re.compile(r"(?im)^[^\w\n]*worse mistake[ \t*]*:(.+)$")
_MOST_DANGEROUS = re.compile(r"(?im)^[^\w\n]*most dangerous to overlook[ \t*]*:(.+)$")
_PREDICT = re.compile(r"(?im)^[^\w\n]*predict[ \t*`]*:\s*(.+?)(?:\W*\balso possible\b.*)?$")
# What can stand behind the name of a column on that line, and what a name of the model's own
# ends at.
_BEHIND = re.compile(
    r"[\"'`*]*\s*(?:$|[,;:()]|[.!?](?:\s|$)|[-\u2013\u2014]+\s|(?:column|because)\b)", re.I
)
_ITS_END = re.compile(r"[,;:(]|\s[-\u2013\u2014]+\s|\b(?:column|because)\b", re.I)
_NOT_SURE = re.compile(r"\bnot (?:\w+ )?sure\b|\bunsure\b", re.I)
_IN_DANGER = re.compile(r"\bdanger\W*(yes|no)\b|\b(no)\s+danger\b", re.I)
# A key with nothing behind it, where the next line is no key itself.
_ALONE = re.compile(
    r"(?im)^([ \t*]*(?:they use it to|worse mistake|most dangerous to overlook|one row is|[a-f]"
    r"|\d{1,3})[ \t*]*[.:)])[ \t*]*"
    r"\n+(?![ \t*]*(?:[a-f]|\d{1,3})[ \t*]*[.)])(?=[^\n:]+$)"
)


class Stopped(Exception):  # noqa: N818
    """Why there are no evals of the agent's, in the words the screen uses."""


class Python(Protocol):
    """A session of its own with the training rows as the DataFrame ``train``."""

    # The column with the base's answers, and the one that is 1 where the base is wrong or
    # says how far off it is.
    said: str
    missed: str
    # The labels in the type the session reads them in, none where a number is predicted.
    labels: tuple[Any, ...]
    # How many rows ``train`` has, and the cells that ran.
    rows: int
    ran: list[Any]

    def run(self, code: str, seconds: float) -> str:
        """What the cell printed or its error, cut to fit. Never raises."""
        ...


def can_ask(look: Look, code: Evals | None = None) -> bool:
    """Whether there is something for the agent to decide: the worse of two mistakes, a label
    that must not be missed, or a group to watch. Where there is not, code's evals stand.
    ``code``: a main score from the command leaves a run by names no question on two labels."""
    if look.free_text:
        return False
    if look.by_names:
        typed = code is not None and code.main_by == "command"
        two = look.pair is not None and not typed
        return two or (look.pair is None and len(look.judged) > 1 and not too_many_labels(look))
    if look.first is None:
        return False
    return look.pair is not None or _can_watch(look)


def can_read(look: Look) -> bool:
    """Whether the agent can read what a person types in their own words: wherever it can be
    asked, and on every run by names but one of free text."""
    return can_ask(look) or (look.by_names and not look.free_text)


def too_many_labels(look: Look) -> bool:
    """Whether the labels are more than the agent is asked about in one question."""
    return len(look.labels) > MOST_ASKED


def can_look(look: Look) -> bool:
    """Whether the agent can test a group of rows here, so that it can look at the data again
    while the run goes."""
    if look.free_text or look.by_names or look.first is None:
        return False
    return _can_watch(look)


def _can_watch(look: Look) -> bool:
    """Whether the rows of some label are enough for a group and for as many outside it."""
    assert look.first is not None
    truth = look.first.truth
    if look.numbers:
        return look.dataset.n_test >= FEWEST and len(truth) >= 2 * FEWEST
    return any((truth == label).sum() >= 2 * FEWEST for label in look.judged)


def pick_target(client: LLMClient, line: str, columns: Sequence[Column]) -> tuple[str, str] | None:
    """The column to predict and why, by an Eval Builder that does this one job. It never
    raises."""
    return EvalBuilder(client).pick_target(line, columns)


class EvalBuilder:
    """Five jobs, each with limits of its own: pick the column to predict, write the evals, weigh
    the two mistakes again, read words typed at the pause, look again while the run goes. A job
    ends with an answer or with ``Stopped``, but the first, which has no answer then."""

    def __init__(
        self,
        client: LLMClient,
        *,
        python: Python | None = None,
        say: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """``say`` gets a line for each step, for the person who waits."""
        self._client, self._python, self._clock = client, python, clock
        self._say = say or (lambda _: None)
        # Of the job that runs: when it began, the calls before it, whether the provider could
        # not read a tool call.
        self._began, self._before, self._malformed = 0.0, 0, False
        # Its calls, failed ones too, and how long it worked, over all jobs.
        self.calls = 0
        self.seconds = 0.0
        # The groups its look while the run goes tested, those too that are too small to judge.
        self.tested: tuple[str, ...] = ()

    def pick_target(self, line: str, columns: Sequence[Column]) -> tuple[str, str] | None:
        """The name of the column that the user's ``line`` seems to be about and why, "" where
        the model gives no reason. None where it is not sure, where two replies name no column
        that could be the answer, and where a call fails."""
        ask = _WORDS["target"]
        if all(column.aside for column in columns):
            return None
        try:
            with self._job():
                said = _short(on_one_line(line), ANSWER)
                said = f"{_WORDS['owner_says'].format(line=said)}\n\n" if said else ""
                user = ask["user"].format(columns=_by_kind(columns), said=said)
                talk = _talk(ask["system"], user)
                while True:
                    text = self._text(talk, 160)
                    try:
                        return _target_in(text, columns)
                    except _No as why:
                        if self.calls - self._before > 1:
                            raise Stopped(f"{self._client.model} named no column") from None
                        # This was the one more chance, also for a reply that cannot be read.
                        self._malformed = True
                        talk += _back(text, ask["again"].format(why=why))
        except Stopped as why:
            log.debug("eval builder: no column to predict: %s", why)
            return None

    def write(self, look: Look, code: Evals, told: Notes | None = None) -> Evals:
        """The evals of a run, on top of what ``code`` writes. ``told``: what the owner of the
        data said earlier. It stands."""
        told = told or Notes()
        with self._job():
            table = _Table(look)
            typed, yours = told.typed, told.use_by == "you"
            means = tuple(m for m in told.means if m.by == "you")
            if look.pair is not None or not look.by_names:
                means = self._meanings(table, means)
            own = [spot for group in code.groups if (spot := look.spot(group.on)) is not None]
            listed = table.weak_groups(own)
            watch = not look.by_names and _can_watch(look)
            tools = _tools(table, self._python)
            talk, seen = self._look(table, listed, tools) if watch else ([], [])
            mistake: Mistake = ""
            why = use = ""
            danger: Danger | None = None
            of_each: list[str] = []
            if look.pair is not None and code.main_by != "command":
                mistake, why, use = self._weigh(table, look.pair, means, typed)
                mistake = mistake or "neither"
            elif look.pair is None and look.by_names:
                danger, of_each = self._must_not_be_missed(table, _owner_says(look, typed, means))
            picked = self._pick(table, listed, talk, tools) if watch else []
            picks = _with_codes(picked, own, table)
            if watch:
                self._say(_picked([by for _, by in picks]))
            names = self._names(table, [spot for spot, _ in picks])
            watched = [
                Group(str(spot.rule), spot.label, spot.words, names.get(number, ""), by)
                for number, (spot, by) in enumerate(picks, 1)
            ]
            use = told.use if yours else "" if typed else use
            by: By = "you" if yours else "agent"
            lines = tuple(line for _, line in seen)
            notes = Notes(self._client.model, use, by, means, (*of_each, *lines), told.said)
            return by_agent(code, look, watched, notes, mistake=mistake, why=why, danger=danger)

    def decide(self, evals: Evals, look: Look, use: str = "") -> Evals:
        """The evals weighed again, after the owner said what a label stands for or, in ``use``,
        what the answers are for: the worse of two mistakes, or, of more labels on a run by
        names, the one that must not be missed."""
        with self._job():
            if look.pair is None:
                notes = evals.notes or Notes()
                owner = _owner_says(look, notes.typed, notes.means)
                danger, of_each = self._must_not_be_missed(_Table(look), owner)
                return with_danger(
                    replace(evals, notes=replace(notes, seen=tuple(of_each))), look, danger
                )
            if (now := self._decided(evals, look, use=use)) is None:
                raise Stopped(f"{self._client.model} gave no answer to that")
            return now

    def _decided(self, evals: Evals, look: Look, *, use: str = "", said: str = "") -> Evals | None:
        """None where the model names no mistake. ``said``: the owner's words on the mistakes,
        weighed with what they use the answers for. A new ``use`` takes the place of both."""
        assert look.pair is not None
        notes = evals.notes or Notes()
        if use:
            notes = replace(notes, use=use, use_by="you", said="")
        elif said:
            notes = replace(notes, said=said)
        typed = notes.typed
        mistake, why, guess = self._weigh(_Table(look), look.pair, notes.means, typed)
        if not mistake:
            return None
        if notes.use_by != "you":
            notes = replace(notes, use="" if typed else guess)
        return replace(with_mistake(evals, look, mistake, why, "agent"), notes=notes)

    def look_again(
        self, question: str, evals: Evals, look: Look, *, before: Sequence[str] = ()
    ) -> str:
        """What code measured for a question of the Supervisor: a line for each group of rows
        the agent named, the weak ones first. It starts from the notes of the first look and
        from ``before``, what the looks since have ``tested``, and no word or number of its
        answer is a model's."""
        with self._job():
            table, notes = _Table(look), evals.notes or Notes()
            own = [spot for group in evals.groups if (spot := look.spot(group.on)) is not None]
            asked = {"question": question, "before": "\n".join((*notes.seen, *before))}
            seen: list[tuple[Spot, str]] = []
            try:
                self._look(table, table.weak_groups(own), _tools(table, None), asked, seen)
            except Stopped as why:
                if not seen:
                    raise
                self._say(f"stopped ({why}), and what it measured stands")
            self.tested = tuple(line for _, line in seen)
            return table.answer([spot for spot, _ in seen])

    def read(self, typed: str, evals: Evals, look: Look) -> eval_words.Reading:
        """What words typed at the pause come to. Those on the worse mistake are weighed like
        what the answers are used for."""

        def ask(messages: Sequence[Message], most: int) -> str:
            return self._text([*messages], most)

        with self._job():
            about = eval_words.about(typed, look, ask)
            # The words are read in a talk of its own, with a second chance of its own.
            self._malformed = False
            if about == "both" and look.pair is not None:
                return eval_words.Reading(mistake_as_said("neither", evals, look))
            if about == "mistake" and look.pair is not None:
                now = self._decided(evals, look, said=typed)
                # A model that cannot tell says that both are as bad.
                if now is not None and now.mistake != "neither":
                    return eval_words.Reading(now)
            columns, labels = _Table(look).columns, about == "label"
            come = eval_words.read(typed, evals, look, columns=columns, ask=ask, labels=labels)
            return replace(come, on_a_mistake=about in ("mistake", "both"))

    # ─── A guarded call ────────────────────────────────────────────────────

    @contextlib.contextmanager
    def _job(self) -> Iterator[None]:
        self._began, self._before, self._malformed = self._clock(), self.calls, False
        try:
            yield
        except Stopped:
            raise
        except Exception as exc:
            log.debug("eval builder: an error of its own", exc_info=True)
            raise Stopped(_reason(exc)) from exc
        finally:
            self.seconds += self._clock() - self._began

    def _left(self) -> float:
        return self._began + JOB_SECONDS - self._clock()

    def _text(self, talk: list[Message], most: int, held_with: Sequence[ToolSpec] = ()) -> str:
        return (self._ask(talk, most, (), held_with).content or "").strip()

    def _ask(
        self,
        talk: list[Message],
        most: int,
        tools: Sequence[ToolSpec],
        held_with: Sequence[ToolSpec] = (),
    ) -> ChatResponse:
        """One reply of the model. Where the provider could not read its tool call, or cut it
        off, the model is told so in ``talk`` and asked again, once in a job. ``held_with``: the
        tools of a talk that has calls in it, sent where the provider takes no such talk without
        them."""
        while True:
            try:
                return self._reply(talk, most, tools)
            except Stopped:
                raise
            except Exception as exc:
                log.debug("eval builder: a call failed", exc_info=True)
                stuck = _STUCK in _said(exc)
                if stuck or _could_not_be_read(exc):
                    if self._malformed:
                        twice = f"{self._client.model} wrote two replies that could not be read"
                        raise Stopped(twice) from exc
                    self._malformed = True
                    told = "stuck" if stuck else "malformed" if tools else "no_tool_now"
                    talk.append(Message(role="user", content=_WORDS[told]))
                elif held_with and "tool" in _said(exc).lower():
                    tools, held_with = held_with, ()
                else:
                    raise Stopped(_reason(exc, call=True)) from exc

    def _reply(self, talk: Sequence[Message], most: int, tools: Sequence[ToolSpec]) -> ChatResponse:
        """The call runs in a thread that is left behind once its time is over: a client can
        wait ten minutes for a reply, and Ctrl-C has to get through."""
        left, limit = self._left(), CALL_SECONDS if self.calls else FIRST_SECONDS
        too_long = f"it took over {JOB_SECONDS / 60:.0f} minutes"
        if left <= 0:
            raise Stopped(too_long)
        sent, came, failed = _fit(talk), list[ChatResponse](), list[BaseException]()
        done = threading.Event()

        def call() -> None:
            try:
                reply = self._client.chat(
                    sent, tools=[*tools] or None, temperature=0.0, max_tokens=most
                )
                came.append(reply)
            except BaseException as exc:
                failed.append(exc)
            finally:
                done.set()

        self.calls += 1
        until = self._clock() + min(limit, left)
        threading.Thread(target=call, name="eval-builder", daemon=True).start()
        while not done.wait(TICK):
            if self._clock() >= until:
                late = f"{self._client.model} did not answer in {limit:.0f} s"
                raise Stopped(late if limit <= left else too_long)
        if failed:
            if isinstance(failed[0], (Exception, KeyboardInterrupt)):
                raise failed[0]
            raise Stopped(_reason(failed[0])) from failed[0]
        # A line for each of many labels is longer than any other answer. A token has four letters.
        room = max(ANSWER, 4 * most)
        return came[0].model_copy(update={"content": _plain(came[0].content or "", room)})

    # ─── What the labels stand for ─────────────────────────────────────────

    def _meanings(self, table: _Table, theirs: tuple[Meaning, ...]) -> tuple[Meaning, ...]:
        """What each label that is a mere code stands for, with no words where it cannot tell.
        What the owner said of one stands."""
        ask, target = _WORDS["meanings"], table.target
        known = {m.label for m in theirs}
        labels = [x for x in table.look.pair or table.look.judged if A_CODE.fullmatch(x)]
        codes = [label for label in labels if label not in known]
        if not codes or len(labels) > MOST_LABELS:
            return theirs
        by_letter = dict(zip(_LETTERS, codes, strict=False))
        values = "\n".join(
            ask["value"].format(
                letter=letter, target=target, label=label, share=_of_100(table.its(label).mean())
            )
            for letter, label in by_letter.items()
        )
        said = _owner_says(table.look, "", theirs)
        user = ask["user"].format(seen=table.seen, said=said, target=target, values=values)
        talk = _talk(_WORDS["names"]["system"], user)
        wrote, found, refused = dict[str, str](), dict[str, str](), list[str]()
        for asking in range(2):
            text = self._text(talk, 60 * len(codes))
            # Of two lines for one letter the first counts.
            lines = dict(reversed(_lettered(text)))
            for letter, label in by_letter.items():
                if letter in lines and label not in found:
                    again = rf"^\W*{re.escape(target)}\s*=+\s*{_spelled(label)}\s*[:,]\s*"
                    wrote[label] = _clean(re.sub(again, "", lines[letter], flags=re.I))
            alike = _alike(wrote, target)
            found = {
                label: words
                for label, words in wrote.items()
                if label not in alike
                and words not in refused
                and not _says_nothing(words, target, label)
                and not table.borrowed(words)
            }
            if len(found) == len(codes) or asking:
                break
            refused = [words for label, words in wrote.items() if words and label not in found]
            borrowed = any(map(table.borrowed, refused))
            why = ask["again"].format(
                lines="; ".join(refused) or ask["line_missing"],
                why=ask["borrowed" if borrowed else "says_nothing"],
                facts="" if borrowed else table.facts(),
                target=target,
            )
            talk += _back(text, why)
        every = " and ".join(filter(None, (", ".join(codes[:-1]), codes[-1])))
        self._say(_step("read what ", f"{target} = {every}", " may stand for"))
        return (*theirs, *(Meaning(label, found.get(label, "")) for label in codes))

    # ─── The look, with tools ──────────────────────────────────────────────

    def _look(
        self,
        table: _Table,
        listed: list[Spot],
        tools: Sequence[ToolSpec],
        asked: Mapping[str, str] | None = None,
        seen: list[tuple[Spot, str]] | None = None,
    ) -> tuple[list[Message], list[tuple[Spot, str]]]:
        """The talk of the look, and each group it tested with a line on it. ``asked``: the
        question of a look while the run goes, and what the first one tested. ``seen`` gets the
        groups as they come, for a look that breaks off."""
        ask, none = _WORDS["look_again" if asked else "look"], _WORDS["look"]["no_groups"]
        shown = {"seen": table.seen, "groups": table.said_of(listed) or none}
        if asked:
            shown |= {name: text or none for name, text in asked.items()}
        talk = _talk(ask["system"].format(calls=CALLS), ask["user"].format(**shown))
        # Each call it made, and whether it was refused.
        made: dict[str, bool] = {}
        seen = [] if seen is None else seen
        repeats = 0
        while (
            self.calls - self._before < CALLS
            and self._clock() - self._began < LOOK_SECONDS
            and repeats < 2
        ):
            reply = self._ask(talk, 500, tools)
            if not reply.tool_calls:
                talk += _back(reply.content or "", _WORDS["no_call"])
                continue
            call = _as_meant(reply.tool_calls[0], tools)
            if call.name == "write_evals":
                break
            key = call.name + json.dumps(call.arguments, sort_keys=True, default=str)
            if call.name == "run_cell" and self._python is not None:
                # Once another cell has run, the same one can give something else.
                key += str(len(self._python.ran))
            if key in made:
                repeats += 1
                told = table.right_shape(call.name, tools) if made[key] else _WORDS["done_already"]
            else:
                try:
                    told, made[key] = self._answer(call, table, listed, seen, tools), False
                except _No as no:
                    told, made[key] = str(no), True
            if others := reply.tool_calls[1:]:
                # The talk keeps the first call alone, so the reply no longer shows them.
                left = "; ".join(
                    f"{other.name} with {json.dumps(other.arguments, default=str)}"
                    for other in others
                )
                told = f"{_WORDS['first_only'].format(left=_short(left, LINE))}\n{told}"
            talk += [
                Message(role="assistant", content=reply.content or None, tool_calls=[call]),
                Message(role="tool", content=_cut(told), name=call.name, tool_call_id=call.id),
            ]
        return talk, seen

    def _answer(
        self,
        call: ToolCall,
        table: _Table,
        listed: list[Spot],
        seen: list[tuple[Spot, str]],
        tools: Sequence[ToolSpec],
    ) -> str:
        """What a tool answers. ``seen`` gets each group that was measured, and a line on it."""
        given, say = call.arguments, _WORDS["answers"]
        if call.name == "look_at_column":
            column = table.column(given.get("column", ""))
            self._say(_step("looked at ", column))
            return table.parts(column, table.label(given.get("label", "")) or table.labels[0])
        if call.name == "run_cell" and self._python is not None:
            before = len(self._python.ran)
            told = self._python.run(given.get("code", ""), self._left())
            if len(self._python.ran) > before:
                self._say("ran Python")
            return told
        if call.name != "test_group":
            names = ", ".join(tool.name for tool in tools)
            raise _No(say["no_tool"].format(name=call.name, tools=names))
        try:
            rule = table.read(given.get("rule", ""))
        except _No as no:
            raise _No(say["no_rule"].format(why=no)) from None
        label = table.label(given.get("label", ""))
        labels = table.labels if label is None else (label,)
        known = {
            x.label: n for n, x in enumerate(listed, 1) if x.rule == rule and x.label in labels
        }
        if len(known) == len(labels):
            return str(say["on_the_list"].format(number=min(known.values())))
        others = (table.look.spot((str(rule), x)) for x in labels if x not in known)
        spots = sorted(filter(None, others), key=lambda spot: spot.elsewhere - spot.here)
        out = [
            say["listed_for"].format(target=table.target, label=x, number=n)
            for x, n in known.items()
        ]
        if not spots:
            return "\n".join(out) or str(say["no_rows"])
        self._say(_step("tested ", table.who(spots[0]), f": {table.counts(spots[0])}"))
        for spot in sorted(spots[:MOST_LABELS], key=table.place):
            out.append(table.measured(spot))
            seen.append((spot, f"{table.rule(rule)}: {out[-1]}"))
        if (many := len(spots) - MOST_LABELS) > 0:
            out.append(say["other_labels"].format(many=many))
        return "\n".join(out)

    # ─── The one question ──────────────────────────────────────────────────

    def _weigh(
        self, table: _Table, pair: tuple[str, str], means: Sequence[Meaning], typed: str
    ) -> tuple[Mistake, str, str]:
        """The mistake that costs the owner more, "" where no reply says one, why, and what they
        do with the answers. ``typed``: the owner's own line on that."""
        ask, target, (rarer, other) = _WORDS["question"], table.target, pair
        words = {m.label: m.words for m in means}
        stands = {x: words.get(x) or f"{target} = {x}" for x in pair}
        # The false alarm stands first: a small model mixes up the two less often then.
        sides: list[tuple[Mistake, str, str]] = [
            ("false alarm", other, rarer),
            ("missed", rarer, other),
        ]
        names = {
            what: on_one_line(ask["mistake"].format(true=true, said=said))
            for what, true, said in sides
        }
        first, second = names.values()
        first_is, second_is = (
            ask["mistake_is"].format(true=stands[true], said=stands[said])
            for _, true, said in sides
        )
        whose = "their_words" if typed else "a_guess"
        user = ask["user"].format(
            seen=table.seen,
            said=_owner_says(table.look, typed, means),
            first=first,
            first_is=first_is,
            second=second,
            second_is=second_is,
            judge=ask[f"judge_by_{whose}"],
            use=ask[f"use_by_{whose}"],
            to_them=ask["to_them"] if typed else "",
        )
        talk = _talk(ask["system"], user)
        mistake: Mistake = ""
        why = use = ""
        for _ in range(2):
            text = self._text(talk, 360)
            worse, because, used = _weighed(text, names)
            if worse:
                mistake, why = worse, because
            use = used or use
            if mistake and use:
                break
            talk += _back(text, ask["again"].format(first=first, second=second))
        self._say("weighed the two mistakes")
        return mistake, why, use

    def _must_not_be_missed(self, table: _Table, owner: str) -> tuple[Danger, list[str]]:
        """The one label of many that puts somebody in danger when a model overlooks it, or none,
        and what it says of each label."""
        ask, look = _WORDS["danger"], table.look
        labels = [label for label in look.labels if eval_words.can_be_told(label, look)]
        listed = "\n".join(map(on_one_line, labels))
        user = ask["user"].format(seen=table.seen, said=owner, labels=listed)
        talk = _talk(_WORDS["question"]["system"], user)
        for _ in range(2):
            text = self._text(talk, max(400, 100 + 40 * len(labels)))
            danger, said = _overlooked(text, labels)
            if danger is not None:
                self._say("weighed what happens when a label is overlooked")
                return danger, said
            talk += _back(text, ask["again"])
        raise Stopped(f"{self._client.model} did not say which label is dangerous to miss")

    # ─── The groups to watch ───────────────────────────────────────────────

    def _pick(
        self,
        table: _Table,
        listed: list[Spot],
        talk: list[Message],
        tools: Sequence[ToolSpec],
    ) -> list[Spot]:
        """The groups it wants watched, asked at the end of the look."""
        ask, numbers = _WORDS["groups"], table.look.numbers
        own = ask["own_of_a_number"]
        if not numbers:
            own = ask["own"].format(target=table.target, label=table.labels[0])
        form, which = own, ask["none_found"]
        if listed:
            form = f"{ask['from_the_list']}\n{own}"
            fit = len({spot.label for spot in listed}) <= MOST_GROUPS
            each = "" if numbers else ask["each_label" if fit else "other_labels"]
            which = ask["pick"].format(most=MOST_GROUPS, each=each)
        talk.append(Message(role="user", content=ask["user"].format(form=form, which=which)))
        best: list[Spot] = []
        for _ in range(ANSWERS):
            text = self._text(talk, 400, tools)
            kept, why = _watched(text, table, listed)
            if _breadth(kept) >= _breadth(best):
                best = kept
            if not why:
                break
            talk += _back(text, ask["again"].format(why="\n- ".join(why)))
        return best

    # ─── Their names ───────────────────────────────────────────────────────

    def _names(self, table: _Table, spots: list[Spot]) -> dict[int, str]:
        """A name for each group it could find one for. A failure here loses nothing but the
        names that are not there yet."""
        names = dict[int, str]()
        if not spots:
            return names
        try:
            self._name(table, spots, names)
        except Exception:
            log.debug("eval builder: some groups have no name", exc_info=True)
        if names:
            some = "it" if len(spots) == 1 else "them"
            some = some if len(names) == len(spots) else f"{len(names)} of {len(spots)}"
            self._say(f"named {some}")
        return names

    def _name(self, table: _Table, spots: list[Spot], names: dict[int, str]) -> None:
        ask, row = _WORDS["names"], ""
        rules = "\n".join(
            ask["rule"].format(
                number=number,
                rule=table.rule(spot.rule, _in_words),
                share=_of_100(spot.rule.mask(table.frame).mean()),
            )
            for number, spot in enumerate(spots, 1)
        )
        talk = _talk(ask["system"], ask["user"].format(seen=table.seen, rules=rules))
        for _ in range(ANSWERS):
            text = self._text(talk, 60 * len(spots) + 60)
            # Two names can stand on one line.
            lines = _behind_keys(re.sub(r"\s+(?=\d+\s*:\s)", "\n", text))
            if (found := _ONE_ROW.search(lines)) is not None:
                row = row or _clean(found[1])
            refused = dict[int, str]()
            for number, name in _numbered(lines):
                if number in names or not 1 <= number <= len(spots):
                    continue
                why = _not_a_name(name, spots[number - 1].rule, table, names.values(), row)
                if why:
                    refused[number] = ask["refused"].format(number=number, name=name, why=why)
                else:
                    names[number] = name
                    refused.pop(number, None)
            if len(names) == len(spots) or not refused:
                return
            talk += _back(text, ask["again"].format(lines="\n".join(refused.values())))


# ─── What the other agents are told ────────────────────────────────────────


def _handed_on(lines: Iterable[str]) -> str:
    """What code found, as the other agents get it: each line that says something, on one line
    whatever a name holds."""
    return "\n".join(on_one_line(line) for line in lines if line)


def told(evals: Evals, look: Look, *, typed: bool = True) -> str:
    """What the Supervisor is told and hands on: how a try is judged, the worse mistake, what
    throws a try out and where the base fails. A group goes by its rule in code's words, for a
    model's name can say the opposite. In numbers of the training rows, and with no text that
    few of them share. ``typed``: with what the owner typed of the labels and the use in their
    own words, which no paper search needs."""
    say, notes, safe = _WORDS["told"], evals.notes or Notes(), eval_words.as_told(evals, look)
    if not typed and any(meaning.by == "you" for meaning in notes.means):
        # What the agent made of the data after it had read the owner's words can repeat them.
        notes = replace(notes, means=(), use="" if notes.use_by == "agent" else notes.use)
    name, label = split_name(evals.main)
    main = evals.main
    if label is not None:
        main = f"{name} of {look.target} = {label}"
        meant = next((m for m in notes.means if m.label == label and m.words), None)
        if meant is not None and (typed or meant.by != "you"):
            form = say["said_to_mean" if meant.by == "you" else "read_as"]
            main += form.format(words=meant.words)
    lowest = say["lowest"] if direction(evals.main) == "minimize" else ""
    mistake = _mistake_told(evals, look, notes, typed=typed)
    judged = (say["main"].format(main=main) + lowest, mistake)
    form, figure = ("off_by", _off) if look.numbers else ("wrong", _of_100)
    weak = [
        say[form].format(
            target=look.target,
            label=group.label,
            rule=group.words,
            here=figure(spot.here),
            elsewhere=figure(spot.elsewhere),
        )
        for group, own in zip(safe.groups, evals.groups, strict=True)
        if (spot := look.spot(own.on)) is not None
        and spot.records >= FEWEST
        and _is_worse(spot, look)
    ]
    # A rule without its end is another rule, so no line that holds one is cut. A bar stays,
    # for one that nobody hears of still throws a try out.
    weak = [line for line in weak if len(line) <= LINE][:LISTED]
    lines = [_short(line, LINE) for line in judged] + [bars_told(evals, look)]
    return _handed_on([*lines, say["weak"] if weak else "", *weak])


def told_by_names(evals: Evals, look: Look) -> str:
    """What the Supervisor of a prompt or a photo run is told: what throws a try out, and what
    the owner typed of the labels and of the use, which a prompt can say."""
    say, notes = _WORDS["told"], evals.notes or Notes()
    typed = [say["owner_says"].format(words=_short(notes.typed, SAID))] if notes.typed else []
    typed += [
        say["owner_means"].format(target=look.target, label=m.label, words=_short(m.words, SAID))
        for m in notes.means
        if m.by == "you" and m.words and eval_words.can_be_told(m.label, look)
    ]
    return _handed_on([bars_told(evals, look), *typed])


def _is_worse(spot: Spot, look: Look) -> bool:
    """Whether the base is clearly worse on a group. One that somebody typed can be any rows."""
    return spot.here - spot.elsewhere >= _lift(spot, look) and spot.clear >= weak_spots.CLEAR


def _lift(spot: Spot, look: Look) -> float:
    """How much worse the base has to be on a group that is called weak."""
    return weak_spots.RATIO * spot.elsewhere if look.numbers else weak_spots.GAP


def study_told(look: Look) -> str:
    """What the study of the training rows adds to the data summary, in place of its ranking of
    the number columns: which columns tell the most about the target by themselves, texts too,
    which it could not measure and which put the rows in nearly the same order. How rare a label
    is and the empty cells stand there already. "" where there is no study to go by."""
    say, study = _WORDS["told"], look.study
    if study is None or study.free_text:
        return ""
    # Whole numbers: a brief that quotes one with a point can read as a made-up score.
    tells = [f"{column} {_of_100(share)}" for column, share in study.tells[:TOLD]]
    copies = [f"{one} and {other}" for one, other in study.copies[:TOLD]]
    names, known = _unmeasured(look, study)[:TOLD], "tells_one" if len(study.labels) > 2 else "tells"
    while True:
        form = say[known if tells else "tells_nothing"]
        most = form.format(target=look.target, columns=", ".join(tells))
        left = say["not_measured"].format(columns=", ".join(names)) if names else ""
        alike = say["copies"].format(pairs=", ".join(copies)) if copies else ""
        note = _handed_on([most, left, alike])
        if len(note) <= ANSWERED or not (tells or names or copies):
            return note[:ANSWERED]
        # Names can be long. The columns that tell the most stay the longest.
        (copies or names or tells).pop()


def _unmeasured(look: Look, study: Study) -> list[str]:
    """The columns whose strength says nothing, for most rows have a value of their own there."""
    known, x = {*study.names, *study.single, *(c for c, _ in study.tells)}, look.dataset.train_features
    words = [c for c in x.columns if str(c) not in known and not is_numeric_dtype(x[c])]
    own = [str(c) for c in words if x[c].astype(str).duplicated(keep=False).mean() < 0.5]
    return [*study.names, *own]


def _mistake_told(evals: Evals, look: Look, notes: Notes, *, typed: bool = True) -> str:
    """What the answers are for and which mistake is worse, each as the guess or as the word of
    the owner it is, "" where nothing is known of either. What the agent makes of the owner's
    words on the use is no word of theirs. ``typed``: with the owner's own words."""
    say, words, theirs = _WORDS["told"], notes.typed, evals.main_by == "you"
    mistake = "" if evals.mistake in ("", "neither") else to_say(evals.mistake, look)
    if theirs and evals.mistake == "neither" and not (words and typed):
        return str(say["either"])
    if theirs or words:
        worse = say["worse" if theirs else "then_worse"].format(mistake=mistake) if mistake else ""
        if not typed:
            return str(say["worse"].format(mistake=mistake)) if mistake else ""
        cut = _short(words, SAID)
        cut += "" if cut.endswith((".", "!", "?")) else "."
        said = say["owner_says"].format(words=cut) if words else say["owner"]
        if theirs and evals.mistake == "neither":
            worse = say["as_bad"]
        return f"{said} {worse}".strip() if words or worse else ""
    used = say["we_assume"].format(use=notes.use.rstrip(" .")) if notes.use else ""
    worse = say["then_worse" if used else "assume_worse"].format(mistake=mistake) if mistake else ""
    return f"{used} {worse}".strip()


def bars_told(evals: Evals, look: Look) -> str:
    """What throws a try out, in one line with no number the user did not type, "" where
    nothing does."""
    say, safe, ways = _WORDS["told"], eval_words.as_told(evals, look), []
    kind = "prompt" if look.asked is not None else "photos" if look.photos is not None else "table"
    what = {"rows": look.rows, "base": say["base"][kind]}
    for bar, own in zip(safe.bars, evals.bars, strict=True):
        form = "further_off" if not bar.label else "fewer" if bar.floor is None else "under"
        least = "" if bar.floor is None else f"{100 * bar.floor:.3g} of 100"
        way = say[form].format(who=bar.who(look.target), least=least, **what)
        ways.append(way + (say["alarms"] if own.lenient else ""))
    out = say["bars"].format(ways=say["or"].join(ways)) if ways else ""
    # One line: the Coder reads it behind its brief.
    if any(bar.floor is not None for bar in evals.bars):
        out += f" {say['reaches'].format(**what)}"
    return _handed_on([out])


class _No(Exception):  # noqa: N818
    """Why something the model wrote is not taken, in words for the model."""


# ─── What the agent may know of the data ───────────────────────────────────


class _Table:
    """A Look as the agent reads it: the training rows the base was asked about, with rounded
    numbers and only the texts that many rows share. Of the holdout it says no more than that
    a group has too few rows."""

    def __init__(self, look: Look) -> None:
        self.look, self.target = look, look.target
        # The labels a group can have, "" where a number is predicted.
        self.labels = ("",) if look.numbers else look.judged
        # A starting prompt has answered a few rows of a prompt run, and the agent reads them all.
        rows = slice(None) if look.first is None or look.by_names else look.first.rows
        self.frame = look.dataset.train_features.iloc[rows].reset_index(drop=True)
        # So many rows have to share a text that is told.
        self.least = eval_words.enough(self.frame)

    @cached_property
    def first(self) -> First:
        if self.look.first is None:
            raise Stopped("the base could not be asked about the training rows")
        return self.look.first

    @cached_property
    def missed(self) -> np.ndarray:
        """1 where the base is wrong, or how far off it is."""
        return self.first.missed().astype(float)

    def its(self, label: str) -> np.ndarray:
        """The rows with that label, every row where a number is predicted."""
        if self.look.numbers:
            return np.ones(len(self.frame), dtype=bool)
        truth = self.look.truth if self.look.by_names else self.first.truth
        return np.asarray(truth == label, dtype=bool)

    # ─── The data and its columns, in words ────────────────────────────────

    @cached_property
    def seen(self) -> str:
        if self.look.photos is not None:
            return self._photos()
        words = {"data": self._data(), "target": self.target, "columns": self.columns}
        asked = ""
        if self.look.asked is not None:
            # Somebody can paste a whole prompt there.
            asked = _WORDS["seen_task"].format(task=_short(self.look.asked, ANSWER))
        return f"{asked}{_WORDS['seen'].format(**words)}"

    def _photos(self) -> str:
        """A photo run as the agent reads it: how many photos, the name of their folder and the
        share of each class. A rare class can be a person's name, as a rare text can."""
        look, each, rare = self.look, _WORDS["class_of_photos"], _WORDS["rare_label"]
        classes = "\n".join(
            each.format(
                label=on_one_line(label) if eval_words.can_be_told(label, look) else rare,
                share=_of_100(look.shares[label]),
            )
            for label in look.labels
            if label in look.shares.index
        )
        many = f"{look.dataset.n_train:,}"
        words = {"many": many, "folder": on_one_line(str(look.photos)), "classes": classes}
        return str(_WORDS["seen_photos"].format(**words))

    def _data(self) -> str:
        look = self.look
        if look.study is None:
            return str(_WORDS["data_unstudied"].format(rows=f"{look.dataset.n_train:,}"))
        line = profile.lines(eval_words.study(look) or look.study)[0]
        if not look.numbers:
            return line
        after = re.search(r" the largest is \S+\. (.+)$", line)
        number, tells = _mostly(look.dataset.train_target), after[1] if after else ""
        words = {"target": self.target, "number": number, "tells": tells}
        return str(_WORDS["data_of_a_number"].format(**words)).rstrip()

    @cached_property
    def shown(self) -> list[str]:
        """The columns it is told of, as they stand in the file. Of a wide table, those that
        tell the most."""
        every = [*map(str, self.frame.columns)]
        tell = [] if self.look.study is None else [column for column, _ in self.look.study.tells]
        most = {*[*dict.fromkeys([*tell, *every])][:COLUMNS]}
        return [column for column in every if column in most]

    @cached_property
    def columns(self) -> str:
        if self.look.photos is not None:
            told = (x for x in self.look.labels if eval_words.can_be_told(x, self.look))
            labels = _short(", ".join(map(on_one_line, told)), ANSWER)
            return str(_WORDS["no_columns"].format(target=self.target, labels=labels))
        lines = (f"{on_one_line(column)}: {self._told(column)}" for column in self.shown)
        return "\n".join(_short(line, LINE) for line in lines)

    def _told(self, column: str) -> str:
        say, cells = _WORDS["columns"], self.frame[column]
        if is_numeric_dtype(cells) and cells.nunique() > 6:
            return _mostly(cells) if cells.count() >= self.least else str(say["few_numbers"])
        texts = self._cells(column)
        many = int(texts[texts != ""].nunique())
        shared = self._shared(column)
        if not is_numeric_dtype(cells):
            shared = [json.dumps(value, ensure_ascii=False) for value in shared]
        if not many:
            return str(say["nothing"])
        if not shared:
            return str(say["no_common_text"].format(many=many))
        if many > 12:
            return str(say["texts"].format(many=many, values=", ".join(shared[:6])))
        rare = many - len(shared)
        return ", ".join(shared) + (say["rare_ones"].format(many=rare) if rare else "")

    def _cells(self, column: str) -> pd.Series:
        """Each cell as text, "" where it holds nothing."""
        cells = self.frame[column]
        return cells.astype(str).str.strip().where(cells.notna(), "")

    def _shared(self, column: str) -> list[str]:
        """The texts of a column that many rows share, the most common first."""
        texts = self._cells(column)
        counts = texts[texts != ""].value_counts()
        return [*counts.index[counts >= self.least]]

    def rule(self, rule: Rule, words: Callable[[Test], str] = str) -> str:
        """A rule with no text in it that few rows share. ``words``: how a condition is put."""
        ways = (" and ".join(self._test(test, words) for test in way) for way in rule.ways)
        return on_one_line(" or ".join(ways))

    def _test(self, test: Test, words: Callable[[Test], str]) -> str:
        rare = {v for v in test.values if not eval_words.shared(test, v, self.frame)}
        if not rare:
            return words(test)
        if common := self._most_common(test):
            return common
        told = dict.fromkeys(_WORDS["rare_value"] if v in rare else v for v in test.values)
        return words(replace(test, values=tuple(told)))  # type: ignore[arg-type]

    def _most_common(self, test: Test) -> str:
        """The words for the most common values of a column, "" where a condition has others."""
        many = len(test.values)
        if many < 2 or {*test.values} != {*groups.by_count(self.frame[test.column])[:many]}:
            return ""
        which = "most_common" if test.op == "in" else "not_most_common"
        return f"{_named(test)} {_WORDS[which].format(many=many)}"

    def _plainly(self, test: Test) -> str:
        """A condition for the other agents, in the words code has for a long list of values."""
        return (len(test.values) > SPELLED and self._most_common(test)) or _in_words(test)

    # ─── What it wrote ─────────────────────────────────────────────────────

    def label(self, said: str) -> str | None:
        """The label a text names, None where it is none a group can have."""
        if self.look.numbers:
            return ""
        for text in (said, said.rpartition("=")[2].removeprefix(" ")):
            bare = _bare(text)
            near = [x for x in self.labels if re.fullmatch(_spelled(_bare(x)), bare, re.I)]
            if near:
                return _as_said(text, near)
        return None

    def column(self, said: str) -> str:
        every = [*map(str, self.frame.columns)]
        near = [column for column in every if _bare(column).lower() == _bare(said).lower()]
        if not near:
            columns = ", ".join(map(on_one_line, self.shown))
            raise _No(_WORDS["answers"]["no_column"].format(columns=columns))
        return _as_said(said, near)

    def read(self, said: str) -> Rule:
        """The rule a text spells. Its refusal names no value that few rows share."""
        try:
            return groups.read(said, self.look.dataset.train_features)
        except NoValueError as exc:
            shared, say = ", ".join(self._shared(exc.column)[:8]), _WORDS["answers"]
            form = say["no_value" if shared else "no_such_value"]
            why = form.format(column=exc.column, value=repr(exc.value), values=shared)
        except RuleError as exc:
            why = str(exc)
        raise _No(on_one_line(why))

    def right_shape(self, name: str, tools: Sequence[ToolSpec]) -> str:
        """What a call that works looks like, in this table's own names: of the tool ``name``
        where it is one of ``tools``, else of the one that measures a group."""
        numbers, texts = list[Test](), list[Test]()
        for column in self.shown:
            cells, shared = self.frame[column], self._shared(column)
            if is_numeric_dtype(cells) and cells.nunique() > 6:
                numbers.append(Test(column, ">", (profile.rounded(_at(cells, [0.5]))[0],)))
            elif shared and not is_numeric_dtype(cells):
                texts.append(Test(column, "==", (shared[0],)))
        tests = [*numbers[:1], *texts[:1]] or [Test(self.shown[0], "is not empty")]
        shapes = {
            "test_group": {"rule": on_one_line(" and ".join(map(str, tests)))},
            "look_at_column": {"column": on_one_line(self.shown[0])},
            "run_cell": {"code": "train.head()"},
        }
        there = name in shapes and any(tool.name == name for tool in tools)
        tool = name if there else "test_group"
        return str(_WORDS["refused_already"].format(tool=tool, fields=json.dumps(shapes[tool])))

    # ─── The numbers ───────────────────────────────────────────────────────

    @cached_property
    def is_weak(self) -> Callable[[Spot], bool]:
        return weak_spots.weak_test(self.look.dataset, self.first)

    def verdict(self, spot: Spot) -> str:
        """Which of the ``verdicts`` a group gets that the model named."""
        everyone = int(self.its(spot.label).sum())
        if spot.holdout < FEWEST or spot.records < max(FEWEST, SMALLEST * everyone):
            return "too_few"
        if spot.here < spot.elsewhere:
            return "better"
        if spot.records > LARGEST * everyone:
            return "too_big"
        if self.is_weak(spot):
            return "weak"
        return "unsure" if spot.here - spot.elsewhere >= _lift(spot, self.look) else "unclear"

    def measured(self, spot: Spot) -> str:
        """What a test of a group is answered with."""
        numbers, say, verdict = self.look.numbers, _WORDS["answers"], self.verdict(spot)
        figure = _off if numbers else _of_100
        form = "too_few" if verdict == "too_few" else "measured"
        return str(
            say[f"{form}_of_a_number" if numbers else form].format(
                records=spot.records,
                target=self.target,
                label=spot.label,
                here=figure(spot.here),
                elsewhere=figure(spot.elsewhere),
                verdict=say["verdicts"].get(verdict),
            )
        )

    def answer(self, spots: Iterable[Spot]) -> str:
        """The groups that a look tested, for the Supervisor, in the words the findings have:
        the weak ones first, whole lines only, and none on a group too small to judge."""
        say, form = _WORDS["told"], "off_by" if self.look.numbers else "wrong"
        figure, lines = _off if self.look.numbers else _of_100, dict[str, bool]()
        for spot in spots:
            if (verdict := self.verdict(spot)) == "too_few":
                continue
            line = say[form].format(
                target=self.target,
                label=spot.label,
                rule=self.rule(spot.rule, self._plainly),
                here=figure(spot.here),
                elsewhere=figure(spot.elsewhere),
            )
            if len(line) <= LINE:
                lines[line + say["verdicts"].get(verdict, "")] = verdict == "weak"
        out: list[str] = []
        for line in sorted(lines, key=lines.__getitem__, reverse=True):
            if len(_handed_on([*out, line])) <= ANSWERED:
                out.append(line)
        return _handed_on(out)

    def who(self, spot: Spot) -> str:
        """The rows of a group, for the person who waits."""
        return f"{self.target} = {spot.label} where {spot.words}" if spot.label else spot.words

    def counts(self, spot: Spot) -> str:
        """How often the base is wrong there, for the person who waits."""
        if self.verdict(spot) == "too_few":
            return "too few rows to judge"
        if self.look.numbers:
            return f"off by {_off(spot.here)}, rows predicted alike by {_off(spot.elsewhere)}"
        return f"wrong on {_of_100(spot.here)} of 100, elsewhere {_of_100(spot.elsewhere)}"

    def weak_groups(self, own: list[Spot]) -> list[Spot]:
        """The weak groups it can pick by number: code's ``own``, then the others with the most
        mistakes, each with its worst part behind it. They stand by label."""
        others = sorted((s for s in self.look.spots if s not in own), key=too_many, reverse=True)
        out = []
        for spot in [*own, *others][:LISTED]:
            part = weak_spots.worst_part(self.look.dataset, self.first, spot)
            out += [spot] if part is None else [spot, part]
        return sorted(out, key=self.place)

    def place(self, spot: Spot) -> int:
        """Where the groups of its label stand on every screen."""
        return 0 if self.look.numbers else self.look.labels.index(spot.label)

    def said_of(self, listed: list[Spot]) -> str:
        """The list of weak groups, under a head for each label."""
        numbers, say, out, label = self.look.numbers, _WORDS["look"], list[str](), ""
        figure = _off if numbers else _of_100
        for number, spot in enumerate(listed, 1):
            its = self.missed[self.its(spot.label)]
            if spot.label != label:
                label, missed = spot.label, _of_100(its.mean())
                out.append(say["label"].format(target=self.target, label=label, missed=missed))
            out.append(
                say["group_of_a_number" if numbers else "group"].format(
                    number=number,
                    rule=self.rule(spot.rule),
                    here=figure(spot.here),
                    elsewhere=figure(spot.elsewhere),
                    share=_of_100(self.missed[self.inside(spot)].sum() / its.sum()),
                )
            )
        return "\n".join(out)

    def parts(self, column: str, label: str) -> str:
        """How often the base is wrong in each part of a column, the largest part first."""
        numbers, say, its = self.look.numbers, _WORDS["answers"], self.its(label)
        figure = _off if numbers else _of_100
        parts = [(words, there & its) for words, there in self._parts(column, its)]
        rows = [part for part in parts if part[1].sum() >= FEWEST]
        rows = sorted(rows, key=lambda part: -int(part[1].sum()))[:12]
        out = [
            say["part_of_a_number" if numbers else "part"].format(
                part=on_one_line(words),
                rows=int(there.sum()),
                missed=figure(self.missed[there].mean()),
            )
            for words, there in rows
        ]
        if not rows:
            out = [f"{on_one_line(column)}: {self._told(column)}"]
        elif sum(there.sum() for _, there in rows) < its.sum():
            out.append(say["small_parts"])
        if not numbers:
            overall = _of_100(self.missed[its].mean())
            out.insert(0, say["label"].format(target=self.target, label=label, missed=overall))
        return "\n".join(out)

    def _parts(self, column: str, its: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
        """The parts of a column in words, and their rows: fifths of a number between rounded
        ends, else each value that many rows share."""
        cells = self.frame[column]
        if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells[its].nunique() > 8:
            cuts = profile.rounded(_at(cells[its], [0.01, 0.2, 0.4, 0.6, 0.8, 0.99]))[1:-1]
            for low, high in pairwise([None, *dict.fromkeys(cuts), None]):
                over = [] if low is None else [Test(column, ">", (low,))]
                up_to = [] if high is None else [Test(column, "<=", (high,))]
                rule = Rule(((*over, *up_to),))
                yield weak_spots.said(rule, self.frame), rule.mask(self.frame)
        else:
            texts = self._cells(column)
            for value in self._shared(column):
                yield f"{column} {value}", (texts == value).to_numpy()
        empty = Rule(((Test(column, "is empty"),),))
        yield str(empty), empty.mask(self.frame)

    def inside(self, spot: Spot) -> np.ndarray:
        """The rows of a group, with its own label."""
        return np.asarray(spot.rule.mask(self.frame) & self.its(spot.label))

    def share(self, spots: Iterable[Spot], of: Iterable[Spot] | None = None) -> float:
        """The part of the base's mistakes, or of those in the groups ``of``, that these groups
        hold, each mistake once."""

        def rows(groups: Iterable[Spot]) -> np.ndarray:
            held = np.zeros(len(self.frame), dtype=bool)
            for spot in groups:
                held |= self.inside(spot)
            return held

        there = self.missed if of is None else self.missed * rows(of)
        return float(there[rows(spots)].sum() / max(1e-9, there.sum()))

    def same(self, one: Spot, other: Spot) -> bool:
        """Whether two groups are nearly the same rows."""
        a, b = self.inside(one), self.inside(other)
        return one.label == other.label and bool((a & b).sum() >= SAME * max(1, (a | b).sum()))

    # ─── What a meaning and a name are held against ────────────────────────

    def facts(self) -> str:
        """How the rows of the rarer of two labels differ from the rest, in the four columns
        that show it best."""
        if self.look.pair is None:
            return ""
        say, rarer = _WORDS["meanings"], self.look.pair[0]
        its, found = self.its(rarer), list[tuple[float, str]]()
        if its.sum() < FEW:
            return ""
        for column in map(str, self.frame.columns):
            cells = self.frame[column]
            if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells.nunique() > 2:
                numbers = cells.astype(float)
                ours, theirs = numbers[its].dropna(), numbers[~its].dropna()
                spread = float(numbers.std())
                if min(len(ours), len(theirs)) < FEW or not spread > 0:
                    continue
                if ours.median() == theirs.median():
                    continue
                here, there = map(_figure, profile.rounded([ours.median(), theirs.median()]))
                fact = say["fact_of_a_number"].format(column=column, here=here, elsewhere=there)
                found.append((abs(ours.mean() - theirs.mean()) / spread, fact))
            elif cells.nunique() <= 60 and (shared := self._shared(column)):
                texts = self._cells(column)
                inside, outside = (
                    texts[rows].value_counts(normalize=True).reindex(shared).fillna(0)
                    for rows in (its, ~its)
                )
                value = (inside - outside).idxmax()
                p, q = float(inside[value]), float(outside[value])
                both = (p + q) / 2
                fact = say["fact"].format(
                    column=column, value=value, here=_of_100(p), elsewhere=_of_100(q)
                )
                found.append(((p - q) / max(0.05, math.sqrt(both * (1 - both))), fact))
        clear = [fact for gap, fact in sorted(found, key=lambda x: -x[0]) if gap > 0.15][:4]
        if not clear:
            return ""
        return str(say["facts"].format(target=self.target, label=rarer, facts="\n".join(clear)))

    def borrowed(self, words: str) -> bool:
        """Whether a meaning compares the rows by another column, as "matches with fewer aces"
        does, and does not say what the label stands for."""
        if _COMPARES.search(words) is None:
            return False
        theirs = {
            _stem(part)
            for column in map(str, self.frame.columns)
            for part in _pieces(column)
            if part not in _SMALL and len(part) > 2
        }
        said = {_stem(part) for part in _pieces(words) if part not in _SMALL}
        return bool(said & (theirs - {_stem(part) for part in _pieces(self.target)}))

    @cached_property
    def _says(self) -> list[tuple[str, set[str], dict[str, set[str]]]]:
        """Each column with the words of its name and of its values. An id's words say what a
        row is, so a name may use them."""
        out = []
        for column in map(str, self.frame.columns):
            cells = self.frame[column]
            if cells.nunique() == len(cells):
                continue
            few = not is_numeric_dtype(cells) and cells.nunique() <= 40
            values = cells.dropna().astype(str).unique() if few else []
            out.append((column, _stems(column), {value: _stems(value) for value in values}))
        return out

    def elsewhere(self, stem: str, columns: Collection[str]) -> str:
        """Where a word stands beside a rule on these ``columns``: the name of another column
        or a value of any."""
        for column, name, values in self._says:
            if column not in columns and stem in name:
                return column
            for value, words in values.items():
                if stem not in words:
                    continue
                if value.strip() not in self._shared(column):
                    return column
                form = _WORDS["names"]["value_of"]
                return str(form.format(column=column, value=value))
        return ""


def _mostly(cells: pd.Series) -> str:
    """A column of numbers by its 1st, middle and 99th value in 100. The lowest and the highest
    are one row's."""
    low, middle, high = map(_figure, profile.rounded(_at(cells, [0.01, 0.5, 0.99])))
    return str(_WORDS["columns"]["number"].format(low=low, middle=middle, high=high))


def _at(cells: pd.Series, parts: Sequence[float]) -> list[float]:
    """These parts of a number, none of them beyond a value that is not the last one: a mean of
    the last two would tell of one row."""
    numbers = cells.dropna().astype(float)
    numbers = numbers[np.isfinite(numbers)]
    low = np.quantile(numbers, 0.01, method="higher")
    high = np.quantile(numbers, 0.99, method="lower")
    return [float(x) for x in np.clip(np.quantile(numbers, parts), low, high)]


def _figure(number: float) -> str:
    return f"{number + 0.0:.10g}"


def _off(size: float) -> str:
    """How far off the base is, in the target's own unit."""
    return f"{size:,.0f}" if size >= 10 else f"{size:.2g}"


def _of_100(share: float) -> str:
    return f"{100 * share:.0f}"


def _short(text: str, room: int) -> str:
    return text if len(text) <= room else f"{text[: room - 3].rstrip()}..."


def _step(head: str, words: str, tail: str = "") -> str:
    """A step in one line of the screen. Where that is too long the words give way."""
    return f"{head}{_short(on_one_line(words), STEP - len(head) - len(tail))}{tail}"


def _plain(text: str, room: int = ANSWER) -> str:
    """What a model wrote, cut to a length, without what it thought aloud before it and without
    the signs that a screen or a file cannot take."""
    return _NO_SIGN.sub("", re.sub(r"(?s)^.*</think>", "", text))[:room]


def _reason(exc: BaseException, *, call: bool = False) -> str:
    """An error in a line of the screen, with no key in it and no query of an address. Of a
    ``call``: in the provider's own words where it sent some."""
    if call and isinstance(exc, _NO_ANSWER):
        return "the server's answer could not be read"
    told = (_told_by(exc) if call else "") or str(exc)
    first = next(iter(told.strip().splitlines()), "")
    line = re.sub(r"(?<=://)[^\s/]*@", "", f"{type(exc).__name__}: {first}")
    line = re.sub(r"(://[^\s?'\"]+)\?[^\s'\"]*", r"\1", line)
    return _short(_KEY.sub(r"\1...", line).rstrip(": "), 120)


# What a client raises over an answer that is not in the form it knows.
_NO_ANSWER = (json.JSONDecodeError, AttributeError, TypeError, LookupError)


def _told_by(exc: BaseException) -> str:
    """What the provider says of a call it refused, "" where it says nothing."""
    body = getattr(exc, "body", None)
    if body is None:
        with contextlib.suppress(Exception):
            body = getattr(exc, "response", None).json()  # type: ignore[union-attr]
    for key in ("error", "message"):
        body = body.get(key, body) if isinstance(body, dict) else body
    return body if isinstance(body, str) else ""


# How Ollama says that it cut a model off which wrote the same token over and over.
_STUCK = "token repeat limit reached"


def _could_not_be_read(exc: BaseException) -> bool:
    """Whether a provider refused the tool call the model itself wrote."""
    said = _said(exc)
    return any(words in said for words in _TURNED_DOWN) or unreadable_tool_call(exc)


# ─── The talk ──────────────────────────────────────────────────────────────


def _talk(system: str, user: str) -> list[Message]:
    return [Message(role="system", content=system), Message(role="user", content=user)]


def _back(text: str, told: str) -> list[Message]:
    """What the model wrote, where it wrote something, and what it is told of it."""
    wrote = [Message(role="assistant", content=text)] if text.strip() else []
    return [*wrote, Message(role="user", content=told)]


def _cut(told: str) -> str:
    end = f"\n{_WORDS['cut']}"
    return told if len(told) <= ANSWER else told[: ANSWER - len(end)] + end


def _fit(talk: Sequence[Message]) -> list[Message]:
    """The talk with its oldest turns cut short where it is too long, the answers of tools
    before the replies. The two newest of each always stay."""
    out, over = [*talk], sum(map(_length, talk)) - TALK
    answers, replies = (
        [n for n, message in enumerate(talk) if message.role == role][:-2]
        for role in ("tool", "assistant")
    )
    for at in [*answers, *replies]:
        short = _in_short(talk[at])
        if over > 0 and _length(short) < _length(talk[at]):
            out[at], over = short, over - _length(talk[at]) + _length(short)
    return out


def _length(message: Message) -> int:
    wrote = (str(value) for call in message.tool_calls for value in call.arguments.values())
    return len(message.content or "") + sum(map(len, wrote))


def _in_short(message: Message) -> Message:
    """An old turn of a long talk. A call keeps its shape."""
    if message.role == "tool":
        return message.model_copy(update={"content": _WORDS["old_answer"]})
    calls = [
        call.model_copy(
            update={"arguments": {key: str(x)[:STEP] for key, x in call.arguments.items()}}
        )
        for call in message.tool_calls
    ]
    content = (message.content or "")[:STEP] or None
    return message.model_copy(update={"content": content, "tool_calls": calls})


def _by_kind(columns: Sequence[Column]) -> str:
    """The columns by name and kind, a line each. What else code says of one can hold a value of
    the file. Of a wide table the ends have lines, for there the answer mostly stands."""
    ask, half = _WORDS["target"], COLUMNS // 2
    lines = [
        f"{_short(on_one_line(column.name), LINE)}: {ask['kinds'].get(column.kind, column.kind)}"
        for column in columns
    ]
    if len(lines) > COLUMNS:
        names = _could_be(columns[half:-half])
        lines[half:-half] = [ask["more"].format(names=names)] if names else []
    return "\n".join(lines)


def _could_be(columns: Iterable[Column]) -> str:
    """The names of the columns that could be the answer, in one line."""
    return _short(", ".join(on_one_line(c.name) for c in columns if not c.aside), ANSWER)


def _owner_says(look: Look, typed: str, means: Iterable[Meaning]) -> str:
    """What the owner of the data typed, a line each, for a question that goes by it."""
    lines = [typed] if typed else []
    for meaning in means:
        if meaning.by == "you" and eval_words.can_be_told(meaning.label, look):
            words = {"target": look.target, "label": meaning.label, "words": meaning.words}
            lines.append(_WORDS["owner_means"].format(**words))
    said = "\n".join(_WORDS["owner_says"].format(line=line) for line in lines)
    return f"{said}\n\n" if said else ""


# ─── The tools ─────────────────────────────────────────────────────────────


def _tools(table: _Table, python: Python | None) -> list[ToolSpec]:
    numbers, cell = table.look.numbers, _WORDS["cell"]
    known = {"target": table.target, "labels": ", ".join(table.labels)}
    if python is not None:
        values = cell["values"].format(values=", ".join(map(repr, python.labels[:8])))
        some = cell["some_rows"].format(some=f"{python.rows:,}")
        known |= {
            "rows": cell["all_rows"] if python.rows == table.look.dataset.n_train else some,
            "values": cell["number"] if numbers else values,
            "said": python.said,
            "missed": python.missed,
            "missed_is": cell["off_by" if numbers else "wrong"],
        }
    out = []
    for name, tool in _WORDS["tools"].items():
        if name == "run_cell" and python is None:
            continue
        fields = {
            field: {"type": "string", "description": words.format(**known)}
            for field, words in tool["fields"].items()
            if field != "label" or not numbers
        }
        needed = [field for field in fields if field != "label"]
        shape = {"type": "object", "properties": fields, "required": needed}
        words = tool["description"].format(**known)
        out.append(ToolSpec(name=name, description=words, parameters=shape))
    return out


def _as_meant(call: ToolCall, tools: Sequence[ToolSpec]) -> ToolCall:
    """The call with small slips put right: another spelling of the tool or a prefix before it,
    its fields in an object of their own or one under another name, a list or a number for a
    text."""
    shapes = {tool.name: tool.parameters for tool in tools}
    apart = re.findall(r"\w+", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", call.name).lower())
    spelled = ["_".join(apart), *apart]
    near = (name for one in spelled for name in get_close_matches(one, shapes, 1, 0.75))
    name = next((one for one in spelled if one in shapes), None) or next(near, None)
    if name is None:
        # What it wrote in the fields of no tool is no use to anyone.
        return ToolCall(id=call.id, name=_plain(call.name)[:STEP], arguments={})
    fields, needed = shapes[name]["properties"], shapes[name]["required"]
    given = _fields_in(call.arguments, fields)
    others = [key for key in given if key not in fields]
    for field in needed:
        if field not in given and len(others) == 1:
            given[field] = given.pop(others.pop())
    texts = {field: _as_text(given[field], field) for field in fields if field in given}
    return ToolCall(id=call.id, name=name, arguments=texts)


def _fields_in(given: Mapping[str, Any], fields: Collection[str]) -> dict[str, Any]:
    """What was given for a call, with what stands inside another object, or in the text of
    one, in its place."""
    out: dict[str, Any] = {}
    for key, value in given.items():
        if key not in fields and isinstance(value, str) and value.lstrip().startswith("{"):
            with contextlib.suppress(ValueError):
                value = json.loads(value)
        if key not in fields and isinstance(value, dict):
            out |= _fields_in(value, fields)
        else:
            out[key if key in fields else key.lower()] = value
    return out


def _as_text(value: Any, field: str) -> str:
    if isinstance(value, list):
        between = {"rule": " and ", "code": "\n"}.get(field)
        value = next(iter(value), "") if between is None else between.join(map(str, value))
    return "" if value is None else _plain(str(value))


# ─── Its answers, read ─────────────────────────────────────────────────────


def _bare(said: str) -> str:
    """A name as a line shows it, without the quotes around it."""
    return on_one_line(said).strip("\"'`").strip()


def _as_said(said: str, near: Sequence[str]) -> str:
    """Of names that are the same but for capitals, blanks and quotes, the one that was said."""
    return next((name for name in (said, _bare(said)) if name in near), near[0])


def _spelled(words: str) -> str:
    """A pattern of words with labels in them. 1.0 is written as 1 too, and the other way."""
    return re.sub(r"(?<!\.)\b(\d+)(?:\\\.0)?\b", r"\1(?:\\.0)?", re.escape(words))


def _clean(said: str) -> str:
    """Words of the model as a screen shows them: on one line, not too long, with no marks around
    them and a small first letter, unless the first word is `I`, a code such as I1 or DSL, or has
    a capital inside."""
    said = _short(on_one_line(said).strip(' *`"').rstrip(' .:*`"'), SAID)
    as_written = re.match(r"(?!A )(?:I\b|[^ a-z]+(?: |$)|\S+[A-Z])", said)
    return said if as_written else said[:1].lower() + said[1:]


def _behind_keys(text: str) -> str:
    """The reply with an answer that stands on the line under its key put behind the key."""
    return _ALONE.sub(r"\1 ", text)


def _target_in(text: str, columns: Sequence[Column]) -> tuple[str, str] | None:
    """The column a reply names and why, None where it says that it is not sure."""
    ask, names = _WORDS["target"], [column.name for column in columns]
    line = _PREDICT.search(text)
    if line is None or "because WHY" in line[1]:
        raise _No(ask["no_line"])
    said = on_one_line(line[1])
    # A column can be called `the end` or `column 5`, so the line as it stands comes first.
    bare = re.sub(r"(?i)^(?:the\s+)?(?:column\b[\s:]*)?[*`\"']*", "", said.strip(" *`\"'"))
    name, behind = _in_front(said, names) or _in_front(bare, names) or ("", "")
    if not name:
        own = _ITS_END.split(bare, maxsplit=1)[0]
        name, behind = _near(own, names), bare[len(own) :]
        if not name:
            own = _short(own.strip(" .*`\"'"), STEP)
            if own.lower() == "none" or _NOT_SURE.search(own):
                return None
            raise _No(ask["no_column"].format(name=own, columns=_could_be(columns)))
    if _NOT_SURE.search(re.split(r"(?i)\bbecause\b", behind, maxsplit=1)[0]):
        return None
    if any(column.aside for column in columns if column.name == name):
        its = _short(on_one_line(name), STEP)
        raise _No(ask["not_that_one"].format(name=its, columns=_could_be(columns)))
    return name, _because(re.sub(r"[\u2013\u2014]", "-", behind))


def _in_front(said: str, names: Sequence[str]) -> tuple[str, str] | None:
    """The column a line begins with, the longest that does, and what stands behind it. No name
    where two differ in capitals or blanks alone and the line has neither."""
    for name in sorted(names, key=lambda name: len(_bare(name)), reverse=True):
        its = _bare(name)
        head, behind = said[: len(its)], said[len(its) :]
        if its and head.lower() == its.lower() and _BEHIND.match(behind):
            same = [x for x in names if _bare(x).lower() == its.lower()]
            fits = [x for x in same if _bare(x) == head] or same
            return (fits[0] if len(fits) == 1 else ""), behind
    return None


def _near(said: str, names: Sequence[str]) -> str:
    """The one column a name is another spelling of, "" where that could be two. x_1 is none of
    x_2."""

    def letters(name: str) -> str:
        return re.sub(r"[\W_]+", "", name).lower()

    def number(name: str) -> str:
        return re.sub(r"\D", "", name)

    its, spelled = letters(said), dict[str, list[str]]()
    for name in names:
        spelled.setdefault(letters(name), []).append(name)
    alike = [x for x in spelled if x and number(x) == number(its)]
    near = [its] if its in alike else get_close_matches(its, alike, 2, ALIKE)
    fits = spelled[near[0]] if len(near) == 1 else []
    return fits[0] if len(fits) == 1 else ""


def _lettered(text: str) -> list[tuple[str, str]]:
    """The lines of a reply that start with a letter. Two can stand on one line."""
    apart = _behind_keys(re.sub(r"\s+(?=[A-F]\s*:\s)", "\n", text))
    return re.findall(r"(?m)^[^\w\n]*([A-F])[ \t]*[.:)](.+)$", apart)


def _numbered(text: str) -> list[tuple[int, str]]:
    """The lines of a reply that start with a number."""
    lines = re.findall(r"(?m)^[ \t*]*(\d{1,3})[ \t*]*[.:)](.+)$", text)
    return [(int(number), _clean(name)) for number, name in lines]


def _weighed(text: str, names: Mapping[Mistake, str]) -> tuple[Mistake, str, str]:
    """The worse mistake, why, and what the answers are used for, each "" where the reply does
    not say. A line that only gives the form back says nothing."""
    ask, why, text = _WORDS["question"], "", _behind_keys(text)
    mistake: Mistake = ""
    each: list[tuple[Mistake, str]] = [*names.items(), ("neither", "neither")]
    # Of labels that differ in a blank alone no reply tells which one it means.
    told_apart = len({*names.values()}) == len(names)
    if told_apart and (line := _WORSE.search(text)) is not None:
        # Two labels can differ in their capitals alone, so those count at first.
        for flag, (what, name) in product((re.NOFLAG, re.I), each):
            end = rf"\W*{_spelled(name)}(?!\w)\W*(?:[Bb]ecause\s+)?(.*)$"
            found = re.match(end, line[1], flag)
            if found is not None and not found[1].startswith("OR "):
                mistake, why = what, "" if found[1].startswith("WHY") else _clean(found[1])
                break
    line = _USE.search(text)
    use = "" if line is None else re.sub(r"^to\s+", "", _clean(line[1]), flags=re.I)
    if any(ask[form].lower() in use.lower() for form in ("use_by_a_guess", "use_by_their_words")):
        use = ""
    return mistake, why, use


def _overlooked(text: str, labels: Sequence[str]) -> tuple[Danger | None, list[str]]:
    """The label a reply calls the most dangerous to overlook, and its line on each. None where
    no line says one, or gives the form back. One that is no label, or that its own line calls no
    danger, comes to none."""
    text, each, harmless = _behind_keys(text), dict[str, str](), set[str]()
    for line in text.splitlines():
        label, rest = _first_label(line, labels)
        if label is not None and label not in each:
            each[label] = _clean(rest.lstrip(" \t*`\"':-"))
            told = _IN_DANGER.findall(rest)
            harmless |= {label} if told and "".join(told[-1]).lower() == "no" else set()
    said = [f"{label}: {words}" for label, words in each.items()]
    if (last := _MOST_DANGEROUS.search(text)) is None or "LABEL OR" in last[1]:
        return None, said
    label, rest = _first_label(last[1], [x for x in labels if x.lower() != "none"])
    if label is None and re.match(r"\W*(?:none|no|nothing)\b", last[1], re.I) is not None:
        return Danger("", _because(last[1])), said
    if label is None or label in harmless:
        return Danger("", ""), said
    return Danger(label, _because(rest)), said


def _first_label(said: str, labels: Sequence[str]) -> tuple[str | None, str]:
    """The label that a line begins with, the longest that does, and what stands behind it. Two
    labels can differ in their capitals alone, so those count at first. A small model writes the
    word LABEL or a number before it."""
    for flag, before in product((re.NOFLAG, re.I), ("", r"(?:\d+[.)]\s+)?(?:LABEL\s*:\s*)?")):
        for label in sorted(labels, key=len, reverse=True):
            its = rf"[\s*`\"'-]*{before}[\s*`\"'-]*{_spelled(_bare(label))}(?!\w)(.*)$"
            if (found := re.match(its, said, flag)) is not None:
                return label, found[1]
    return None, said


def _because(said: str) -> str:
    """The reason on a line, "" where none stands there or only the form is given back."""
    found = re.search(r"\bbecause\b\W*(.+)$", said, re.I) or re.search(r"[,:;(-]\s*(.+)$", said)
    return "" if found is None or found[1].startswith("WHY") else _clean(found[1])


def _watched(text: str, table: _Table, listed: list[Spot]) -> tuple[list[Spot], list[str]]:
    """The groups a reply names, and why it has to be written again: nothing where the rest of
    it stands without the lines that cannot be used."""
    ask, target = _WORDS["groups"], table.target
    # Lines a model adds that say nothing of a group, and its word that there is none.
    others = rf"main\s*:|none\b|(?:{re.escape(target)}\s*=\s*)?\S+ means\b"
    kept: list[Spot] = []
    strange, dropped, why = list[str](), list[str](), list[str]()
    for line in text.splitlines():
        line = re.sub(r"^[\s`*]*(?:[-•]\s+|\d+[.)]\s+)?", "", line).strip(" \t`*")
        found = re.fullmatch(r"watch\b[\s:*]*(.+)", line, re.I)
        if found is None:
            if line and not re.match(others, line, re.I):
                strange.append(ask["refused"].format(line=line[:STEP], why=ask["no_line"]))
            continue
        try:
            spot = _group_named(found[1].strip().rstrip("."), table, listed)
            if any(table.same(one, spot) for one in kept):
                raise _No(ask["near_copy"])
            kept.append(spot)
        except _No as no:
            dropped.append(ask["refused"].format(line=_short(line, LINE), why=no))
    named = {spot.label for spot in kept}
    others_left = [x for x in dict.fromkeys(spot.label for spot in listed) if x not in named]
    for label in others_left[: max(0, MOST_GROUPS - len(named))]:
        why.append(ask["label_left_out"].format(target=target, label=label))
    if len(kept) > MOST_GROUPS:
        kept = _of_each_label(kept)
        dropped.append(ask["too_many"].format(most=MOST_GROUPS))
    if listed and not kept:
        why.append(ask["none_left"])
    if not strange and not why:
        return kept, []
    return kept, [*strange[:REFUSED], *why, *dropped[:REFUSED]]


def _group_named(who: str, table: _Table, listed: list[Spot]) -> Spot:
    """The group of a watch line: one of the list, or a weak one by a rule of its own."""
    ask, target, numbers = _WORDS["groups"], table.target, table.look.numbers
    if (found := re.fullmatch(r"group (\d{1,9})(?:\s*[:(-].*)?", who, re.I)) is not None:
        number = int(found[1])
        if not 1 <= number <= len(listed):
            raise _No(ask["no_group"].format(number=number))
        return listed[number - 1]
    # A label can hold a `where` or an `and` itself.
    own = "|".join(_spelled(_bare(x)) for x in sorted(table.labels, key=len, reverse=True))
    form = (
        rf"(?:rows with )?{_spelled(_bare(target))}\s*=+\s*"
        rf"[\"']?({own}|.+?)[\"']?\s+(?:where|and)\s+(.+)"
    )
    its = re.match(form, who, re.I)
    if its is None and not numbers:
        raise _No(ask["no_form"].format(target=target))
    rule = table.read(who if its is None else its[2])
    label = "" if its is None else table.label(its[1])
    if label is None:
        raise _No(ask["no_label"].format(label=its[1] if its else ""))
    on_the_list = next((s for s in listed if s.rule == rule and s.label == label), None)
    if on_the_list is not None:
        return on_the_list
    spot = table.look.spot((str(rule), label))
    if spot is None:
        raise _No(_WORDS["answers"]["no_rows"])
    if table.verdict(spot) != "weak":
        said = table.measured(spot)
        raise _No(said.partition("; ")[2] or said)
    return spot


def _picked(by: Sequence[By]) -> str:
    """How many groups the agent picked, and how many code added to them."""
    its = by.count("agent")
    added = f", code added {len(by) - its}" if len(by) > its else ""
    return f"picked {its or 'no'} group{'s' * (its > 1)}{added}"


def _breadth(spots: list[Spot]) -> tuple[int, int]:
    return len({spot.label for spot in spots}), len(spots)


def _of_each_label(spots: list[Spot]) -> list[Spot]:
    """As many as are watched: one of each label before a second of any, in their order."""
    seen, turn = Counter[str](), []
    for at, spot in enumerate(spots):
        seen[spot.label] += 1
        turn.append((seen[spot.label], at))
    return [spots[at] for at in sorted(at for _, at in sorted(turn)[:MOST_GROUPS])]


def _with_codes(picked: list[Spot], own: list[Spot], table: _Table) -> list[tuple[Spot, By]]:
    """The groups to watch, by label and the most mistakes first. Code's ``own`` come back, the
    biggest first, while the agent's leave out too many of the mistakes in them. Of too many the
    one goes that costs the least, never the last of a label while another has two."""
    kept: list[tuple[Spot, By]] = [(spot, "agent") for spot in picked]
    left = [*own]
    while left:
        spots = [spot for spot, _ in kept]
        if table.share(spots, own) >= COVER:
            break
        held = [table.share([*spots, spot], own) for spot in left]
        best = left.pop(held.index(max(held)))
        if not any(table.same(best, spot) for spot in spots):
            kept.append((best, "code"))
    while len(kept) > MOST_GROUPS:
        many = Counter(spot.label for spot, _ in kept)
        can = [one for one in kept if many[one[0].label] > 1] or kept
        held = [table.share(spot for spot, _ in kept if spot != one[0]) for one in can]
        kept.remove(can[held.index(max(held))])
    return sorted(kept, key=lambda one: (table.place(one[0]), -too_many(one[0])))


# ─── What a meaning and a name may not say ─────────────────────────────────


def _each(words: str) -> frozenset[str]:
    return frozenset(words.split())


_UP = _each(
    "high higher over above more long longer large larger old older many expensive big bigger"
    " greater elevated strong heavy"
)
_DOWN = _each(
    "low lower under below less short shorter small smaller young younger few fewer cheap cheaper"
    " new newer little limited minimal light"
)
_COMPARES = re.compile(
    r"\b(many|few|fewer|more|less|longer|shorter|long|short|higher|lower|high|low|larger|smaller"
    r"|large|small|often|above|over|under|below|at most|at least|up to|older|younger|farther"
    r"|closer|enough|mostly|usually|typically|frequent|heavier|lighter|bigger|greater|known"
    r"|unknown)\b",
    re.I,
)
# Words of a column's name that any sentence can hold.
_SMALL = _each(
    "the of in is a to on and or for with by at no not per last days day number num type total"
    " time age year years has have was are from this that id name count level rate value"
)
# Words that say nothing of a row, beside a label that is a number.
_FILLERS = _each(
    "with of is a the are that have has row rows value values category level whose where which who"
    " marked labeled labelled as equal equals to in for an one ones class group status type"
    " code coded recorded given set flagged number listed it its"
)
_ANYONE = re.compile(r"loan|custo|perso|peopl|patie|phone|item|recor|case|entr")
_JOINING = _each("a an the of in is are with and or where that whose for to by")
_LIMIT = re.compile(
    r"\b(threshold|cut-?off|ceiling|limit|bound|stated|listed|given|certain|specified)\b", re.I
)
_YES_OR_NO = ("yes", "no", "true", "false")
# What a number of a rule can be counted in, whatever its column is called.
_UNITS = re.compile(r"\d ((?:day|week|month|year|hour|minute|second|euro|dollar|pound)s?)\b")
# How a model says that it cannot tell.
_CANNOT_TELL = re.compile(
    r"\W*(?:unknown|unclear|unsure|n/?a|not (?:known|clear|sure)|(?:i )?(?:do not|don.?t|cannot"
    r"|can.?t) (?:know|tell|say)\b.*)?\W*",
    re.I,
)
_WITHOUT = r"\b(?:without|not|non|no)[ -](?:(?:an?|the|on|in|at|of|with|from|having|using) )*"
_LEFT_OUT = re.compile(
    r"\b(?:no|not|non|without|other|others|except|but|never|outside|lack\w*|exclud\w*|un\w+"
    r"|apart|besides|neither|nor|off|instead|rest)\b|n.t\b",
    re.I,
)
_IN_WORDS = {"==": "is", "in": "is", "!=": "is not", "not in": "is not"} | {
    ">=": "at least",
    "<=": "up to",
    ">": "over",
    "<": "under",
}


def _named(test: Test) -> str:
    """The column of a condition as a rule writes it."""
    return str(Test(test.column, "is empty", (), test.of)).removesuffix(" is empty")


def _in_words(test: Test) -> str:
    """A condition as the names are asked with it."""
    values = [_figure(value) if isinstance(value, float) else value for value in test.values]
    said = (", " if test.op == "not in" else " or ").join(values)
    return f"{_named(test)} {_IN_WORDS.get(test.op, test.op)} {said}".rstrip()


def _stem(word: str) -> str:
    return word[:5]


def _spaced(text: str) -> str:
    """A name such as MonthlyCharges or monthly_charges in words of their own."""
    return re.sub(r"([^\W\d_A-Z])([A-Z])", r"\1 \2", text).replace("_", " ").lower()


def _pieces(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", _spaced(text))


def _telling(text: str) -> list[str]:
    """The words of four letters or more, and the short ones in capitals, as DSL."""
    capitals = {word.lower() for word in re.findall(r"\b[A-Z]{2,3}\b", text)}
    return [word for word in _pieces(text) if len(word) > 3 or word in capitals]


def _stems(text: str) -> set[str]:
    return {_stem(word) for word in _telling(text)}


def _word_stems(text: str) -> set[str]:
    return {_stem(word) for word in re.findall(r"[^\W_]+", text.lower())}


def _beside(words: str, target: str, label: str) -> set[str] | None:
    """The words of a meaning that names its value, but for the column, the value and those that
    say nothing. None where it does not name the value."""
    said = _word_stems(re.sub(r"(?<=\d)\.0\b", "", words))
    value = _word_stems(label.removesuffix(".0"))
    if not value <= said:
        return None
    return said - _word_stems(target) - value - {_stem(word) for word in _FILLERS}


def _says_nothing(words: str, target: str, label: str) -> bool:
    """Whether a meaning only says the column and the value again, as "loans with status 1", or
    that the model cannot tell."""
    if _CANNOT_TELL.fullmatch(words) is not None:
        return True
    beside = _beside(words, target, label) if re.fullmatch(r"-?\d+(?:\.0)?", label) else None
    return beside is not None and all(map(_ANYONE.match, beside))


def _alike(said: Mapping[str, str], target: str) -> set[str]:
    """The labels whose meanings are the same but for the label, as "pipes marked 1" and "pipes
    marked 0"."""
    beside = {label: _beside(words, target, label) for label, words in said.items()}
    return {x for x, own in beside.items() if own is not None and [*beside.values()].count(own) > 1}


def _not_a_name(name: str, rule: Rule, table: _Table, taken: Iterable[str], row: str) -> str:
    """Why a name does not fit its rule, "" where it does. ``row``: what the model said one row
    of the table is."""
    say, tests = _WORDS["names"], [test for way in rule.ways for test in way]
    low, text = name.lower(), str(rule)
    if len(name.split()) > NAME or len(name) == SAID:
        return str(say["too_long"])

    def words(said: str) -> set[str]:
        return {_stem(word) for word in re.findall(r"[^\W_][\w.]*", _spaced(said))} - _JOINING

    told = " ".join(map(_in_words, tests))
    if not words(name) - words(told) - words(text):
        start = say["start_with"].format(row=row) if row else say["start"]
        return str(say["the_rule_again"].format(start=start))
    if raw := re.search(r"\w*_\w*", name):
        return str(say["a_column_name"].format(word=raw[0]))
    if words(name) <= words(row):
        return str(say["every_row"])

    mine = {test.column for test in tests}
    # The word for a row was asked for, and a unit behind a number of the rule is that number's.
    more = row if len(row.split()) <= 4 else ""
    more = " ".join([more, *_UNITS.findall(low)])
    inside = _stems(text).union(_stems(more), *map(_stems, mine))
    for word in _telling(name):
        if _stem(word) not in inside and (where := table.elsewhere(_stem(word), mine)):
            return str(say["another_column"].format(word=repr(word), where=where))

    if odd := _numbers_in(name) - {x for x in _numbers_in(name) if _is_said(x, name, text)}:
        return str(say["another_number"].format(number=_figure(min(odd))))
    said = {*re.findall(r"[a-z]+", low)}
    ups = any(test.op in (">", ">=") for test in tests)
    downs = any(test.op in ("<", "<=") for test in tests)
    for goes, against, ours in ((ups and not downs, _DOWN, _UP), (downs and not ups, _UP, _DOWN)):
        if goes and said & against and not said & ours:
            return str(say["other_way"].format(word=repr(min(said & against))))

    if why := _names_some(low, tests, table) or _opposite(low, tests, table):
        return why
    values = {str(value).lower() for test in tests for value in test.values}
    if re.search(r"\b(?:no|not|without)\b[^,]*\bor\b", low) and values & {"yes", "true"}:
        return str(say["neither"])
    if not re.search(r"\d", name):
        if _LIMIT.search(name):
            return str(say["no_number"])
        share = float(rule.mask(table.frame).mean())
        if (which := said & (_UP | _DOWN)) and share > 2 / 3:
            return str(say["not_true"].format(word=repr(min(which)), share=_of_100(share)))
    return str(say["taken"]) if low in {other.lower() for other in taken} else ""


def _numbers_in(text: str) -> set[float]:
    """The numbers of a text, 1,400 as one."""
    found = re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", text)
    return {float(number.replace(",", "")) for number in found}


def _is_said(number: float, name: str, rule: str) -> bool:
    """Whether a number of a name is one of its rule, rounded or as a percentage."""
    own = _numbers_in(rule)
    if "%" in name or "percent" in name.lower():
        own |= {100 * x for x in own}
    return any(number == x or round(number) == round(x) for x in own)


def _names_some(name: str, tests: Sequence[Test], table: _Table) -> str:
    """Why a name leaves out a part of the values its rule lists. A yes or a no is said in
    other words: there the name of the column stands for it, and one word for another value."""
    singular = _word_stems(re.sub(r"men\b", "man", re.sub(r"ives\b", "ife", name)))
    for test in tests:
        values = [_figure(v) if isinstance(v, float) else v for v in test.values]
        if test.op != "in" or len(values) > 6:
            continue
        named = [v for v in values if _word_stems(v) and _word_stems(v) <= singular]
        if yes_or_no := [v for v in values if v.lower() in _YES_OR_NO]:
            words = _word_stems(name)
            named = yes_or_no if _stems(test.column) & words else []
            named += [v for v in values if named and v not in named and _stems(v) & words]
        if named and len(named) < len(values):
            others = [
                repr(text if eval_words.shared(test, value, table.frame) else _WORDS["rare_value"])
                for text, value in zip(values, [*test.values], strict=True)
                if text not in named
            ]
            form = _WORDS["names"]["some_values"]
            return str(form.format(value=repr(named[0]), others=", ".join(others)))
    return ""


def _opposite(name: str, tests: Sequence[Test], table: _Table) -> str:
    """Why a name says the opposite of its rule: `without` right before a value the rule asks
    for, or a value the rule leaves out and no word that leaves it out."""
    for test in tests:
        for value in test.values:
            if isinstance(value, float) or value.lower() in _YES_OR_NO:
                continue
            its = rf"{re.escape(value.lower())}(?!\w)"
            without = re.search(_WITHOUT + its, name) is not None
            left_out = _LEFT_OUT.search(name) is not None
            named = re.search(rf"(?<!\w){its}", name) is not None
            wants = test.op in ("==", "in")
            if (wants and without) or (test.op in ("!=", "not in") and named and not left_out):
                rule = table.rule(Rule(((test,),)), _in_words)
                return str(_WORDS["names"]["opposite"].format(rule=rule))
    return ""
