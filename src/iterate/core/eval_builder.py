"""The Eval Builder: the agent that decides, before the first try, how every try of a run is
judged. It says what the labels stand for, which of two mistakes costs the owner more, which
groups of rows are watched and what to call them. Code measures what it names, makes the main
score out of the worse mistake and refuses what cannot be right."""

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
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from iterate.core import eval_words, groups, profile, weak_spots
from iterate.core.evals import MOST_GROUPS, Group, Meaning, Notes, by_agent, with_mistake
from iterate.core.groups import Rule, RuleError, Test
from iterate.core.prompt_runtime import _TURNED_DOWN, _said
from iterate.core.weak_spots import FEWEST, LARGEST, SMALLEST
from iterate.llm.ollama_client import unreadable_tool_call
from iterate.prompts import PROMPTS
from iterate.schemas.llm import ChatResponse, Message, ToolCall, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    import pandas as pd

    from iterate.core.evals import By, Evals, Look, Mistake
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
# The letters of a whole talk, of a tool's answer, of a column's line and of a step.
TALK, ANSWER, LINE, STEP = 40_000, 3_000, 400, 90
COLUMNS = 40
# The weak groups on the list, each with its worst part behind it.
LISTED = 7
MOST_LABELS = 6
# Two groups that share this part of their rows are one and the same.
SAME = 0.7
# The part of the mistakes in code's own groups that the agent's have to hold.
COVER = 0.9

# A label that does not speak for itself, unlike `clay` or `malignant`.
_CODE = re.compile(r"-?\d+(\.\d+)?|yes|no|true|false|.{1,2}", re.I)
_LETTERS = "ABCDEF"
_KEY = re.compile(
    r"\b(?:sk|pk|rk|gsk|xai|hf)[-_][-\w*]{6,}|\bAIza[-\w]{8,}|\bbearer\s+\S+"
    r"|\b(?=\w*\d)(?=\w*[a-z])\w{24,}\b",
    re.I,
)
# What a rule is refused with that names a value its column does not hold.
_NO_VALUE = re.compile(r"(?P<column>.+?) has no value (?P<value>.+); it has .*", re.S)
_ONE_ROW = re.compile(r"(?im)^\W*one row is[^\w\n]*(.+)$")
_USE = re.compile(r"(?im)^\W*they use it to[^\w\n]*(.+)$")
_WORSE = re.compile(r"(?im)^\W*worse mistake[ \t]*:(.+)$")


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


def can_ask(look: Look) -> bool:
    """Whether there is something for the agent to decide. Where there is not, code's evals
    stand."""
    if look.free_text or look.first is None:
        return False
    return look.numbers or bool(look.judged)


class EvalBuilder:
    """Three jobs, each with limits of its own: write the evals, weigh the two mistakes again,
    read words typed at the pause. A job ends with an answer or with ``Stopped``."""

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

    def write(self, look: Look, code: Evals, told: Notes | None = None) -> Evals:
        """The evals of a run, on top of what ``code`` writes. ``told``: what the owner of the
        data said earlier. It stands."""
        told = told or Notes()
        with self._job():
            table = _Table(look)
            typed = told.use if told.use_by == "you" else ""
            means = self._meanings(table, tuple(m for m in told.means if m.by == "you"))
            own = [spot for group in code.groups if (spot := look.spot(group.on)) is not None]
            listed = table.weak_groups(own)
            tools = _tools(table, self._python)
            talk, seen = self._look(table, listed, tools)
            mistake: Mistake = ""
            why = use = ""
            if look.pair is not None and code.main_by != "command":
                mistake, why, use = self._weigh(table, look.pair, means, typed)
            picks = _with_codes(self._pick(table, listed, talk, tools), own, table)
            names = self._names(table, [spot for spot, _ in picks])
            watched = [
                Group(str(spot.rule), spot.label, spot.words, names.get(number, ""), by)
                for number, (spot, by) in enumerate(picks, 1)
            ]
            notes = Notes(
                self._client.model, typed or use, "you" if typed else "agent", means, tuple(seen)
            )
            return by_agent(code, look, watched, notes, mistake=mistake, why=why)

    def decide(self, evals: Evals, look: Look, use: str = "") -> Evals:
        """The evals with the worse mistake weighed again, after the owner said what a label
        stands for or, in ``use``, what the answers are for. Only for two labels."""
        notes = evals.notes or Notes()
        typed = use or (notes.use if notes.use_by == "you" else "")
        with self._job():
            assert look.pair is not None
            mistake, why, guess = self._weigh(_Table(look), look.pair, notes.means, typed)
            now = with_mistake(evals, look, mistake, why, "agent")
        notes = replace(notes, use=typed or guess, use_by="you" if typed else "agent")
        return replace(now, notes=notes)

    def read(self, typed: str, evals: Evals, look: Look) -> eval_words.Reading:
        """What words typed at the pause come to."""
        with self._job():
            return eval_words.read(
                typed,
                evals,
                look,
                columns=_Table(look).columns,
                ask=lambda messages, most: self._text([*messages], most),
            )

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
        """One reply of the model. Where the provider could not read its tool call the model is
        told so in ``talk`` and asked again, once in a job. ``held_with``: the tools of a talk
        that has calls in it, sent where the provider takes no such talk without them."""
        told = _WORDS["malformed" if tools else "no_tool_now"]
        while True:
            try:
                return self._reply(talk, most, tools)
            except Stopped:
                raise
            except Exception as exc:
                log.debug("eval builder: a call failed", exc_info=True)
                if _could_not_be_read(exc):
                    if self._malformed:
                        twice = f"{self._client.model} wrote two tool calls that could not be read"
                        raise Stopped(twice) from exc
                    self._malformed = True
                    talk.append(Message(role="user", content=told))
                elif held_with and "tool" in _said(exc).lower():
                    tools, held_with = held_with, ()
                else:
                    raise Stopped(_reason(exc)) from exc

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
            raise failed[0]
        return came[0]

    # ─── What the labels stand for ─────────────────────────────────────────

    def _meanings(self, table: _Table, theirs: tuple[Meaning, ...]) -> tuple[Meaning, ...]:
        """What each label that is a mere code stands for, with no words where it cannot tell.
        What the owner said of one stands."""
        ask, target = _WORDS["meanings"], table.target
        known = {m.label for m in theirs}
        labels = [x for x in table.look.pair or table.look.judged if _CODE.fullmatch(x)]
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
        said = _owner_says(target, "", theirs)
        user = ask["user"].format(seen=table.seen, said=said, target=target, values=values)
        talk = _talk(_WORDS["names"]["system"], user)
        found: dict[str, str] = {}
        for asking in range(2):
            text = self._text(talk, 60 * len(codes))
            refused = []
            for letter, words in _lettered(text):
                label = by_letter.get(letter)
                if label is None or label in found:
                    continue
                again = rf"^\W*{re.escape(target)}\s*=+\s*{_spelled(label)}\s*[:,]\s*"
                words = _clean(re.sub(again, "", words, flags=re.I))
                if _says_nothing(words, target, label) or table.borrowed(words):
                    refused.append(words)
                else:
                    found[label] = words
            if len(found) == len(codes) or asking:
                break
            borrowed = any(map(table.borrowed, refused))
            why = ask["again"].format(
                lines="; ".join(filter(None, refused)) or ask["line_missing"],
                why=ask["borrowed" if borrowed else "says_nothing"],
                facts="" if borrowed else table.facts(),
                target=target,
            )
            talk += _back(text, why)
        self._say(_step("read what ", f"{target} = {' and '.join(codes)}", " may stand for"))
        return (*theirs, *(Meaning(label, found.get(label, "")) for label in codes))

    # ─── The look, with tools ──────────────────────────────────────────────

    def _look(
        self, table: _Table, listed: list[Spot], tools: Sequence[ToolSpec]
    ) -> tuple[list[Message], list[str]]:
        """The talk of the look, and a line for each idea it tested."""
        ask = _WORDS["look"]
        user = ask["user"].format(seen=table.seen, groups=table.said_of(listed) or ask["no_groups"])
        talk = _talk(ask["system"].format(calls=CALLS), user)
        # Each call it made, and whether it was refused.
        made: dict[str, bool] = {}
        repeats, seen = 0, list[str]()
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
                told = table.right_shape(call.name) if made[key] else _WORDS["done_already"]
            else:
                try:
                    told, made[key] = self._answer(call, table, listed, seen, tools), False
                except _No as no:
                    told, made[key] = str(no), True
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
        seen: list[str],
        tools: Sequence[ToolSpec],
    ) -> str:
        """What a tool answers. ``seen`` gets a line for each group that was measured."""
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
        if number := next((n for n, spot in enumerate(listed, 1) if spot.rule == rule), 0):
            return str(say["on_the_list"].format(number=number))
        label = table.label(given.get("label", ""))
        out, spots = [], []
        for each in table.labels[:MOST_LABELS] if label is None else [label]:
            spot = table.look.spot((str(rule), each))
            out.append(say["no_rows"] if spot is None else table.measured(spot))
            if spot is not None:
                spots.append(spot)
                seen.append(f"{table.rule(rule)}: {out[-1]}")
        if spots:
            worst = max(spots, key=lambda spot: spot.here - spot.elsewhere)
            self._say(_step("tested ", worst.words, f": {table.counts(worst)}"))
        return "\n".join(out)

    # ─── The one question ──────────────────────────────────────────────────

    def _weigh(
        self, table: _Table, pair: tuple[str, str], means: Sequence[Meaning], typed: str
    ) -> tuple[Mistake, str, str]:
        """The mistake that costs the owner more, why, and what they do with the answers.
        ``typed``: the owner's own line on that."""
        ask, target, (rarer, other) = _WORDS["question"], table.target, pair
        words = {m.label: m.words for m in means}
        stands = {x: words.get(x) or f"{target} = {x}" for x in pair}
        # The false alarm stands first: a small model mixes up the two less often then.
        sides: list[tuple[Mistake, str, str]] = [
            ("false alarm", other, rarer),
            ("missed", rarer, other),
        ]
        names = {what: ask["mistake"].format(true=true, said=said) for what, true, said in sides}
        first, second = names.values()
        first_is, second_is = (
            ask["mistake_is"].format(true=stands[true], said=stands[said])
            for _, true, said in sides
        )
        whose = "their_words" if typed else "a_guess"
        user = ask["user"].format(
            seen=table.seen,
            said=_owner_says(target, typed, means),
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
        return mistake or "neither", why, use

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
        self._say(f"picked {len(best)} group{'s' * (len(best) != 1)}")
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
            some = "them" if len(names) == len(spots) else f"{len(names)} of {len(spots)}"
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
            lines = re.sub(r"\s+(?=\d+\s*:\s)", "\n", text)
            if (found := _ONE_ROW.search(lines)) is not None:
                row = row or _clean(found[1])
            refused = []
            for number, name in _numbered(lines):
                if number in names or not 1 <= number <= len(spots):
                    continue
                why = _not_a_name(name, spots[number - 1].rule, table, names.values(), row)
                if why:
                    refused.append(ask["refused"].format(number=number, name=name, why=why))
                else:
                    names[number] = name
            if len(names) == len(spots) or not refused:
                return
            talk += _back(text, ask["again"].format(lines="\n".join(refused)))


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
        x = look.dataset.train_features
        self.frame = (x if look.first is None else x.iloc[look.first.rows]).reset_index(drop=True)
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
        return np.asarray(self.first.truth == label, dtype=bool)

    # ─── The data and its columns, in words ────────────────────────────────

    @cached_property
    def seen(self) -> str:
        words = {"data": self._data(), "target": self.target, "columns": self.columns}
        return str(_WORDS["seen"].format(**words))

    def _data(self) -> str:
        look = self.look
        if look.study is None:
            return str(_WORDS["data_unstudied"].format(rows=f"{look.dataset.n_train:,}"))
        line = profile.lines(look.study)[0]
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
        return "\n".join(_short(f"{column}: {self._told(column)}", LINE) for column in self.shown)

    def _told(self, column: str) -> str:
        say, cells = _WORDS["columns"], self.frame[column]
        if is_numeric_dtype(cells) and cells.nunique() > 6:
            return _mostly(cells)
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
        return " or ".join(ways)

    def _test(self, test: Test, words: Callable[[Test], str]) -> str:
        rare = {value for value in test.values if not self.tells(test, value)}
        many = len(test.values)
        if not rare:
            return words(test)
        if many > 1 and {*test.values} == {*groups.by_count(self.frame[test.column])[:many]}:
            which = "most_common" if test.op == "in" else "not_most_common"
            return f"{_named(test)} {_WORDS[which].format(many=many)}"
        told = dict.fromkeys(_WORDS["rare_value"] if v in rare else str(v) for v in test.values)
        return words(replace(test, values=tuple(told)))

    def tells(self, test: Test, value: str | float) -> bool:
        """Whether a value of a rule is a number or a text that many rows share."""
        if isinstance(value, float):
            return True
        op = test.op if test.op in ("contains", "has word") else "=="
        return bool(replace(test, op=op, values=(value,)).mask(self.frame).sum() >= self.least)

    # ─── What it wrote ─────────────────────────────────────────────────────

    def label(self, said: str) -> str | None:
        """The label a text names, None where it is none a group can have."""
        if self.look.numbers:
            return ""
        for text in (_bare(said), _bare(said.rpartition("=")[2])):
            near = [x for x in self.labels if re.fullmatch(_spelled(x), text, re.I)]
            if near:
                return text if text in near else near[0]
        return None

    def column(self, said: str) -> str:
        every = [*map(str, self.frame.columns)]
        near = [column for column in every if column.lower() == _bare(said).lower()]
        if not near:
            raise _No(_WORDS["answers"]["no_column"].format(columns=", ".join(self.shown)))
        return _bare(said) if _bare(said) in near else near[0]

    def read(self, said: str) -> Rule:
        """The rule a text spells. Its refusal names no value that few rows share."""
        try:
            return groups.read(said, self.look.dataset.train_features)
        except RuleError as exc:
            why, say = str(exc), _WORDS["answers"]
            found = _NO_VALUE.fullmatch(why)
            if found is not None and found["column"] in self.frame:
                shared = ", ".join(self._shared(found["column"])[:8])
                form = say["no_value" if shared else "no_such_value"]
                why = form.format(column=found["column"], value=found["value"], values=shared)
            raise _No(why) from None

    def right_shape(self, name: str) -> str:
        """What a call that works looks like, in this table's own names."""
        numbers, texts = list[Test](), list[Test]()
        for column in self.shown:
            cells, shared = self.frame[column], self._shared(column)
            if is_numeric_dtype(cells) and cells.nunique() > 6:
                numbers.append(Test(column, ">", (_rounded(_at(cells, [0.5]))[0],)))
            elif shared and not is_numeric_dtype(cells):
                texts.append(Test(column, "==", (shared[0],)))
        tests = [*numbers[:1], *texts[:1]] or [Test(self.shown[0], "is not empty")]
        rule = " and ".join(map(str, tests))
        fields = {
            "look_at_column": {"column": self.shown[0]},
            "run_cell": {"code": "train.head()"},
        }.get(name, {"rule": rule})
        tool = name if "rule" not in fields else "test_group"
        return str(_WORDS["refused_already"].format(tool=tool, fields=json.dumps(fields)))

    # ─── The numbers ───────────────────────────────────────────────────────

    @cached_property
    def is_weak(self) -> Callable[[Spot], bool]:
        return weak_spots.weak_test(self.look.dataset, self.first)

    def verdict(self, spot: Spot) -> str:
        """Which of the ``verdicts`` a group gets that the model named."""
        everyone = int(self.its(spot.label).sum())
        if spot.here < spot.elsewhere:
            return "better"
        if spot.holdout < FEWEST or spot.records < max(FEWEST, SMALLEST * everyone):
            return "too_few"
        if spot.records > LARGEST * everyone:
            return "too_big"
        return "weak" if self.is_weak(spot) else "unclear"

    def measured(self, spot: Spot) -> str:
        """What a test of a group is answered with."""
        numbers, say = self.look.numbers, _WORDS["answers"]
        figure = _off if numbers else _of_100
        return str(
            say["measured_of_a_number" if numbers else "measured"].format(
                records=spot.records,
                target=self.target,
                label=spot.label,
                here=figure(spot.here),
                elsewhere=figure(spot.elsewhere),
                verdict=say["verdicts"][self.verdict(spot)],
            )
        )

    def counts(self, spot: Spot) -> str:
        """How often the base is wrong in a group, for the person who waits."""
        if self.look.numbers:
            return f"off by {_off(spot.here)}, elsewhere {_off(spot.elsewhere)}"
        return f"wrong on {_of_100(spot.here)} of 100, elsewhere {_of_100(spot.elsewhere)}"

    def weak_groups(self, own: list[Spot]) -> list[Spot]:
        """The weak groups it can pick by number: code's ``own``, then the others with the most
        mistakes, each with its worst part behind it. They stand by label."""
        others = sorted((s for s in self.look.spots if s not in own), key=_too_many, reverse=True)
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
        rows = [(words, there & its) for words, there in self._parts(column, its)]
        rows = sorted((x for x in rows if x[1].any()), key=lambda x: -int(x[1].sum()))[:12]
        out = [
            say["part_of_a_number" if numbers else "part"].format(
                part=words, rows=int(there.sum()), missed=figure(self.missed[there].mean())
            )
            for words, there in rows
        ]
        if not rows:
            out = [f"{column}: {self._told(column)}"]
        if not numbers:
            overall = _of_100(self.missed[its].mean())
            out.insert(0, say["label"].format(target=self.target, label=label, missed=overall))
        return "\n".join(out)

    def _parts(self, column: str, its: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
        """The parts of a column in words, and their rows: fifths of a number between rounded
        ends, else each value that many rows share."""
        cells = self.frame[column]
        if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells[its].nunique() > 8:
            cuts = _rounded(_at(cells[its], [0.01, 0.2, 0.4, 0.6, 0.8, 0.99]))[1:-1]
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
        for column in map(str, self.frame.columns):
            cells = self.frame[column]
            if is_numeric_dtype(cells) and not is_bool_dtype(cells) and cells.nunique() > 2:
                numbers = cells.astype(float)
                ours, theirs = numbers[its].dropna(), numbers[~its].dropna()
                spread = float(numbers.std())
                if ours.empty or theirs.empty or not spread > 0 or ours.median() == theirs.median():
                    continue
                here, there = map(_figure, _rounded([ours.median(), theirs.median()]))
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
    low, middle, high = map(_figure, _rounded(_at(cells, [0.01, 0.5, 0.99])))
    return str(_WORDS["columns"]["number"].format(low=low, middle=middle, high=high))


def _at(cells: pd.Series, parts: Sequence[float]) -> list[float]:
    numbers = cells.dropna().astype(float)
    return [float(x) for x in np.quantile(numbers[np.isfinite(numbers)], parts)]


def _rounded(numbers: Sequence[float]) -> list[float]:
    """The numbers in two digits, or in as many as keep them apart: 2008 to 2018, not 2000 to
    2000."""
    spread = max(numbers) - min(numbers)
    out = []
    for number in numbers:
        size = min((x for x in (abs(number), spread) if x > 0), default=1.0)
        out.append(round(number, 1 - math.floor(math.log10(size))))
    return out


def _figure(number: float) -> str:
    return f"{number:.10g}"


def _off(size: float) -> str:
    """How far off the base is, in the target's own unit."""
    return f"{size:,.0f}" if size >= 10 else f"{size:.2g}"


def _of_100(share: float) -> str:
    return f"{100 * share:.0f}"


def _short(text: str, room: int) -> str:
    return text if len(text) <= room else f"{text[: room - 3].rstrip()}..."


def _step(head: str, words: str, tail: str = "") -> str:
    """A step in one line of the screen. Where that is too long the words give way."""
    return f"{head}{_short(words, STEP - len(head) - len(tail))}{tail}"


def _reason(exc: BaseException) -> str:
    """An error in a line of the screen, with no key in it and no query of an address."""
    first = next(iter(str(exc).strip().splitlines()), "")
    line = re.sub(r"(?<=://)[^\s/@]+@", "", f"{type(exc).__name__}: {first}")
    line = re.sub(r"(://[^\s?'\"]+)\?[^\s'\"]*", r"\1", line)
    return _short(_KEY.sub("...", line).rstrip(": "), 120)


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
    """The talk with its oldest tool answers left out where it is too long. The two newest
    always stay."""
    old, out = _WORDS["old_answer"], [*talk]
    over = -TALK
    for message in talk:
        wrote = [str(value) for call in message.tool_calls for value in call.arguments.values()]
        over += sum(map(len, [message.content or "", *wrote]))
    for at in [n for n, message in enumerate(talk) if message.role == "tool"][:-2]:
        saved = len(talk[at].content or "") - len(old)
        if over > 0 and saved > 0:
            out[at], over = talk[at].model_copy(update={"content": old}), over - saved
    return out


def _owner_says(target: str, typed: str, means: Iterable[Meaning]) -> str:
    """What the owner of the data typed, a line each, for a question that goes by it."""
    lines = [typed] if typed else []
    for meaning in means:
        if meaning.by == "you":
            words = {"target": target, "label": meaning.label, "words": meaning.words}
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
        return call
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
        return str(next(iter(value), "")) if between is None else between.join(map(str, value))
    return "" if value is None else str(value)


# ─── Its answers, read ─────────────────────────────────────────────────────


def _bare(said: str) -> str:
    """A name without the quotes around it."""
    return said.strip().strip("\"'`").strip()


def _spelled(words: str) -> str:
    """A pattern of words with labels in them. 1.0 is written as 1 too, and the other way."""
    return re.sub(r"(?<!\.)\b(\d+)(?:\\\.0)?\b", r"\1(?:\\.0)?", re.escape(words))


def _clean(said: str) -> str:
    """Words of the model as a screen shows them: no marks around them, and a small first
    letter unless the word is all capitals."""
    said = said.strip(' \t*`"').rstrip(' .:*`"')
    return said if said[1:2].isupper() else said[:1].lower() + said[1:]


def _lettered(text: str) -> list[tuple[str, str]]:
    """The lines of a reply that start with a letter. Two can stand on one line."""
    apart = re.sub(r"\s+(?=[A-F]\s*:\s)", "\n", text)
    return re.findall(r"(?m)^\W*([A-F])[ \t]*[.:)](.+)$", apart)


def _numbered(text: str) -> list[tuple[int, str]]:
    """The lines of a reply that start with a number."""
    lines = re.findall(r"(?m)^[\s*]*(\d{1,3})[ \t*]*[.:)](.+)$", text)
    return [(int(number), _clean(name)) for number, name in lines]


def _weighed(text: str, names: Mapping[Mistake, str]) -> tuple[Mistake, str, str]:
    """The worse mistake, why, and what the answers are used for, each "" where the reply does
    not say. A line that only gives the form back says nothing."""
    ask, why = _WORDS["question"], ""
    mistake: Mistake = ""
    if (line := _WORSE.search(text)) is not None:
        for what, name in [*names.items(), ("neither", "neither")]:
            end = rf"\W*{_spelled(name)}(?!\w)\W*(?:because\s+)?(.*)$"
            found = re.match(end, line[1], re.I)
            if found is not None and not found[1].startswith("OR "):
                mistake, why = what, "" if found[1].startswith("WHY") else _clean(found[1])
    line = _USE.search(text)
    use = "" if line is None else re.sub(r"^to\s+", "", _clean(line[1]), flags=re.I)
    if any(ask[form].lower() in use.lower() for form in ("use_by_a_guess", "use_by_their_words")):
        use = ""
    return mistake, why, use


def _watched(text: str, table: _Table, listed: list[Spot]) -> tuple[list[Spot], list[str]]:
    """The groups a reply names, and why it has to be written again: nothing where the rest of
    it stands without the lines that cannot be used."""
    ask, target = _WORDS["groups"], table.target
    # Lines a model adds that say nothing of a group, and its word that there is none.
    others = rf"main\s*:|none\b|(?:{re.escape(target)}\s*=\s*)?\S+ means\b"
    kept: list[Spot] = []
    dropped, why = list[str](), list[str]()
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)", "", line).strip(" \t`*")
        found = re.fullmatch(r"watch\s*:?\s*(.+)", line, re.I)
        if found is None:
            if line and not re.match(others, line, re.I):
                why.append(ask["refused"].format(line=line[:80], why=ask["no_line"]))
            continue
        try:
            spot = _group_named(found[1].strip().rstrip("."), table, listed)
            if any(table.same(one, spot) for one in kept):
                raise _No(ask["near_copy"])
            kept.append(spot)
        except _No as no:
            dropped.append(ask["refused"].format(line=line, why=no))
    named = {spot.label for spot in kept}
    others_left = [x for x in dict.fromkeys(spot.label for spot in listed) if x not in named]
    for label in others_left[: max(0, MOST_GROUPS - len(named))]:
        why.append(ask["label_left_out"].format(target=target, label=label))
    if len(kept) > MOST_GROUPS:
        kept = _of_each_label(kept)
        dropped.append(ask["too_many"].format(most=MOST_GROUPS))
    if listed and not kept:
        why.append(ask["none_left"])
    return kept, [*why, *dropped] if why else []


def _group_named(who: str, table: _Table, listed: list[Spot]) -> Spot:
    """The group of a watch line: one of the list, or a weak one by a rule of its own."""
    ask, target, numbers = _WORDS["groups"], table.target, table.look.numbers
    if (found := re.fullmatch(r"group (\d{1,9})(?:\s*[:(-].*)?", who, re.I)) is not None:
        number = int(found[1])
        if not 1 <= number <= len(listed):
            raise _No(ask["no_group"].format(number=number))
        return listed[number - 1]
    form = rf"(?:rows with )?{re.escape(target)}\s*=+\s*[\"']?(.+?)[\"']?\s+(?:where|and)\s+(.+)"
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
        raise _No(table.measured(spot).partition("; ")[2])
    return spot


def _breadth(spots: list[Spot]) -> tuple[int, int]:
    return len({spot.label for spot in spots}), len(spots)


def _of_each_label(spots: list[Spot]) -> list[Spot]:
    """As many as are watched: one of each label before a second of any, in their order."""
    seen, turn = Counter[str](), []
    for at, spot in enumerate(spots):
        seen[spot.label] += 1
        turn.append((seen[spot.label], at))
    return [spots[at] for at in sorted(at for _, at in sorted(turn)[:MOST_GROUPS])]


def _too_many(spot: Spot) -> float:
    """The mistakes the base makes in a group over those it makes on as many rows elsewhere."""
    return spot.records * (spot.here - spot.elsewhere)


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
    return sorted(kept, key=lambda one: (table.place(one[0]), -_too_many(one[0])))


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
    " marked labeled labelled as equal equals to in for an one ones not class group status type"
    " code coded recorded given set flagged number listed it its"
)
_ANYONE = re.compile(r"loan|custo|perso|peopl|patie|phone|item|recor|case|entr")
_JOINING = _each("a an the of in is are with and or where that whose for to by")
_LIMIT = re.compile(
    r"\b(threshold|cut-?off|ceiling|limit|bound|stated|listed|given|certain|specified)\b", re.I
)
_YES_OR_NO = ("yes", "no", "true", "false")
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


def _says_nothing(words: str, target: str, label: str) -> bool:
    """Whether a meaning only says the column and the value again, as "loans with status 1"."""

    def stems(text: str) -> set[str]:
        return {_stem(word) for word in re.findall(r"[^\W_]+", text.lower())}

    number = re.fullmatch(r"-?(\d+)(?:\.0)?", label)
    said = stems(re.sub(r"(?<=\d)\.0\b", "", words))
    if number is None or not stems(number[1]) <= said:
        return not words
    left = said - stems(target) - stems(number[1]) - {_stem(word) for word in _FILLERS}
    return all(_ANYONE.match(word) for word in left)


def _not_a_name(name: str, rule: Rule, table: _Table, taken: Iterable[str], row: str) -> str:
    """Why a name does not fit its rule, "" where it does. ``row``: what the model said one row
    of the table is."""
    say, tests = _WORDS["names"], [test for way in rule.ways for test in way]
    low, text = name.lower(), str(rule)

    def words(said: str) -> set[str]:
        return {_stem(word) for word in re.findall(r"[^\W_][\w.]*", _spaced(said))} - _JOINING

    told = " ".join(map(_in_words, tests))
    if not words(name) - words(told) - words(text):
        start = say["start_with"].format(row=row) if row else say["start"]
        return str(say["the_rule_again"].format(start=start))
    if raw := re.search(r"\w*_\w*", name):
        return str(say["a_column_name"].format(word=raw[0]))

    mine = {test.column for test in tests}
    inside = _stems(text).union(*map(_stems, mine))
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

    if why := _names_some(low, tests, table):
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
    other words."""

    def words(text: str) -> set[str]:
        return {_stem(word) for word in re.findall(r"[^\W_]+", text.lower())}

    singular = re.sub(r"men\b", "man", re.sub(r"ives\b", "ife", name))
    for test in tests:
        values = [_figure(v) if isinstance(v, float) else v for v in test.values]
        if test.op != "in" or len(values) > 6 or any(v.lower() in _YES_OR_NO for v in values):
            continue
        named = [v for v in values if words(v) and words(v) <= words(singular)]
        if named and len(named) < len(values):
            others = [
                repr(text if table.tells(test, value) else _WORDS["rare_value"])
                for text, value in zip(values, [*test.values], strict=True)
                if text not in named
            ]
            form = _WORDS["names"]["some_values"]
            return str(form.format(value=repr(named[0]), others=", ".join(others)))
    return ""
