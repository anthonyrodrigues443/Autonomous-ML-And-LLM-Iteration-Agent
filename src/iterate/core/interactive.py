"""Interactive run control: the seam between a human at the terminal and the loop.

One ``RunController`` is fed by a listener thread and drained by the loop at safe
boundaries. The controller never touches the console, an LLM or Memory; the
listener thread only parses control words and enqueues text, and everything heavy
runs on the MAIN thread inside ``checkpoint``. A message takes effect only at a
boundary, so the instant ack is timing-only.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Protocol

log = logging.getLogger(__name__)

# An interpreter takes the drained batch of user lines plus whether a coding
# session is live right now, and distributes each line (session note, brief
# note, standing rule, or an answered question via ``reply``). Bound by the
# supervised loop at run start; absent before that.
Interpreter = Callable[[list[str], bool], None]

_RULES_LIMIT = 3  # standing rules shown to the supervisor — lean context, dead-ends style
_NOTE_CHARS = 200  # cap on one steer note; what is stored is exactly what the model sees
_RULE_CHARS = 90  # cap on one standing rule (dead-ends style) — stored = stamped = shown
_WAIT_SLICE = 1.0  # a wait re-checks this often even when no typed line pokes it
_MOVE_SECONDS = 10.0  # the longest a stop waits for a typed line to finish what it moves


class _Keepalive(Protocol):
    def keepalive(self) -> None: ...


def too_late(line: str) -> str:
    """What is said of a line the run ended before."""
    return f"the run is over, so this came too late: {line}"


_ENDS = "stopping — the run ends with its best so far"


def _clip(text: str, limit: int = _NOTE_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0]


class RunController:
    """Shared state between the stdin listener and the supervised loop.

    Thread contract: ``submit_line`` (and nothing else) may be called from the
    listener thread; every other method runs on the main thread at a boundary.
    """

    def __init__(
        self,
        *,
        reply: Callable[[str], None] | None = None,
        keepalive_interval: float = 240.0,
    ) -> None:
        self._reply_fn = reply
        self._keepalive_interval = keepalive_interval
        # A simple queue, for a Ctrl-C handler may empty it in the middle of any step.
        self._lines: queue.SimpleQueue[str] = queue.SimpleQueue()
        # The lines the loop reads now. Its reader takes each out once it is answered.
        self._in_hand: list[str] = []
        # The run's end is written from what stands now, so no typed line counts any more.
        self.over = False
        # What was said as it ended, for a full screen, which closes over it.
        self.last_words: list[str] = []
        self._moving = threading.RLock()
        self._midway = False
        self._presses: list[Callable[[], None]] = []
        self._running = threading.Event()  # set = running; cleared = pause requested
        self._running.set()
        self._poke = threading.Event()
        # Set when the stdin listener ends (EOF, or the run was backgrounded): nobody can
        # answer a question any more, so a wait must not start or go on.
        self._input_closed = False  # set by every typed line and stop; a wait re-checks
        self._lock = threading.Lock()
        self._abort = False
        # True while the loop waits between experiments for a budget, or sits paused there: no
        # cell is in flight, so a typed stop winds the run down instead of quitting at once.
        self._waiting = False
        self._parked = False
        self._session_notes: list[str] = []  # for the LIVE coding session
        self._brief_notes: list[str] = []  # for the next supervisor planning turn
        self._rules: list[str] = []  # standing, every future planning turn
        self.paused_seconds_total = 0.0  # the run-level deadline subtracts this
        self.status = "starting"  # one short phrase the ack quotes
        self.interpreter: Interpreter | None = None
        # Structured UI events (brief issued / cell executed / score recorded) —
        # presentation only. The TUI subscribes; plain mode leaves it None.
        self.on_event: Callable[[str, dict[str, object]], None] | None = None
        # The RUNNING session's cell transcript (the coder shares its live list
        # for the session's duration) — Q&A about "the work on screen" needs it,
        # because an in-flight experiment is not in Memory yet.
        self.live_cells: Sequence[object] | None = None
        # Hard-quit hook: bound by the CLI/TUI. When set, a typed stop means
        # "terminate NOW, keep what is on disk" (notebooks + memory persist
        # incrementally, so nothing already earned is lost). When absent (tests,
        # or no front end bound yet), stop degrades to the graceful wind-down.
        self.on_stop_now: Callable[[], None] | None = None
        # Set by a front end that handed back the snapshot on a hard quit, where the
        # loop's thread may still be inside a cell.
        self.quit_now = False
        # Bound by the loop on an IMAGE run only: reads a typed ask before the clip
        # below shortens it, and returns (the mark to store in front of the note, one
        # line for the user). A clipped layer stack still parses, as a smaller
        # network, so what the harness read has to travel with the note.
        self.note_reader: Callable[[str], tuple[str, str]] | None = None
        # Live run snapshot, bound by the loop: returns a RunResult built from
        # whatever has FINISHED so far, callable at any instant — the hard quit
        # uses it to print the summary table even while a cell is mid-flight.
        self.snapshot: Callable[[], object] | None = None

    # ── listener side (the only cross-thread entry point) ────────────────────

    def submit_line(self, line: str) -> None:
        """Accept one typed line. Control words act immediately; anything else
        queues for the next boundary with a timing-only ack. Every line, whatever it
        does, wakes a wait so it re-checks at once."""
        try:
            self._submit(line)
        finally:
            self._poke.set()

    def _submit(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        word = text.lower().rstrip(" .!?")  # "stop." means stop
        if word.startswith("/"):
            # Slash form: explicitly a command, never chat. An unknown one is
            # rejected here rather than delivered to the agent as guidance.
            command = word[1:].strip()
            if command in ("pause", "resume", "stop"):
                word = command
            else:
                self.reply(f"unknown command: {text} — commands are /pause, /resume, /stop")
                return
        if self.over and word != "stop":
            self.say_last(too_late(text))
            return
        if word == "pause":
            if self.abort_requested:
                self.reply("already stopping — the run is winding down")
                return
            self._running.clear()
            self.reply("pausing — the loop parks once the current step finishes")
        elif word == "resume":
            if self.abort_requested:
                self.reply("stop was already requested — the run is winding down")
                return
            self._running.set()
            if self._waiting:
                self.reply(f"the run is {self.status}: type what it asked for, or stop")
                return
            self.reply("resuming")
        elif word == "stop":
            with self._lock:
                self._abort = True
            idle = self._waiting or self._parked
            self._running.set()  # a paused loop must wake to see the abort
            if idle:
                # Nothing is running, so the run ends the way a finished one does,
                # its record written, with no re-score sent.
                self.quit_now = True
                self.reply(_ENDS)
            elif self.on_stop_now is not None:
                self.reply(
                    _ENDS
                    if self.over
                    else "stopped — quitting now; everything already saved is kept"
                )
                with contextlib.suppress(Exception):
                    self.on_stop_now()
            else:
                self.reply("stopping — winding down at the next safe point; finished work is kept")
        else:
            self._lines.put(text)
            self.reply(f"queued ({self.status}) — delivering at the next safe point")

    def request_graceful_stop(self) -> None:
        """Wind the run down at the next safe point (single Ctrl-C's polite
        form): the in-flight session still banks its floor and Memory gets
        finalized. A typed stop is the HARD form (see ``on_stop_now``)."""
        with self._lock:
            self._abort = True
        self._running.set()
        self._poke.set()
        self.reply(
            "stopping gracefully — winding down at the next safe point "
            "(Ctrl-C again, or /stop, quits immediately)"
        )

    def reply(self, text: str) -> None:
        """Show ``text`` to the user; a broken console must never kill the run."""
        if self._reply_fn is not None:
            with contextlib.suppress(Exception):
                self._reply_fn(text)

    def bind_reply(self, fn: Callable[[str], None] | None) -> None:
        """Attach (or detach) the user-facing output channel — the plain path's
        console printer or the TUI's log pane."""
        self._reply_fn = fn

    def emit(self, kind: str, **payload: object) -> None:
        """Publish one structured UI event. Free when nobody subscribes; a
        broken renderer must never kill the run."""
        if self.on_event is not None:
            with contextlib.suppress(Exception):
                self.on_event(kind, payload)

    # ── loop/coder side (main thread only) ────────────────────────────────────

    @property
    def abort_requested(self) -> bool:
        with self._lock:
            return self._abort

    @property
    def rules(self) -> tuple[str, ...]:
        return tuple(self._rules)

    def add_session_note(self, text: str, *, whole: bool = False) -> None:
        """``whole``: not cut, for a line of the harness's own."""
        self._session_notes.append(text if whole else _clip(text))

    def add_brief_note(self, text: str) -> None:
        mark, said = self._read_note(text)
        # The reader's own mark is the only part of a note the lever ladder reads, so a
        # typed one is defanged: what the user wrote is words, never a verdict.
        note = _clip(text.replace("[ask:", "(ask:"))
        self._brief_notes.append(f"{mark} {note}" if mark else note)
        if said:
            self.reply(said)

    def requeue_brief_note(self, note: str) -> None:
        """Put a drained note back exactly as it was stored. It has been read once
        already; reading it again would print the reply twice and stack a second mark
        in front of it, eating the user's own words off the clipped end."""
        self._brief_notes.append(note)

    def _read_note(self, text: str) -> tuple[str, str]:
        if self.note_reader is None:
            return "", ""
        try:
            return self.note_reader(text)
        except Exception:  # reading a steer degrades, it never crashes the run
            log.warning("interactive: note_reader failed; storing the note as typed", exc_info=True)
            return "", ""

    def add_rule(self, text: str) -> None:
        clipped = _clip(text, _RULE_CHARS)
        self._rules.append(clipped)
        if len(clipped) < len(text.strip()):
            self.reply(f"rule stored shortened to fit the lean cap: {clipped!r}")
        if len(self._rules) > _RULES_LIMIT:  # lean context: oldest rule gives way
            dropped = self._rules.pop(0)
            self.reply(f"rule list is full ({_RULES_LIMIT}); dropped the oldest: {dropped!r}")

    def take_session_notes(self) -> list[str]:
        notes, self._session_notes = self._session_notes, []
        return notes

    def take_brief_notes(self) -> list[str]:
        notes, self._brief_notes = self._brief_notes, []
        return notes

    def take_lines(self, onto: list[str] | None = None) -> list[str]:
        """What was typed since the last safe point and nobody has read, behind the lines
        ``onto``, which are being read. Their reader takes each out once it is answered."""
        lines: list[str] = [] if onto is None else onto
        with contextlib.suppress(queue.Empty):
            while True:
                lines.append(self._lines.get_nowait())
        self._in_hand = lines
        return lines

    def unread(self) -> list[str]:
        """Every typed line with no answer yet, those first whose reading was cut off."""
        return self.take_lines(self._in_hand)

    def give_back(self, lines: Sequence[str]) -> None:
        """Leave taken lines for the next safe point."""
        for line in lines:
            self._lines.put(line)
        self._in_hand = []

    @contextlib.contextmanager
    def moving(self) -> Iterator[bool]:
        """Around a typed line that may move the evals, the best, its files and the memory:
        the run's end is written before all of it or after. Yields whether the run still
        goes, and nothing may move where it does not."""
        try:
            with self._moving:
                self._midway = True
                try:
                    yield not self.over
                finally:
                    self._midway = False
        finally:
            self._press()

    def after_the_move(self, press: Callable[[], None]) -> bool:
        """Keep a Ctrl-C, whose handler runs in the middle of any step, until what moves now
        has moved. False where nothing does."""
        if self._midway:
            self._presses.append(press)
        return self._midway

    def _press(self) -> None:
        if self._presses:
            try:
                self._presses.pop(0)()
            finally:
                # The first raises. A second one quits at once.
                self._press()

    def say_last(self, text: str) -> None:
        """Say a line of the run's end."""
        self.last_words.append(text)
        self.reply(text)

    def close(self) -> None:
        """No typed line counts from here on, though the loop's thread may go on: the run's end
        is written from what stands now. A line that nobody had answered is said back."""
        # Never for good: the thread that moves something may wait for a screen that is gone.
        held = self._moving.acquire(timeout=_MOVE_SECONDS)
        try:
            self.over = True
            unread, self._in_hand = [*self.unread()], []
        finally:
            if held:
                self._moving.release()
        for line in unread:
            self.say_last(too_late(line))

    def checkpoint(self, kernel: _Keepalive | None = None) -> float:
        """The boundary: interpret queued messages, honor a pause, return the
        seconds spent paused so the CALLER credits its own clocks (the coder
        shifts its wall-ceiling anchor; the loop's deadline subtracts the shared
        total). ``kernel`` (when a session is live) gets a keepalive at every
        blocking edge — before/after interpretation (whole LLM calls can hide in
        a drain) and periodically while paused — so an e2b lease outlives all of
        it. Pausing blocks IN PLACE, never by returning, so the kernel and every
        local survive untouched; an abort is never pausable."""
        self._tick(kernel)
        if self._drain(live_session=kernel is not None):
            self._tick(kernel)  # interpretation may have burned minutes of lease
        if self.abort_requested or self._running.is_set():
            return 0.0
        self.reply(
            "paused (kernel kept alive) — type resume to continue, stop to end the run"
            if kernel is not None
            else "paused between experiments — type resume to continue, stop to end the run"
        )
        prior_status, self.status = self.status, "paused"
        started = time.monotonic()
        last_keepalive = started
        self._parked = kernel is None
        try:
            while not self._running.wait(timeout=min(1.0, self._keepalive_interval)):
                if self.abort_requested:  # stop typed after pause must never park forever
                    break
                now = time.monotonic()
                if kernel is not None and now - last_keepalive >= self._keepalive_interval:
                    self._tick(kernel)
                    last_keepalive = now
                if self._drain(live_session=kernel is not None):  # chatting while paused works
                    self._tick(kernel)
                    last_keepalive = time.monotonic()
        finally:
            self._parked = False
        paused = time.monotonic() - started
        self.paused_seconds_total += paused
        self.status = prior_status
        self._drain(live_session=kernel is not None)
        self._tick(kernel)
        if not self.abort_requested:
            self.reply(f"resumed after {paused:.0f}s (clocks were suspended)")
        return paused

    @property
    def input_open(self) -> bool:
        return not self._input_closed

    def close_input(self) -> None:
        """The listener's last word: no more lines will come."""
        self._input_closed = True
        self._poke.set()

    def wait_until(
        self,
        done: Callable[[], bool],
        *,
        ask: str,
        status: str = "waiting for a serving budget",
    ) -> float:
        """Hold the loop between experiments until ``done()`` holds or the user stops,
        for the one thing the run cannot go on without (a serving budget that lets
        something through, or a tuning budget that pays for another experiment). What
        was typed before is routed first, and ``ask`` is said
        only when that did not settle it. Lines typed meanwhile are routed as they land,
        and the seconds spent here count as paused, so no deadline burns while the run
        waits on a person. Returns those seconds."""
        self._poke.clear()
        self._drain(live_session=False)
        if done() or self.abort_requested or self._input_closed:
            return 0.0
        prior_status, self.status = self.status, status
        started = time.monotonic()
        self._waiting = True
        try:
            self.reply(ask)
            while not (done() or self.abort_requested or self._input_closed):
                self._poke.wait(timeout=_WAIT_SLICE)
                self._poke.clear()
                self._drain(live_session=False)
        finally:
            self._waiting = False
            waited = time.monotonic() - started
            self.paused_seconds_total += waited
            self.status = prior_status
        return waited

    @staticmethod
    def _tick(kernel: _Keepalive | None) -> None:
        if kernel is not None:
            with contextlib.suppress(Exception):
                kernel.keepalive()

    def _drain(self, *, live_session: bool) -> bool:
        """Route everything queued; returns whether any message was processed."""
        if self.over:
            return False
        batch = self.take_lines()
        if not batch:
            return False
        # A model may read for a minute, and a stop typed meanwhile does not wait for it.
        parked, self._parked = self._parked, False
        try:
            if self.interpreter is None:
                self._default_route(batch, live_session)
            else:
                self.interpreter(batch, live_session)
        except Exception:  # interpretation degrades, it never crashes the run
            log.warning("interactive: interpreter failed; treating messages as steers", exc_info=True)
            self._default_route(batch, live_session)
        finally:
            self._parked = parked
        self._in_hand = []
        return True

    def _default_route(self, batch: list[str], live_session: bool) -> None:
        """The least-destructive route when nothing can interpret: a steer for
        the work in front of us, visible to the live session (if any) and to the
        next planning turn."""
        for text in batch:
            if live_session:
                self.add_session_note(text)
            self.add_brief_note(text)
        where = "the running session and the next brief" if live_session else "the next brief"
        self.reply(f"delivered {len(batch)} message(s) as guidance for {where}")


__all__ = ["Interpreter", "RunController"]
