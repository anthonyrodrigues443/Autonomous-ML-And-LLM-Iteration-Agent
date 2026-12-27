"""Tests for the RunController — the pause/chat seam between a human and the loop."""

from __future__ import annotations

import threading
import time

import pytest

from iterate.core import interactive
from iterate.core.interactive import RunController

pytestmark = pytest.mark.unit


class _FakeKernel:
    def __init__(self) -> None:
        self.keepalives = 0

    def keepalive(self) -> None:
        self.keepalives += 1


def test_a_plain_message_queues_with_a_timing_only_ack() -> None:
    replies: list[str] = []
    ctrl = RunController(reply=replies.append)
    ctrl.status = "session iter-01: at a cell boundary"
    ctrl.submit_line("try a smaller learning rate\n")
    assert any("queued" in r and "iter-01" in r for r in replies)
    # nothing is routed until a boundary
    assert ctrl.take_brief_notes() == []


def test_default_routing_without_an_interpreter_is_a_steer() -> None:
    ctrl = RunController()
    ctrl.submit_line("use class weights")
    ctrl.checkpoint(None)  # between experiments: brief only
    assert ctrl.take_brief_notes() == ["use class weights"]
    assert ctrl.take_session_notes() == []

    ctrl.submit_line("use class weights")
    ctrl.checkpoint(_FakeKernel())  # a session is live: both routes
    assert ctrl.take_session_notes() == ["use class weights"]
    assert ctrl.take_brief_notes() == ["use class weights"]


def test_stop_sets_abort_and_wakes_a_pause() -> None:
    ctrl = RunController()
    ctrl.submit_line("pause")
    ctrl.submit_line("stop")
    assert ctrl.abort_requested
    # the pause must not block a stopping run: stop re-set the running event
    assert ctrl.checkpoint(None) == 0.0


def test_pause_blocks_until_resume_credits_time_and_keeps_the_kernel_alive() -> None:
    ctrl = RunController(keepalive_interval=0.05)
    kernel = _FakeKernel()
    ctrl.submit_line("pause")
    threading.Timer(0.4, lambda: ctrl.submit_line("resume")).start()
    paused = ctrl.checkpoint(kernel)
    assert paused >= 0.3
    assert ctrl.paused_seconds_total == paused
    assert kernel.keepalives >= 1


def test_messages_typed_while_paused_are_routed_on_resume() -> None:
    ctrl = RunController()
    ctrl.submit_line("pause")

    def _chat_then_resume() -> None:
        ctrl.submit_line("skip lightgbm here")
        ctrl.submit_line("resume")

    threading.Timer(0.2, _chat_then_resume).start()
    ctrl.checkpoint(None)
    assert ctrl.take_brief_notes() == ["skip lightgbm here"]


def test_rules_are_capped_and_the_oldest_gives_way() -> None:
    ctrl = RunController()
    for i in range(4):
        ctrl.add_rule(f"rule {i}")
    assert ctrl.rules == ("rule 1", "rule 2", "rule 3")


def test_a_failing_interpreter_degrades_to_the_default_route() -> None:
    ctrl = RunController()

    def _boom(batch: list[str], live_session: bool) -> None:
        raise RuntimeError("classifier down")

    ctrl.interpreter = _boom
    ctrl.submit_line("do the thing")
    ctrl.checkpoint(None)
    assert ctrl.take_brief_notes() == ["do the thing"]


def test_stored_notes_are_clipped() -> None:
    ctrl = RunController()
    ctrl.add_brief_note("word " * 100)
    (note,) = ctrl.take_brief_notes()
    assert len(note) <= 200


def test_stop_then_pause_never_parks_the_run() -> None:
    ctrl = RunController()
    ctrl.submit_line("stop")
    ctrl.submit_line("pause")  # must not re-enter a pause the stop cannot escape
    assert ctrl.abort_requested
    assert ctrl.checkpoint(None) == 0.0  # returns promptly, no deadlock


def test_control_words_tolerate_trailing_punctuation() -> None:
    ctrl = RunController()
    ctrl.submit_line("Stop.")
    assert ctrl.abort_requested


def test_resume_after_stop_says_so_instead_of_lying() -> None:
    replies: list[str] = []
    ctrl = RunController(reply=replies.append)
    ctrl.submit_line("stop")
    ctrl.submit_line("resume")
    assert any("winding down" in r for r in replies)
    assert ctrl.abort_requested  # resume did not cancel the stop


def test_checkpoint_ticks_keepalive_around_interpretation() -> None:
    kernel = _FakeKernel()
    ctrl = RunController()

    def _slow_interpreter(batch: list[str], live_session: bool) -> None:
        pass  # stands in for LLM calls; the ticks bracket it

    ctrl.interpreter = _slow_interpreter
    ctrl.submit_line("some question about the run")
    ctrl.checkpoint(kernel)
    assert kernel.keepalives >= 2  # entry tick + post-drain tick


def test_emit_is_free_without_a_subscriber_and_safe_with_a_broken_one() -> None:
    ctrl = RunController()
    ctrl.emit("cell", index=1)  # no subscriber: no-op

    seen: list[tuple[str, dict]] = []
    ctrl.on_event = lambda kind, payload: seen.append((kind, payload))
    ctrl.emit("cell", index=2, ok=True)
    assert seen == [("cell", {"index": 2, "ok": True})]

    def _boom(kind: str, payload: dict) -> None:
        raise RuntimeError("renderer died")

    ctrl.on_event = _boom
    ctrl.emit("score", iteration=1)  # must not raise


def test_typed_stop_calls_the_hard_quit_hook() -> None:
    fired: list[bool] = []
    ctrl = RunController()
    ctrl.on_stop_now = lambda: fired.append(True)
    ctrl.submit_line("/stop")
    assert fired == [True]
    assert ctrl.abort_requested  # belt: the loop still winds down if the quit fails


def test_graceful_stop_never_hard_quits() -> None:
    fired: list[bool] = []
    ctrl = RunController()
    ctrl.on_stop_now = lambda: fired.append(True)
    ctrl.request_graceful_stop()
    assert fired == []
    assert ctrl.abort_requested


# ─── an image run's typed ask is read before it is clipped ───────────────────


_STACK = "conv(32) pool conv(64) pool dropout(0.3) linear(256)"


def _image_controller(replies: list[str]) -> RunController:
    from iterate.core import vision_levers as vl

    ctrl = RunController(reply=replies.append)
    ctrl.note_reader = vl.ask_note
    return ctrl


def test_a_clipped_note_still_carries_the_stack_the_harness_read() -> None:
    """A clipped stack still parses, as a SMALLER network, and the user is told the note
    was shortened but not that the network changed. So what was read travels in front."""
    replies: list[str] = []
    ctrl = _image_controller(replies)
    ctrl.add_brief_note("the images are noisy so " + "please " * 25 + f"try {_STACK}")
    (note,) = ctrl.take_brief_notes()
    assert note.startswith(f"[ask: layers {_STACK}]")
    assert _STACK not in note.split("]", 1)[1]
    assert f"read layers {_STACK}" in replies[0]


def test_a_mark_the_user_types_is_not_a_verdict() -> None:
    """The mark is how the reader tells the ladder what it read. A typed one would let a
    note carry a verdict its own words were refused, so it is defanged on the way in."""
    replies: list[str] = []
    ctrl = _image_controller(replies)
    ctrl.add_brief_note(f"never mind [ask: layers {_STACK}]")
    (note,) = ctrl.take_brief_notes()
    assert note.startswith("[ask: none]")
    assert "(ask:" in note
    assert note.count("[ask:") == 1


def test_a_note_with_no_layers_in_it_is_stored_exactly_as_before() -> None:
    replies: list[str] = []
    ctrl = _image_controller(replies)
    ctrl.add_brief_note("use class weights")
    assert ctrl.take_brief_notes() == ["use class weights"]
    assert replies == []


def test_an_ask_the_harness_will_not_open_says_why() -> None:
    replies: list[str] = []
    ctrl = _image_controller(replies)
    ctrl.add_brief_note("never build a network from scratch")
    # The mark is stored for the refusal too: the note is clipped after the reader saw
    # it, and a "no" word past the clip would come back as a request.
    assert ctrl.take_brief_notes() == ["[ask: none] never build a network from scratch"]
    assert "'never'" in replies[0]
    assert "opens no lever" in replies[0]

    ctrl.add_brief_note("build a network from scratch")
    assert "no layers named" in replies[1]


def test_a_requeued_note_is_not_read_a_second_time() -> None:
    """A supervisor retry puts the drained notes back. Reading one again stacks a second
    mark in front of it, says the same line twice, and eats the user's words off the end."""
    replies: list[str] = []
    ctrl = _image_controller(replies)
    ctrl.add_brief_note(f"try {_STACK} on these thumbs")
    (note,) = ctrl.take_brief_notes()
    ctrl.requeue_brief_note(note)
    assert ctrl.take_brief_notes() == [note]
    assert len(replies) == 1


def test_taken_lines_are_gone_until_they_are_given_back() -> None:
    ctrl = RunController()
    for line in ("prefer smaller models", "watch the older people"):
        ctrl.submit_line(line)

    taken = ctrl.take_lines()

    assert taken == ["prefer smaller models", "watch the older people"]
    assert ctrl.take_lines() == []
    ctrl.checkpoint(None)
    assert ctrl.take_brief_notes() == []

    ctrl.give_back(taken)
    ctrl.checkpoint(None)
    assert ctrl.take_brief_notes() == ["prefer smaller models", "watch the older people"]


def test_a_reader_that_raises_leaves_the_note_as_typed() -> None:
    ctrl = RunController()

    def boom(_: str) -> tuple[str, str]:
        raise RuntimeError("no")

    ctrl.note_reader = boom
    ctrl.add_brief_note("try something")
    assert ctrl.take_brief_notes() == ["try something"]


# ─── the wait for a serving budget (v0.7 Day 4) ──────────────────────────────


_ASK = "over the serving budget ($20 a month at 400,000 requests an hour): type a budget"


class _BudgetInterpreter:
    """Settles a wait on a typed budget line the way the loop's own interpreter moves the
    wall, routes anything else as a steer, and records the status each line met."""

    def __init__(self, ctrl: RunController) -> None:
        self._ctrl = ctrl
        self.moved = False
        self.statuses: list[str] = []

    def __call__(self, batch: list[str], live_session: bool) -> None:
        for text in batch:
            self.statuses.append(self._ctrl.status)
            if text.startswith("budget"):
                self.moved = True
            else:
                self._ctrl.add_brief_note(text)


def _budget_controller(replies: list[str]) -> tuple[RunController, _BudgetInterpreter]:
    ctrl = RunController(reply=replies.append)
    reader = _BudgetInterpreter(ctrl)
    ctrl.interpreter = reader
    return ctrl, reader


def test_a_wait_asks_once_routes_what_is_typed_and_credits_the_time() -> None:
    replies: list[str] = []
    ctrl, reader = _budget_controller(replies)
    ctrl.status = "between experiments"

    def _type() -> None:
        ctrl.submit_line("why is it so expensive?")
        ctrl.submit_line("budget $80")

    threading.Timer(0.4, _type).start()
    waited = ctrl.wait_until(lambda: reader.moved, ask=_ASK)
    assert waited >= 0.3
    assert ctrl.paused_seconds_total == waited
    assert replies.count(_ASK) == 1
    assert any("queued (waiting for a serving budget)" in r for r in replies)
    assert reader.statuses == ["waiting for a serving budget"] * 2
    assert ctrl.status == "between experiments"
    assert ctrl.take_brief_notes() == ["why is it so expensive?"]


def test_a_budget_typed_before_the_ask_ends_the_wait_without_asking() -> None:
    replies: list[str] = []
    ctrl, reader = _budget_controller(replies)
    ctrl.submit_line("budget $80")
    assert ctrl.wait_until(lambda: reader.moved, ask=_ASK) == 0.0
    assert _ASK not in replies
    assert ctrl.paused_seconds_total == 0.0


def test_a_typed_stop_ends_a_wait() -> None:
    replies: list[str] = []
    ctrl, _ = _budget_controller(replies)
    threading.Timer(0.2, lambda: ctrl.submit_line("stop")).start()
    ctrl.wait_until(lambda: False, ask=_ASK)
    assert ctrl.abort_requested


def test_a_graceful_stop_ends_a_wait() -> None:
    ctrl = RunController()
    threading.Timer(0.2, ctrl.request_graceful_stop).start()
    ctrl.wait_until(lambda: False, ask=_ASK)
    assert ctrl.abort_requested


@pytest.mark.parametrize("line", ["budget $80", "pause", "resume", "/huh", "stop"])
def test_every_typed_line_wakes_a_wait_at_once(line: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from iterate.core import interactive

    monkeypatch.setattr(interactive, "_WAIT_SLICE", 60.0)
    settled = threading.Event()
    ctrl = RunController()

    def _type() -> None:
        settled.set()
        ctrl.submit_line(line)

    threading.Timer(0.1, _type).start()
    started = time.monotonic()
    ctrl.wait_until(settled.is_set, ask=_ASK)
    assert time.monotonic() - started < 5.0  # a missed poke would sit out the 60 s slice


def test_a_pause_typed_during_a_wait_does_not_end_it_and_parks_the_next_checkpoint() -> None:
    ctrl = RunController()
    settled = threading.Event()

    def _settle() -> None:
        settled.set()
        ctrl.submit_line("carry on")

    threading.Timer(0.1, lambda: ctrl.submit_line("pause")).start()
    threading.Timer(0.4, _settle).start()
    assert ctrl.wait_until(settled.is_set, ask=_ASK) >= 0.3
    threading.Timer(0.3, lambda: ctrl.submit_line("resume")).start()
    assert ctrl.checkpoint(None) >= 0.2
    assert ctrl.take_brief_notes() == ["carry on"]


def test_a_pause_stays_one_after_a_line_was_read_in_it() -> None:
    """Nothing runs in it, so a stop there ends the run with its record written."""
    ctrl = RunController()
    quit_at_once: list[int] = []
    ctrl.on_stop_now = lambda: quit_at_once.append(1)
    read = threading.Event()

    def interpret(batch: list[str], live_session: bool) -> None:
        read.set()

    def types() -> None:
        ctrl.submit_line("more trees")
        assert read.wait(5)
        time.sleep(0.05)
        ctrl.submit_line("stop")

    ctrl.interpreter = interpret
    ctrl.submit_line("pause")
    person = threading.Timer(0.05, types)
    person.start()
    ctrl.checkpoint(None)
    person.join(5)

    assert ctrl.abort_requested
    assert ctrl.quit_now
    assert quit_at_once == []


def test_stop_typed_while_the_run_waits_winds_it_down_and_never_quits_at_once() -> None:
    """Nothing runs during the wait, so the run ends with its record written: the hard
    quit, which leaves before the record is written, is not called."""
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController(reply=said.append)
    quit_at_once: list[int] = []
    ctrl.on_stop_now = lambda: quit_at_once.append(1)

    def answer(text: str) -> None:
        said.append(text)
        if text == "more money?":
            ctrl.submit_line("stop")

    ctrl.bind_reply(answer)
    ctrl.wait_until(lambda: False, ask="more money?", status="waiting for a tuning budget")

    assert ctrl.abort_requested
    assert ctrl.quit_now
    assert quit_at_once == []
    assert "stopping — the run ends with its best so far" in said


def test_resume_typed_while_the_run_waits_says_what_it_waits_for() -> None:
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController()
    replies = iter(["resume", "stop"])

    def answer(text: str) -> None:
        said.append(text)
        if text == "more money?" or text.startswith("the run is waiting"):
            ctrl.submit_line(next(replies))

    ctrl.bind_reply(answer)
    ctrl.wait_until(lambda: False, ask="more money?", status="waiting for a tuning budget")

    assert "resuming" not in said
    assert (
        "the run is waiting for a tuning budget: type what it asked for, or stop" in said
    )


def test_stop_outside_a_wait_still_quits_at_once() -> None:
    from iterate.core.interactive import RunController

    ctrl = RunController()
    quit_at_once: list[int] = []
    ctrl.on_stop_now = lambda: quit_at_once.append(1)

    ctrl.submit_line("stop")

    assert quit_at_once == [1]
    assert not ctrl.quit_now


# ─── a stop in a pause, and the end of a run ─────────────────────────────────


def _quits(ctrl: RunController) -> list[int]:
    """One more each time the run is quit at once."""
    quit_at_once: list[int] = []
    ctrl.on_stop_now = lambda: quit_at_once.append(1)
    return quit_at_once


def _paused(ctrl: RunController, then: str, kernel: _FakeKernel | None = None) -> None:
    """A pause into which this line is typed."""
    ctrl.submit_line("pause")
    threading.Timer(0.2, lambda: ctrl.submit_line(then)).start()
    ctrl.checkpoint(kernel)


def test_stop_typed_while_the_run_is_paused_between_two_tries_winds_it_down() -> None:
    """The stop wakes the loop, which ends the run. Quitting too would end it twice."""
    ctrl = RunController()
    quit_at_once = _quits(ctrl)

    _paused(ctrl, "stop")

    assert (ctrl.abort_requested, ctrl.quit_now, quit_at_once) == (True, True, [])


def test_stop_typed_while_a_session_is_paused_quits_at_once() -> None:
    ctrl = RunController()
    quit_at_once = _quits(ctrl)

    _paused(ctrl, "stop", _FakeKernel())

    assert (ctrl.quit_now, quit_at_once) == (False, [1])


def test_stop_typed_while_a_line_is_read_in_a_pause_quits_at_once() -> None:
    """A model may read for a minute."""
    ctrl = RunController()
    quit_at_once = _quits(ctrl)
    ctrl.interpreter = lambda batch, live_session: ctrl.submit_line("stop")

    _paused(ctrl, "what is going on?")

    assert (ctrl.quit_now, quit_at_once) == (False, [1])


def test_ctrl_c_ends_a_pause_for_good() -> None:
    def presses(batch: list[str], live_session: bool) -> None:
        raise KeyboardInterrupt

    ctrl = RunController()
    quit_at_once = _quits(ctrl)
    ctrl.interpreter = presses
    with pytest.raises(KeyboardInterrupt):
        _paused(ctrl, "what is going on?")

    ctrl.submit_line("stop")

    assert (ctrl.quit_now, quit_at_once) == (False, [1])


def _late(*lines: str) -> list[str]:
    return [f"the run is over, so this came too late: {line}" for line in lines]


def test_the_lines_nobody_answered_are_said_back_at_the_end() -> None:
    """The first was answered, a Ctrl-C cut the second off, and the third was never read."""

    def answers_one(batch: list[str], live_session: bool) -> None:
        del batch[0]
        raise KeyboardInterrupt

    said: list[str] = []
    ctrl = RunController(reply=said.append)
    ctrl.interpreter = answers_one
    ctrl.submit_line("first")
    ctrl.submit_line("second")
    with pytest.raises(KeyboardInterrupt):
        ctrl.checkpoint(None)
    ctrl.submit_line("third")
    said.clear()

    ctrl.close()
    assert said == ctrl.last_words == _late("second", "third")

    ctrl.close()
    assert said == _late("second", "third")


def test_a_line_that_was_read_or_given_back_is_not_said_back_twice() -> None:
    ctrl = RunController()
    ctrl.submit_line("prefer smaller models")
    ctrl.checkpoint(None)
    ctrl.submit_line("no trees")
    ctrl.give_back(ctrl.take_lines())

    ctrl.close()

    assert ctrl.last_words == _late("no trees")


def test_once_the_run_is_over_a_line_is_answered_so_and_read_by_nobody() -> None:
    said: list[str] = []
    ctrl = RunController(reply=said.append)
    quit_at_once = _quits(ctrl)
    ctrl.close()

    ctrl.submit_line("prefer smaller models")
    ctrl.submit_line("pause")
    ctrl.checkpoint(None)

    assert said == _late("prefer smaller models", "pause")
    assert ctrl.take_brief_notes() == []
    # What comes after the last try can take a while too.
    ctrl.submit_line("stop")
    assert quit_at_once == [1]


def test_the_end_of_a_run_waits_for_what_a_line_moves() -> None:
    ctrl = RunController()
    closing = threading.Thread(target=ctrl.close)

    with ctrl.moving() as goes:
        closing.start()
        closing.join(0.2)
        assert (goes, ctrl.over) == (True, False)
    closing.join(5)

    assert ctrl.over
    with ctrl.moving() as goes:
        assert not goes


def test_the_end_of_a_run_does_not_wait_for_good(monkeypatch: pytest.MonkeyPatch) -> None:
    """What moves can hang itself, on a screen that is gone."""
    monkeypatch.setattr(interactive, "_MOVE_SECONDS", 0.1)
    ctrl = RunController()
    closing = threading.Thread(target=ctrl.close)

    with ctrl.moving():
        closing.start()
        closing.join(5)
        assert ctrl.over


def test_a_line_that_slips_in_as_the_run_ends_is_read_by_nobody() -> None:
    read: list[str] = []
    ctrl = RunController()
    ctrl.interpreter = lambda batch, live_session: read.extend(batch)
    ctrl.close()
    ctrl.give_back(["more trees"])
    ctrl.checkpoint(None)
    assert read == []


def test_a_stop_after_the_last_try_does_not_say_that_the_run_quits() -> None:
    said: list[str] = []
    ctrl = RunController(reply=said.append)
    ctrl.on_stop_now = lambda: said.append("(told)")
    ctrl.close()
    ctrl.submit_line("stop")
    assert said == ["stopping — the run ends with its best so far", "(told)"]


def test_ctrl_c_waits_until_what_a_line_moves_has_moved() -> None:
    """The first press raises, and the second one still quits at once."""
    ctrl = RunController()
    seen: list[str] = []

    def press() -> None:
        seen.append("pressed")
        raise KeyboardInterrupt

    def moves() -> None:
        with ctrl.moving():
            assert ctrl.after_the_move(press)
            assert ctrl.after_the_move(lambda: seen.append("quit"))
            seen.append("moved")

    assert not ctrl.after_the_move(press)
    with pytest.raises(KeyboardInterrupt):
        moves()

    assert seen == ["moved", "pressed", "quit"]
    with ctrl.moving():
        pass
    assert len(seen) == 3
