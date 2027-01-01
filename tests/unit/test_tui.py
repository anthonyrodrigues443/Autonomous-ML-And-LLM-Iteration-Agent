"""Tests for the TUI face — typed input reaches the controller, logs reach the pane.

Textual's Pilot drives a headless app; the fake "run" is a thread worker parked
on an event, exactly like the real loop parked inside a cell.
"""

from __future__ import annotations

import logging
import threading
import time

import pytest
from rich.text import Text
from textual import events
from textual.widgets import Input, RichLog, Static

from iterate import cli
from iterate.core import evals
from iterate.core.interactive import RunController
from iterate.ui.tui import IterateTUI, _WidgetLogHandler


def test_widget_log_handler_formats_and_forwards() -> None:
    lines: list[object] = []

    class _AppStub:
        def post_line(self, text: object) -> None:
            lines.append(text)

    handler = _WidgetLogHandler(_AppStub())  # type: ignore[arg-type]
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    handler.emit(record)
    assert len(lines) == 1
    assert getattr(lines[0], "plain", str(lines[0])) == "hello world"


def test_widget_log_handler_never_raises() -> None:
    class _BrokenApp:
        def post_line(self, text: object) -> None:
            raise RuntimeError("pane gone")

    handler = _WidgetLogHandler(_BrokenApp())  # type: ignore[arg-type]
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "x", (), None)
    handler.emit(record)  # must not raise


@pytest.mark.asyncio
async def test_a_line_wraps_at_the_edge_of_a_narrow_screen() -> None:
    release = threading.Event()
    app = IterateTUI(lambda: release.wait(timeout=10), RunController(), title="t")
    line = "evals: Not fine with you? Type: Churn = 0 must not get worse"
    async with app.run_test(size=(48, 20)) as pilot:
        await pilot.pause()
        app.post_line(line)
        await pilot.pause()
        shown = [strip.text.rstrip() for strip in app.query_one(RichLog).lines]
        release.set()
    assert " ".join(shown).endswith(line)
    assert max(map(len, shown)) <= 48


@pytest.mark.asyncio
@pytest.mark.parametrize("wide", [100, 48])
async def test_a_screen_drawn_for_the_log_stands_in_it_whole(wide: int) -> None:
    """Each line as the plain console has it at that width, and none cut at the scroll bar."""
    group = "verdict = ironic, short texts, under 52 characters: 16 of 27 wrong, the others 20"
    rows = [
        ("labels", ["verdict = ironic: 65 of 101 right", "verdict = not ironic: 80 of 99 right"]),
        ("groups", ["Every try is counted on this one:", evals.Row("  1  ", group, "")]),
    ]
    parts = [*cli._screen_parts(rows, wide - cli._AROUND_THE_LOG)]
    release = threading.Event()
    app = IterateTUI(lambda: release.wait(timeout=10), RunController(), title="t")
    async with app.run_test(size=(wide, 40)) as pilot:
        await pilot.pause()
        app.render_event("screen", {"parts": [Text("What it gets wrong", "bold"), "", *parts]})
        await pilot.pause()
        log = app.query_one(RichLog)
        shown = [strip.text.rstrip() for strip in log.lines]
        assert log.scrollable_content_region.width == wide - cli._AROUND_THE_LOG
        release.set()
    assert shown[:3] == ["", "What it gets wrong", ""]
    assert max(map(len, shown)) <= wide - cli._AROUND_THE_LOG
    # A group that takes more than one line keeps the room beside its number.
    assert [line[:24] for line in shown if "1  " in line] == ["              1  verdict"]
    whole = " ".join(" ".join(shown).split())
    assert whole.endswith(
        "labels verdict = ironic: 65 of 101 right verdict = not ironic: 80 of 99 right groups"
        f" Every try is counted on this one: 1 {group}"
    )


@pytest.mark.asyncio
async def test_no_sign_that_a_terminal_obeys_gets_onto_the_screen() -> None:
    """A column, a label or a file can be called like one that writes a window's title."""
    name = "left\x1b]0;mine\x07\x9b2J"
    release = threading.Event()
    app = IterateTUI(lambda: release.wait(timeout=10), RunController(), title=f"target={name}")
    score = {"iteration": 1, "metric": f"f1 of {name}", "score": 0.5}
    cell = {"code": f"df[{name!r}]; df['{name}']", "ok": True, "status": "ok", "index": 1}
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.post_line(Text(f"it predicts {name}", "dim"))
        app.render_event("score", score)
        app.render_event("cell", cell)
        app.render_event("screen", {"parts": [*cli._screen_parts([("labels", [name])], 80)]})
        await pilot.pause()
        log = app.query_one(RichLog)
        shown = [log.render_line(y).text for y in range(log.size.height)]
        shown.append(str(app.query_one("#status", Static).render()))
        release.set()
    assert sum("left]0;mine2J" in line for line in shown) == 5
    assert all(line.isprintable() for line in shown)


@pytest.mark.asyncio
async def test_typed_message_reaches_the_controller() -> None:
    ctrl = RunController()
    release = threading.Event()

    def run_fn() -> str:
        release.wait(timeout=10)
        return "done"

    app = IterateTUI(run_fn, ctrl, title="t")
    ctrl.bind_reply(app.post_reply)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.query_one(Input).value = "prefer catboost"
        await pilot.press("enter")
        await pilot.pause()
        release.set()
        await pilot.pause(0.2)
    ctrl.checkpoint(None)  # drain at a boundary, as the loop would
    assert ctrl.take_brief_notes() == ["prefer catboost"]
    assert app.result == "done"
    assert app.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pasted", "sent", "waits"),
    [
        ("group 1 must not get worse\ndrop group 2\n", 2, ""),
        ("group 1 must not get worse\r\n\r\ndrop group 2\r\nyes", 2, "yes"),
        ("one line", 0, "one line"),
        ("one line\n", 0, "one line"),
    ],
    ids=["whole lines", "the last one not ended", "one line", "one whole line"],
)
async def test_pasted_lines_are_sent_one_by_one(pasted: str, sent: int, waits: str) -> None:
    ctrl = RunController()
    release = threading.Event()
    app = IterateTUI(lambda: release.wait(timeout=10), ctrl, title="t")
    async with app.run_test() as pilot:
        await pilot.pause()
        box = app.query_one(Input)
        box.focus()
        box.post_message(events.Paste(pasted))
        await pilot.pause()
        assert box.value == waits
        release.set()
        await pilot.pause(0.2)
    assert ctrl.take_lines() == ["group 1 must not get worse", "drop group 2"][:sent]


@pytest.mark.asyncio
async def test_what_stood_in_the_box_goes_with_the_first_pasted_line() -> None:
    ctrl = RunController()
    release = threading.Event()
    app = IterateTUI(lambda: release.wait(timeout=10), ctrl, title="t")
    async with app.run_test() as pilot:
        await pilot.pause()
        box = app.query_one(Input)
        box.focus()
        box.value = "drop group "
        box.cursor_position = len(box.value)
        box.post_message(events.Paste("1\ndrop group 2\n"))
        await pilot.pause()
        release.set()
        await pilot.pause(0.2)
    assert ctrl.take_lines() == ["drop group 1", "drop group 2"]


@pytest.mark.asyncio
async def test_ctrl_c_is_a_graceful_stop_not_a_quit() -> None:
    ctrl = RunController()
    release = threading.Event()

    def run_fn() -> str:
        release.wait(timeout=10)
        return "wound-down"

    app = IterateTUI(run_fn, ctrl, title="t")
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert ctrl.abort_requested  # the run winds down; the app did not die
        release.set()
        await pilot.pause(0.2)
    assert app.result == "wound-down"


@pytest.mark.asyncio
async def test_worker_thread_can_own_a_sqlite_memory(tmp_path) -> None:
    """Regression: the run (and its sqlite Memory) execute on the TUI's worker
    thread — the connection must be created there, never on the main thread."""
    from iterate.core.memory import SqliteMemory
    from iterate.schemas.experiment import ExperimentResult, Metrics

    ctrl = RunController()

    def run_fn() -> str:
        memory = SqliteMemory(tmp_path / "m.db")  # born on the worker, used on the worker
        run_id = memory.start_run(
            "t",
            ExperimentResult(
                experiment_id="b",
                metrics=Metrics(values={"f1": 0.5}, primary="f1", direction="maximize", n_samples=10),
            ),
        )
        memory.finish_run(run_id, "done")
        return run_id

    app = IterateTUI(run_fn, ctrl, title="t")
    async with app.run_test() as pilot:
        # Waits on the CONDITION, not a duration. A fixed pause(0.3) is a guess at
        # how long a worker thread needs to open sqlite and write two rows, and it
        # failed a release PR once on a slower runner then passed on a re-run with
        # no code change. This finishes the instant the worker does and still
        # survives a machine ten times slower.
        deadline = time.monotonic() + 10.0
        while app.result is None and app.error is None and time.monotonic() < deadline:
            await pilot.pause(0.02)
    assert app.error is None, f"worker-thread Memory failed: {app.error}"
    assert isinstance(app.result, str)
    assert app.result


@pytest.mark.asyncio
async def test_slash_opens_the_palette_and_enter_completes_without_sending() -> None:
    from textual.widgets import OptionList

    ctrl = RunController()
    release = threading.Event()

    def run_fn() -> str:
        release.wait(timeout=10)
        return "ok"

    app = IterateTUI(run_fn, ctrl, title="t")
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("/")
        palette = app.query_one(OptionList)
        assert palette.display
        assert palette.option_count == 3
        # arrows move the highlight; enter completes INTO the box, sends nothing
        await pilot.press("down", "down", "enter")
        chat = app.query_one(Input)
        assert chat.value == "/stop"
        assert not palette.display
        assert not ctrl.abort_requested  # nothing was sent yet
        # the second, deliberate enter sends it
        await pilot.press("enter")
        await pilot.pause()
        assert ctrl.abort_requested
        release.set()
        await pilot.pause(0.2)
    assert app.result == "ok"


@pytest.mark.asyncio
async def test_palette_filters_and_escape_closes() -> None:
    from textual.widgets import OptionList

    ctrl = RunController()
    release = threading.Event()

    def run_fn() -> str:
        release.wait(timeout=10)
        return "ok"

    app = IterateTUI(run_fn, ctrl, title="t")
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("/", "p")
        palette = app.query_one(OptionList)
        assert palette.display
        assert palette.option_count == 1  # only /pause matches "/p"
        await pilot.press("escape")
        assert not palette.display
        release.set()
        await pilot.pause(0.2)


def test_unknown_slash_command_is_rejected_by_the_controller() -> None:
    replies: list[str] = []
    ctrl = RunController(reply=replies.append)
    ctrl.submit_line("/dance")
    assert any("unknown command" in r for r in replies)
    ctrl.checkpoint(None)
    assert ctrl.take_brief_notes() == []  # never delivered as chat


def test_slash_forms_of_control_words_work_everywhere() -> None:
    ctrl = RunController()
    ctrl.submit_line("/stop")
    assert ctrl.abort_requested


@pytest.mark.asyncio
async def test_double_ctrl_c_quits_immediately() -> None:
    ctrl = RunController()
    release = threading.Event()

    def run_fn() -> str:
        release.wait(timeout=10)
        return "x"

    app = IterateTUI(run_fn, ctrl, title="t")
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert ctrl.abort_requested  # first press: graceful request only
        assert not app.quit_requested
        await pilot.press("ctrl+c")
        await pilot.pause()
    assert app.quit_requested
    release.set()


@pytest.mark.asyncio
async def test_typed_stop_quits_immediately_when_the_hook_is_bound() -> None:
    ctrl = RunController()
    release = threading.Event()

    def run_fn() -> str:
        release.wait(timeout=10)
        return "x"

    app = IterateTUI(run_fn, ctrl, title="t")
    ctrl.on_stop_now = app.quit_immediately
    async with app.run_test() as pilot:
        await pilot.pause()
        app.query_one(Input).value = "stop"
        await pilot.press("enter")
        await pilot.pause()
    assert app.quit_requested
    release.set()


def test_the_specialists_are_visible_in_the_transcript() -> None:
    """Carry-in from the v0.4 certification: only brief, cell and score had styled
    events, so the Researcher and Critic — the two headline v0.4 specialists —
    reached the transcript as dim ambient lines indistinguishable from routine
    chatter. They do the most interesting work in a run and were the hardest thing
    in it to see."""
    from iterate.ui.tui import _specialist_style

    assert _specialist_style("agent loop: researched 10 papers -> 3 suggestions")
    assert _specialist_style("critic: rejected iteration 2 for a proven leak")
    assert _specialist_style("agent loop: dropped what-helped claims contradicted by the verdict")
    assert _specialist_style("paper search: arXiv did not answer a search within 20 seconds")


def test_ordinary_chatter_stays_dim() -> None:
    """The styling only means something if most lines do not have it."""
    from iterate.ui.tui import _specialist_style

    assert not _specialist_style("coder[iter-01]: session ended without a valid submission")
    assert not _specialist_style("loaded: (1200, 1) train / (300, 1) holdout")


@pytest.mark.parametrize(
    ("metric", "scores", "rows"),
    [
        (
            "f1 of 1",
            (0.5, 0.4, 0.6169),
            ["✓ iteration 1: f1 of 1 = 0.4000", "✓ iteration 2: f1 of 1 = 0.6169  ← best so far"],
        ),
        (
            "rmse",
            (350.0, 400.0, 310.6881),
            ["✓ iteration 1: rmse=400.0000", "✓ iteration 2: rmse=310.6881  ← best so far"],
        ),
    ],
    ids=["a label", "no label"],
)
def test_the_full_screens_row_names_the_label(
    metric: str, scores: tuple[float, ...], rows: list[str]
) -> None:
    """A real loop's events, a baseline and two tries, as the screen prints them."""
    from types import SimpleNamespace

    from iterate.core.agent_loop import run_supervised
    from iterate.core.coder import CodingResult
    from iterate.core.memory import InMemoryMemory
    from iterate.core.scoring import direction
    from iterate.core.supervisor import SupervisorDecision
    from iterate.core.terminator import MaxIterations
    from iterate.schemas.experiment import ExperimentResult, Metrics

    baseline, *tries = (
        ExperimentResult(
            experiment_id="x",
            metrics=Metrics(values={metric: score}, primary=metric, direction=direction(metric)),
        )
        for score in scores
    )
    sessions = iter([CodingResult(result=result, cells=[]) for result in tries])
    ctrl = RunController()
    app = IterateTUI(lambda: None, ctrl, title="t")
    shown: list[object] = []
    app.post_line = shown.append  # type: ignore[method-assign]
    ctrl.on_event = app.render_event

    run_supervised(
        target=SimpleNamespace(name="tabular-model", baseline=lambda: baseline),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=SimpleNamespace(  # type: ignore[arg-type]
            decide=lambda **_: SupervisorDecision(False, "a try", "next: one more column")
        ),
        make_coder=lambda: SimpleNamespace(run=lambda **_: next(sessions)),  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
        controller=ctrl,
    )

    printed = [getattr(line, "plain", "") for line in shown]
    assert [line for line in printed if line.startswith("✓ iteration")] == rows


def test_the_full_screen_says_which_try_was_thrown_out() -> None:
    """A best, a try that scores higher and breaks the bar, and one that only scores lower."""
    from tests.unit.test_agent_loop import _judged_loop, _one_bar

    ctrl = RunController()
    app = IterateTUI(lambda: None, ctrl, title="t")
    shown: list[object] = []
    app.post_line = shown.append  # type: ignore[method-assign]
    ctrl.on_event = app.render_event

    _judged_loop(_one_bar(), (60, 40), (45, 0), (60, 50), controller=ctrl)

    printed = [getattr(line, "plain", "") for line in shown]
    assert [line for line in printed if line.startswith("✓ iteration")] == [
        "✓ iteration 1: f1 of yes = 0.6000  ← best so far",
        "✓ iteration 2: f1 of yes = 0.6207  thrown out",
        "✓ iteration 3: f1 of yes = 0.5714",
    ]


@pytest.mark.parametrize("quit_now", [True, False])
def test_the_caller_is_told_when_the_loop_may_still_be_running(
    monkeypatch: pytest.MonkeyPatch, quit_now: bool
) -> None:
    """A hard quit hands back the snapshot while the loop's thread may still be inside a
    cell: the caller stops the run's spend before it re-scores anything, and no line typed
    before the quit moves the best after it."""
    from iterate.ui import tui

    class _App:
        def __init__(self, run_fn: object, controller: RunController, *, title: str) -> None:
            self.quit_requested = quit_now
            self.error = None
            self.result = "finished"

        def post_reply(self, text: str) -> None: ...

        def render_event(self, kind: str, payload: object) -> None: ...

        def quit_immediately(self) -> None: ...

        def run(self) -> None: ...

    monkeypatch.setattr(tui, "IterateTUI", _App)
    ctrl = RunController()
    ctrl.snapshot = lambda: "snapshot" if ctrl.over else "too early"
    ctrl.submit_line("drop group 1")

    shown = tui.run_in_tui(lambda: None, ctrl, title="t", configure_logging=lambda **kw: None)

    assert shown == ("snapshot" if quit_now else "finished")
    assert ctrl.quit_now is quit_now
    late = ["the run is over, so this came too late: drop group 1"]
    assert ctrl.last_words == (late if quit_now else [])
