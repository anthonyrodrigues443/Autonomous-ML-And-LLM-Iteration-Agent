"""The network a photo run leaves, through `iterate run` itself: the loop, its hooks, the judge and
the typed lines are the real ones, and each session hands in answers and marker bytes for a
network that this file made up."""

from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest

from iterate import cli as cli_module
from iterate.core import codegen
from iterate.core import coder as coder_module
from iterate.core.agent_loop import run_supervised
from iterate.core.coder import Cell, CodingResult
from iterate.core.interactive import RunController
from iterate.core.supervisor import SupervisorDecision
from iterate.core.terminator import MaxIterations
from iterate.deliver import int8, saved_model
from tests.unit import evals_fixtures as fx
from tests.unit.test_cli_pause_by_names import _photo_run, _Weighs
from tests.unit.test_cli_run_evals import _no_paper_is_fetched, _terminal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from iterate.core.orchestrator import RunResult
    from iterate.schemas.experiment import Experiment, ExperimentResult

__all__ = ["_no_paper_is_fetched"]

pytestmark = pytest.mark.unit

# 60 ants, 80 bees and 100 cats are held out.
_ANIMALS = {"ant": 120, "bee": 160, "cat": 200}
_ANT = "label = ant must not get worse"


@pytest.fixture(autouse=True)
def _no_int8_child_and_room_on_the_disk(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(int8, "torch_here", lambda: False)
    monkeypatch.setattr(saved_model, "_free", lambda folder: 2**40)
    int8._STATE.clear()
    yield
    int8._STATE.clear()


class _Session(NamedTuple):
    """What a try finds of the ants, the bees and the cats, the network it leaves, and what
    is typed or done while it runs."""

    ants: int
    bees: int = 80
    cats: int = 100
    network: bytes | None = b""
    types: Sequence[str] = ()
    does: Callable[[], None] | None = None
    own: bool = False


# The base gets 185 of the 240 right, 45 ants among them. The first try gets 190. The second gets
# 200 and only 20 ants, so a bar on the ants throws it out.
_BASE = _Session(45, 60, 80)
_FIRST = _Session(50, 60, 80)
_LOSES_ANTS = _Session(20, 80, 100)
_WORSE = _Session(10, 60, 80)


class _Ran(NamedTuple):
    result: Any
    folder: Path
    # The networks beside best_model.pt as each session began.
    waited: list[list[str]]

    @property
    def said(self) -> str:
        return " ".join(self.result.output.split())

    @property
    def network(self) -> bytes | None:
        path = self.folder / saved_model.BEST_MODEL
        return path.read_bytes() if path.exists() else None

    @property
    def saved(self) -> dict[str, Any]:
        found: dict[str, Any] = json.loads((self.folder / "best.json").read_text())
        return found


def _bytes_of(number: int, session: _Session) -> bytes | None:
    return f"network {number}".encode() if session.network == b"" else session.network


def _play(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *sessions: _Session,
    terminal: bool = True,
    notebooks: str = "none",
    ends: Callable[[RunResult], RunResult] = lambda result: result,
) -> _Ran:
    """`iterate run` on photos of three animals, with these sessions in the place of real ones."""
    runs, waited = tmp_path / "dot" / "runs", list[list[str]]()

    def loop(**kw: Any) -> RunResult:
        slot, chat, data = kw["make_coder"]()["keep_model"], kw["controller"], kw["dataset"]
        truth = [str(label) for label in data.test_target]

        def result_of(session: _Session, network: bytes | None) -> ExperimentResult:
            found, left = [], dict(zip(_ANIMALS, session[:3], strict=True))
            for label in truth:
                left[label] -= 1
                found.append(label if left[label] >= 0 else "cat" if label != "cat" else "bee")
            answers = "\n".join(found).encode()
            scored = codegen.score_predictions(data, answers, metric="accuracy", experiment_id="x")
            recipe: dict[str, Any] = {"backbone": "resnet18", "image_size": 64, "epochs": 3}
            recipe = {"model": "own_net"} if session.own else recipe
            if network is not None:
                recipe["model_sha256"] = hashlib.sha256(network).hexdigest()
            kept = {**scored.artifacts, codegen.RECIPE_JSON: json.dumps(recipe)}
            return scored.model_copy(update={"artifacts": kept})

        class Target:
            name = "vision-model"

            def baseline(self) -> ExperimentResult:
                return result_of(_BASE, None)

            def meta_json(self) -> bytes:
                return b'{"image_size": 64}'

        class Supervisor:
            def __init__(self) -> None:
                self.at = 0

            def decide(self, **_: Any) -> SupervisorDecision:
                self.at += 1
                return SupervisorDecision(False, f"try {self.at}", "next: backbone: resnet18")

        class Coder:
            def __init__(self, number: int, session: _Session) -> None:
                self.number, self.session = number, session

            def run(self, **_: Any) -> CodingResult:
                waited.append(sorted(p.name for p in runs.glob(f"*/{saved_model.WAITING}/*.pt")))
                slot.unlink(missing_ok=True)
                for line in self.session.types:
                    chat.submit_line(line)
                if self.session.does is not None:
                    self.session.does()
                network = None if self.session.own else _bytes_of(self.number, self.session)
                if network is not None:
                    slot.write_bytes(network)
                line = {"backbone": "resnet18", "image_size": 64, "epochs": 3, "seed": self.number}
                line = {"model": "own_net", "image_size": 64} if self.session.own else line
                call = "submit_probabilities(p, model='own_net')" if self.session.own else "submit(f)"
                cell = Cell(call, f"SUBMITTED {json.dumps(line)}", "", None, "agent")
                result = result_of(self.session, network)
                return CodingResult(result=result, cells=[cell], predictions_sha256=str(self.number))

        coders = iter([Coder(n, session) for n, session in enumerate(sessions, 1)])
        no_model = dict.fromkeys(("summarizer", "researcher", "critic"))
        mine = {"target": Target(), "supervisor": Supervisor(), "make_coder": lambda: next(coders)}
        return ends(
            run_supervised(**kw | no_model | mine | {"terminator": MaxIterations(len(sessions))})
        )

    if terminal:
        _terminal(monkeypatch)
    monkeypatch.setattr(coder_module, "CodingAgent", lambda *a, **kw: kw)
    typed = "drop all bars\nyes\n" if terminal else None
    flags = ("--metric", "accuracy", "--notebooks", notebooks)
    result, _ = _photo_run(
        tmp_path, monkeypatch, _Weighs([]), *flags, rows=_ANIMALS, typed=typed, loop=loop
    )
    (folder,) = (folder for folder in runs.iterdir() if folder.name != "cut")
    return _Ran(result, folder, waited)


def _nothing_waits(ran: _Ran) -> None:
    assert not (ran.folder / saved_model.WAITING).exists()


@pytest.mark.parametrize("notebooks", ["none", "best"])
def test_a_bar_typed_while_the_run_goes_brings_back_the_network_of_an_earlier_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, notebooks: str
) -> None:
    third = _WORSE._replace(types=[_ANT])
    ran = _play(tmp_path, monkeypatch, _FIRST, _LOSES_ANTS, third, notebooks=notebooks)
    assert ran.result.exit_code == 0, ran.result.output
    assert "Tries 2 and 3 are thrown out, and try 1 is the best now." in ran.said
    assert ran.network == b"network 1"
    assert ran.saved["description"] == "try 1"
    assert ran.saved["artifact_path"] == str(ran.folder / saved_model.BEST_MODEL)
    assert "no network was saved" not in ran.said
    # The first try's waited while the third was running, and at the end nothing does.
    first = hashlib.sha256(b"network 1").hexdigest()
    assert ran.waited == [[], [], [f"{first}.pt"]]
    _nothing_waits(ran)


@pytest.mark.parametrize("line", ["drop all bars", "undo"])
def test_the_network_goes_there_and_back_with_the_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    """The bar is typed in the third session and taken off in the fourth."""
    third, fourth = (_WORSE._replace(types=[typed]) for typed in (_ANT, line))
    ran = _play(tmp_path, monkeypatch, _FIRST, _LOSES_ANTS, third, fourth)
    assert ran.result.exit_code == 0, ran.result.output
    assert "Tries 2 and 3 are thrown out, and try 1 is the best now." in ran.said
    assert "Tries 2, 3 and 4 count again, and try 2 is the best now." in ran.said
    assert ran.network == b"network 2"
    assert ran.saved["description"] == "try 2"
    _nothing_waits(ran)


def test_a_try_the_bar_threw_out_as_it_came_wins_with_its_own_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _FIRST._replace(types=[_ANT])
    dropped = _WORSE._replace(types=["drop all bars"])
    ran = _play(tmp_path, monkeypatch, first, _LOSES_ANTS, dropped)
    assert "Tries 2 and 3 count again, and try 2 is the best now." in ran.said
    assert (ran.network, ran.saved["description"]) == (b"network 2", "try 2")


def test_a_run_that_ends_with_no_best_leaves_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = _play(tmp_path, monkeypatch, _LOSES_ANTS, _WORSE._replace(types=[_ANT]))
    assert ran.result.exit_code == 0, ran.result.output
    assert "Tries 1 and 2 are thrown out, and the base is the best again." in ran.said
    assert ran.network is None
    assert "no network was saved: no try won" in ran.said
    assert not (ran.folder / "best.json").exists()
    _nothing_waits(ran)


def test_a_network_the_agent_wrote_itself_still_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The best moves to it, away from a try that left one."""
    own = _FIRST._replace(own=True)
    ran = _play(tmp_path, monkeypatch, own, _LOSES_ANTS, _WORSE._replace(types=[_ANT]))
    assert ran.saved["description"] == "try 1"
    assert ran.network is None
    why = "the winner is the agent's own network, which this version does not save"
    assert f"no network was saved: {why}" in ran.said


def test_two_tries_with_the_same_network_are_told_apart_by_their_scores_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    same = _LOSES_ANTS._replace(network=b"the same")
    first = _FIRST._replace(network=b"the same")
    ran = _play(tmp_path, monkeypatch, first, same, _WORSE._replace(types=[_ANT]))
    assert (ran.network, ran.saved["description"]) == (b"the same", "try 1")


def test_with_no_room_on_the_disk_the_run_says_which_network_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(saved_model, "FREE_BYTES", 2**60)
    ran = _play(tmp_path, monkeypatch, _FIRST, _LOSES_ANTS, _WORSE._replace(types=[_ANT]))
    assert ran.result.exit_code == 0, ran.result.output
    assert ran.waited == [[], [], []]
    why = f"under {saved_model.FREE_BYTES // 2**30} GB were free on the disk"
    assert ran.saved["description"] == "try 1"
    assert ran.network is None
    assert f"the network of try 1 could not be kept ({why}): only its code is left" in caplog.messages
    assert f"no network was saved: the winning try's could not be kept ({why})" in ran.said


def test_in_a_script_no_network_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    best = _Session(50, 80, 100)
    ran = _play(tmp_path, monkeypatch, _FIRST, _LOSES_ANTS, _WORSE, best, terminal=False)
    assert ran.result.exit_code == 0, ran.result.output
    assert ran.waited == [[], [], [], []]
    assert ran.network == b"network 4"


class _Exited(SystemExit):
    pass


def _press_ctrl_c() -> None:
    raise KeyboardInterrupt


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, bool]]:
    """Of each keeper of networks: where the sessions stage theirs, and whether the others wait."""
    seen: list[tuple[Path, bool]] = []
    real = saved_model.Networks.__init__

    def noted(self: saved_model.Networks, staged: Path, *, typing: bool) -> None:
        seen.append((staged.parent, typing))
        real(self, staged, typing=typing)

    monkeypatch.setattr(saved_model.Networks, "__init__", noted)
    return seen


@pytest.mark.parametrize("how", ["a typed stop", "a Ctrl-C", "a crash"])
def test_however_the_run_ends_no_network_waits_behind_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, made: list[tuple[Path, bool]], how: str
) -> None:
    """A typed stop ends the process where it stands, and nothing behind it clears up."""
    ends = []

    def left() -> list[Path]:
        waiting = tmp_path.glob(f"dot/runs/*/{saved_model.WAITING}")
        return [folder for folder in (made[0][0], *waiting) if folder.exists()]

    def exits(code: int) -> None:
        ends.append(left())
        raise _Exited(code)

    def crashes(result: RunResult) -> RunResult:
        raise RuntimeError("the memory is gone")

    monkeypatch.setattr(os, "_exit", exits)
    last = _WORSE
    if how == "a typed stop":
        last = _WORSE._replace(types=["stop"])
    elif how == "a Ctrl-C":
        last = _WORSE._replace(does=_press_ctrl_c)
    given = {"ends": crashes} if how == "a crash" else {}
    ran = _play(tmp_path, monkeypatch, _FIRST, _LOSES_ANTS, last, **given)

    assert len(ran.waited[-1]) == 1
    assert ends == ([[]] if how == "a typed stop" else [])
    assert left() == []
    # The second try is the best as the run ends.
    assert ran.network == b"network 2"


@pytest.mark.parametrize("how", ["a typed stop", "a Ctrl-C"])
def test_a_stop_as_a_new_best_is_written_leaves_the_network_of_the_best_that_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Its network is in place a moment before the run calls that try its best."""
    chats: list[RunController] = []
    begin, write = RunController.__init__, cli_module._write_experiment_notebook

    def noted(self: RunController, **given: Any) -> None:
        begin(self, **given)
        chats.append(self)

    def stopped(exp: Experiment, **given: Any) -> Any:
        if exp.iteration == 2 and given["is_best"]:
            if how == "a Ctrl-C":
                raise KeyboardInterrupt
            chats[-1].submit_line("stop")
        return write(exp, **given)

    def exits(code: int) -> None:
        raise _Exited(code)

    monkeypatch.setattr(os, "_exit", exits)
    monkeypatch.setattr(RunController, "__init__", noted)
    monkeypatch.setattr(cli_module, "_write_experiment_notebook", stopped)
    ran = _play(tmp_path, monkeypatch, _FIRST, _Session(55, 70, 90), notebooks="best")

    assert "best: try 1 (" in ran.said
    assert ran.network == b"network 1"
    _nothing_waits(ran)


def test_a_stop_right_behind_a_bar_leaves_the_network_of_the_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exits(code: int) -> None:
        raise _Exited(code)

    monkeypatch.setattr(os, "_exit", exits)
    bar, stop = (_WORSE._replace(types=[line]) for line in (_ANT, "stop"))
    ran = _play(tmp_path, monkeypatch, _FIRST, _LOSES_ANTS, bar, stop)
    assert "best: try 1 (" in ran.said
    assert ran.network == b"network 1"


@pytest.mark.parametrize(
    ("rows", "flags", "terminal", "wait"),
    [
        ({"ant": 60, "bee": 60}, (), True, True),
        ({"ant": 60, "bee": 60}, (), False, False),
        ({"ant": 58, "bee": 58}, (), True, False),
        ({str(n): 6 for n in range(25)}, ("--labels-as", "numbers"), True, False),
    ],
    ids=["at a terminal", "in a script", "no class with 30 holdout photos", "a number"],
)
def test_the_others_wait_only_where_a_typed_line_can_move_the_best(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    made: list[tuple[Path, bool]],
    rows: dict[str, int],
    flags: tuple[str, ...],
    terminal: bool,
    wait: bool,
) -> None:
    if terminal:
        _terminal(monkeypatch)
    # The numbers' photos are alike, and that asks for a yes of its own.
    typed = "yes\nyes\n" if terminal else None
    result, calls = _photo_run(tmp_path, monkeypatch, _Weighs([]), *flags, rows=rows, typed=typed)
    assert len(calls) == 1, result.output
    assert [typing for _, typing in made] == [wait]


@pytest.mark.parametrize(
    ("mark", "direction", "score"),
    [
        ({}, "maximize", 0.75),
        ({}, "minimize", -0.75),
        ({"failed_eval": "finds clearly fewer"}, "maximize", 0.75),
        ({"critic_rejected": "reads the answers"}, "maximize", None),
        ({"over_budget": 80.0}, "maximize", None),
        ({}, None, None),
    ],
    ids=["scored", "lower is better", "thrown out", "a leak", "too dear", "failed"],
)
def test_a_network_is_kept_for_a_try_that_a_line_can_let_win(
    mark: dict[str, Any], direction: str | None, score: float | None
) -> None:
    tried = fx.passed([], 0.75)
    assert tried.result is not None
    assert tried.result.metrics is not None
    metrics = tried.result.metrics.model_copy(update={"direction": direction})
    result = tried.result.model_copy(update={"metrics": metrics if direction else None})
    tried.candidate.changes.update(mark)
    assert cli_module._can_win(tried.model_copy(update={"result": result})) == score


def test_the_next_photo_run_clears_what_one_left_that_was_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left = tmp_path / "dot" / "runs" / "cut" / saved_model.WAITING
    left.mkdir(parents=True)
    (left / saved_model._HELD).touch()
    (left / "0a1b.pt").write_bytes(b"x" * 3 * 2**20)

    ran = _play(tmp_path, monkeypatch, _FIRST)
    assert not left.exists()
    assert f"removed 1 network (3.0 MB) that a run left in {left} when it was cut off" in ran.said
