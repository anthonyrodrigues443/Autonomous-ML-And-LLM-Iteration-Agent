"""What a table run asks its Eval Builder, shows at its pause and keeps, frozen.

Prompt runs and photo runs go through the same code, and the quality runs are measured on tables.
The expected file was recorded before the other two had evals; tests/fixtures/evals/README.txt
says how."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from iterate.core import eval_words, evals, operating
from iterate.core.eval_builder import EvalBuilder
from tests.unit import evals_fixtures as fx
from tests.unit import test_eval_builder as agent
from tests.unit.test_evals_pause import _pause

if TYPE_CHECKING:
    from collections.abc import Callable

    from iterate.core.evals import Evals, Look

pytestmark = pytest.mark.unit

FROZEN = Path(__file__).resolve().parent.parent / "fixtures" / "evals" / "table-runs.json"
TABLES: dict[str, Callable[[], Look]] = {
    "two labels": fx.leavers,
    "three labels": agent.three_labels,
    "a number": agent.a_number,
}
_USE = "I use it to visit everyone it marks"
_MISS = "they use it to: call them\nworse mistake: real {0}, said {1}, because a lost one is gone"
_ALARM = "worse mistake: real {1}, said {0}, because you drive there for nothing"
# Lines that code reads, on the screen of code's own evals.
_TYPED = (
    *("the other mistake is worse", "both are as bad", "main is accuracy", "main is precision"),
    *("group 1 must not get worse", "find at least 8 in 10 of group 1", "drop all bars"),
    *("main is f1", "watch nothing at all", "main is roc_auc", "I use it to call them", "help"),
)


def _screen(now: Evals, seen: Look) -> dict[str, Any]:
    shown = evals.lines(now, seen)
    return {
        "lines": [[head, [["".join(row)] for row in rows]] for head, rows in shown],
        "with nobody asked": [
            [head, ["".join(row) for row in rows]]
            for head, rows in evals.lines_unasked(now, seen, typing=False)
        ],
        "for a model": eval_words.screen(now, seen),
        "kept": now.kept(),
    }


def _model(seen: Look, asked: str) -> agent.Model:
    rule = {"rule": "group 1"}
    return agent.Model(
        question=asked.format(*(seen.pair or ("a", "b"))),
        means=["A: they left\nB: they stayed"],
        look=[("test_group", rule), ("look_at_column", {"column": "z"}), ("write_evals", {})],
        about="wish",
    )


def _sent(model: agent.Model) -> list[Any]:
    """Each call of the model with what is new in it: the messages behind those of the call
    before, and the tools where they are others."""
    out: list[Any] = []
    before: list[Any] = []
    tools: list[Any] = []
    for sent in model.sent:
        talk = [
            [m.role, m.content, [[call.name, call.arguments] for call in m.tool_calls]]
            for m in sent.messages
        ]
        pairs = enumerate(zip(talk, before, strict=False))
        same = next((n for n, (a, b) in pairs if a != b), len(before))
        offered = [[tool.name, tool.description, tool.parameters] for tool in sent.tools]
        new = {"step": sent.step, "after": same, "says": talk[same:], "most": sent.most}
        out.append(new | ({"tools": offered} if offered != tools else {}))
        before, tools = talk, offered
    return out


def _at_the_pause(seen: Look, *typed: str) -> str:
    model = _model(seen, _MISS)
    tally = operating.OperatingTally(operating.Harness.of("ollama", model.model, None))
    client = operating.RoleClient(model, operating.EVAL_BUILDER, tally)
    paused = _pause(seen, *typed, builder=cli_module._Builder(client, tally, None))
    return re.sub(r"\b\d+ s\b", "N s", paused.output)


def _all_of(name: str) -> dict[str, Any]:
    seen = TABLES[name]()
    code = evals.by_code(seen)
    said: dict[str, Any] = {"code": _screen(code, seen)}
    for line in _TYPED:
        answer = evals.read_reply(line, code, seen)
        shown = answer if isinstance(answer, evals.Evals) else None
        said[f"typed: {line}"] = repr(answer) if shown is None else _screen(shown, seen)["lines"]
        said[f"cannot be read: {line}"] = evals.can_read(code, seen, line)
    model = _model(seen, _MISS)
    now = EvalBuilder(model).write(seen, code)
    said["the agent"] = {"shows": _screen(now, seen), "is sent": _sent(model)}
    model = _model(seen, _ALARM)
    if seen.pair is not None:
        weighed = EvalBuilder(model).decide(now, seen, _USE)
        said["a use weighed"] = {"shows": _screen(weighed, seen), "is sent": _sent(model)}
    model = agent.Model(about="wish", look="group 1 must not get worse")
    read = EvalBuilder(model).read("the first group must stay as it is", now, seen)
    assert read.evals is not None
    said["own words"] = {"shows": _screen(read.evals, seen), "is sent": _sent(model)}
    said["the pause"] = _at_the_pause(seen, "help", "group 1 must not get worse", "undo", "yes")
    return said


@pytest.mark.parametrize("name", TABLES)
def test_a_table_run_asks_shows_and_keeps_what_it_did(name: str) -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    now = json.loads(json.dumps(_all_of(name), ensure_ascii=False))
    assert [*now] == [*frozen[name]]
    for part, what in now.items():
        assert what == frozen[name][part], part
