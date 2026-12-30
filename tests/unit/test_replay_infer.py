"""The trial of who names the column to predict: its tables, what it counts, and what it asks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from evals import replay_infer
from iterate.core import eval_builder
from iterate.llm import factory
from iterate.schemas.llm import ChatResponse

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


class _Says:
    model = "stand-in"

    def __init__(self, reply: str) -> None:
        self.reply, self.asked = reply, 0

    def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        self.asked += 1
        return ChatResponse(model=self.model, content=self.reply)


def test_the_made_up_tables_come_in_two_orders_with_their_column_and_their_line() -> None:
    tables = list(replay_infer.made_up())
    assert len(tables) == 48
    first, again = tables[0], tables[1]
    assert (first[0], again[0]) == replay_infer.ORDERS
    assert first[1] == again[1]
    assert list(first[2].columns) != list(again[2].columns)
    assert set(first[2].columns) == set(again[2].columns)
    assert all(right in frame.columns and line for _, _, frame, right, line in tables)


def test_the_page_counts_the_model_and_code_apart() -> None:
    pick = replay_infer.Pick("shuffled", "shop", "sold", "sold", "", 4.0, "price", False)
    wrong = replay_infer.Pick("shuffled", "farm", "ill", "", "", 6.0, "herd", True)
    assert replay_infer.page([pick, wrong]) == [
        "shuffled: the model 1 of 2, code alone 0. Code was sure of 1, 1 of them wrong. Half of "
        "the questions took under 5 s",
        "  shuffled, farm: no answer, it is ill.",
    ]


def test_a_table_of_your_own_is_asked_beside_the_made_up_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    file, kept = tmp_path / "shop.csv", tmp_path / "picks.json"
    file.write_text("colour;sold\n" + "red;1\nblue;0\n" * 20, encoding="utf-8")
    model = _Says("predict: sold, because it is what the shop wants to know.\nalso possible: none")
    monkeypatch.setattr(factory, "build_client", lambda *args, **kwargs: model)
    monkeypatch.setattr(replay_infer, "made_up", lambda: iter(()))

    asked = ["m", "--table", str(file), "sold", "what will sell", "--json", str(kept)]
    assert replay_infer.main(asked) == 0

    assert "your tables: the model 1 of 1" in capsys.readouterr().out
    pick = json.loads(kept.read_text(encoding="utf-8"))["picks"][0]
    assert (pick["table"], pick["model"], model.asked) == ("shop.csv", "sold", 1)
    with pytest.raises(SystemExit):
        replay_infer.main(["m", "--table", str(file), "price", "what will it cost"])


def test_it_asks_as_a_run_does() -> None:
    assert replay_infer.pick_target is eval_builder.pick_target
