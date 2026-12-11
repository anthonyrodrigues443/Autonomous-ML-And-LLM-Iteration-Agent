"""Where the chosen settings are written: the `settings:` block of prompts.yaml, after the
screen's and before the versions, `call:` beside it; and the one line the session's
opening cell prints, only where a settings search chose them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from iterate.core import codegen
from iterate.core.call_settings import CallSettings
from iterate.core.prompting import Prompt
from iterate.deliver import prompt_record
from iterate.targets.prompt import PromptTarget, settings_line
from tests.unit.prompt_fixtures import comments

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

MEDIUM = CallSettings(
    max_tokens=1024,
    temperature=None,
    effort="medium",
    thinking="adaptive",
    tool="auto",
    strict=True,
)


def _record(**kw: object) -> dict[str, object]:
    text = prompt_record.build(
        task="t",
        metric="f1",
        direction="maximize",
        model_under_test="m",
        baseline_prompt=Prompt(system="s", user_template="{input}"),
        baseline_score=0.7,
        history=[],
        call=MEDIUM.as_dict(),
        **kw,  # type: ignore[arg-type]
    )
    loaded: dict[str, object] = yaml.safe_load(text)
    return loaded


def test_the_settings_block_follows_the_screen_and_comes_before_the_versions() -> None:
    kept = _record(screen={"chosen": "x"}, settings={"chosen": {"label": "effort medium"}})
    keys = list(kept)
    assert (
        keys.index("call") < keys.index("screen") < keys.index("settings") < keys.index("versions")
    )
    assert kept["settings"] == {"chosen": {"label": "effort medium"}}


def test_a_run_with_no_search_has_no_settings_block() -> None:
    assert "settings" not in _record()


def test_the_opening_cell_prints_the_settings_line_only_when_given() -> None:
    plain = codegen.prompt_session_preamble()
    line = settings_line(MEDIUM)
    assert line == (
        "settings: thinks first at effort medium, up to 1,024 tokens (chosen by the settings "
        "search)"
    )
    searched = codegen.prompt_session_preamble(line)
    assert f"print({line!r})" in searched
    assert f"print({line!r})" not in plain
    assert searched.replace(f"print({line!r})\n", "") == plain


@pytest.mark.parametrize(("searched", "printed"), [(True, True), (False, False)])
def test_the_target_hands_the_session_the_line_only_after_a_search(
    tmp_path: Path, searched: bool, printed: bool
) -> None:
    target = PromptTarget(
        comments(tmp_path),
        metric="f1",
        task="t",
        target_backend="anthropic",
        target_model="claude-opus-5-5",
        run=None,
        settings=MEDIUM,
        settings_searched=searched,
    )
    assert (settings_line(MEDIUM) in target.session_preamble()) is printed
    assert (
        target.rescored_on(comments(tmp_path / "x"), target.baseline_prompt)._settings_searched
        is searched
    )
