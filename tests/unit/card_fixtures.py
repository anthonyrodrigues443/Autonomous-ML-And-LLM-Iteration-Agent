"""Claude's Models API records as a test reads them, so no test reaches the network.

The files are the records Anthropic's Models API served on 2026-12-09, unedited.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from iterate.llm.claude_models import Served

CARDS = Path(__file__).resolve().parent.parent / "fixtures" / "model_cards"


def card_names() -> list[str]:
    return sorted(path.stem for path in CARDS.glob("*.json"))


def card(model: str) -> dict[str, Any] | None:
    """The record of ``model``, matched by the longest file name it starts with, as an
    alias like claude-haiku-4-5 is served under its dated ID; None for a model with no
    record here."""
    matches = [name for name in card_names() if model.startswith(name)]
    if not matches:
        return None
    loaded: dict[str, Any] = json.loads((CARDS / f"{max(matches, key=len)}.json").read_text())
    return loaded


def served(model: str | None) -> Served | None:
    """What the key check reads for ``model``: its names and its record, or None when no
    model was asked for or none is kept here."""
    if model is None or (found := card(model)) is None:
        return None
    return Served([model, str(found["id"])], found)


def with_fields(model: str, **changes: Any) -> dict[str, Any]:
    """The record of ``model`` with top-level fields changed, for a lifecycle a test
    needs."""
    found = card(model)
    assert found is not None, model
    return {**found, **changes}
