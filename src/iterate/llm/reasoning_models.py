"""Models under test that reason before they answer, on providers other than Anthropic.

A prompt run allows an answer 64 tokens, and these spend them reasoning, so every
record comes back unusable and is still billed. Refused before anything is written
until Day 8 makes them callable. Kept apart from the clients so the refusal needs no
provider's library.
"""

from __future__ import annotations

# By provider: the model IDs, and the prefixes every ID of a family starts with.
_NAMED: dict[str, frozenset[str]] = {
    "groq": frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"}),
}
_FAMILIES: dict[str, tuple[str, ...]] = {
    "openai": ("gpt-5",),
}
# A model on the same provider that answers inside the cap.
_INSTEAD: dict[str, str] = {
    "groq": "qwen/qwen3.8-27b answers in 26 tokens",
    "openai": "gpt-4.1-mini or gpt-4o-mini",
}


def refused(provider: str, model: str) -> str | None:
    """Why a prompt run does not call this model on this provider yet, or None."""
    name = model.strip()
    wanted = name.lower()
    named = wanted in _NAMED.get(provider, frozenset())
    family = next((p for p in _FAMILIES.get(provider, ()) if wanted.startswith(p)), None)
    if not named and family is None:
        return None
    callable_later = f"the {family} models" if family is not None else "these"
    return (
        f"{provider} {name} reasons before it answers, and a prompt run allows an answer 64 "
        "tokens, so every record would come back unusable. Day 8 makes "
        f"{callable_later} callable; pick another model for now ({_INSTEAD[provider]})"
    )


__all__ = ["refused"]
