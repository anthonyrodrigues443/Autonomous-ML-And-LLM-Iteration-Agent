"""Words for a terminal and its shell. A name in a stranger's file can hold signs that they obey."""

from __future__ import annotations

import os
import re
import shlex

# All but the tab and the line break.
_OBEYED = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def harmless(text: str) -> str:
    """The text without the signs that a terminal obeys."""
    return _OBEYED.sub("", text)


def for_a_shell(word: str) -> str:
    """The word as zsh and bash read it back, with the signs that a terminal obeys spelled out."""
    if word.isprintable():
        bare = shlex.quote(word)
        # zsh reads an open =ls as the path of ls.
        return f"'{bare}'" if bare[0] == "=" else bare

    def spelled(sign: str) -> str:
        # The bash of a Mac looks for an earlier command behind a ! in such quotes.
        plain = sign.isprintable() and sign not in "'\\!"
        return sign if plain else "".join(f"\\x{byte:02x}" for byte in os.fsencode(sign))

    return f"$'{''.join(map(spelled, word))}'"


__all__ = ["for_a_shell", "harmless"]
