"""The words of a command that a run prints, read back by real shells."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from iterate.utils.shell import for_a_shell, harmless

pytestmark = pytest.mark.unit

# Without what the user has set up in theirs.
_SHELLS = {"bash": ["bash", "--norc", "--noprofile", "-c"], "zsh": ["zsh", "-f", "-c"]}


def read_back(command: str, shell: str = "bash") -> list[str]:
    """The words that a program gets where this stands behind its name."""
    asks = [*_SHELLS[shell], f"printf '%s\\0' {command}"]
    got = subprocess.run(asks, capture_output=True, check=True).stdout
    return os.fsdecode(got).split("\0")[:-1]


_PRINTED = [
    *("Churn", "two words", "", "it's gone!", 'say "yes"', "\u5ba2\u6237", "a\\b", "a\\", "!!"),
    *("=ls", "~", "#1", "-x", "a=b", "50%", "*", "?select=a.csv", "[red]x", "{a,b}", "(x)"),
    *("$HOME", "`id`", "$(id)", "a;id", "a|b", "a&b", "<x>"),
]
_SPELLED_OUT = [
    *("its\nsmell", "a\tb", "a\rb", "\x1b[2Kx", "\x1b0f", "\x9b1G", "\x7f", "a\u00a0b"),
    *("it's\x1b!!", "\\\x1b\\", "$HOME\x1b`id`", '"\x1b"', "\x1b'; id; '", "\u202eevil"),
    os.fsdecode(b"caf\xe9"),
]


@pytest.mark.parametrize("shell", _SHELLS)
def test_a_shell_reads_back_every_word_as_it_was(shell: str) -> None:
    if shutil.which(shell) is None:
        pytest.skip(f"there is no {shell} here")
    words = [*_PRINTED, *_SPELLED_OUT]
    assert read_back(" ".join(map(for_a_shell, words)), shell) == words


def test_only_the_signs_that_a_terminal_obeys_are_taken_out() -> None:
    obeyed = [*map(chr, [*range(9), *range(11, 32), *range(127, 160)])]
    assert harmless("".join(obeyed)) == ""
    for text in ("a\tb\nc", "\u00a0caf\u00e9 \u5ba2\u6237", "[red]x"):
        assert harmless(text) == text


def test_no_sign_that_a_terminal_obeys_stands_in_a_command() -> None:
    assert all(for_a_shell(word).isprintable() for word in _SPELLED_OUT)
    # A shell that is typed into puts an earlier command in the place of an open !!.
    assert for_a_shell("it's\x1b!!") == r"$'it\x27s\x1b\x21\x21'"


def test_a_plain_word_stays_as_it_is() -> None:
    assert list(map(for_a_shell, ("Churn", "--drop", "my file.csv"))) == [
        "Churn",
        "--drop",
        "'my file.csv'",
    ]
