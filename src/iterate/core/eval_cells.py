"""The Eval Builder's own Python: a few cells on the training rows, before the first try. The
session is given no row, no name and no count of the holdout."""

from __future__ import annotations

import contextlib
import io
import itertools
import logging
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from iterate.core import codegen
from iterate.core.coder import _cell, _looks_truncated
from iterate.core.eval_words import can_be_told
from iterate.core.profile import MOST_ROWS, SEED
from iterate.prompts import PROMPTS

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from iterate.adapters.compute.kernel import CellResult, StatefulKernel
    from iterate.core.coder import Cell
    from iterate.core.evals import Look

log = logging.getLogger(__name__)

MOST_CELLS = 6
CELL_SECONDS = 20.0
# How many characters of an answer the model reads, and how many of them an error may take.
MOST_SHOWN, MOST_ERROR = 3_000, 1_000

_SAYS: dict[str, str] = PROMPTS["eval_builder"]["python"]

# The caps come first: a library reads them when it is loaded.
_OPENING = (
    "import os\n"
    "for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', "
    "'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):\n"
    "    os.environ.setdefault(_v, '1')\n"
    "import random, pandas as pd, numpy as np\n"
    "random.seed(42); np.random.seed(42)\n"
    # A table of more columns than this loses the ones in its middle.
    "pd.set_option('display.max_columns', 50)\n"
)
_COLOUR = re.compile(r"\x1b\[[0-9;]*m")


class Cells:
    """A session that starts with the first cell that runs. Its ``train`` holds the training
    rows the base was asked about, MOST_ROWS of them at most, with two columns more: ``said``
    names the one with the base's answers, ``missed`` the one that is 1 where the base is wrong
    or, where a number is predicted, says how far off it is."""

    def __init__(self, look: Look, kernel: Callable[[], StatefulKernel]) -> None:
        assert look.first is not None
        self._look, self._first, self._make = look, look.first, kernel
        self._kernel: StatefulKernel | None = None
        self._closed = False
        self._last = ""
        # The cells it ran, for the notebook.
        self.ran: list[Cell] = []

        self.target = look.target
        taken = {self.target, *map(str, look.dataset.train_features.columns)}
        self.said = _free("base_said", taken)
        self.missed = _free("off_by" if look.numbers else "wrong", taken)

        self.rows = len(self._first.rows)
        self._kept = np.arange(self.rows)
        if self.rows > MOST_ROWS:
            some = np.random.default_rng(SEED).choice(self.rows, MOST_ROWS, replace=False)
            self.rows, self._kept = MOST_ROWS, np.sort(some)

        self._type = "float64"
        # The labels of these rows a model may be told, in the type the session reads them in.
        # None for a number.
        self.labels: tuple[Any, ...] = ()
        if not look.numbers:
            truth, said = self._first.truth[self._kept], self._first.said[self._kept]
            # Both columns get one type, or a label the base never gives leaves one of them
            # numbers and the other text.
            read = _as_read(np.concatenate([truth, said])).dtype
            self._type = str(read) if is_numeric_dtype(read) else "str"
            told = np.array([x for x in pd.unique(truth) if can_be_told(x, look)], dtype=object)
            self.labels = tuple(_as_read(told, self._type).dropna().tolist())

    def run(self, code: str, seconds: float) -> str:
        """What the cell printed, or why it did not run. A cell gets ``seconds``, and never more
        than CELL_SECONDS. Raises nothing but KeyboardInterrupt."""
        if self._closed:
            return _SAYS["not_there"]
        if len(self.ran) == MOST_CELLS or seconds <= 0:
            return _SAYS["no_more"]
        try:
            refused = self._refused(code)
        except Exception:
            # Half of an emoji or a null character: Python cannot read it either.
            return _SAYS["unreadable"]
        try:
            return refused or self._answer(code, seconds)
        except Exception:
            log.debug("eval cells: no python", exc_info=True)
            self.close()
            return _SAYS["not_there"]

    def close(self) -> None:
        """May be called twice, and where no cell ran."""
        self._closed = True
        self._leave()

    def _leave(self) -> None:
        if self._kernel is not None:
            with contextlib.suppress(Exception):
                self._kernel.close()
            self._kernel = None

    def _refused(self, code: str) -> str:
        """Why a cell is not run, or "" where it is."""
        code.encode()
        if not _what_runs(code):
            return _SAYS["empty"]
        if cut := _looks_truncated(code):
            return _SAYS["cut"].format(error=cut)
        if codegen.runs_installer(code) is not None:
            return _SAYS["installer"]
        # Once another cell has run, the same one can give something else.
        return _SAYS["again"] if _what_runs(code) == self._last else ""

    def _answer(self, code: str, seconds: float) -> str:
        """What the model reads of a cell that is run."""
        if self._kernel is None:
            self._kernel = self._make()
            self._kernel.start({codegen.TRAIN_CSV: self._train_csv()})
            self._open(self._kernel, seconds)
        limit = min(CELL_SECONDS, seconds)
        result = self._kernel.run_cell(code, timeout=limit)
        self._last = _what_runs(code)
        notes = []
        if result.ended:
            # It may be the cell before this one that ended it.
            self._last = ""
            notes.append(_SAYS["ended"])
        elif result.timed_out:
            notes.append(_SAYS["too_long"].format(seconds=max(1, round(limit))))
        if result.restarted:
            # A cell can have written over the file of this session.
            self._leave()
            notes.append(_SAYS["restarted"])
        ran, told = _cell(code, result, "agent"), "\n".join(notes)
        if told:
            said = {"type": "stream", "name": "stderr", "text": f"{told}\n"}
            ran = replace(ran, outputs=[*ran.outputs, said])
        self.ran.append(ran)
        return _shown(result, told)

    def _open(self, kernel: StatefulKernel, seconds: float) -> None:
        """Set the caps and the seeds and read ``train``."""
        types = {self.target: self._type, self.said: self._type}
        opening = f"{_OPENING}train = pd.read_csv({codegen.TRAIN_CSV!r}, dtype={types})"
        result = kernel.run_cell(opening, timeout=seconds)
        if not result.ok:
            raise RuntimeError(f"the opening cell did not run: {result.error}")

    def _train_csv(self) -> bytes:
        first, kept = self._first, self._kept
        train = self._look.dataset.train_features.iloc[first.rows[kept]].copy()
        train[self.target] = first.truth[kept]
        train[self.said] = first.said[kept]
        missed = first.missed()[kept]
        train[self.missed] = missed if self._look.numbers else missed.astype(int)
        file: str = train.to_csv(index=False)
        return file.encode()


def _free(name: str, taken: Collection[str]) -> str:
    """``name``, or the first of name_2, name_3 and so on that is not taken."""
    others = (f"{name}_{n}" for n in itertools.count(2))
    return next(x for x in itertools.chain([name], others) if x not in taken)


def _as_read(labels: np.ndarray, dtype: str | None = None) -> pd.Series:
    """Each of these labels once, as pandas reads it from a file."""
    file = pd.Series(pd.unique(labels), name="label").to_csv(index=False)
    # A label can be a blank.
    return pd.read_csv(io.StringIO(file), dtype=dtype, skip_blank_lines=False)["label"]


def _what_runs(code: str) -> str:
    """A cell without its empty lines and its comments."""
    lines = (line.rstrip() for line in code.splitlines())
    return "\n".join(line for line in lines if line and not line.lstrip().startswith("#"))


def _shown(result: CellResult, told: str) -> str:
    """What a cell printed and what its last line gives, as a notebook shows them, then its
    error and what is ``told`` of it. Only what it printed is cut to fit."""
    texts = []
    for output in result.outputs:
        if "data" in output:
            texts.append(output["data"].get("text/plain", "") + "\n")
        elif output.get("name") == "stdout":
            texts.append(output["text"])
    printed = "".join(texts).strip("\n")
    end = "\n".join(filter(None, [_error(result)[-MOST_ERROR:], told]))
    room = MOST_SHOWN - len(end) - 1
    if len(printed) > room:
        mark = "\n" + _SAYS["cut_here"]
        printed = printed[: room - len(mark)] + mark
    if not printed and not end:
        # A magic that fails raises nothing.
        last = result.stderr.strip().rpartition("\n")[2]
        return last if last.startswith("UsageError") else _SAYS["nothing"]
    return "\n".join(filter(None, [printed, end]))


def _error(result: CellResult) -> str:
    """The lines of the cell an error came from, and what the error says. The lines of a
    library are left out: they name folders of the user's machine."""
    frames = [
        _COLOUR.sub("", frame).strip("\n")
        for output in result.outputs
        if output["type"] == "error"
        for frame in output["traceback"]
    ]
    own = [frame for frame in frames[:-1] if frame.startswith("Cell In")]
    return "\n".join([*own, *frames[-1:]]) or result.error or ""
