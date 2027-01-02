"""Which table of an unpacked dataset a run gets: one file, or the train and the test file that came
with it.

``expect_a_table`` goes by the names of the files alone, so it can stand in front of a download.
``choose`` reads the tables too, and says in one line what it took, what it left out and why. Of a
form for answers, such as a sample submission, only the header is read: its answers are made up."""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import quote

import pandas as pd

from iterate.adapters.data.linking import (
    HOLDOUT_NAMES,
    IMAGE_SUFFIXES,
    SKIP_DIRS,
    TABLE_SUFFIXES,
    TRAIN_NAMES,
    side_of,
    words_of,
)
from iterate.adapters.data.tabular import ExcelFileError, read_table

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

# Fewer pictures than this can be the charts beside a table.
FEWEST_PHOTOS = 20

# What to do with files that no run reads, the kind that most likely holds the table first.
_HELPS = (
    (
        ".xlsx .xls .xlsm .xlsb .ods",
        "Download it, open the {} file you need in Excel, save the sheet as CSV (File, Save As) "
        "and pass that",
    ),
    (
        ".7z .rar .zip .gz .bz2 .xz .zst .tar .tgz",
        "Download it, unpack the {} file and pass the table in it",
    ),
    (
        ".sqlite .sqlite3 .db .sql .mdb",
        "Download it, save the table you need of the {} database as CSV and pass that",
    ),
    (
        ".json .jsonl .ndjson",
        "Download it, turn the {} file into a CSV, a row for each record, and pass that",
    ),
    (".txt", "If a {} file holds the table, name it in the link, as in {select}"),
)


class NoTable(ValueError):  # noqa: N818
    """There is no table for a run; the message says what is there and what helps."""


class Several(ValueError):  # noqa: N818
    """Somebody has to say which table to take. ``tables``: all of them, or those that the ``file``
    of a link can mean, or those with the column to predict. ``apart``: a table that belongs to
    the only one of these. ``out``: what is left out, each with why, and ``left_out`` is the
    sentence on that."""

    def __init__(
        self,
        tables: Sequence[Table],
        out: Sequence[str],
        *,
        file: str,
        target: str,
        apart: str = "",
    ) -> None:
        there = "your link leads to" if file else "it holds"
        many = f"{len(tables)} tables" if len(tables) > 1 else "one table"
        all_have_it = target and all(target in one.columns for one in tables)
        which = f" with a column {target}" if all_have_it else ""
        takes = "a run takes one"
        if apart:
            takes = f"{apart} starts with the same column. A run joins no tables, so it learns from "
            takes += f"{tables[0].name} alone"
        text = f"{there} {many}{which}, and {takes}{_left_out(out)}"
        super().__init__(_shown(text))
        self.tables, self.left_out = tuple(tables), _left_out(out)


@dataclass(frozen=True)
class Table:
    """A table as a run reads it. ``name``: its path in the folder."""

    path: Path
    name: str
    rows: int
    columns: tuple[str, ...]

    @property
    def size(self) -> str:
        wide = len(self.columns)
        return f"{self.rows:,} row{'s' * (self.rows > 1)}, {wide:,} column{'s' * (wide > 1)}"


@dataclass(frozen=True)
class Picked:
    """What a run gets: ``data`` alone, or ``train`` and ``holdout`` where the dataset brings its
    own split. ``told``: the line for the screen. ``missing``: the columns that a test file lacks,
    the likeliest one to predict first. ``because``: why it is that one, "" for a guess.
    ``judged``: how Kaggle judges the competition it comes from, in its words, and what that
    score is called here. ``labels``: the table with the labels of photos that the user named, where
    it lies in the dataset."""

    data: Path | None
    train: Path | None
    holdout: Path | None
    told: str
    missing: tuple[str, ...] = ()
    because: str = ""
    judged: tuple[str, str] = ("", "")
    labels: Path | None = None


def are_photos(names: Iterable[str], *, file: str = "") -> bool:
    """Whether a link leads to photos, by the names of the files. ``file``: what it names. A table
    beside them is one that is wanted; a form, a photo or a folder was open when it was copied. In
    the folder that it names twenty are enough too, if they are more than the tables there."""
    table = file[:-4] if _ending(file) == ".zip" else file  # so a competition has its tables
    if _ending(table) in (*TABLE_SUFFIXES, ".txt") and not is_form(table):
        return False
    kept = kept_names(names)
    for some in (kept, _named(kept, file) if file else []):
        photos = sum(_ending(name) in IMAGE_SUFFIXES for name in some)
        if photos >= FEWEST_PHOTOS and photos > len(_tables(some)):
            return True
    return False


def to_pick(names: Iterable[str], home: Path | None = None) -> str:
    """A table among these files that a link can name, "" where there is none. Where the files lie in
    ``home`` already it is one that can be read and has two columns."""

    def is_one(name: str) -> bool:
        try:
            return home is None or len(_read(home, name).columns) > 1
        except ValueError:
            return False

    return next(filter(is_one, sorted(_tables(kept_names(names)), key=_is_test)), "")


def expect_a_table(names: Iterable[str], *, file: str = "") -> None:
    """Raise what ``choose`` would where the names of the files say so already: no table, or no
    such ``file``. What a .zip among them holds is not known before it is opened."""
    kept = kept_names(names)
    try:
        _candidates(kept, file)
    except NoTable:
        if not any(_ending(name) == ".zip" for name in kept):
            raise


def choose(
    home: Path,
    *,
    file: str = "",
    target: str = "",
    ask: Callable[[Several], Table | None] | None = None,
) -> Picked | None:
    """The table or the split a run gets of the files in ``home``: the ``file`` that a link names,
    by its path there or its own name; the only table; a train and a test file with the same
    columns; a train file alone where its test file lacks some; the only table with the column
    ``target``; else the one that ``ask`` gives back. None where ``ask`` gives None, for stop.
    Where a train file cannot be used, nothing is taken unasked.

    Raises Several where there is nobody to ask, and NoTable where there is nothing to take."""
    names = kept_names(one.relative_to(home).as_posix() for one in home.rglob("*") if one.is_file())
    forms = {name: _header(home / name) for name in names if is_form(name)}
    some = once(home, _candidates(names, file))
    tables, out = _readable(home, some)
    if not tables:
        where = repr(file) if file else "it"
        others = _there([name for name in once(home, _tables(names)) if name not in some])
        raise NoTable(f"there is no table in {where} for a run: {_listed(out)}{others}")
    if file and len(tables) == 1:
        table, how = tables[0], "as your link says"
        tables, _ = _readable(home, [name for name in _tables(names) if _is_test(name)])
    else:
        unasked = not any(_is_train(name) for name in {*some} - {one.name for one in tables})
        if unasked and (picked := _by_their_names(tables, forms, out)):
            return picked
        fit = [one for one in tables if target in one.columns] or tables
        apart = _apart_from(fit[0], tables) if len(fit) == 1 else ""
        several = Several(fit, out, file=file, target=target, apart=apart)
        if len(fit) == 1 and unasked and not apart:
            table, how = fit[0], f"the only one with a column {target}"
        elif ask is None:
            raise several
        elif asked := ask(several):
            table, how = asked, "as you said"
        else:
            return None
    test, missing, because = _missing(table, tables, forms)
    if missing:
        out.append(f"{test} has no column {missing[0]}")
    told = _shown(f"using {table.name}, {how}: {table.size}{_left_out(out)}")
    return Picked(table.path, None, None, told, missing, because)


def _by_their_names(
    tables: Sequence[Table], forms: Mapping[str, Sequence[str]], out: Sequence[str]
) -> Picked | None:
    """What a run gets where nobody has to say it: the only table, a train file with its test
    file, or a train file alone. ``out``: what is left out already, each with why."""
    made_up = [f"{name} has no true answers" for name in forms]
    if len(tables) == 1:
        left = [*out, *made_up]
        how = "the only table a run can use" if left else "the only CSV in it"
        told = f"using {tables[0].name}, {how}: {tables[0].size}{_left_out(left)}"
        return Picked(tables[0].path, None, None, _shown(told))
    tests = [one for one in tables if _is_test(one.name)]
    rest = [one for one in tables if not _is_test(one.name)]
    if len(rest) != 1 or not _is_train(rest[0].name):
        return None
    train = rest[0]
    _, missing, because = _missing(train, tests, forms)
    if not missing and not any({*one.columns} == {*train.columns} for one in tests):
        return None
    why = {one.name: _why_not(one, train, missing) for one in tests}
    own = [one for one in tests if not why[one.name]]
    holdout = min(own, key=lambda one: HOLDOUT_NAMES.index(side_of(one.name)), default=None)
    left = [f"{x.name} {why[x.name] or 'is one more test file'}" for x in tests if x is not holdout]
    left = [*out, *left, *made_up]
    if holdout is None:
        told = _shown(f"using {train.name}: {train.size}{_left_out(left)}")
        return Picked(train.path, None, None, told, missing, because)
    told = (
        f"using {train.name} and {holdout.name}, the split it comes with: {train.rows:,} rows to "
        f"learn from, {holdout.rows:,} to score on, {len(train.columns):,} columns"
    )
    told = _shown(told + _left_out(left))
    return Picked(None, train.path, holdout.path, told, missing, because)


def _apart_from(answers: Table, tables: Sequence[Table]) -> str:
    """The table with what tells these answers, where they lie in a file of their own, as
    train_labels.csv does beside train_values.csv. "" where this one can be learned from alone."""
    for one in tables:
        alike = one is not answers and one.columns[0] == answers.columns[0]
        if alike and (_is_train(one.name) or (len(answers.columns) < 3 and not _is_test(one.name))):
            return one.name
    return ""


def _why_not(test: Table, train: Table, missing: Sequence[str]) -> str:
    """Why a run cannot score on this test file, to stand behind its name, "" where it can."""
    if missing and missing[0] not in test.columns:
        return f"has no column {missing[0]}"
    if {*test.columns} != {*train.columns}:
        return "has other columns"
    return f"repeats rows of {train.name}" if _repeats(test.path, train.path) else ""


def _repeats(test: Path, train: Path) -> bool:
    """Whether more than 1 in 10 of the first rows of a test file stand in the train file too. A
    model has learned their answers, so a score on them says nothing."""

    def rows(file: Path) -> Iterator[tuple[str, ...]]:
        # Not line by line: texts with line breaks share lines where no row is the same.
        with file.open(encoding="latin-1", newline="") as lines:
            each = filter(None, csv.reader(lines))
            # pandas writes the number of a row under no name, and each file has its own.
            first = 1 if next(each, [""])[0] == "" else 0
            yield from (tuple(row[first:]) for row in each)

    try:
        some = {*islice(rows(test), 1_000)}
        return len(some.intersection(rows(train))) * 10 > len(some)
    except csv.Error:  # a cell longer than this reader takes
        return False


def _lacks(test: Table, table: Table) -> list[str]:
    """The columns of a table that a test file does not have."""
    gone = [name for name in table.columns if name not in test.columns]
    return [name for name in gone if "Unnamed: " not in name]


def _missing(
    table: Table, tables: Sequence[Table], forms: Mapping[str, Sequence[str]]
) -> tuple[str, tuple[str, ...], str]:
    """The test file that goes with this table, the columns it lacks, the likeliest one to predict
    first, and why it is that one, "" where that is a guess among several. A form for answers tells
    it, else it is the last. Empty where there is no such file."""
    found = []
    for test in tables:
        if not _is_test(test.name):
            continue
        gone = _lacks(test, table)
        shared = len({*test.columns} & {*table.columns})
        others = {*words_of(test.name)} ^ {*words_of(table.name)}
        alike = others <= {*TRAIN_NAMES, *HOLDOUT_NAMES}
        # Half of its columns will do for test.csv beside train.csv. Another name needs them all.
        if gone and shared * (2 if alike else 1) >= len(test.columns):
            found.append((alike, shared, test, gone))
    if not found:
        return "", (), ""
    *_, test, gone = max(found, key=lambda one: one[:2])
    asked = {column: form for form, columns in forms.items() for column in columns}
    first, because = [column for column in gone if column in asked], ""
    if len(gone) == 1:
        because = f"{test.name} has every column but this one"
    elif len(first) == 1:
        because = f"{asked[first[0]]} asks for it and {test.name} does not have it"
    missing = (*first, *(column for column in gone[::-1] if column not in asked))
    return test.name, missing, _shown(because)


def _left_out(out: Sequence[str]) -> str:
    if not out:
        return ""
    return f". {_listed(out)}, so {'it is' if len(out) == 1 else 'they are'} left out"


# ─── By the names of the files ─────────────────────────────────────────────


def kept_names(names: Iterable[str]) -> list[str]:
    """The names without what a Mac, Windows or a notebook leaves in a folder, top folder first."""
    litter = {*SKIP_DIRS, "_DS_Store", "Thumbs.db", "desktop.ini"}
    kept = [n for n in names if not any(p[:1] == "." or p in litter for p in n.split("/"))]
    return sorted(kept, key=lambda name: (name.count("/"), name))


def _candidates(names: Sequence[str], file: str) -> list[str]:
    """The tables a run may take: all of them, or those that ``file`` names."""
    some = _named(names, file) if file else names
    tables = _tables(some)
    if file and len(some) == 1 and _ending(some[0]) == ".txt":
        return [*some]
    if tables:
        return tables
    if file and (others := _there(_tables(names))):
        # Not that it is not there: an archive can be unpacked without its other kinds of files.
        why = "is no CSV"
        if some and is_form(some[0]):
            why = "is a sample submission, and its answers are made up"
        elif not some and _ending(file) in (*TABLE_SUFFIXES, ".txt"):
            why = "is not in it"
        raise NoTable(f"{file!r} {why}{others}")
    if not names:
        raise NoTable("there is no file in it")
    kinds = {_ending(name) for name in names}
    ways = (
        way.format(one, select=_select([name for name in names if _ending(name) == one]))
        for each, way in _HELPS
        for one in each.split()
        if one in kinds
    )
    way = next(ways, "Download it, turn the table you need into a CSV and pass that")
    if kinds <= IMAGE_SUFFIXES:
        way = f"A link needs {FEWEST_PHOTOS} photos. Download it and pass its folder with --data"
    what = "CSV to learn from" if any(map(is_form, names)) else "CSV"
    raise NoTable(f"there is no {what} in it, only {_held(names)}. {way}")


def _select(names: Sequence[str]) -> str:
    """How a link names one of these files, as Kaggle writes it: the first that is no test file."""
    return f"?select={quote(min(names, key=_is_test), safe='')}"


def _named(names: Sequence[str], file: str) -> list[str]:
    """The files that ``file`` means: one by its path or its own name, or all in a folder."""

    def plain(name: str) -> str:
        # A disk, an archive and an address can write one name in two ways.
        return unicodedata.normalize("NFC", name).casefold().strip("/")

    # What a zip in the archive holds lies in a folder with its name.
    asked = plain(file).removesuffix(".zip")
    found = [name for name in names if f"{plain(name)}/".startswith(f"{asked}/")]
    return found or [name for name in names if plain(PurePosixPath(name).name) == asked]


def _tables(names: Iterable[str]) -> list[str]:
    return [name for name in names if _ending(name) in TABLE_SUFFIXES and not is_form(name)]


def is_form(name: str) -> bool:
    """Whether a table is a form for answers, as sample_submission.csv is. Many submissions, as in
    submissions.csv, are data, and so is a subset."""
    stem = PurePosixPath(name).stem.lower()
    its = re.search(r"subm+ission(?!s)|submit(?!t)|sample[ _-]?sub$", stem)
    return its is not None and _ending(name) in TABLE_SUFFIXES


def _is_train(name: str) -> bool:
    return side_of(name) in TRAIN_NAMES


def _is_test(name: str) -> bool:
    return side_of(name) in HOLDOUT_NAMES


def _ending(name: str) -> str:
    return PurePosixPath(name).suffix.lower()


def _held(names: Sequence[str]) -> str:
    """What is there: a few files by their names, more of them by their kinds."""
    if len(names) <= 4:
        return _listed([PurePosixPath(name).name for name in names])
    kinds = Counter(_ending(name) or "without an ending" for name in names)
    said = [f"{many:,} {kind}" for kind, many in kinds.most_common(3)]
    others = len(names) - sum(many for _, many in kinds.most_common(3))
    return _listed([*said, f"{others:,} more"] if others else said)


def _there(tables: Sequence[str]) -> str:
    return f". The dataset holds {_listed(tables, most=10)}" if tables else ""


def _listed(words: Sequence[str], most: int = 4) -> str:
    if len(words) > most:
        words = [*words[: most - 1], f"{len(words) - most + 1:,} more"]
    return _shown(" and ".join(filter(None, [", ".join(words[:-1]), *words[-1:]])))


def _shown(text: str) -> str:
    """The text with nothing in it that breaks a line or moves the cursor, as a name can."""
    return "".join(sign if sign.isprintable() else " " for sign in text)


# ─── By what is in them ────────────────────────────────────────────────────


def once(home: Path, names: Sequence[str]) -> list[str]:
    """The names without a second one for the same file: an archive can hold it in two folders."""
    own = [PurePosixPath(name).name.casefold() for name in names]
    many = Counter(own)
    kept: dict[tuple[str, bytes], str] = {}
    for name, short in zip(names, own, strict=True):
        what = b""
        if many[short] > 1:
            with (home / name).open("rb") as file:
                what = hashlib.file_digest(file, "sha256").digest()
        kept.setdefault((short, what), name)
    return [*kept.values()]


def _readable(home: Path, names: Sequence[str]) -> tuple[list[Table], list[str]]:
    """The tables in these files, and the files that hold none for a run, each with why."""
    tables, out = [], []
    for name in names:
        try:
            tables.append(_read(home, name))
        except ValueError as why:
            out.append(f"{name} {why}")
    return tables, out


def _read(home: Path, name: str) -> Table:
    """The table in a file. Raises ValueError with what is wrong, to stand behind its name."""
    file = home / name
    try:
        # A run reads the table it takes again, and warns then.
        with warnings.catch_warnings(action="ignore"):
            table = read_table(file)
    except ExcelFileError:
        raise ValueError("is an Excel file") from None
    except pd.errors.EmptyDataError:
        raise ValueError("is empty") from None
    except ValueError as exc:
        raise ValueError(f"cannot be read as a CSV ({str(exc).strip()})") from None
    with file.open("rb") as raw:
        # Two bytes for a letter, as in UTF-16, read as names and cells all the same.
        if b"\0" in raw.read(100):
            raise ValueError("cannot be read as a CSV (is it in UTF-8?)")
    columns = tuple(map(str, table.columns))
    if table.empty:
        raise ValueError("has no rows")
    if len(columns) == 1 and not _is_test(name):
        raise ValueError("has only one column (commas, semicolons or tabs part the cells of a CSV)")
    return Table(file, name, len(table), columns)


def _header(form: Path) -> list[str]:
    """The names of the columns of a form for answers, with no row of it read."""
    with form.open(encoding="utf-8-sig", errors="replace") as lines:
        return next(csv.reader([lines.readline(100_000)]), [])


__all__ = [
    "NoTable",
    "Picked",
    "Several",
    "Table",
    "are_photos",
    "choose",
    "expect_a_table",
    "is_form",
    "kept_names",
    "once",
]
