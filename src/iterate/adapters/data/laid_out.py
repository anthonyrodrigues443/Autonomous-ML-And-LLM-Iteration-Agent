"""The photos of an unpacked dataset, laid out the way the folder rules read them.

``linking`` proves which label a photo has or refuses the folder, and it refuses most of what people
upload: test photos without labels beside the train folder, folders in folders, a whole folder a
second time, a form for answers that names the photos like a label table. ``lay_out`` asks first
where the labels are, in a table or in the names of the folders. Then it makes a second folder out
of hard links with the photos that this source labels, and says what it left out. The dataset itself
stays as it came, and what each photo is called is decided by ``linking`` alone."""

from __future__ import annotations

import contextlib
import filecmp
import functools
import os
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from iterate.adapters.data.kaggle import half
from iterate.adapters.data.linking import (
    ACCEPT,
    AMOUNT_NAMES,
    CLASS_NAMES,
    HOLDOUT_NAMES,
    IMAGE_SUFFIXES,
    ON_KAGGLE,
    PAUSE,
    TABLE_SUFFIXES,
    TRAIN_NAMES,
    all_apart,
    counts_rows,
    found_by_path,
    has_split,
    key_strings,
    named_targets,
    pick_target,
    read_table,
    side_of,
)
from iterate.adapters.data.unpacked import NoTable, is_form, kept_names, once

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

# The folder beside a dataset in which its photos are laid out. No dataset can have a dot.
WHERE = "photos.1"
# The line names so many of the things that are left out. So many columns of a table are looked
# through for the names of the photos, and so many of its rows for their paths.
TOLD, READ, TRIED = 8, 8, 1_000
# The share of the train photos that a table has to label, beside class folders and without them,
# and the share of its photos that have to be of one side for a table of that side.
HALF, FEW, MOST = 0.5, 0.1, 0.8
# What a folder can be called that holds the photos of every class.
ALL = frozenset(
    ["image", "images", "img", "imgs", "photo", "photos", "picture", "pictures", "data", "dataset"]
)
# What the folder rules call the two sides of a split.
TRAIN, TEST = TRAIN_NAMES[0], HOLDOUT_NAMES[0]

Parts = tuple[str, ...]


@dataclass(frozen=True)
class LaidOut:
    """``folder``: what a run gets. ``told``: the line for the screen. ``labels``: the table that the
    user named, where it lies in the dataset and so in the folder too."""

    folder: Path
    told: str
    labels: Path | None = None


def lay_out(
    home: Path, *, labels: Path | None = None, key: str | None = None, target: str | None = None
) -> LaidOut:
    """The folder for a run on the photos in ``home``, made where none stands as it should.
    ``labels``, ``key`` and ``target``: the table and its columns, where the user names them."""
    names = kept_names(files_in(home))
    photos = [name for name in names if _ending(name) in IMAGE_SUFFIXES]
    if not photos:
        raise NoTable("there are no photos in it")
    mine = _named_by(home, labels)
    forms = [name for name in names if is_form(name) and name != mine]
    tables = [name for name in names if _ending(name) in TABLE_SUFFIXES and name not in forms]
    tables = once(home, tables)
    masks = _masks(photos)
    twice = _copies(home, [name for name in photos if name not in masks])
    places = {name: (*name.split("/"),) for name in photos if name not in masks | twice}
    read, broken = _read(
        home, [mine] if mine else tables, [*map(_parts, photos)], key, target, sure=bool(mine)
    )
    where = _stepped_through(places)
    # A few pictures beside the folders, as a logo, have no label where no table names them.
    known = set[str]().union(*(table.every for table in read.values()))
    beside = {name for name, at in where.items() if len(at) == 1 and _plain(name) not in known}
    beside = beside if len(beside) < FEW * len(where) else set()
    where = _stepped_through({name: at for name, at in places.items() if name not in beside})
    more = _beside_the_split(where, known)
    where = _stepped_through({name: at for name, at in where.items() if at[0] not in more})
    chosen = _choose(where, read, mine)
    used = sum(at[0] not in chosen.aside for at in where.values())
    gone = chosen.aside.keys() - chosen.stay
    tops = {name: at[0] for name, at in where.items() if at[0] not in gone}
    kept = {name: places[name] for name in tops}
    # Again: of one side alone the classes are the top folders.
    its = _layout(read, chosen, tops, _stepped_through(kept))
    if chosen.source:
        cut = _in_front([at[:-1] for at in kept.values()])
        *above, last = (
            _layout(read, chosen, tops, {name: at[n:] for name, at in kept.items()}, n)
            for n in range(cut + 1)
        )
        # Where more rows find their photo so, only the folders go that hold all of the photos.
        its = max(its, last, key=lambda one: _found(read, chosen, one))
        # Where rows name such a folder it stays: one of another folder is about another photo. With
        # a split the sides are in its place.
        for other in above * (not chosen.sides):
            its = other if 0 < _found(read, chosen, other) != _found(read, chosen, its) else its
    laid = its.photos | its.tables
    folder = home.parent / WHERE / home.name  # its name gets into a run's records
    if not _stands(home, folder, laid):
        _link(home, folder, laid)
    unused = broken | chosen.unused | its.same
    aside = more | chosen.aside
    left = [f"{one} ({_photos(many)}, {why})" for one, (many, why) in aside.items()]
    left += [f"{_photos(len(beside))} beside the folders"] * bool(beside)
    left += [f"{len(masks):,} mask{'s' * (len(masks) != 1)} of other photos"] * bool(masks)
    left += [f"{_photos(len(twice))} in it a second time"] * bool(twice)
    left += [f"{name} ({unused[name]})" for name in tables if name in unused]
    left += [f"{name} (a form for answers)" for name in forms]
    if len(left) > TOLD:
        left[TOLD - 1 :] = [f"{len(left) - TOLD + 1:,} more"]
    told = f"{_photos(used)}. Left out: {'; '.join(left)}" if left else _photos(used)
    ours = next((folder.joinpath(*at) for at, name in its.tables.items() if name == mine), None)
    return LaidOut(folder, told, ours)


def _beside_the_split(where: Mapping[str, Parts], known: set[str]) -> dict[str, tuple[int, str]]:
    """The folders beside the one that holds both the train and the test folder, each with how many
    photos it has and why it goes. None where a table names their photos, or where no table names
    those of the split and it has no class folders or few photos: then they can be the classes."""
    sides: dict[str, set[str]] = defaultdict(set)
    for at in where.values():
        sides[at[0]].add(_side(at[1:2]) if len(at) > 2 else "")
    whole = [top for top, its in sides.items() if {TRAIN, TEST} <= its]
    if len(whole) != 1:
        return {}
    ours = {name: at for name, at in where.items() if at[0] == whole[0]}
    others = {name: at for name, at in where.items() if name not in ours}
    few = len(others) > MOST * len(where) or not any(len(at) > 3 for at in ours.values())
    if (few and not any(_plain(name) in known for name in ours)) or any(
        len(at) == 1 or _side(at[:1]) or _plain(name) in known for name, at in others.items()
    ):
        return {}
    many = Counter(at[0] for at in others.values())
    return {top: (many[top], "neither train nor test") for top in many}


def _parts(name: str) -> Parts:
    return (*name.split("/"),)


def _in_front(folders: Sequence[Parts]) -> int:
    """How many folders stand in front of all of these."""
    low, high = min(folders), max(folders)
    both = enumerate(zip(low, high, strict=False))
    return next((n for n, (one, other) in both if one != other), min(len(low), len(high)))


def _named_by(home: Path, labels: Path | None) -> str:
    """The table of the user by its name in the dataset, or by its whole path where it lies outside,
    "" for none."""
    if labels is None:
        return ""
    its, home = labels.resolve(), home.resolve()
    return its.relative_to(home).as_posix() if its.is_relative_to(home) else str(its)


@dataclass(frozen=True)
class _Layout:
    """The ``photos`` and the ``tables``, each by its place in the new folder, and why a table gets
    none there: because another one has the ``same`` name."""

    photos: dict[Parts, str]
    tables: dict[Parts, str]
    same: dict[str, str]


def _layout(
    read: Mapping[str, _Table],
    chosen: _Chosen,
    tops: Mapping[str, str],
    where: Mapping[str, Parts],
    cut: int | None = None,
) -> _Layout:
    """With ``cut`` a table keeps its place in the dataset, so many folders less. Without it one whose
    paths lead out of its folder takes this folder along, and the others stand at the top."""
    photos = {(chosen.sides.get(tops[x], at[0]), *at[1:]): x for x, at in where.items()}
    tables: dict[Parts, str] = {}
    first: dict[str, str] = {}
    same: dict[str, str] = {}
    # The one with the labels before another one of its name.
    for name in sorted(read, key=lambda one: one not in chosen.source):
        if name in chosen.unused or Path(name).is_absolute():
            continue
        *folders, own = name.split("/")
        if cut is not None and not read[name].up:
            folders = folders[cut:]
        else:
            folders = folders[len(folders) - read[name].up :] * bool(read[name].rows)
        # By small letters: a Mac takes Labels.csv and labels.csv for one file.
        upper = first.setdefault("/".join([*folders, own]).casefold(), name)
        if upper == name:
            tables[*folders, own] = name
        else:
            same[name] = f"{upper} has the same name"
    return _Layout(photos, tables, same)


def _found(read: Mapping[str, _Table], chosen: _Chosen, its: _Layout) -> int:
    """How many rows of the tables with the labels find their photo there by its path."""
    places = ["/".join(at) for at in its.photos]
    folder = {name: "/".join(at[:-1]) for at, name in its.tables.items()}
    many = 0
    for one in chosen.source:
        cells = [cell for cell, _ in read[one].rows]
        few = cells[:: len(cells) // TRIED + 1]
        many += found_by_path(few, places, folder.get(one, ""))
    return many


def _photos(many: int) -> str:
    return f"{many:,} photo{'s' * (many != 1)}"


def files_in(folder: Path) -> Iterator[str]:
    """The path of each file in a folder."""
    for top, _, files in os.walk(folder):
        above = Path(top).relative_to(folder).as_posix()
        yield from (one if above == "." else f"{above}/{one}" for one in files)


def _ending(name: str) -> str:
    return os.path.splitext(name)[1].lower()


# ─── what is no photo of its own ─────────────────────────────────────────


def _masks(photos: Sequence[str]) -> set[str]:
    """The pictures that say where something is in the photo beside them, as 1_mask.png in 1.png."""
    plain = {name: name.rpartition(".")[0] for name in photos}
    there, found = {*plain.values()}, set[str]()
    for name, own in plain.items():
        of = re.sub(r"_mask(_\d+)?$", "", own, flags=re.IGNORECASE)
        if of != own and of in there:
            found.add(name)
    return found


def _copies(home: Path, photos: Sequence[str]) -> set[str]:
    """The photos that lie in the dataset a second time, on the same side and in a folder of the
    same name: an archive is often packed with itself inside."""
    alike: dict[tuple[str, str, str, int], list[str]] = defaultdict(list)
    for name in photos:
        *above, own = ("", *name.split("/"))
        side = next((side for one in above if (side := side_of(one))), "")
        size = os.path.getsize(f"{home}/{name}")
        alike[side, above[-1].casefold(), own.casefold(), size].append(name)
    copies: set[str] = set()
    for first, *others in alike.values():
        # Not by their times: all that came by a link have the same.
        copies.update(x for x in others if filecmp.cmp(home / first, home / x, shallow=False))
    return copies


def _stepped_through(where: Mapping[str, Parts]) -> dict[str, Parts]:
    """Each photo's place without the folders that are alone in the folder above them."""
    inside: dict[Parts, set[str]] = defaultdict(set)
    for at in where.values():
        for depth, part in enumerate(at):
            inside[at[:depth]].add(part)
    return {
        name: (*(one for n, one in enumerate(at[:-1]) if len(inside[at[:n]]) > 1), at[-1])
        for name, at in where.items()
    }


# ─── what the tables say ─────────────────────────────────────────────────


@dataclass(frozen=True)
class _Table:
    """``names``: what it calls the photos, by the side that it says they are on, "" for none, and
    ``inside`` by each folder that it says they are in, and by what ``_alike`` makes of it.
    ``rows``: each name beside its label, where the rules see one. ``called``: whether the column of
    the labels is called like a class, or the user says that they are in this table. ``words``: what
    each of its columns holds that is called like a label. ``up``: how many folders above its own
    its paths begin. ``split``: whether it says which photos are held back. ``again``: whether it
    names a photo again and again, as a table of boxes does. ``twice``: whether two of its rows say
    the same name, and the rules keep neither. ``alone``: the share of its rows that have a photo of
    their own. ``apart``: whether each label is another text, as in a list of the classes. ``amount``:
    whether the label is called like an amount, as an age is."""

    names: dict[str, set[str]]
    inside: dict[str, set[str]]
    rows: list[tuple[str, str]]
    called: bool
    words: list[set[str]]
    up: int = 0
    split: bool = False
    again: bool = False
    twice: bool = False
    alone: float = 0.0
    apart: bool = False
    amount: bool = False

    @functools.cached_property
    def labels(self) -> bool:
        """Whether it can be the one with the labels. One label alone says nothing of the classes."""
        return not (self.again or self.apart) and self.kinds > 1

    @functools.cached_property
    def kinds(self) -> int:
        return len({label for _, label in self.rows})

    @functools.cached_property
    def every(self) -> set[str]:
        return set().union(*self.names.values())

    @functools.cached_property
    def given(self) -> dict[str, set[str]]:
        """Each name with its labels."""
        given: dict[str, set[str]] = defaultdict(set)
        for cell, label in self.rows:
            given[_plain(cell)].add(label)
        return given

    def is_of(self, side: set[str], photos: set[str]) -> bool:
        """Whether most of the photos that it names have a name that is there on this side."""
        named = self.every & photos
        return bool(named) and len(named & side) >= MOST * len(named)

    @functools.cached_property
    def calls(self) -> dict[str, set[str]]:
        """What it calls the photos on each side, and with them those of which it says no side."""
        none = self.names.get("", set())
        return {side: none | self.names.get(side, set()) for side in ("", TRAIN, TEST)}


def _read(
    home: Path,
    tables: Iterable[str],
    places: Sequence[Parts],
    key: str | None = None,
    target: str | None = None,
    *,
    sure: bool = False,
) -> tuple[dict[str, _Table], dict[str, str]]:
    """Each table that can be read, and why not for the others. ``sure``: the user says that the
    labels are in it, and maybe in which columns, ``key`` and ``target``."""
    read, broken = dict[str, _Table](), dict[str, str]()
    often = Counter(_plain(at[-1]) for at in places)
    photos = {*often}
    for table in tables:
        try:
            frame = read_table(home / table)
        except ValueError as why:
            what = str(why).partition(";")[0].removeprefix(PurePosixPath(table).name)
            broken[table] = f"it{what}"
            continue
        # One of pixels has thousands of columns, and where the photos are called by numbers all of
        # them name some. So a few cells tell which are read whole.
        few = frame[:: len(frame) // 50 + 1]
        known = {x: photos.intersection(map(_plain, key_strings(few[x]))) for x in frame}
        some = sorted(filter(known.get, known), key=lambda x: (x != key, -len(known[x])))[:READ]
        # The names of the masks are as many, and those of other pictures.
        some = [x for x in some if x == key or not re.search("mask|thumb", str(x).lower())]
        # One of a single column says nothing of the photos.
        some *= len(frame.columns) > 1
        cells = {x: key_strings(frame[x]) for x in some}
        # A column of numbers can name photos by chance, and those of the rows name them all. So one
        # of file names goes before it where that finds half as many. Whole cells count, because two
        # paths can end in one name.
        many = {x: sum(_plain(cell) in photos for cell in {*cells[x]}) for x in some}
        files = {x for x in some if _ending(max(cells[x], key=len)) in IMAGE_SUFFIXES}
        files = {x for x in files if many[x] >= FEW * len(frame)}
        counted = {x for x in some if counts_rows(frame[x])}
        best = max((many[x] for x in some if not files or x not in counted), default=0)
        most = {x for x in some if x not in counted and many[x] >= HALF * best}
        some.sort(key=lambda x: (x != key, x not in most, x not in files, -many[x]))
        named, rows, called = cells[some[0]] if some else [], list[tuple[str, str]](), sure
        apart = amount = False
        for x in some:
            label, block = (target, []) if target in frame else pick_target(frame, {x})
            if label or block:
                its = frame[label] if label else frame[block].idxmax(axis=1)
                rows = [row for row in zip(cells[x], key_strings(its), strict=True) if all(row)]
                named = [cell for cell, _ in rows]
                called = sure or bool(block) or str(label).lower() in CLASS_NAMES
                apart = not block and all_apart(frame[label])
                amount = not sure and str(label).lower() in AMOUNT_NAMES
                break
        # The rows that stand there once more, by the whole cell and by the name of the photo. The
        # rules keep none of two rows on one photo.
        calls, whole = Counter(map(_plain, named)), Counter(named)
        more = sum(many - often[one] for one, many in calls.items() if many > often[one] > 0)
        again = 2 * min(more, len(named) - len(whole))
        alone = sum(calls[x] <= often[x] for x in map(_plain, (y for y in whole if whole[y] == 1)))
        names, inside = defaultdict[str, set[str]](set), defaultdict[str, set[str]](set)
        for cell in named:
            *folders, own = ON_KAGGLE.sub("", cell.replace("\\", "/")).split("/")
            names[_side(folders)].add(_plain(own))
            for folder in {*folders, *map(_alike, folders)} - {""}:
                inside[folder].add(_plain(own))
        like = (key_strings(frame[x]) for x in named_targets(frame))
        words = [{*map(_letters, its)} for its in like]
        up = max(
            (re.split(r"[\\/]", x).count("..") for x in named if _plain(x) in photos), default=0
        )
        read[table] = _Table(
            names=dict(names),
            inside=dict(inside),
            rows=rows,
            called=called,
            words=words,
            up=up,
            split=has_split(frame),
            again=again > (1 - PAUSE) * len(named),
            twice=len(whole) < len(named),
            alone=alone / max(1, len(named)),
            apart=apart,
            amount=amount,
        )
    return read, broken


def _held(places: Iterable[Parts], depth: int) -> dict[str, set[str]]:
    """The folders at this depth that hold a photo of each name."""
    holds: dict[str, set[str]] = defaultdict(set)
    for at in places:
        holds[_plain(at[-1])].add(at[depth])
    return holds


def _below(places: Iterable[Parts]) -> Counter[tuple[str, str]]:
    """How many photos of each name lie below a folder of each name, as it is compared."""
    return Counter((_plain(at[-1]), one) for at in places for one in map(_letters, at[:-1]))


def _confirmed(
    table: _Table,
    holds: Mapping[str, set[str]],
    below: Callable[[], Counter[tuple[str, str]]],
    allow: float | None = None,
) -> set[str]:
    """The folders of which a table says the same as their names: it labels nearly all photos of a
    folder alike, and no two folders alike. None where it says something else. ``below``: what
    ``_below`` makes of all photos. ``allow``: the share of the rows that can say something else,
    where a name tells the photo. It is more where some of them find no photo of their own: then the
    folders are the better labels."""
    allow = 1 - (ACCEPT if table.alone >= ACCEPT else PAUSE) if allow is None else allow
    given: dict[str, Counter[str]] = defaultdict(Counter)
    said: Counter[tuple[str, str]] = Counter()
    several = 0
    for cell, label in table.rows:
        its, folders = holds.get(_plain(cell), set()), cell.replace("\\", "/").split("/")[:-1]
        # Two folders can hold a photo of one name, and then only the path tells.
        its = its.intersection(folders) or its
        said[_plain(cell), _letters(label)] += bool(its)
        several += len(its) > 1
        if len(its) == 1:
            given[min(its)][label] += 1
    every = sum(x.total() for x in given.values())
    tops = {one for its in holds.values() for one in its} if several else set()
    called = {label for (_, label), many in said.items() if many}
    if several > every or tops - given.keys():
        # Each class counts its photos from 0, and none of a small one has a name of its own. So
        # only the names of the labels can say it: each has its folder, or each folder its label, and
        # nearly each row a photo in one that is called so.
        own = {*map(_letters, tops)}
        same = called <= own or own <= called
        same = same and (said - below()).total() <= (1 - PAUSE) * said.total()
        if same or several > every:
            return {one for one in tops if same and _letters(one) in called}
    first = {folder: labels.most_common(1)[0][0] for folder, labels in given.items()}
    alike = sum(
        many
        for folder, labels in given.items()
        for label, many in labels.items()
        if _letters(label) == _letters(first[folder])
    )
    same = alike >= (1 - allow) * every and len({*first.values()}) == len(first)
    # The folders of which no photo has a name of its own have the labels that are left.
    left = tops - given.keys()
    left = left if len(called - {*map(_letters, first.values())}) >= len(left) else set()
    return {*first} | left if same else set()


# ─── where the labels are ────────────────────────────────────────────────


@dataclass(frozen=True)
class _Chosen:
    """``source``: the tables with the labels, none where the names of the folders are the labels.
    What a run does not use: the top folders ``aside``, each with how many photos it holds and why,
    and the tables ``unused``, each with why. ``stay``: those of the folders that are laid out all
    the same, because the table with the labels names their photos. ``sides``: what the folders of
    the split are to be called, where the rules do not know their names."""

    source: list[str]
    aside: dict[str, tuple[int, str]]
    stay: set[str]
    sides: dict[str, str]
    unused: dict[str, str]


def _choose(where: Mapping[str, Parts], every: Mapping[str, _Table], mine: str) -> _Chosen:
    """Where the labels are, in a table or in the names of the folders, and what this source labels.
    ``mine``: the table that the user names, which is the source in any case."""
    tops: dict[str, list[Parts]] = defaultdict(list)
    for at in where.values():
        if len(at) > 1:
            tops[at[0]].append(at)
    stems = {top: _stems(places) for top, places in tops.items()}
    size = {top: len(places) for top, places in tops.items()}
    tests = sorted((x for x in tops if _side([x]) == TEST), key=lambda x: (*_rank(x), -size[x]))
    loose = [at for at in where.values() if len(at) == 1]
    # Where both sides count from 0, a table of the test side names train photos too.
    held = set[str]().union(*(stems[top] for top in tests))
    there = _stems(where.values())
    theirs = {x for x, table in every.items() if _says_test(x) and table.is_of(held, there)}
    tables = {one: table for one, table in every.items() if one == mine or one not in theirs}
    below = functools.cache(lambda: _below(where.values()))
    train, learn, classes = _train_side(tops, tests, tables, bool(loose), below)
    rest = [at for top in learn for at in tops[top]] + loose * (not train)
    if not rest:  # a test folder can be all there is
        return _Chosen([], {}, set(), {}, {})
    learned = _stems(rest)
    classes = classes if len(classes) > 1 else set()
    labels = {one: table for one, table in tables.items() if table.labels}
    shares = {one: _share(table, learned) for one, table in tables.items()}

    def sure(top: str, one: str) -> set[str]:
        """The photos of this folder that a table names with this folder before them."""
        inside = tables[one].inside
        return stems[top] & (inside.get(top) or inside.get(_alike(top), set()))

    def named(top: str, by: Sequence[str]) -> int:
        """How many photos of this folder these tables name, each by a name that no train photo
        has, or with this folder before it."""
        side, many = _side([top]), list[int]()
        for one in by:
            its = stems[top] & tables[one].calls[side]
            many.append(len(its - learned | its & sure(top, one)))
        return min(many, default=0)

    def fits(top: str, by: Sequence[str]) -> bool:
        """Whether its photos have labels, the most of them, or so many of a test folder that no
        rule could join the table without them. Where both sides use the same names, such a row can
        be about a train photo that did not come."""
        many, apart = named(top, by), learned.isdisjoint(stems[top])
        needed = top in tests and any(
            (many if apart else len(sure(top, x))) > (1 - PAUSE) * len(tables[x].rows) for x in by
        )
        return needed or 2 * many >= len(stems[top])

    deep = any(len(at) > 2 + bool(train) for at in rest)
    source = [mine] if mine in labels else _sources(labels, shares, classes, deep, held, there)
    if len(source) > 1:
        # One for both sides goes before one for each, and a second one that says the same goes.
        many = {one: sum(named(top, [one]) for top in tests if fits(top, [one])) for one in source}
        source = [one for one in source if many[one] >= ACCEPT * max(many.values())]
        first = labels[source[0]].every
        source = [x for n, x in enumerate(source) if not n or labels[x].every & there - first]

    twins = [x for x in tests if train and _classes(tops[x]) and _classes(tops[x]) <= classes]
    holds = _held([*rest, *(at for top in twins for at in tops[top])], 1 if train else 0)
    ours = _held(rest, 1 if train else 0)  # where both sides count from 0 it can be about one
    its, asked = {one: tables[one] for one in source}, source
    if classes and not mine:
        said = [_confirmed(x, holds, below) or _confirmed(x, ours, below) for x in its.values()]
        more = any(tables[one].split and not tables[one].twice for one in source)
        more = more or any(fits(top, source) for top in tests)
        if all(said):
            # Where the folders say the same as the table, they are the labels: every rule can read
            # them, but for folders in a class folder. The table stays if it alone says the sides,
            # that a folder has no label, or another label for a few photos where it names them all.
            few = [x for x in source if min(shares[x], tables[x].alone) >= ACCEPT]
            most = [x for x in source if shares[x] >= HALF]
            more = more or any(y != classes for x, y in zip(its, said, strict=True) if x in most)
            more = more or not all(_confirmed(tables[x], holds, below, allow=0) for x in few)
            source = source if deep or (more and not twins) else []
        elif (
            twins
            and not more
            and not any(x.called or (_says_labels(one) and not x.amount) for one, x in its.items())
        ):
            # The folders can be patients or places, or the table can be about something else.
            raise NoTable(
                f"{source[0]} says something else than the names of the folders, and no rule sees "
                "which of the two are the labels. Name the table with --labels, --key and --target, "
                "or delete it there"
            )
    by_folders = bool(classes) and not source
    # Where no rule sees a label, the Linker or the user may see one in a table that names them all.
    by = source or [one for one in tables if shares[one] >= HALF]

    def has_labels(top: str) -> bool:
        return top in twins if by_folders else fits(top, by)

    kept = next(filter(has_labels, tests), "")
    # A folder without the word train gets it, but not where the table names the photos by its name.
    by_path = (
        f"{train}/" in cell.replace("\\", "/") for one in source for cell, _ in labels[one].rows
    )
    split = bool(train and kept) and (by_folders or bool(_side([train])) or not any(by_path))
    others = {top: stems[top] for top in tops if top != kept and top not in learn}
    # The train photos come first: one about them names masks too, where they are called like them.
    whose = {train or TRAIN: learned} | others
    listed_in = {_whose(one, table, whose) for one, table in every.items() if one not in source}
    aside: dict[str, tuple[int, str]] = {}
    stay: set[str] = set()
    for top in others:
        places = tops[top]
        listed = bool(source or split) and not by_folders and has_labels(top)
        if listed and not split:
            continue  # without a split every photo with a label is used
        stay |= {top} if listed else set()
        if train and top not in tests:
            why = "one train folder is enough" if _side([top]) else "neither train nor test"
        elif top in tests and has_labels(top):
            why = "one test folder is enough"
        elif by_folders and _classes(places):
            why = f"with classes that {train} does not have"
            why = why if train else "it lies beside the folders that are the classes"
        elif some := named(top, source):
            why = f"only {some:,} with a label"
        elif top in listed_in:
            why = "listed in a table of their own"
        elif source or (asked and top not in tests):
            why = f"without a label in {PurePosixPath(asked[0]).name if mine else asked[0]}"
        else:
            why = (
                "in folders, but no other photo has a label"
                if _classes(places)
                else "without labels"
            )
        aside[top] = len(places), why
    sides = {train: side_of(train) or TRAIN, kept: side_of(kept)} if split else {}
    about = "about the test photos" if kept else "about photos that are left out"
    unused = dict.fromkeys(every.keys() - tables.keys(), about)
    unused |= _unused(every, source, classes, [stems[top] for top in aside])
    return _Chosen(source, aside, stay, sides, {} if mine else unused)


def _train_side(
    tops: Mapping[str, Sequence[Parts]],
    tests: Sequence[str],
    tables: Mapping[str, _Table],
    loose: bool,
    below: Callable[[], Counter[tuple[str, str]]],
) -> tuple[str, list[str], set[str]]:
    """The train folder, "" where there is none, the folders with the photos to learn from, and the
    folders that can be classes. ``loose``: whether there are photos beside the folders. ``below``:
    what ``_below`` makes of all photos."""
    others = [top for top in tops if top not in tests]
    stems = {top: _stems(tops[top]) for top in others}
    labels = [one for one in tables.values() if one.labels]
    # The only folder beside the test photos is the train side, whatever it is called.
    trains = [x for x in others if (len(others) == 1 and not loose) or _side([x]) == TRAIN]
    trains.sort(key=lambda x: (*_rank(x), -len(tops[x])))
    # Without a test folder one that nothing labels is a class like the others, as training_real.
    good = [
        x for x in trains if _classes(tops[x]) or any(_share(y, stems[x]) >= HALF for y in labels)
    ]
    if train := next(iter(good or (trains if tests else [])), ""):
        return train, [train], _classes(tops[train])
    holds = _held((at for top in others for at in tops[top]), 0)

    def speaks(table: _Table, same: set[str], top: str) -> bool:
        """Whether this table can tell if this folder is a class. One called images is none where a
        table has a few kinds for its photos, whatever the column is called."""
        few = _letters(top) in ALL and table.kinds <= HALF * len(table.rows)
        return _share(table, stems[top]) >= HALF and (table.called or bool(same) or few)

    said = [(table, _confirmed(table, holds, below)) for table in labels]
    said = [(table, same) for table, same in said if any(speaks(table, same, x) for x in others)]
    if all(same for _, same in said):
        # A folder that the table does not name, or calls something else, has no label.
        learn = [x for x in others if not said or any(x in same for _, same in said)]
        return "", learn, {*learn}
    # None of them is a class where a table with the labels says something else.
    learn = [x for x in others if any(_share(table, stems[x]) for table, _ in said)]
    return "", learn, set()


def _share(table: _Table, photos: set[str]) -> float:
    """How many of these train photos a table names."""
    return len(photos & table.calls[TRAIN]) / len(photos)


def _unused(
    tables: Mapping[str, _Table],
    source: Sequence[str],
    classes: Iterable[str],
    aside: Iterable[set[str]],
) -> dict[str, str]:
    """The tables that would speak against the source of the labels, each with why it goes."""
    every, unused = {*map(_letters, classes)}, dict[str, str]()
    for one, table in tables.items():
        if one in source or not (table.rows or table.words):
            continue
        if source:
            unused[one] = f"{source[0]} has the labels"
        elif every and table.rows:
            unused[one] = "the folder names are the labels"
        elif table.rows and any(_about(table, photos) for photos in aside):
            unused[one] = "about photos that are left out"
        elif table.apart:
            unused[one] = "another text in each row"
        elif every and any(every <= words for words in table.words):
            unused[one] = "a list of the classes"
    return unused


def _sources(
    labels: Mapping[str, _Table],
    shares: Mapping[str, float],
    classes: set[str],
    deep: bool,
    held: set[str],
    there: set[str],
) -> list[str]:
    """The tables that label the most train photos, of those with a column that is called like a
    class. Else the one that is called like the labels, or the only other one. Such a column can also
    hold patients or sizes, so beside class folders it has no more kinds than there are folders, or
    two rows for each where the table is called like the labels. ``deep``: whether these folders have
    folders in them, which no rule can read. ``held`` and ``there``: the names of the test photos and
    of all."""
    able = list[str]()
    for one, table in labels.items():
        few = len(table.rows) // 2 if _says_labels(one) else len(classes)
        if shares[one] >= (HALF if classes else FEW) and (
            table.called or not classes or table.kinds <= few
        ):
            able.append(one)
    if not able:
        # Of a part of the photos it counts where the folders can be no classes: no rule can read
        # them, or not one of its labels is called like a folder.
        called = {*map(_letters, classes)}
        parts = [x for x, its in labels.items() if its.called and its.alone >= PAUSE]
        parts = [x for x in parts if shares[x] >= FEW]
        able = [
            x for x in parts if deep or called.isdisjoint(_letters(y) for _, y in labels[x].rows)
        ]
    able = [one for one in able if not _says_test(one)] or able
    named = [one for one in able if _says_labels(one)]
    # A score is a label in labels.csv, and an age is none in train_people.csv.
    scores = [x for x in named if labels[x].amount and "label" in PurePosixPath(x).stem.lower()]
    sure = [one for one in able if labels[one].called or one in scores]
    # One with a few checked photos does not go before one with all of them that is called so.
    most = max((shares[one] for one in named), default=0.0)
    if sure := [one for one in sure if shares[one] >= HALF * most]:
        most = max(shares[one] for one in sure)
        best = [one for one in sure if shares[one] >= ACCEPT * most]
        best.sort(key=lambda one: -sum(_plain(cell) in there for cell, _ in labels[one].rows))
        # Two of them can say different things of a photo, and then the name has to tell, or a
        # person. One about test photos that are called like train photos does not count, and one
        # called labels with a few of them neither. In train.csv the others can be test photos.
        odd = [
            one
            for one in sure
            if _differ(labels[one], labels[best[0]])
            and (one in best or not labels[one].is_of(held, there))
        ]
        if not odd:
            return [one for one in best if not labels[one].twice] or best
        both = [*best, *(one for one in odd if one not in best)]
        whole = [
            one
            for one in both
            if one in named
            and (shares[one] >= HALF * most or _side([PurePosixPath(one).stem]) == TRAIN)
        ]
        if len(both := whole or both) > 1:
            raise _which(both, "label its photos in different ways")
        return both
    # One of something else is not the source where another has a label for some of the photos.
    others = any(x.called and shares[one] >= FEW for one, x in labels.items())
    some = named or able * (not others)
    most = max((shares[one] for one in some), default=0.0)
    some = [one for one in some if shares[one] >= HALF * most]
    if len(some) > 1:
        raise _which(some, "name its photos")
    return some


def _which(tables: Iterable[str], what: str) -> NoTable:
    *first, last = sorted(tables)
    return NoTable(
        f"{', '.join(first)} and {last} {what}, and no rule sees which one holds the labels. Name "
        "that table with --labels, --key and --target"
    )


def _differ(one: _Table, other: _Table) -> bool:
    """Whether two tables label the photos that both of them name in different ways. Two photos can
    have one name, on two sides."""
    both = one.given.keys() & other.given.keys()
    return sum(one.given[x].isdisjoint(other.given[x]) for x in both) > (1 - ACCEPT) * len(both)


def _whose(one: str, table: _Table, tops: Mapping[str, set[str]]) -> str:
    """The folder whose photos this table is about, "" for none of them. Two folders can call their
    photos alike, and then the name of the table tells."""
    sides = {*map(_alike, PurePosixPath(one).parts)} - {""}
    its = {
        top: (len(table.every & photos) / len(photos), _alike(top) in sides)
        for top, photos in tops.items()
        if _about(table, photos)
    }
    return max(its, key=lambda top: its[top], default="")


def _about(table: _Table, photos: set[str]) -> bool:
    """Whether a table names at least half of these photos and hardly any other."""
    both = len(table.every & photos)
    return both >= HALF * len(photos) and both >= MOST * len(table.every)


def _classes(places: Sequence[Parts]) -> set[str]:
    """The folders in a top folder."""
    return {at[1] for at in places if len(at) > 2}


def _stems(places: Iterable[Parts]) -> set[str]:
    return {_plain(at[-1]) for at in places}


def _plain(name: str) -> str:
    """A photo's name as ``linking`` compares it with a table's: without its folder and ending, in
    small letters, a number without the zeros in front."""
    own = name.replace("\\", "/").rpartition("/")[2]
    stem = (own if _ending(own) not in IMAGE_SUFFIXES else own.rpartition(".")[0]).casefold()
    return stem.lstrip("0") or "0" if stem.isdecimal() else stem


@functools.lru_cache(maxsize=1 << 16)
def _letters(text: str) -> str:
    """A class as it is compared: Apple scab is the same as apple_scab, but A+ is not A-."""
    # A Mac can write an accent as a sign of its own.
    own = unicodedata.normalize("NFC", text).casefold().strip(" _.,()[]")
    return re.sub(r"(?<=[^\W_])[\W_]+(?=[^\W_])", "", own) or text


_KNOWN = (*TRAIN_NAMES, *HOLDOUT_NAMES)


def _side(folders: Iterable[str]) -> str:
    """The side that the first of these folders says which says one, "" for none."""
    said = next(filter(None, map(side_of, folders)), "")
    return said and (TRAIN if said in TRAIN_NAMES else TEST)


def _alike(folder: str) -> str:
    """The same for the names of one side, "" for none: val, valid and validation are one, and test
    is another."""
    return side_of(folder)[:3]


def _says_test(table: str) -> bool:
    """Whether a table is called like one of the test side. Its own name goes before its folders."""
    return _side(PurePosixPath(table).parts[::-1]) == TEST


def _says_labels(table: str) -> bool:
    """Whether a table is called like the one with the labels, as train.csv and labels.csv are."""
    stem = PurePosixPath(table).stem
    return _side([stem]) == TRAIN or "label" in stem.lower()


def _rank(top: str) -> tuple[bool, int, bool]:
    """Of two folders for one side the one that is called just so comes first, and masks last."""
    return "mask" in top.lower(), [*_KNOWN, ""].index(side_of(top)), top.lower() not in _KNOWN


# ─── the folder ──────────────────────────────────────────────────────────


def _stands(home: Path, folder: Path, laid: Mapping[Parts, str]) -> bool:
    """Whether the folder holds just this, and each file as it is in the dataset now."""
    held = {(*one.split("/"),) for one in kept_names(files_in(folder))}
    return held == {*laid} and all(
        filecmp.cmp(f"{home}/{name}", f"{folder}/{'/'.join(at)}") for at, name in laid.items()
    )


def _link(home: Path, folder: Path, laid: Mapping[Parts, str]) -> None:
    """Make the folder whole or not at all. A disk that knows no hard links gets copies, with the
    times of the files."""
    new = half(home)
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir()
    try:
        for at, name in laid.items():
            to = new.joinpath(*at)
            to.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(home / name, to)
            except FileExistsError:  # a copy would write into the dataset through the link
                raise
            except OSError:
                shutil.copy2(home / name, to)
        if not _stands(home, folder, laid):  # another run can have been faster
            shutil.rmtree(folder, ignore_errors=True)
            folder.parent.mkdir(exist_ok=True)
            with contextlib.suppress(OSError):
                new.rename(folder)
    finally:
        shutil.rmtree(new, ignore_errors=True)


__all__ = ["LaidOut", "lay_out"]
