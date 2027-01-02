"""Which column a run predicts and which it leaves out, by code and before the rows are split.

``look`` says what each column holds, ``choose`` names the one to predict, ``lines`` puts both on
the screen, and ``read`` takes what a person types back. Some of these rows are the holdout later,
so nothing here goes by what one column tells about another. Nothing here changes the data."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from difflib import get_close_matches
from itertools import islice, takewhile
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from iterate.adapters.data.tabular import LABELS_AS
from iterate.core.groups import on_one_line
from iterate.utils.shell import for_a_shell

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

# Of a column that names its rows, this part of the filled cells stand once.
OWN = 0.95
# Fewer filled cells than this tell nothing about an id.
FEWEST = 20
# The words of a column are read on so many of its cells.
LOOKED_AT = 2_000
# Whole numbers this tight would have repeated so many times by luck. A column with more than this
# part of those repeats is a measurement, such as an income or a loan amount.
REPEATS, BY_LUCK = 10, 0.02
# Letters and digits in the same order on this part of the rows: a code.
SAME_SHAPE = 0.9
# The split takes whole numbers with more values than this for a measurement.
MOST_LABELS = 20
# So many columns are tried for one to offer: each can take a look at the whole file.
TRIED = 12
# What stands behind "split by" for a split that keeps nothing together.
ROWS = "rows"

# What a column of such a kind holds. None of these is the answer, but for the first.
_HOLDS = {
    "numbers as text": "numbers stored as text",
    "row name": "another one on every row",
    "dates": "dates",
    "files": "names of files",
    "long text": "long texts",
    "texts": "other words on most rows",
    "one value": "the same on every row",
    "nothing": "empty on every row",
}
_TEXTS = ("long text", "texts")
_NO_NEWS = ("one value", "nothing")

_SAYS_ID = re.compile(
    r"(?:^|[\W_])(?:id|ids|uid|uuid|guid|key|sku|serial|hash|e-?mail|phone|no|nr|nbr|num|number"
    r"|code|barcode|vin|isbn|ssn)$|^(?:id|uuid|guid)[\W_]"
    r"|^(?:index|idx|row|rownames?|row[\W_]?(?:id|no|num|number|index)|unnamed: ?\d+)$"
    r"|(?-i:[a-z](?:ID|Id|UID|Uid|Key|Uuid|UUID|Guid|No|Nr|Num|Number|Code)$)"
    r"|^(?:customer|client|user|patient|member|order|product|account|employee|student|passenger"
    r"|case|record|loan|card|item|session|device|store|transaction)(?:id|no|nr|num)$",
    re.I,
)
_SAYS_WHEN = re.compile(
    r"(?:^|[\W_])(?:year|yr|date|dt|day|week|month|quarter|hour|minute|second|time|timestamp|t"
    r"|step|period|epoch|age)(?:$|[\W_])",
    re.I,
)
_DATE = re.compile(
    r"(?:\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?"
    r"|\d{1,2}[-/. ](?:\d{1,2}|[A-Za-z]{3,9})[-/. ]\d{2,4})(?:[ T,]|$)"
)
_HEX = re.compile(r"[0-9a-fA-F-]{16,}")
_PICTURE = re.compile(r"\.(?:jpe?g|png|bmp|gif|tiff?|webp)$", re.I)
_FILE = re.compile(
    rf"{_PICTURE.pattern}|\.(?:wav|mp3|flac|ogg|m4a|mp4|avi|mov|mkv|webm|pdf|dcm|nii|npy|npz|gz"
    r"|csv|tsv|txt|json|xml|parquet)$",
    re.I,
)
# A number, with a currency before it or a unit behind it.
_NUMBER = re.compile(
    r"([$\u20ac\u00a3\u00a5\u20b9]|rs\.?|usd|eur|inr|gbp)?\s*"
    r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:\.\d{3}){2,}|\d+)?(?:[.,]\d+)?(?:e[-+]?\d+)?)"
    r"\s*(\D{0,6})",
    re.I,
)


@dataclass(frozen=True)
class Column:
    name: str
    # number, numbers as text, labels, yes or no, dates, row name, files, long text, texts, one
    # value or nothing. A model is told it, so it never holds a value or a count.
    kind: str
    # Why it cannot be the answer, "" where it could be.
    aside: str
    # Why it is left out, "" where it stays in.
    why: str
    # What it holds, for the user's own screen.
    holds: str
    number: bool = False
    many: int = 0
    # Whether some of its cells are empty. The split takes no such column for the answer.
    gaps: bool = False

    @property
    def refused(self) -> bool:
        """Whether no table run takes it for the answer, which is known before one tries."""
        return self.gaps or self.kind == "numbers as text"


@dataclass(frozen=True)
class Choice:
    """What is predicted and what is left out, with who said so."""

    columns: tuple[Column, ...]
    target: str = ""
    why: str = ""
    # The other columns that could be it, the likeliest first.
    others: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()
    sure: bool = False
    by: str = "rules"  # rules | line | file | model | command | run | you
    # What was said of whole numbers: numbers, classes or nothing.
    labels_as: str | None = None
    # The column whose rows are held back whole, "" for a split by single rows.
    split_by: str = ""
    # The columns that give this answer away, each with why, as the training rows show it. None
    # until they are looked for.
    away: tuple[tuple[str, str], ...] | None = field(default=None, compare=False)
    # The columns that a person said to keep: none is proposed again.
    kept: tuple[str, ...] = field(default=(), compare=False)
    # Of ``drop`` the ones that a person said to leave out: no new look brings them back.
    out: tuple[str, ...] = field(default=(), compare=False)
    # The columns that the last run left out, or was split by.
    last: tuple[str, ...] = field(default=(), compare=False)

    @property
    def names(self) -> list[str]:
        return [column.name for column in self.columns]

    @property
    def unseen(self) -> tuple[str, ...]:
        """The columns that no try sees."""
        return tuple(dict.fromkeys((*self.drop, *filter(None, [self.split_by]))))

    def why_out(self, name: str) -> str:
        """Why code would leave this column out, "" where it would not."""
        if name == self.split_by:
            return "the rows are split by it"
        return dict(self.away or ()).get(name) or self.of(name).why

    def of(self, name: str) -> Column:
        return next((c for c in self.columns if c.name == name), Column(name, "", "", "", ""))

    def another(self, cannot: Callable[[str], str] | None = None) -> str:
        """The likeliest other column to predict, "" for none. ``cannot``: why one cannot be."""
        # What is out because a test file does not have it can well be the answer.
        out = {n for n in self.unseen if n in self.out or self.of(n).why != _NOT_IN_TEST}
        each = (n for n in self.others if n not in out and not self.of(n).refused)
        return next((n for n in islice(each, TRIED) if cannot is None or not cannot(n)), "")


@dataclass(frozen=True)
class Correction:
    """What a typed line asks for, all of it: the run starts over as if these had been its flags."""

    target: str
    drop: tuple[str, ...]
    labels_as: str | None = None
    split_by: str = ""


# ─── What each column holds ────────────────────────────────────────────────


def look(frame: pd.DataFrame) -> tuple[Column, ...]:
    """What each column holds, by its cells and its name, in the order of the file."""
    return tuple(_look_at(str(name), frame.iloc[:, at]) for at, name in enumerate(frame.columns))


def _look_at(name: str, cells: pd.Series) -> Column:
    held = cells.dropna()
    if not is_numeric_dtype(cells) and not is_datetime64_any_dtype(cells):
        held = held[held.astype(str).str.strip() != ""]
    many, number = int(held.nunique()), is_numeric_dtype(cells) and not is_bool_dtype(cells)
    kind, why = _kind(name, held, many, len(cells))
    holds = _HOLDS.get(kind) or _values(held, many, number)
    aside = f"it {'is' if kind in _NO_NEWS else 'holds'} {holds}"
    if many < 2 and kind not in _NO_NEWS:
        aside = "it holds one value and empty cells"
    elif kind not in _HOLDS or kind == "numbers as text" or (kind in _TEXTS and _is_answer(name)):
        aside = ""
    out = why or (aside if kind in _NO_NEWS else "")
    return Column(name, kind, aside, out, holds, number, many, len(held) < len(cells))


def _kind(name: str, held: pd.Series, many: int, rows: int) -> tuple[str, str]:
    """The kind of a column by its filled cells, and why it names rows or files alone."""
    if many < 2 and len(held) in (0, rows):
        return "one value" if many else "nothing", ""
    if is_datetime64_any_dtype(held):
        return "dates", ""
    if many == 2:
        return "yes or no", ""
    own = many >= OWN * len(held)
    can_name_rows = own and len(held) >= max(FEWEST, rows / 2)
    if is_numeric_dtype(held):
        whole = bool(np.isfinite(held).all() and (held % 1 == 0).all())
        if whole and can_name_rows and (why := _numbers_rows(name, held)):
            return "row name", why
        return "labels" if whole and many <= MOST_LABELS else "number", ""
    texts = _some_of(held).astype(str).str.strip()
    if texts.str.contains(_FILE).mean() >= 0.98:
        # Pictures can be what a photo run learns from.
        pictures = texts.str.contains(_PICTURE).all()
        return "files", "it holds names of files" if own and not pictures else ""
    numbers, days = _reads_as_numbers(texts), texts.str.match(_DATE).mean() > 0.9
    if can_name_rows and not days and _is_code(texts, _says_id(name), numbers):
        return "row name", _own(held)
    if numbers and many > 6:
        return "numbers as text", ""
    if days:
        return "dates", ""
    if many > max(MOST_LABELS, len(held) / 2):
        return "long text" if texts.str.split().str.len().median() >= 5 else "texts", ""
    return "labels", ""


def _some_of(held: pd.Series) -> pd.Series:
    return held if len(held) <= LOOKED_AT else held.sample(LOOKED_AT, random_state=0)


def _says_id(name: str) -> bool:
    return _SAYS_ID.search(name.strip().rstrip(".")) is not None


def _own(held: pd.Series) -> str:
    return "every row has its own" if held.is_unique else "nearly every row has its own"


def _numbers_rows(name: str, held: pd.Series) -> str:
    """Why these whole numbers, nearly all different, only name their rows, "" where they may be
    a measurement. A year or a day counts up too, and says when."""
    if _SAYS_WHEN.search(name) or (held.between(1800, 2100).all() and not _says_id(name)):
        return ""
    room = float(held.max()) - float(held.min()) + 1
    by_luck = len(held) * (len(held) - 1) / 2 / room
    tight = by_luck >= REPEATS and len(held) - held.nunique() <= BY_LUCK * by_luck
    if tight and held.is_monotonic_increasing:
        return "it only numbers the rows"
    return _own(held) if tight or _says_id(name) else ""


def _is_code(texts: pd.Series, says_id: bool, numbers: bool) -> bool:
    """Whether these texts, nearly all different, only name their rows: a word each, all of one
    shape or under a name that says so."""
    if texts.str.contains(r"\s").mean() > 0.02:
        return False
    if says_id or numbers:
        return says_id
    shapes = texts.str.replace(r"[^\W\d_]+", "A", regex=True).str.replace(r"\d+", "9", regex=True)
    alike = max(shapes.value_counts().iloc[0] / len(texts), texts.str.fullmatch(_HEX).mean())
    return bool(min(alike, texts.str.contains(r"\d").mean()) >= SAME_SHAPE)


def _reads_as_numbers(texts: pd.Series) -> bool:
    """Whether all but a few of these texts are one number, in one unit. Two numbers with no unit
    are more likely marks."""
    units = _taken_apart(texts)["unit"].str.lower().value_counts()
    fewest = 2 if units.size and units.index[0] else 3
    return bool(texts.nunique() >= fewest and units.max() >= 0.98 * len(texts))


def _taken_apart(texts: pd.Series) -> pd.DataFrame:
    """The currency, the number and the unit of each text that is one number."""
    parts = texts[texts.str.contains(r"\d")].str.extract(rf"^{_NUMBER.pattern}$", flags=re.I)
    parts.columns = ["money", "number", "unit"]
    return parts.assign(unit=parts["unit"].str.strip())


_COMMA, _POINT = "a comma before the fraction", "a point between thousands"


def as_number(cells: pd.Series) -> tuple[pd.Series, str, str] | None:
    """A column of texts as numbers, the unit or the currency they stand in, "" for none, and in
    words how they are written where that is not as in 1,234.5. Empty where a cell is no number
    in that unit. None for a column that holds anything else."""
    if is_numeric_dtype(cells):
        return None
    texts = cells.dropna().astype(str).str.strip()
    texts = texts[texts != ""]
    # One mark, such as ? or unknown, can stand for every number that is missing.
    marks = texts[~texts.str.contains(r"\d")]
    if 0 < len(marks) < len(texts) / 2:
        texts = texts[texts != marks.mode()[0]]
    if not _reads_as_numbers(_some_of(texts)):
        return None
    parts = _taken_apart(texts)
    units = parts["unit"].str.lower()
    parts = parts[units == units.mode()[0]]
    numbers = parts["number"]
    unit = str(parts["unit"].mode()[0] or parts["money"].fillna("").mode()[0])
    written = _written(numbers, money=_MONEY.fullmatch(unit) is not None)
    if written == _COMMA:
        numbers = numbers.str.replace(",", ".")
    else:
        numbers = numbers[~numbers.str.contains(_A_FRACTION)].str.replace(",", "")
    if written == _POINT:
        numbers = numbers.str.replace(".", "")
    read = pd.to_numeric(numbers, errors="coerce")
    return read.reindex(cells.index), unit, written


# A comma with other than three digits behind it.
_A_FRACTION = r",(?!\d{3}(?!\d))"
_MONEY = re.compile(r"[$\u20ac\u00a3\u00a5\u20b9]|rs\.?|usd|eur|euros?|inr|gbp", re.I)


def _written(numbers: pd.Series, *, money: bool) -> str:
    """How these numbers are written, "" for the way of 1,234.5 and where it cannot be told."""
    commas = numbers[numbers.str.contains(",")]
    if len(commas):
        # A few beside commas between thousands can be slips, such as 1,2500 among prices.
        odd = commas.str.contains(_A_FRACTION)
        many = odd.sum() > 0.02 * len(numbers) and odd.mean() > 0.05
        return _COMMA if many or (odd.sum() > 2 and odd.mean() > 0.5) else ""
    points = numbers.str.contains(".", regex=False)
    pointed = numbers[points]
    if not points.any() or not pointed.str.fullmatch(r"[-+]?[1-9]\d{0,2}(?:\.\d{3})+").all():
        return ""
    if (pointed.str.count(r"\.") > 1).any():
        return _POINT
    # 290 beside 1.628 is money. 2 beside 1.250 is a weight, and 146 beside 145.500 a frequency.
    whole = pd.to_numeric(numbers[~points], errors="coerce").abs().median()
    far = pd.to_numeric(pointed).abs().median() * 10 < whole
    return _POINT if whole >= 100 and (money or far) else ""


@dataclass(frozen=True)
class TextNumbers:
    """A column whose numbers are stored as text. ``blank``: its cells of nothing but spaces, on
    which float() fails; an empty cell is none of them. ``other``: its cells that hold something
    else than a number in ``unit``. ``written``: how, where that is not as in 1,234.5."""

    column: str
    unit: str
    blank: int
    other: int
    written: str = ""


def text_numbers(frame: pd.DataFrame) -> tuple[TextNumbers, ...]:
    """The columns of these rows whose numbers are stored as text, in the order of the file."""
    out = []
    for at, column in enumerate(look(frame)):
        cells = frame.iloc[:, at]
        a_name = column.kind in ("row name", "dates", "files")
        if not a_name and (read := as_number(cells)) is not None:
            numbers, unit, written = read
            blank = int((cells.dropna().astype(str).str.strip() == "").sum())
            other = int(cells.notna().sum() - numbers.notna().sum()) - blank
            out.append(TextNumbers(column.name, unit, blank, other, written))
    return tuple(out)


def numbers_in_words(frame: pd.DataFrame, *, most: int = 4) -> str:
    """The columns of the training rows whose numbers are stored as text, each with its unit and
    its cells that are none, "" for no such column."""

    def cells(many: int, are: str) -> str:
        its = f"{many:,} training cells are" if many > 1 else "1 training cell is"
        return f"{its} {are}" if many else ""

    said = []
    for one in text_numbers(frame):
        unit = f"in {on_one_line(one.unit)}" if one.unit else ""
        written = f"with {one.written}" if one.written else ""
        blank, other = cells(one.blank, "blank"), cells(one.other, "no number")
        its = ", ".join(filter(None, [unit, written, blank, other]))
        said.append(f"{on_one_line(one.column)} ({its})" if its else on_one_line(one.column))
    return _listed(said, most=most)


def _values(held: pd.Series, many: int, number: bool) -> str:
    """What a column of numbers or labels holds, in words that fit between brackets."""
    if many > 4 and number:
        whole = "whole numbers" if (held % 1 == 0).all() else "numbers"
        return f"{whole}, {_figure(held.min())} to {_figure(held.max())}"
    each = sorted(held.unique()) if number else list(held.value_counts().index)
    said = [_figure(v) if number else _short(str(v)) for v in each[:4]]
    return _listed(said, "or") if many <= 4 else f"{many:,} labels, such as {_listed(said[:2])}"


def _figure(value: float) -> str:
    # Four digits can be a year.
    if value % 1 == 0 and abs(value) < 10_000:
        return f"{value:.0f}"
    return f"{value:,.0f}" if 1000 <= abs(value) < 1e15 else f"{value:.4g}"


def _short(text: str) -> str:
    text = on_one_line(text)
    return text if len(text) <= 30 else f"{text[:27].rstrip()}..."


def _listed(names: Sequence[str], word: str = "and", most: int = 4) -> str:
    if len(names) > most:
        names = [*names[: most - 1], f"{len(names) - most + 1} more"]
    return f" {word} ".join(filter(None, [", ".join(names[:-1]), *names[-1:]]))


# ─── Which one is the answer ───────────────────────────────────────────────

# A column with this name is the answer, and with one of the others it may be.
_ANSWER = re.compile(r"target|label|class|y|outcome")
_LIKELY = re.compile(r"classification|response|result|output|diagnosis|status")
# Behind "predict" stands what is asked for. Behind the others it can be what is sorted, as in
# "classify the texts".
_PREDICTS = r"predict(?:ing|ion\s+of|s)?|estimat(?:e|es|ing|ion\s+of)|forecast(?:s|ing)?"
_SORTS = r"classify(?:ing)?|classifies"
_TELLS = (
    r"determin(?:e|es|ing)|detect(?:s|ing)?|guess(?:es|ing)?|find\s+out|tell(?:s|ing)?"
    r"|work(?:s|ing)?\s+out"
)
_GOAL = re.compile(rf"\b(?:(?P<predict>{_PREDICTS})|(?P<sort>{_SORTS})|{_TELLS})\b", re.I)
_NEXT_GOAL = re.compile(
    r"(?:\s*[,;.]\s*|\s+(?=(?:and|or|but|then|now|so)\b))"
    rf"(?=[^,;.]*?\b(?:{_PREDICTS}|{_SORTS}|{_TELLS})\b)",
    re.I,
)
# In front of a goal these take it back.
_NOT = re.compile(
    r"n't\b|\b(?:dont|not|never|cannot|no\s+longer|stop\w*|instead\s+of|rather\s+than"
    r"|(?:i|we|they|you)\s+used\s+to)\b",
    re.I,
)
_ASKS = re.compile(r"whether|if|who|which|what|when|that|how")
_WILL = re.compile(r"will|would|can|could|is|are|was|were|has|have|had|get")
_LEAD = re.compile(
    r"me|us|the|an?|their|its|our|my|whether|if|which|what|how|much|many|when|who|of|number"
    r"|amount|level|value|kind|type"
)
# What can stand right behind a name that is asked for. "customers who leave" asks for no
# customers, and "contract cancellations" for no contract.
_ENDS = re.compile(
    r"\W|and|or|from|by|using|based|given|for|of|in|per|because|so|before|after|when|as|on|next"
    r"|this|within|each|every|column|field|instead|but|without|ignoring|excluding"
)
_STOPS = re.compile(rf"{_ENDS.pattern}|{_WILL.pattern}|that|who|with|to|at|exceed|where")
# Words that say nothing of which column is meant.
_SMALL = re.compile(
    r"\d+|\w|number|num|type|value|total|count|level|name|of|the|and|for|per|is|has|was|in"
)
_ENDING = re.compile(r"(?:e?s|e|y|e?d|al|l?ed|l?ing|l?ations?|ions?|is|ies|e?rs?|ment|ness|ive)?")


def _one(word: str) -> str:
    """The word without the s of many. Both sides of a comparison go through it."""
    if len(word) < 4:
        return word
    word = re.sub(r"(?<=ss|sh|ch)es$|(?<=x)es$", "", re.sub(r"ies?$", "y", word))
    return re.sub(r"(?<![sui])s$", "", word)


def _words(text: str, signs: str = "") -> list[str]:
    """The words of a name or a line, in small letters: TotalCharges, total_charges and "total
    charge" have the same. ``signs``: a pattern of other marks to keep."""
    apart = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return [_one(word) for word in re.findall(rf"[^\W_]+{signs}", apart.lower())]


def _joined(text: str) -> str:
    return "".join(_words(text))


def _is_answer(name: str) -> bool:
    return _ANSWER.fullmatch(_joined(name)) is not None


def _goals(line: str) -> tuple[list[tuple[str, list[str]]], bool]:
    """What a line asks for, each time as the verb and the words behind it with their commas,
    and whether it takes a goal back, as "don't predict churn" does."""
    goals, back = [], False
    for part in _NEXT_GOAL.split(line.replace("\u2019", "'")):
        if (goal := _GOAL.search(part)) is None:
            continue
        if _NOT.search(part, 0, goal.start()):
            back = True
            continue
        verb = "predict" if goal["predict"] else "sort" if goal["sort"] else "tell"
        goals.append((verb, _asked(part[goal.end() :])))
    return goals, back


def _asked(behind: str) -> list[str]:
    """The words behind the verb. Of "if a customer will churn" the question is what stands
    behind "will"."""
    words = _words(behind, signs=r"|[,;:?!(&]|\.(?=\s|$)|(?<=\s)-(?=\s)")
    while words[:1] in (["me"], ["us"], [":"]):
        words = words[1:]
    if words and _ASKS.fullmatch(words[0]):
        at = next((n for n, word in enumerate(words) if _WILL.fullmatch(word)), len(words))
        last = [word for word in words[at + 1 :] if word != "be"]
        head = words[:at]
        while head and head[-1] in ("it", "they", "there", "he", "she"):
            head = head[:-1]
        words = last if last and not _ENDS.fullmatch(last[0]) else head
    return words


def _by_whole_name(verb: str, words: list[str], line: str, columns: Sequence[Column]) -> list[str]:
    """The columns that these words of a line ask for by their whole names."""
    if verb == "sort" and {"by", "into", "as", "in", "to"} & {*words}:
        return []
    named: dict[str, list[str]] = {}
    for column in columns:
        # Texts, pictures and rows are what a line sorts, unless it says predict.
        if (verb == "predict" or not column.aside) and (spelled := _joined(column.name)):
            named.setdefault(spelled, []).append(column.name)
    if not verb:
        return named.get(_joined(line), [])
    found: list[str] = []
    while words:
        lead = next((n for n, w in enumerate(words) if not _LEAD.fullmatch(w)), len(words) - 1)
        fits = [
            (end - start, end)
            for start in range(lead + 1)
            for end in range(start + 1, len(words) + 1)
            if "".join(words[start:end]) in named
            and (end == len(words) or _ENDS.fullmatch(words[end]))
            # "year on year growth" asks for no year.
            and words[start:end] != words[end + 1 : 2 * end - start + 1]
        ]
        if not fits:
            break
        # "time in hospital" asks for time_in_hospital, not for time.
        long, end = max(fits)
        its = named["".join(words[end - long : end])]
        exact = [name for name in its if name in line]
        found += exact if len(exact) == 1 else its
        # "price and rooms" asks for two.
        words = words[end + 1 :] if words[end : end + 1] in (["and"], ["or"], [","], ["&"]) else []
    return found


def _held_by(said: Collection[str], names: Iterable[str]) -> list[str]:
    """The names whose every telling word is said, the ones with the most words."""

    def alike(a: str, b: str) -> bool:
        # In their endings alone: a house is no household.
        same = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(a, b, strict=False)))
        return a == b or (same >= 4 and all(_ENDING.fullmatch(word[same:]) for word in (a, b)))

    fits = []
    for name in names:
        its = {word for word in _words(name) if not _SMALL.fullmatch(word)}
        if its and all(any(alike(word, one) for one in said) for word in its):
            fits.append((len(its), name))
    most = max((many for many, _ in fits), default=0)
    return [name for many, name in fits if many == most]


def choose(
    columns: Sequence[Column], line: str = "", *, missing: Sequence[str] = (), because: str = ""
) -> Choice:
    """The column to predict and the ones to leave out, by the user's ``line`` and the names and
    kinds of the columns. It is sure only of a column the line asks for by its whole name, and
    where the line names no other one and takes no goal back, of one with the name of an answer and
    of the only one that could be it. Of one that a test file points at it is sure where there is
    no line, or one that names it.

    ``missing``: the columns that a test file beside these rows does not have, the likeliest one
    first. ``because``: why it is that one, "" for a guess."""
    line = _apart_from_a_split(line, [column.name for column in columns])[0]
    could = [column.name for column in columns if not column.aside]
    # Where the answers are texts, no other column may be left.
    free = could or [c.name for c in columns if c.kind in _TEXTS]
    goals, back = _goals(line)
    each = (_by_whole_name(*goal, line, columns) for goal in goals or [("", [])])
    whole = list(dict.fromkeys(name for names in each for name in names))
    # x beside y is a place, not a question and its answer.
    place = {"x", "y"} <= {_joined(c.name) for c in columns}
    ignored = {*mentioned(" ".join(p[0] for p in _OUT_OR_IN.finditer(_on_a_line(line))), free)}
    if len(ignored) == len(free):
        ignored = set()
    known = [n for n in free if _is_answer(n) and not (place and _joined(n) == "y")]
    known = [n for n in known if n not in ignored]
    likely = [n for n in free if _LIKELY.fullmatch(_joined(n)) and n not in ignored]
    asked: list[str] = []
    for _, words in goals:
        until = next((n for n, w in enumerate(words) if n and _STOPS.fullmatch(w)), len(words))
        asked += [name for name in _held_by(words[:until], free) if name not in asked]
    # What it says of leaving out and keeping names no answer.
    in_line = _held_by(_words(_OUT_OR_IN.sub("", _on_a_line(line))), free)
    # Of several that the test file does not have, one that the line names goes first, then, in a
    # guess, one that is called like an answer.
    lacks = [name for name in missing if name in free and name not in ignored]
    lacks.sort(key=lambda x: (x not in (*asked, *in_line), not because and x not in known))
    # The last column first, and the code of a thing after the thing.
    last = free[::-1]
    last.sort(key=lambda name: (name in ignored, _words(name)[-1:] in (["id"], ["ids"])))
    ranked = list(dict.fromkeys([*whole, *lacks, *known, *asked, *likely, *in_line, *last]))

    def made(target: str, why: str, *, sure: bool = False, by: str = "rules") -> Choice:
        others = tuple(name for name in ranked if name != target)
        return Choice(tuple(columns), target, why, others, proposed(columns, target), sure, by)

    if len(whole) == 1:
        return made(whole[0], "your line asks for it", sure=True, by="line")
    if whole:
        return made(whole[0], "it is one of those that your line asks for")
    if not ranked:
        return made("", "no column could be the answer")
    if lacks:
        why, named = because if lacks[0] == missing[0] else "", {*asked, *in_line}
        other = back or named - {*lacks} or (goals and not named)
        return made(
            lacks[0],
            why or "it is one of several that the test file does not have",
            # Words that name no column can still mean another one.
            sure=bool(why and not other and (named or not line.strip())),
            by="rules" if other else "file",
        )
    if len(could) == 1:
        return made(could[0], "no other column could be the answer", sure=not back)
    if len(known) == 1:
        sure = not back and not {*asked, *in_line} - {*known}
        return made(known[0], "a column with that name is usually the answer", sure=sure)
    for fits, why in (
        (asked, "your line seems to ask for it"),
        (likely, "its name sounds like an answer"),
        (in_line, "your line names it"),
    ):
        if len(fits) == 1:
            return made(fits[0], why)
    if known or asked:
        return made(ranked[0], "it is one of several that could be it")
    return made(last[0], "it is the last column that could be the answer, so this is a guess")


def proposed(columns: Sequence[Column], target: str = "") -> tuple[str, ...]:
    """The columns to leave out where ``target`` is predicted. Names of rows or files stay where
    nothing else is left to learn from."""
    inputs = [column for column in columns if column.name != target]
    out = [column for column in inputs if column.why]
    if len(out) == len(inputs):
        out = [column for column in out if column.kind in _NO_NEWS]
    return tuple(column.name for column in out) if len(out) < len(inputs) else ()


def settled(choice: Choice, target: str, why: str, by: str) -> Choice:
    """The same columns with this one to predict, as a model, a flag or the user named it."""
    could = choice.target and choice.of(choice.target).why in ("", _NOT_IN_TEST)
    before = (choice.target,) if could else ()
    others = tuple(name for name in (*before, *choice.others) if name != target)
    away = choice.away if target == choice.target else None
    out = dict.fromkeys((*_dropped_for(choice, target), *proposed(choice.columns, target)))
    drop = tuple(name for name in out if name != target)
    return replace(
        choice, target=target, why=why, others=others, drop=drop, sure=True, by=by, away=away
    )


def _dropped_for(choice: Choice, target: str) -> tuple[str, ...]:
    """What stays left out where ``target`` is predicted: what gives one answer away says nothing
    of another."""
    of_it = {name for name, _ in choice.away or ()} if target != choice.target else {}
    return tuple(name for name in choice.drop if name not in of_it or name in choice.out)


_BESIDE_PHOTOS = "a photo run learns from the photos alone"
NO_PHOTO = "The photos are not looked at, only the names of their files."


def beside_photos(columns: Sequence[Column], photos: str) -> tuple[Column, ...]:
    """The columns of a list of photos: what stands beside them can go, for a photo run sees
    nothing else."""
    return tuple(c if c.name == photos else replace(c, why=_BESIDE_PHOTOS) for c in columns)


_NOT_IN_TEST = "it is missing in the test file, so a score with it can be too good"


def beside_a_test_file(columns: Sequence[Column], missing: Collection[str]) -> tuple[Column, ...]:
    """The columns of a table that comes with a test file: what is not in there is not known when a
    model is asked, so it can go, but for the one to predict."""
    return tuple(replace(c, why=c.why or _NOT_IN_TEST) if c.name in missing else c for c in columns)


# ─── The two lines of the screen ───────────────────────────────────────────


def lines(
    choice: Choice,
    *,
    asks: bool,
    sent: bool = False,
    task: str = "",
    cannot: Callable[[str], str] | None = None,
) -> list[tuple[str, list[str]]]:
    """What is predicted and what no try sees, each with its reason. ``asks``: a question follows,
    so what to type stands there too. ``sent``: a model gets the columns with every record.
    ``task``: classification or regression, once that is known. ``cannot``: why a column cannot
    be predicted, "" where it can."""
    its, holds = choice.of(choice.target), choice.of(choice.target).holds
    task = task or LABELS_AS.get(choice.labels_as or "", "")
    because = f", because {on_one_line(choice.why).rstrip(' .')}" if choice.why else ""
    if choice.by in ("command", "you"):
        because = ", as you said"
    offers = []
    if asks and (other := choice.another(cannot)):
        offers.append(f"Another one? Type: predict {on_one_line(other)}")
    if its.number and its.kind == "labels" and its.many > 4:
        kind, turned = ("numbers", "labels") if task == "regression" else ("labels", "numbers")
        holds += f", taken as {kind}" if task else ""
        offers.append(f"To predict it as {turned}, type: as {turned}")
    predicts = [f"{on_one_line(its.name)} ({holds}){because}."]

    away = [name for name, _ in choice.away or () if name in choice.drop]
    left = [name for name in choice.names if name in choice.unseen and name not in away] + away
    stay = [name for name in choice.names if name not in (choice.target, *left)]
    inputs = [on_one_line(name) for name in stay]
    used = f"{inputs[0]} is used." if len(inputs) == 1 else f"All {len(inputs)} others are used."
    if sent:
        goes = "goes" if len(inputs) == 1 else "go"
        used = f"{_listed(inputs)} {goes} to the model with every record."
    elif left and len(inputs) > 1:
        used = f"{len(inputs)} of the other {len(inputs) + len(left)} are used."
    columns = [f"{used} Left out: {_reasons(choice, left)}." if left else used]
    beside = [on_one_line(name) for name in stay if choice.of(name).why == _BESIDE_PHOTOS]
    if beside:
        so = f" For a photo run, type: leave out {', '.join(beside)}" if asks else ""
        columns.append(f"{NO_PHOTO}{so}")
    if asks:
        predicts += offers
        # An id is hardly ever wrong, and what gives the answer away can be an honest column.
        back = [name for name in left if name != choice.split_by]
        for name in map(on_one_line, away[:1] or back[:1]):
            photos = not beside and any(choice.why_out(x) == _BESIDE_PHOTOS for x in left)
            wrong = f"To use {name} and look at no photo, type" if photos else "Wrong? Type"
            columns.append(f"{wrong}: keep {name}")
    return [("predicts", predicts), ("columns", columns)]


def _reasons(choice: Choice, names: Sequence[str]) -> str:
    """These columns with why each is best left out, those with the same reason together."""
    away, alike = dict(choice.away or ()), dict[str, list[str]]()
    for name in names:
        by_hand, why = "as you said", choice.why_out(name)
        if name in choice.last:
            by_hand = "as your last run did"
            # The file can have other rows by now.
            why += ", as your last run found" if name in away else ""
            why += ", as in your last run" if name == choice.split_by else ""
        alike.setdefault(f"because {why}" if why else by_hand, []).append(name)
    reasons = []
    for why, its in alike.items():
        # Each of these can be an honest column, so none is hidden behind a count.
        said = _listed([on_one_line(name) for name in its], most=12 if its[0] in away else 4)
        if len(its) > 1:
            why = re.sub(r"^because it\b", "because each", why)
        else:
            why = re.sub(r"^because together they give\b", "because with others it gives", why)
        reasons.append(f"{said}, {why}")
    return "; ".join(reasons)


def still_in(choice: Choice, names: Sequence[str], *, asks: bool) -> str:
    """One line on the columns that give the answer away and are in the run, with what to type.
    ``asks``: a question follows."""
    them = "it" if len(names) == 1 else "them"
    said = (
        f"{'S' if asks else 's'}till in the run: {_reasons(choice, names)}. With {them} in, every "
        "score can look better than it is"
    )
    if not {*choice.names} - {choice.target, *choice.unseen, *names}:
        return f"{said}, and no other column is left to learn from."
    way = f"type: leave out {', '.join(map(on_one_line, names))}"
    if not asks:
        way = f"add: {' '.join(f'--drop {for_a_shell(name)}' for name in names)}"
    return f"{said}. To leave {them} out, {way}"


# ─── What a person types ───────────────────────────────────────────────────

_OPEN = (
    r"(?:(?:no|nope|yes|ok|okay|but|and|also|then|please|actually|rather|instead|now|sorry"
    r"|(?:can|could)\s+you|i\s+want(?:\s+you)?\s+to|i(?:'d|\s+would)\s+like(?:\s+you)?\s+to|let's"
    r"|(?:you|it)\s+should)\b[\s,.:;-]*)*"
)
_PREDICT = re.compile(
    rf"{_OPEN}(?:predict|guess|forecast|estimate)\s+(?P<who>.+)|--target[\s=]\s*(?P<flag>.+)", re.I
)
_THE_TARGET = (
    r"(?:(?:the|my)\s+)?(?:target|answer|(?:column|one)\s+to\s+predict)(?:\s+column)?"
    r"(?:\s+instead)?"
)
# Lines that name another column to predict without the verb: only a whole name counts there.
_IT_IS = re.compile(
    rf"{_OPEN}(?:(?:the\s+)?(?:target|answer|column\s+to\s+predict)(?:\s+column)?|it|that)"
    r"(?:'s|\s+is|\s*=|\s+should\s+be)\s+(?P<who>.+)"
    rf"|{_OPEN}(?:(?:change|set|switch)\s+(?:{_THE_TARGET}|it)?\s*(?:\bto\b|=)\s*(?P<to>.+)"
    rf"|(?:use|take|make)\s+(?P<made>.+?)(?:\s+as)?\s+{_THE_TARGET}|i\s+meant?\s+(?P<meant>.+)"
    rf"|(?P<its>.+?)\s+(?:is|should\s+be)\s+{_THE_TARGET})"
    r"|no\s*[,.:;-]+\s*(?P<no>.+)|(?:(?:use|take|try)\s+)?(?P<instead>.+?),?\s+instead",
    re.I,
)
# ``maybe`` in these two: what stands behind verbs that bars and groups are changed with too.
_OUT = re.compile(
    rf"{_OPEN}(?:leave\s+out\s+(?P<who>.+)"
    r"|(?:leave|take)\s+(?!out\b)(?P<its>.+?)\s+out(?:\s+of\s+it)?(?:,?\s+please)?"
    r"|(?:drop|remove|ignor(?:e|ing)|exclud(?:e|ing)|delete|skip|without(?:\s+using)?|take\s+out"
    r"|(?:don'?t|do\s+not|never)\s+(?:use|include|look\s+at|learn\s+from))\s+(?P<maybe>.+))"
    r"|--drop[\s=]\s*(?P<flag>.+)",
    re.I,
)
_KEEP = re.compile(
    rf"{_OPEN}(?:(?:use|include|(?:don'?t|do\s+not)\s+(?:leave\s+out|drop|remove|ignore))"
    r"\s+(?P<maybe>.+)|(?:keep|(?:bring|put)\s+back)\s+(?P<who>.+)"
    r"|(?:bring|put)\s+(?P<its>.+?)\s+back(?:\s+in)?)",
    re.I,
)
_KEEP_ALL = re.compile(
    rf"{_OPEN}(?:(?:keep|use)\s+(?:everything|every\s+column|all(?:\s+(?:of\s+)?(?:the\s+)?columns)?)"
    r"|leave\s+(?:out\s+nothing|nothing\s+out))",
    re.I,
)
_AS = re.compile(
    rf"(?:--labels-as|(?P<what>.*?)[\s,]*\bas(?:\s+an?)?|{_OPEN}(?:it(?:'s|\s+is)\s+an?"
    r"|they(?:'re|\s+are)|these\s+are))[\s=]+(?P<how>numbers?|labels?|class(?:es)?"
    r"|categor(?:y|ies))(?:,?\s+not\s.*)?",
    re.I,
)
# "no split by patient_id" can ask for it and against it.
_SPLIT = re.compile(
    rf"(?!no\s+split\b){_OPEN}(?:split"
    r"(?:\s+(?:it|them|(?:(?:the|my)\s+)?(?:rows|data|file|table)))?\s+(?:by|on|per)\s+(?P<who>.+)"
    r"|hold\s+(?:back\s+whole\s+(?P<back>.+)|whole\s+(?P<whole>.+?)\s+back)|by\s+(?P<maybe>.+))"
    r"|--split-by[\s=]\s*(?P<flag>.+)",
    re.I,
)
# What stands around the name in such a line. The screen says "the start of Image ID" where an id
# holds whose a row is.
_AROUND_IT = re.compile(
    r"^(?:(?:the\s+start\s+of|the|whole|single|each|every|new)\s+)+|\s+again$", re.I
)
_TAKE = re.compile(rf"{_OPEN}(?:(?:(?P<new>predict)|read|take|treat|use|see)\s+(?P<who>.+))?", re.I)
# How a wish about the columns starts, and one about how a try is judged.
_A_WISH = (
    r"(?:predict|leave|drop|remove|ignor(?:e|ing)|exclud(?:e|ing)|without|keep|bring\s+back"
    r"|put\s+back|(?:don'?t|do\s+not|never)\s+(?:use|include|leave|drop|remove|ignore|predict)"
    r"|(?:change|set|switch)\s+(?:the\s+)?target|as\s+(?:numbers|labels)"
    r"|(?:read|take|treat)\s+(?:it|them)\s+as|split\s+(?:\w+\s+){0,2}?(?:by|on|per)"
    r"|hold\s+(?:back\s+)?whole|--(?:target|drop|labels-as|split-by))\b"
)
_JUDGES = re.compile(
    r"(?:(?:also|only)\s+)?(?:(?:the\s+)?main(?:\s+score)?\s*(?:is\b|[:=])|--metric\b|watch\b"
    r"|(?:score|judge)\s+by\b|find\s+at\s+least\b|(?:i|we)\s+use\s+(?:it|this)\s+(?:to|for)\b"
    r"|(?:use\s+)?(?:f1|accuracy|precision|recall|mae|rmse|r2|roc_auc|log_loss)\b"
    r"|no\s+(?:groups?|bars?)\b|[^,;]*?\b(?:means|stands\s+for|as\s+bad|other\s+mistake"
    r"|(?:is|are|be|get)\s+(?:(?:far|much|the)\s+)?worse)\b)",
    re.I,
)
# Where one more wish starts on the same line.
_THEN = re.compile(
    r"(?<!n't)(?<!\bdont)(?<!\bnot)(?<!never)(?:\s*[,;.]\s*|\s+)"
    rf"(?:(?:and|but|then|also)\s+)*(?={_A_WISH})",
    re.I,
)
# The same for wishes of both kinds. A sentence on what the answers are for can hold "predict",
# so a sign or a joining word has to stand there.
_AND = re.compile(
    r"(?:(?:\s*[,;.&+]\s*|\s+(?=(?:and|but|then|also|so)\s))"
    r"(?:(?:and|but|then|also|so|please|(?:can|could)\s+you)\s+)*"
    rf"(?={_A_WISH}|{_JUDGES.pattern})|\s+(?=--\w))",
    re.I,
)
# "don't predict churn, predict tenure" asks for tenure.
_NOT_THAT = re.compile(
    rf"{_OPEN}(?:(?:don'?t|do\s+not|never)\s+predict|(?:stop|instead\s+of)\s+predicting)"
    r"\s+(.+)",
    re.I,
)
# What follows such a verb in the first line: up to a sign, with more names behind a comma, and no
# question.
_FOLLOWS = (
    rf"[^,;.]*(?:,\s*(?!(?:{_ASKS.pattern}|{_PREDICTS}|{_SORTS}|{_TELLS})\b)\w+(?:\s+\w+){{0,3}}\s*"
    r"(?=[,;.]|$))*"
)
# What the first line can say beside the column to predict. "drop their contract" and "without a
# job" are about people, so nothing goes by it.
_OUT_OR_IN = re.compile(
    r"\b(?:leav(?:e|ing)\s+(?:\S+\s+){0,2}?out|drop(?:ping)?(?!\s+out\b)|remov(?:e|ing)"
    r"|ignor(?:e|ing)|exclud(?:e|ing)|without|keep(?:ing)?|(?:bring|put)\s+back"
    r"|(?:don'?t|not|never)\s+(?:use|include|look\s+at|learn\s+from)"
    r"|(?:only\s+us(?:e|ing)|us(?:e|ing)\s+only)|(?:(?<=[,;]\s)|(?<=\())(?:no|not))\b"
    + _FOLLOWS,
    re.I,
)
_TO_KEEP = re.compile(
    r"\b(?:keep(?:ing)?|(?:bring|put)(?:\s+back|(?=\s.+\sback\b))"
    r"|(?:don'?t|do\s+not|never)\s+(?:leave\s+out|drop(?!\s+out\b)|remove|ignore))\b",
    re.I,
)
# In front of a wish to keep it turns it round.
_NOT_SO = re.compile(r"(?:n't|\b(?:dont|not|never))\s+$", re.I)
# Where such a wish ends: at what it is not about, at its reason and at the next wish.
_KEPT_UNTIL = re.compile(
    r"[\s,]+(?:but|except|excluding|without|(?:other|rather)\s+than|apart\s+from|instead\s+of"
    r"|(?:and\s+)?not|because|since|so|even|as|in|for)\b"
    rf"|(?:\s*[,;]\s*(?:(?:and|but|then|also)\s+)*|\s+(?:(?:and|but|then|also)\s+)+)(?={_A_WISH})",
    re.I,
)
_READ_AS = re.compile(
    r"\bas\s+(?:an?\s+)?(?:(numbers?)|labels?|class(?:es)?|categor(?:y|ies))\b", re.I
)
_OF_THE_EVALS = re.compile(
    r"(?:(?:all|the|every)\s+)*(?:groups?|bars?)(?:\s+\d+|\s+(?:on|of|where)\s.*)?", re.I
)
# "the tenure one" is a group on the screen.
_OF_SOME_ROWS = re.compile(
    r"[=<>%]|\b(?:must|where|at\s+(?:least|most)|more|fewer|less|better|worse|over|under|ones?)\b",
    re.I,
)
_BEFORE_A_NAME = re.compile(r"^(?:(?:the|a|an|my|our|columns?|fields?)\s+)+", re.I)
_BEHIND_A_NAME = re.compile(
    r"(?:,?\s+(?:columns?|fields?|please|too|as\s+well|also|then|now|instead))+$", re.I
)
# A reason behind the name, or the column it is not.
_ITS_REASON = re.compile(
    r"[\s,(]+(?:(?:instead\s+of|rather\s+than|not)\s.*"
    r"|(?P<why>(?:because|since|so|as\s+(?:it|they|we|i)|it(?:'s|\s+is))\s.*))$"
    r"|,\s+(?P<it>(?:it|we|they|i)\s.*)$",
    re.I,
)
_LISTED = re.compile(r"\s*[,;&]\s*(?:and\s+)?|\s+(?:and|or)\s+|\s+--drop[\s=]\s*", re.I)
# Words that point at something and name no column.
_POINTS = re.compile(r"\d+|it|this|that|them|those|these|all|last|first|one|rest|other|both|new")


def nearest(said: str, names: Sequence[str], *, whole: bool = False) -> list[str]:
    """The columns these words can mean: the one with that name, however it is spelled, else those
    whose names hold every one of the words. ``whole``: the first alone."""
    bare = said.strip(" .!?\"'`")
    short = _BEHIND_A_NAME.sub("", _BEFORE_A_NAME.sub("", bare)).strip(" \"'`")
    for text in dict.fromkeys((said.strip(), bare, short)):
        for form in (str, str.lower, _joined):
            if (its := form(text)) and (same := [n for n in names if form(n.strip()) == its]):
                return same
    words = _words(short)
    if whole or all(_POINTS.fullmatch(word) for word in words):
        return []
    return [name for name in names if {*words} <= {*_words(name)}]


def mentioned(said: str, names: Sequence[str]) -> list[str]:
    """The columns that a line holds by their whole names. "time in hospital" names no time."""
    words, found, taken = _words(said), set[str](), set[int]()
    long = {name: len(_words(name)) for name in names}
    # A task can be a page of words, and "zip code" can be a column of one.
    most, ends = max(long.values(), default=0) + 1, range(1, len(words) + 1)
    where = {"".join(words[a:b]): {*range(a, b)} for b in ends for a in range(max(0, b - most), b)}
    for name in sorted(long, key=long.__getitem__, reverse=True):
        at = where.get(_joined(name), set())
        if at and not at & taken:
            found.add(name)
            taken |= at
    return [name for name in names if name in found]


def to_keep(line: str, names: Sequence[str]) -> list[str]:
    """The columns that a line says to keep, the ones that are in the run already too."""
    (line, marks), kept, at = _marked(_on_a_line(line), names), set[str](), 0
    while (wish := _TO_KEEP.search(line, at)) is not None:
        what = re.match(_FOLLOWS, _KEPT_UNTIL.split(line[wish.end() :], maxsplit=1)[0], re.I)
        said = what[0] if what else ""
        at = wish.end() + len(said)
        # "keep height out" is no wish to keep it.
        if not _NOT_SO.search(line[: wish.start()]) and not said.lower().endswith(" out"):
            kept |= {marks[mark] for mark in re.findall(r"mark\d+x", said) if mark in marks}
            kept |= {*mentioned(said, names)}
    return [name for name in names if name in kept]


def _marked(line: str, names: Sequence[str]) -> tuple[str, dict[str, str]]:
    """The line with a mark in the place of each column whose name has several words, and what
    each mark stands for: such a name can hold "leave", "without" or "out"."""
    words = [*re.finditer(r"[^\W_]+", line)]
    bare = [_joined(word[0]) for word in words]
    long = {name: len(_words(name)) for name in names}
    most, ends = max(long.values(), default=0), range(1, len(words) + 1)
    where = {"".join(bare[a:b]): (a, b) for b in ends for a in range(max(0, b - most), b)}
    marks, taken = dict[str, str](), dict[int, tuple[int, str]]()
    for name in sorted(names, key=long.__getitem__, reverse=True):
        a, b = where.get(_joined(name), (0, 0)) if long[name] > 1 else (0, 0)
        if a < b and not any(a < end and at < b for at, (end, _) in taken.items()):
            taken[a] = b, f"mark{len(taken)}x"
            marks[taken[a][1]] = name
    for a, (b, mark) in sorted(taken.items(), reverse=True):
        line = f"{line[: words[a].start()]}{mark}{line[words[b - 1].end() :]}"
    return line, marks


def keeps_all(line: str) -> bool:
    """Whether a typed line says to keep every column."""
    return any(_KEEP_ALL.fullmatch(one) for one in _parts(_on_a_line(line), _THEN))


def to_leave_out(line: str, names: Sequence[str]) -> list[str]:
    """The columns that a typed line says to leave out, the ones that are out already too."""
    wishes = (_OUT.fullmatch(one) for one in _parts(_on_a_line(line), _THEN))
    each = (_several(wish[wish.lastgroup or 0], names)[0] for wish in wishes if wish)
    return [name for its in each for name in its]


def _apart_from_a_split(line: str, names: Sequence[str]) -> tuple[str, str]:
    """The first line without its wish for a split by a column, and that wish, "" for none. A
    column can be called "split per km"."""
    each = _THEN.split(_on_a_line(line))
    asks = [one for one in each if (its := _SPLIT.fullmatch(one)) and not its["maybe"]]
    wish = next((one for one in asks if not nearest(one, names, whole=True)), "")
    return (", ".join(one for one in each if one != wish), wish) if wish else (line, "")


def split_in(line: str, choice: Choice) -> str:
    """The column that the first line wants the rows split by, ROWS for none, "" where it asks for
    no split or has it already."""
    wish = _apart_from_a_split(line, choice.names)[1]
    new = _wish(wish, choice, ()) if wish else None
    if isinstance(new, Correction):
        return new.split_by or ROWS
    its = {choice.target, choice.split_by}
    return next((name for name in mentioned(wish, choice.names) if name not in its), "")


def splits(line: str, choice: Choice) -> list[str]:
    """The columns that a line wants the rows split by, where a run can go by one."""
    # A column can be called "split per km".
    line, marks = _marked(_on_a_line(line), choice.names)
    each, found = _THEN.split(line), list[str]()
    for before, one in zip(["", *each], each, strict=False):
        wish = _SPLIT.fullmatch(one)
        if wish and not wish["maybe"] and not re.search(r"\bno$", before, re.I):
            who = re.sub(r"mark\d+x", lambda m: marks.get(m[0], m[0]), wish[wish.lastgroup or 0])
            found += named(who, choice.names)
    return [name for name in dict.fromkeys(found) if name != choice.target]


def named(said: str, names: Sequence[str]) -> list[str]:
    """The columns that the words behind "split by" name, [] where one of them names none."""
    return _several(_split_by_what(said), names)[0]


ONE_SPLIT = "The rows are split by one column at a time. Take the one that will be new to the model"


def asks_for_a_split(line: str, names: Sequence[str]) -> bool:
    """Whether a line typed while a run goes wants the rows split another way and nothing else.
    "split on tenure" can be about the trees. ``names``: the columns of the run. One that was
    left out is told by a name such as patient_id."""
    each = _parts(_on_a_line(line), _THEN)
    for one in each:
        wish = _SPLIT.fullmatch(one)
        if wish is None or wish["maybe"] or re.search(r"\bsplit\b.*?\s(?:on|per)\s", one, re.I):
            return False
        who = _split_by_what(wish[wish.lastgroup or 0])
        ids = (1 < len(_words(x)) < 4 and _says_id(x) for x in _LISTED.split(who))
        if not (_joined(who) == _joined(ROWS) or named(who, names) or all(ids)):
            return False
    return bool(each)


def split_by_nothing(line: str, choice: Choice) -> bool:
    """Whether the first line wants a split by something that is no column, such as time."""
    wish = _apart_from_a_split(line, choice.names)[1]
    new = _wish(wish, choice, ()) if wish else None
    said = isinstance(new, str) and not new.endswith(" already.")
    return said and not mentioned(wish, choice.names)


def beside(line: str, choice: Choice) -> tuple[list[str], str, bool]:
    """What the first line says that nothing is done with: the columns it names behind a verb of
    leaving out, how it wants the target read where that is not the usual way, and whether it
    speaks of leaving out or keeping and names no column. A column it names in any other way is
    one to go by: "predict the animal on the photo"."""
    line, names = _on_a_line(line), choice.names
    wishes = [part[0] for part in _OUT_OR_IN.finditer(line)]
    out = [wish for wish in wishes if not re.match(r"keep|bring|put|only|us(?:e|ing)", wish, re.I)]
    aside = {choice.target, *choice.unseen, *to_keep(line, names)}
    others = [name for name in mentioned(" ".join(out), names) if name not in aside]
    its, how, said = choice.of(choice.target), "", _READ_AS.search(line)
    if its.number and choice.labels_as is None and said:
        kind = "numbers" if said[1] else "classes"
        how = kind if (kind == "numbers") != (its.kind == "number") else ""
    only = any(re.match(r"only|us(?:e|ing)", wish, re.I) for wish in wishes)
    held = mentioned(" ".join(wishes), names)
    return others, how, bool(wishes) and not others and (only or not held)


def reason(said: str, names: Sequence[str]) -> str:
    """The words of a line that ``read`` takes for the reason of a wish, "" for none. They can be
    about how a try is judged."""
    for one in _parts(_on_a_line(said), _THEN):
        cut = _ITS_REASON.search(re.sub(rf"^{_OPEN}", "", one, flags=re.I))
        why = "" if cut is None else cut["why"] or cut["it"] or ""
        if why and not any(_joined(why) in _joined(name) for name in names):
            return why
    return ""


def _on_a_line(said: str) -> str:
    return " ".join(said.replace("\u2019", "'").split()).strip(" .!")


def read(
    said: str, choice: Choice, watched: Collection[str] | None = None, *, task: str = ""
) -> Correction | str | None:
    """What a typed line asks of the target or the columns, a line to say back, or None for one
    that is about the evals. ``watched``: the columns that a group or a bar stands on, best with
    the number of each, for "drop Contract" can mean either. ``task``: classification or
    regression, as the rows are read now."""
    line, watched, names = _on_a_line(said), watched or (), choice.names
    asks = [" ".join(name.lower().split()) for name in names if name.strip().endswith("?")]
    if line.endswith("?") and not line.lower().endswith(tuple(asks)):
        if re.search(r"(?:^|\W)(?:can|could)\s+you\b", line, re.I) is None:
            return None
        line = line.rstrip(" ?")
    if len(many := splits(line, choice)) > 1:
        return f"{ONE_SPLIT}. Type: {'   or: '.join(f'split by {name}' for name in many)}"
    each = _THEN.split(line)
    stay = [x for x in each if not (no := _NOT_THAT.fullmatch(x)) or not nearest(no[1], names)]
    if len(stay) < len(each) and any(map(_PREDICT.match, stay)):
        line = ", ".join(stay)
    answer = _wish(line, choice, watched)
    if apart := _of_both_kinds(line, answer, choice, watched):
        return apart
    if len(each := _parts(line, _THEN)) > 1:
        now, held = choice, ""
        # The column to predict first, for "leave out churn, predict tenure", then the split, for
        # "keep patient_id, split by rows", and "keep all" before what the line leaves out.
        first = _PREDICT.match, _SPLIT.match, _KEEP_ALL.fullmatch
        for one in sorted(each, key=lambda one: [not is_one(one) for is_one in first]):
            new = _wish(one, now, watched)
            if isinstance(new, Correction):
                now = _with(now, new)
            elif new and new.endswith(" already."):
                held = held or new
            else:
                # A part about the evals leaves the whole line to their reader.
                ours = all(_wish(one, choice, watched) is not None for one in each)
                if new and (ours or isinstance(answer, str)):
                    as_it_was = now.split_by == choice.split_by
                    answer = new if as_it_was else f"Nothing changed. {new}"
                break
        else:
            answer = held if now == choice and held else _as_it_is(now)
    kind = next((kind for kind, its in LABELS_AS.items() if its == task), None)
    as_now = replace(_as_it_is(choice), labels_as=kind)
    if kind and not choice.labels_as and isinstance(answer, Correction):
        if answer == as_now:
            return _already(choice, kind)
        if (answer.target, answer.labels_as) == (choice.target, kind):
            return replace(answer, labels_as=None)
    return answer


def _of_both_kinds(
    line: str, answer: Correction | str | None, choice: Choice, watched: Collection[str]
) -> str:
    """What to say to a line that holds a wish about the columns and one about the evals, "" for
    any other. ``answer``: what the whole line comes to. One of the two would else be lost."""
    mine, rest = list[str](), list[str]()
    for one in _parts(line, _AND):
        its = _wish(one, choice, watched)
        if its is None:
            # What stands behind the name of a column can be the reason, or one more name.
            reason = isinstance(answer, Correction) and not _JUDGES.match(one)
            if not reason and not nearest(one, choice.names, whole=True):
                rest.append(one)
        # "predict who leaves" says what the answers are for, and no column.
        elif isinstance(its, Correction) or not (
            its.endswith(" already.") or (_PREDICT.match(one) and _NAMES in its)
        ):
            mine.append(one)
    if not mine or not rest:
        return ""
    return f"Type them one at a time: {', '.join(mine)}   then: {'   then: '.join(rest)}"


def _parts(line: str, cut: re.Pattern[str]) -> list[str]:
    """The wishes of a line, without words such as yes and please that stand alone."""
    return [one for one in cut.split(line) if not re.fullmatch(_OPEN, one, re.I)]


def pick(said: str, choice: Choice) -> Correction | str:
    """An answer to the question in front, where the name of a column is enough. The proposed one
    and an empty line are a yes. What --labels-as says goes for the column that is picked."""
    line = _on_a_line(said)
    opened = rf"{_OPEN}(?:(?:predict|guess|forecast|estimate|use|take|try|i\s+meant?)\s+)?"
    bare = re.sub(opened, "", line, count=1, flags=re.I) or line
    if not line or nearest(bare, choice.names) == [choice.target]:
        return _as_it_is(choice)
    kind = _AS.fullmatch(bare)
    if (answer := read(line, choice)) is None:
        who, how = (kind["what"], kind["how"]) if kind and kind["what"] else (bare, "")
        answer = _target(who, choice, how) or _no_such(bare, choice.names, "predict")
    if isinstance(answer, str) or answer.target == choice.target or kind is not None:
        return answer
    if choice.labels_as == "numbers" and not choice.of(answer.target).number:
        return (
            f"{answer.target} does not hold plain numbers, so it cannot be read as numbers. Type: "
            f"predict {answer.target} as labels"
        )
    return replace(answer, labels_as=choice.labels_as)


def _as_it_is(choice: Choice) -> Correction:
    return Correction(choice.target, choice.drop, choice.labels_as, choice.split_by)


def _with(choice: Choice, new: Correction) -> Choice:
    return replace(
        choice,
        target=new.target,
        drop=new.drop,
        labels_as=new.labels_as,
        split_by=new.split_by,
    )


def _already(choice: Choice, kind: str) -> str:
    said = "labels" if kind == "classes" else kind
    return f"{choice.target} is predicted as {said} already."


def _wish(line: str, choice: Choice, watched: Collection[str]) -> Correction | str | None:
    """What one line asks for, as ``read`` says it."""
    names = choice.names
    if (new := _AS.fullmatch(line)) is not None:
        if (its := _TAKE.fullmatch(new["what"] or "")) is None:
            return None
        who = its["who"] or "it"
        if _POINTS.fullmatch(who.lower()) or nearest(who, names) == [choice.target]:
            return _read_as(choice, new["how"])
        if its["new"]:
            return _target(who, choice, new["how"])
        only = f"Only {choice.target}, which the run predicts, is read as numbers or as labels."
        return only if nearest(who, names) else None
    if (new := _PREDICT.fullmatch(line)) is not None:
        return _target(new["flag"] or new["who"], choice)
    if _KEEP_ALL.fullmatch(line) is not None:
        if {*choice.drop} - {choice.split_by}:
            return replace(_as_it_is(choice), drop=())
        if choice.split_by:
            return (
                f"No model sees {choice.split_by} where the rows are split by it (to have it in "
                f"the run, type: split by {ROWS}). Every other column is used already."
            )
        return "Every column is used already."
    if (new := _SPLIT.fullmatch(line)) is not None:
        answer = _split(new[new.lastgroup or 0], choice, sure=not new["maybe"])
        if answer is not None:
            return answer
    if (out := _OUT.fullmatch(line)) is not None:
        return _left_out(out[out.lastgroup or 0], choice, watched, sure=not out["maybe"])
    if (kept := _KEEP.fullmatch(line)) is not None:
        answer = _kept(kept[kept.lastgroup or 0], choice, watched, sure=not kept["maybe"])
        if answer is not None:
            return answer
    if (new := _IT_IS.fullmatch(line)) is not None:
        # Where the target is called "target", such a line is about its labels.
        if new["who"] and _joined(choice.target) in ("target", "answer"):
            return None
        who = _ITS_REASON.sub("", new[new.lastgroup or 0])
        if nearest(who, names, whole=True):
            return _target(who, choice)
        near = [] if _OF_SOME_ROWS.search(who) else _near(who, names)
        return _no_such(who, names, "predict") if near and choice.target not in near else None
    return None


_NAMES = " The columns: "


def _near(said: str, names: Sequence[str]) -> list[str]:
    """The columns these words can mean, or the one that is spelled nearly like them."""
    if near := nearest(said, names):
        return near
    spelled = {_joined(name): name for name in names if _joined(name)}
    bare = _joined(_BEFORE_A_NAME.sub("", said))
    return [spelled[one] for one in get_close_matches(bare, spelled, 1, 0.8)]


def _no_such(said: str, names: Sequence[str], verb: str) -> str:
    """What to type in the place of words that are not one column."""
    near = _near(said, names)
    head = "Which one?" if len(near) > 1 else f"There is no column {said!r}."
    if near:
        return f"{head} Type: {'   or: '.join(f'{verb} {name}' for name in near[:4])}"
    return f"{head}{_NAMES}{_listed([*names], most=13)}"


def _several(said: str, names: Sequence[str], *, whole: bool = False) -> tuple[list[str], str]:
    """The columns of a list of names, and the first words of it that are not one column."""
    wrong = said
    for words in dict.fromkeys((said, _ITS_REASON.sub("", said))):
        one = len(nearest(words, names, whole=whole)) == 1
        each = [words] if one else [part for part in _LISTED.split(words) if part]
        found = [nearest(part, names, whole=whole) for part in each]
        if found and all(len(its) == 1 for its in found):
            return [its[0] for its in found], ""
        wrong = next((p for p, its in zip(each, found, strict=True) if len(its) != 1), said)
    return [], wrong


def _split_by_what(said: str) -> str:
    return _AROUND_IT.sub("", _BEHIND_A_NAME.sub("", _ITS_REASON.sub("", said)))


def _split(said: str, choice: Choice, *, sure: bool) -> Correction | str | None:
    """The run with whole ones of a column held back, or by single rows again. ``sure``: whether
    the line says split: "by accuracy" is about the evals, and "by tenure" can be."""
    who = _split_by_what(said)
    if _joined(who) == _joined(ROWS):
        if choice.split_by:
            return replace(_as_it_is(choice), split_by="")
        return "The rows are split one by one already."
    # Of patient_id and patient_age "patient" means the first.
    near = nearest(said, choice.names, whole=True) or nearest(who, choice.names)
    ids = [name for name in near if _says_id(name)]
    near = ids or near
    if len(near) != 1:
        return _no_such(who, choice.names, "split by") if sure or near else None
    if near[0] == choice.split_by:
        return f"The rows are split by {near[0]} already."
    if not sure and not ids:
        return f"To hold whole ones of {near[0]} back, type: split by {near[0]}"
    return replace(_as_it_is(choice), split_by=near[0])


def _read_as(choice: Choice, how: str) -> Correction | str:
    kind = "numbers" if how.lower().startswith("n") else "classes"
    if not choice.of(choice.target).number and kind == "numbers":
        return f"{choice.target} does not hold plain numbers, so it is predicted as labels."
    if not choice.of(choice.target).number or kind == choice.labels_as:
        return _already(choice, kind)
    return replace(_as_it_is(choice), labels_as=kind)


def _target(said: str, choice: Choice, how: str = "") -> Correction | str | None:
    """The run with another column to predict. None for words that go on about the evals, such as
    "predict fewer false alarms"."""
    names = choice.names
    found = nearest(said, names) or nearest(_ITS_REASON.sub("", said), names)
    if len(found) != 1:
        of_the_evals = not found and (_OF_SOME_ROWS.search(said) or len(said.split()) > 5)
        return None if of_the_evals else _no_such(said, names, "predict")
    its = choice.of(found[0])
    if its.name == choice.target:
        return _read_as(choice, how) if how else f"{its.name} is what it predicts already."
    if its.kind in _NO_NEWS:
        return f"I cannot predict {its.name}: {its.aside}."
    # An id that was predicted is one to leave out again.
    before = (choice.target,) if choice.of(choice.target).why else ()
    drop = _dropped_for(choice, its.name)
    drop = tuple(name for name in (*drop, *before) if name != its.name)
    if not {*names} - {its.name, *drop}:
        drop = proposed(choice.columns, its.name)
    split_by = "" if its.name == choice.split_by else choice.split_by
    new = replace(choice, target=its.name, drop=drop, labels_as=None, split_by=split_by)
    as_labels = not its.number and not how.lower().startswith("n")
    return _read_as(new, how) if how and not as_labels else _as_it_is(new)


def _left_out(
    said: str, choice: Choice, watched: Collection[str], *, sure: bool
) -> Correction | str | None:
    """The run without these columns too. ``sure``: whether the verb speaks of columns alone."""
    names = choice.names
    named = nearest(said, names, whole=True)
    if _OF_THE_EVALS.fullmatch(said) and not (sure and named):
        return None
    found, wrong = _several(said, names, whole=not sure)
    if wrong:
        answer = _no_such(wrong, names, "leave out")
        return answer if sure or (" Type: " in answer and not _OF_SOME_ROWS.search(said)) else None
    if not sure and (both := [name for name in found if name in watched]):
        number = watched[both[0]] if isinstance(watched, Mapping) else "N"
        its = f"leave out {both[0]}   or: drop group {number}"
        return f"Out of the run, or only the group? Type: {its}"
    if choice.target in found:
        other = choice.another()
        way = f" For another one, type: predict {other}" if other else ""
        return f"{choice.target} is what it predicts.{way}"
    if {*found} <= {*choice.unseen}:
        return f"{_listed(found)} {'is' if len(found) == 1 else 'are'} left out already."
    drop = tuple(dict.fromkeys((*choice.drop, *found)))
    if not {*names} - {choice.target, choice.split_by, *drop}:
        return "Then no column is left to learn from."
    return replace(_as_it_is(choice), drop=drop)


def _kept(
    said: str, choice: Choice, watched: Collection[str], *, sure: bool
) -> Correction | str | None:
    """The run with these columns again. ``sure``: whether the verb speaks of columns that are
    not left out too."""
    found, wrong = _several(said, choice.names)
    if wrong:
        answer = _no_such(wrong, choice.drop, "keep")
        return answer if " Type: " in answer else None
    if choice.split_by in found:
        return (
            f"No model sees {choice.split_by} where the rows are split by it. To have it in the "
            f"run, type: split by {ROWS}, keep {choice.split_by}"
        )
    if {*found} & {*choice.drop}:
        return replace(_as_it_is(choice), drop=tuple(n for n in choice.drop if n not in found))
    if not sure or {*found} & {*watched, choice.target}:
        return None
    return f"{_listed(found)} {'is' if len(found) == 1 else 'are'} used already."
