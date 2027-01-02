"""Tabular data loading + deterministic train/holdout split.

Loads a CSV and produces a reproducible, stratified split as a `TabularDataset`.
The split is leakage-safe by construction: it happens here, *before* any
preprocessing (which is the model's job, fit on train only). A content hash of
the data is recorded so any result is traceable to the exact data + split that
produced it.

The split is reproducible via a fixed seed (the data is static within a run).
Hash-based splitting — robust when the data itself evolves between runs — is a
later concern (see IDEAS / Week 8 discovery).
"""

from __future__ import annotations

import functools
import hashlib
import io
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

DEFAULT_TEST_SIZE = 0.2
DEFAULT_SEED = 42
# Above this many distinct target values, a numeric target is treated as regression.
_MAX_CLASSES_FOR_STRATIFY = 20
# Above this share of rows carrying their own distinct answer, the column is one-off
# text rather than a set of categories — 48 unique summaries in 60 rows is not a
# 48-class problem, and a count alone cannot tell the two apart.
_MOSTLY_UNIQUE = 0.5

LABELS_AS = {"classes": "classification", "numbers": "regression"}


@dataclass(frozen=True)
class TabularDataset:
    """A loaded tabular dataset, split into train + a sealed holdout.

    Holds live pandas objects (not a persisted contract), so it's a dataclass —
    not a Pydantic schema. The holdout stays untouched until scoring.
    """

    train_features: pd.DataFrame
    train_target: pd.Series
    test_features: pd.DataFrame
    test_target: pd.Series
    target: str
    features: list[str]
    seed: int
    test_size: float
    data_hash: str  # content fingerprint of the full dataset (a data version)
    user_split: bool = False  # the caller supplied train and holdout; nothing was shuffled
    task: str = "classification"  # the one place the task is decided; explicit metric wins
    labels_as: str | None = None  # the caller's word on whole-number labels: classes or numbers
    facts: tuple[str, ...] = ()  # host-run check lines, aggregate only, never a holdout row
    sources: tuple[Path, Path] | None = None  # the train and holdout files, links followed
    owner: str = ""  # what the rows are held back whole by, as a screen calls it; "" for by rows
    owners: pd.Series | None = None  # a number for whose each row is, training and holdout rows

    @property
    def n_train(self) -> int:
        return len(self.train_features)

    @property
    def n_test(self) -> int:
        return len(self.test_features)

    def owners_of(self, rows: pd.DataFrame) -> np.ndarray | None:
        """Whose each of these rows is, None where the split goes by single rows."""
        return None if self.owners is None else self.owners.loc[rows.index].to_numpy()

    @property
    def same_labels(self) -> bool:
        """Whether both sides hold the same labels. Where they do not, a column of
        probabilities has no label to be read by."""
        return set(self.train_target.unique()) == set(self.test_target.unique())


def _content_hash(frame: pd.DataFrame) -> str:
    """A stable content fingerprint of a dataframe — lightweight data versioning."""
    row_hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()[:16]


def train_fingerprint(dataset: TabularDataset) -> str:
    """The content fingerprint of the training rows, their features and target."""
    return _content_hash(pd.concat([dataset.train_features, dataset.train_target], axis=1))


def looks_like_classification(target: pd.Series) -> bool:
    """Discrete target: classification. Continuous target: regression.

    Text and booleans are classes. A number with a fractional part is a measurement,
    never a class. An integer-valued column is the only ambiguous case, and it reads
    as classes while it stays small; --labels-as settles that case, and an explicit
    metric overrides all of this.
    """
    values = target.dropna()
    if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
        return True
    numbers = values.astype(float)
    if bool((numbers % 1 != 0).any()):
        return False
    return bool(numbers.nunique() <= _MAX_CLASSES_FOR_STRATIFY)


def mostly_unique(target: pd.Series) -> bool:
    """Whether most rows have an answer of their own, as free text does. The RATIO decides
    this, not the count: 150 intents across 2,400 rows are a closed set, just a big one."""
    values = target.dropna()
    return bool(values.nunique() / max(1, len(values)) > _MOSTLY_UNIQUE)


def _has_fractions(numbers: pd.Series) -> bool:
    return bool((numbers.dropna().astype(float) % 1 != 0).any())


def why_not_labels(train: pd.Series, holdout: pd.Series) -> str:
    """Why no try on a table can be scored by label on these numbers, or "" where one can:
    scikit-learn takes no number with a fractional part for a label, and a try may answer
    labels of the training rows only. A few words among the numbers make them text."""
    name = repr(str(train.name))
    if all(pd.api.types.is_numeric_dtype(side) for side in (train, holdout)):
        for side, whose in ((train, name), (holdout, f"the holdout's {name}")):
            if _has_fractions(side):
                return f"{whose} has {describe_target(side)}"
    elif (no_numbers(train) + no_numbers(holdout)) * 2 >= len(train) + len(holdout):
        return ""
    return "" if holdout.isin(train).any() else f"no training row has a {name} the holdout has"


def describe_target(target: pd.Series) -> str:
    """Why the task was read the way it was, for the line printed before a run."""
    values = target.dropna()
    n = int(values.nunique())
    if pd.api.types.is_bool_dtype(values):
        return "a boolean column"
    if not pd.api.types.is_numeric_dtype(values):
        return f"{n} text labels"
    if bool((values.astype(float) % 1 != 0).any()):
        return f"{n} distinct numbers with fractional values"
    return f"{n} distinct integer values"


class LabelsAsError(ValueError):
    """--labels-as names a reading these labels cannot take; the message says why."""


class OwnAnswersError(ValueError):
    """More than half as many different answers as rows, so some stand on one row and no split
    has each on both sides. What helps goes by the kind of run, which the loader is not told."""

    def __init__(self, target: pd.Series) -> None:
        given = target.count()
        rows = f"{len(target):,} rows"
        if given < len(target):
            rows = f"the {given:,} of its {rows} that have one"
        super().__init__(
            f"{str(target.name)!r} has {target.nunique():,} different answers in {rows}, too many "
            "for a split to have each on both sides"
        )
        self.numbers = pd.api.types.is_numeric_dtype(target)
        # The rows to correct in a column of numbers, which a few words turn into one of text.
        of_numbers = no_numbers(target) * 2 < given
        words = no_numbers(target, learned=True)
        self.without = words + len(target) - given if of_numbers else 0
        # A label on this many rows can be learned once the rows are split by hand.
        self.repeats = int(target.value_counts().iloc[0]) >= 10 and not (
            self.numbers and _has_fractions(target)
        )


def task_for_labels(target: pd.Series, labels_as: str) -> str:
    """The task ``--labels-as`` names. It settles whole numbers only: text and booleans
    are never numbers, and a number with a fractional part is never a class."""
    if labels_as not in LABELS_AS:
        raise ValueError(f"labels_as must be classes or numbers, got {labels_as!r}")
    values = target.dropna()
    numbers = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
    if labels_as == "numbers" and not numbers:
        raise LabelsAsError(
            f"--labels-as numbers cannot read {target.name!r} ({describe_target(target)}) "
            "as numbers: text and true/false labels are classes"
        )
    if labels_as == "classes" and numbers and bool((values.astype(float) % 1 != 0).any()):
        raise LabelsAsError(
            f"--labels-as classes cannot read {target.name!r} ({describe_target(target)}) "
            "as classes: a number with a fractional part is a measurement, never a class"
        )
    return LABELS_AS[labels_as]


def _resolve_task(target: pd.Series, task: str | None, labels_as: str | None = None) -> str:
    if labels_as is not None:
        return task_for_labels(target, labels_as)
    if task is not None:
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be classification or regression, got {task!r}")
        return task
    return "classification" if looks_like_classification(target) else "regression"


log = logging.getLogger(__name__)


class ExcelFileError(ValueError):
    """The file is an Excel file, whatever its name says; the message says what to do."""


_EXCEL_NAMES = {".xlsx", ".xlsm", ".xlsb"}
# An .xlsx file is a zip file. pandas opens a CSV in a .zip by its name.
_ZIP, _OLD_EXCEL = b"PK\x03\x04", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


@functools.cache
def _from_a_pipe(path: Path) -> bytes:
    """What a pipe holds, kept because it can be read only once."""
    return path.read_bytes()


@functools.cache
def _say_latin(path: Path) -> None:
    """Said once: a run reads its file for every column it may offer."""
    log.info("%s is not UTF-8; re-reading as latin-1", path)


def _refuse_excel(path: Path, first: bytes) -> None:
    zipped = first.startswith(_ZIP) and path.suffix.lower() != ".zip"
    if zipped or first == _OLD_EXCEL or path.suffix.lower() in _EXCEL_NAMES:
        raise ExcelFileError(
            f"{path.name} is an Excel file, and iterate reads CSV files; open it in Excel, save "
            "the sheet as CSV (File, Save As) and start again with that file"
        )


def read_table(path: str | Path, *, at_once: bool = False) -> pd.DataFrame:
    """The rows of a file as its user knows them: split by commas, semicolons or tabs, in UTF-8
    or not.

    Plain `pd.read_csv` assumes UTF-8 and raises `UnicodeDecodeError` on anything
    else. That is not an edge case: any European export with a euro sign or an
    accented product name is latin-1, and the user's first contact with the tool
    would be a decoding traceback on a file that opens fine in every spreadsheet.
    Try UTF-8 first, then latin-1, which is byte-complete and cannot itself fail. Where nearly
    all signs are UTF-8, the broken ones are replaced instead: read as latin-1 every other word
    with an accent would be another word.

    ``at_once``: pandas reads a long file in pieces, and the 1005 of a piece of numbers is another
    value than the 1005 of a piece with a word in it. Read at once, a column has one type.
    """
    path = Path(path)
    # A Mac goes on reading a file under /dev where the last look at it stopped.
    piped = path.exists() and (not path.is_file() or path.is_relative_to("/dev"))

    def opened() -> Path | io.BytesIO:
        return io.BytesIO(_from_a_pipe(path)) if piped else path

    with io.BytesIO(_from_a_pipe(path)) if piped else path.open("rb") as file:
        _refuse_excel(path, file.read(8))
    how = {"low_memory": False} if at_once else {}
    try:
        return _read_split(opened, **how)
    except UnicodeDecodeError:
        if _nearly_utf_8(_from_a_pipe(path) if piped else path.read_bytes()):
            return _read_split(opened, encoding_errors="replace", **how)
        _say_latin(path)
        return _read_split(opened, encoding="latin-1", **how)


def _nearly_utf_8(raw: bytes) -> bool:
    text = raw.decode("utf-8", "replace")
    signs = len(text) - len(text.encode("ascii", "ignore"))
    return text.count("\ufffd") <= 0.1 * signs


# Commas that can stand between thousands.
_THOUSANDS = r"[-+]?[1-9]\d{0,2}(?:,\d{3})+"


def _read_split(opened: Callable[[], Path | io.BytesIO], **how: Any) -> pd.DataFrame:
    # The header alone, since commas in a text can make the rows under it unreadable. It is split
    # by the sign that gives the most columns, and by commas where two give as many.
    wide = {sign: len(pd.read_csv(opened(), nrows=0, sep=sign, **how).columns) for sign in ",;\t"}
    sign = max(wide, key=lambda one: wide[one])
    if sign == ",":
        return pd.read_csv(opened(), **how)
    frame = pd.read_csv(opened(), sep=sign, **how)
    texts = {
        name: frame[name].dropna().astype(str)
        for name in frame
        if not pd.api.types.is_numeric_dtype(frame[name])
    }
    if not any(cells.str.contains(",").any() for cells in texts.values()):
        return frame
    commas = pd.read_csv(opened(), sep=sign, decimal=",", **how)
    numbers = [name for name in texts if pd.api.types.is_numeric_dtype(commas[name])]
    # Where every comma can stand between thousands, 999 and 1,234 would turn into 999 and 1.234.
    if any(
        (texts[name].str.contains(",") & ~texts[name].str.fullmatch(_THOUSANDS)).any()
        for name in numbers
    ):
        return frame.assign(**{name: commas[name].to_numpy() for name in numbers})
    return frame


def _without(frame: pd.DataFrame, drop: Sequence[str], target: str) -> pd.DataFrame:
    """The rows without these columns. One that this file does not have is left out already."""
    if not drop:
        return frame
    if target in drop:
        raise ValueError(f"{target!r} is the column to predict, so it cannot be left out")
    left = frame.drop(columns=[*drop], errors="ignore")
    if target in left.columns and len(left.columns) == 1:
        raise ValueError("no column is left to learn from; leave out fewer of them")
    return left


class SplitByError(ValueError):
    """The rows cannot be held back whole by this column; the message says why."""


def _refuse_unknown(drop: Sequence[str], *files: pd.DataFrame) -> None:
    names = [str(name) for name in files[0].columns]
    for one in drop:
        if not any(one in file.columns for file in files):
            raise ValueError(f"there is no column {one!r} to leave out; the columns are {names}")


def split_frame(
    frame: pd.DataFrame,
    target: str,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    stratify: bool = True,
    task: str | None = None,
    labels_as: str | None = None,
    split_by: str = "",
) -> TabularDataset:
    """A deterministic train/holdout split of one frame.

    ``stratify`` keeps the class balance identical in train and holdout for a
    classification target; it is ignored for a regression target. ``task`` is the
    caller's word (an explicit metric) and overrides the heuristic. ``labels_as``
    (classes or numbers) decides the task over both, and raises LabelsAsError for
    labels it cannot name. ``split_by``: the column that says whose a row is. All rows of an
    owner then stand on one side, and the column is no feature.
    """
    if target not in frame.columns:
        raise ValueError(f"target column {target!r} not in columns {list(frame.columns)}")

    data_hash, owners = _content_hash(frame), None
    if split_by:
        # Whose a row is is looked up by its name, and a file can give two rows one name.
        frame = frame if frame.index.is_unique else frame.reset_index(drop=True)
        owners = _owners(frame, target, split_by)
    features = _features(frame, target, split_by)
    feature_frame = frame[features]
    target_col = frame[target]
    resolved = _resolve_task(target_col, task, labels_as)
    if resolved == "classification":
        _refuse_mixed(target_col)

    stratify_on = target_col if (stratify and resolved == "classification") else None
    # scikit-learn refuses both too: its message lists every answer, or says "contains NaN".
    if stratify_on is not None and mostly_unique(target_col):
        raise OwnAnswersError(target_col)
    if stratify_on is not None and (empty := int(target_col.isna().sum())):
        raise ValueError(f"{no_answer(target, empty, len(target_col))}; {_READS_AS_EMPTY}")
    if owners is None:
        train_feat, test_feat, train_tgt, test_tgt = train_test_split(
            feature_frame,
            target_col,
            test_size=test_size,
            random_state=seed,
            stratify=stratify_on,
        )
    else:
        kept, held = _whole(owners, target_col, stratify_on is not None, test_size, seed)
        train_feat, test_feat = feature_frame.iloc[kept], feature_frame.iloc[held]
        train_tgt, test_tgt = target_col.iloc[kept], target_col.iloc[held]

    return TabularDataset(
        train_features=train_feat,
        train_target=train_tgt,
        test_features=test_feat,
        test_target=test_tgt,
        target=target,
        features=features,
        seed=seed,
        test_size=test_size,
        data_hash=data_hash,
        task=resolved,
        labels_as=labels_as,
        owner="" if owners is None else str(owners.name),
        owners=owners,
    )


def _features(frame: pd.DataFrame, target: str, split_by: str = "") -> list[str]:
    """The columns to learn from."""
    features = [col for col in frame.columns if col not in (target, split_by)]
    if not features:
        raise ValueError(f"beside {target!r} no column is left to learn from")
    return features


def _owners(frame: pd.DataFrame, target: str, split_by: str) -> pd.Series:
    """Whose each row is by this column, or why no split can go by it."""
    from iterate.core import together

    if split_by not in frame.columns:
        names = [str(name) for name in frame.columns]
        raise SplitByError(f"there is no column {split_by!r} to split by; the columns are {names}")
    if split_by == target:
        raise SplitByError(f"{split_by!r} is the column to predict, so no split can go by it")
    if len(frame.columns) == 2:
        raise SplitByError(f"beside {split_by!r} no column is left to learn from")
    owners = together.owners(frame, split_by)
    if (many := int((owners.value_counts() > 1).sum())) < together.FEWEST:
        stand = "no value" if not many else f"only {many} value{'s' * (many > 1)}"
        raise SplitByError(
            f"{stand} of {split_by!r} stand{'s' * (many < 2)} on more than one row, and to hold "
            f"whole ones back takes {together.FEWEST}"
        )
    return owners


def _whole(
    owners: pd.Series, target: pd.Series, labels: bool, share: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """The rows to learn from and the rows held back, by position and in no order, with all rows
    of an owner on one side."""
    from iterate.core import together

    held = together.held_back(owners.to_numpy(), target, labels, share=share, seed=seed)
    if labels and (gone := {*target.unique()} - ({*target[held]} & {*target[~held]})):
        few = owners.groupby(target).nunique()[[*gone]]
        many, label = int(few.min()), " ".join(str(few.idxmin()).split())[:30]
        raise SplitByError(
            f"only {many:,} of {owners.name} {'has' if many == 1 else 'have'} {target.name} = "
            f"{label}, so a split that holds whole ones back would lack it on one side"
        )
    order = np.random.default_rng(seed).permutation(len(held))
    return order[~held[order]], order[held[order]]


_READS_AS_EMPTY = (
    "a label written None, NA, N/A or null reads as empty too, so write it as another word"
)


def no_answer(target: str, empty: int, rows: int) -> str:
    return (
        f"{target!r} is empty in {empty:,} of the {rows:,} rows, and no model can learn from such a "
        "row or be scored on it; take them out and start again"
    )


def _refuse_mixed(labels: pd.Series) -> None:
    """pandas reads a big file in pieces, and one stray word leaves numbers in one piece
    and text in the next. Such labels cannot be sorted, or matched to an answer."""
    values = labels.dropna().unique()
    texts = [v for v in values if isinstance(v, str)]
    if texts and len(texts) < len(values):
        number = next(v for v in values if not isinstance(v, str))
        # The word itself, and not a number that was read as text beside it.
        word = next((v for v in texts if _number(v) is None), texts[0])
        # Where most rows have a label of their own, one is a holdout answer.
        such = "" if mostly_unique(labels) else f", such as {number} and {word!r}"
        raise ValueError(
            f"some labels of {str(labels.name)!r} are numbers and some are text{such}; "
            "write them all one way"
        )


def _number(label: Any) -> float | None:
    """The number a label stands for, true and false included, or None for a word."""
    text = str(label).strip().lower()
    try:
        return float({"true": "1", "false": "0"}.get(text, text))
    except ValueError:
        return None


def no_numbers(answers: pd.Series, *, learned: bool = False) -> int:
    """How many of these no score of numbers can read, empty cells aside: words and infinity.
    ``learned``: a model learns from them, so what pandas keeps as text counts too, such as
    1_000 or a number beside the space a web page leaves."""
    rows = answers.value_counts()
    if learned:
        read = pd.to_numeric(rows.index.astype(str), errors="coerce")
        return int(rows[~np.isfinite(read)].sum())

    def reads(one: Any) -> bool:
        try:
            return math.isfinite(float(one))
        except (ValueError, OverflowError):
            return False

    return sum(int(n) for one, n in rows.items() if not reads(one))


def _in_one_type(train: pd.Series, holdout: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Both sides' labels in one type. Two files can write one label as 1 and 1.0, as 1
    and True, or as 1.0 and "1" where only one of them also holds a word, and a name or a
    count reads the text. The training rows' way of writing it is kept where the holdout's
    labels can be written so too."""
    numeric = [pd.api.types.is_numeric_dtype(side) for side in (train, holdout)]
    if train.dtype == holdout.dtype or not any(numeric):
        return train, holdout
    if not all(numeric):
        written = {_number(v): str(v) for v in train.unique()}
        written.pop(None, None)
        as_train = {v: written.get(_number(v), str(v)) for v in holdout.unique()}
        return train.astype(str), holdout.map(as_train)
    cast = holdout.astype(train.dtype)
    if bool((cast == holdout).all()):
        return train, cast
    # True is 1 beside a 2, and 4 is 4.0 beside 4.5.
    cast = train.astype(holdout.dtype)
    return cast if bool((cast == train).all()) else train, holdout


def words_for_numbers(train: pd.DataFrame, holdout: pd.DataFrame) -> dict[str, str]:
    """The columns with numbers to learn from and a word in the holdout, each with that word. A
    table model that has learned numbers stops there."""
    words = {}
    for name in train.select_dtypes("number"):
        if name in holdout and not pd.api.types.is_numeric_dtype(holdout[name]):
            words[name] = next((x for x in holdout[name].dropna() if _number(x) is None), "")
    return {name: word for name, word in words.items() if word}


def dataset_from_frames(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    target: str,
    *,
    seed: int = DEFAULT_SEED,
    task: str | None = None,
    labels_as: str | None = None,
) -> TabularDataset:
    """A dataset from a split the CALLER made. Membership and labels are untouched.

    Rows are shuffled with the fixed seed, pairing kept, because a file sorted by
    label would otherwise reach the kernel with its order encoding the answer. The
    holdout is reordered to the training frame's columns so the kernel sees one
    layout, and its index is kept disjoint from train. ``labels_as`` is checked on
    the holdout's labels too, which are scored as the task it names.
    """
    for name, frame in (("train", train), ("holdout", holdout)):
        if target not in frame.columns:
            raise ValueError(
                f"target column {target!r} not in the {name} columns {list(frame.columns)}"
            )
        if frame.empty:
            raise ValueError(f"the {name} file has no rows")
        if empty := int(frame[target].isna().sum()):
            words = "" if pd.api.types.is_numeric_dtype(frame[target]) else f"; {_READS_AS_EMPTY}"
            raise ValueError(
                f"the {name} file has {empty} empty {target!r} value(s); take them out and start "
                f"again{words}"
            )
    features = _features(train, target)
    missing = sorted(set(features) - set(holdout.columns))
    extra = sorted(set(holdout.columns) - set(train.columns))
    if missing or extra:
        raise ValueError(
            f"train and holdout columns differ: the holdout is missing {missing} "
            f"and has extra {extra}"
        )
    holdout = holdout[[*features, target]]
    holdout.index = pd.RangeIndex(len(train), len(train) + len(holdout))
    train = train.sample(frac=1, random_state=seed)
    holdout = holdout.sample(frac=1, random_state=seed)

    resolved = _resolve_task(train[target], task, labels_as)
    train_target, test_target = train[target], holdout[target]
    in_text = not pd.api.types.is_numeric_dtype(test_target)
    if resolved == "regression" and in_text and not no_numbers(test_target):
        # No model learns from it, so 1_000 is scored as the number it is.
        test_target = test_target.map(float)
    if labels_as is not None:
        task_for_labels(test_target, labels_as)
    if resolved == "classification":
        for side in (train_target, test_target):
            _refuse_mixed(side)
        train_target, test_target = _in_one_type(train_target, test_target)
        unseen = set(test_target.unique()) - set(train_target.unique())
        if unseen:
            # Where every row has an answer of its own, a class is a holdout answer.
            named = [] if mostly_unique(train_target) else sorted(str(v) for v in unseen)[:5]
            log.warning(
                "holdout has %d class(es) absent from train%s",
                len(unseen),
                f": {named}" if named else "",
            )

    n_train, n_test = len(train), len(holdout)
    return TabularDataset(
        train_features=train[features],
        train_target=train_target,
        test_features=holdout[features],
        test_target=test_target,
        target=target,
        features=features,
        seed=seed,
        test_size=n_test / (n_train + n_test),
        data_hash=_content_hash(
            pd.concat([train.sort_index(), holdout.sort_index()], ignore_index=True)
        ),
        user_split=True,
        task=resolved,
        labels_as=labels_as,
    )


def load_csv(
    path: str | Path,
    target: str,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    stratify: bool = True,
    task: str | None = None,
    labels_as: str | None = None,
    drop: Sequence[str] = (),
    split_by: str = "",
) -> TabularDataset:
    """Load a CSV and return a deterministic train/holdout split. ``drop``: the columns that
    nothing after this may see. The split is the same with them and without. ``split_by``: as in
    ``split_frame``, and it can be one of ``drop``, for an id can say whose a row is."""
    frame = read_table(path, at_once=bool(split_by))
    _refuse_unknown(drop, frame)
    dataset = split_frame(
        _without(frame, [one for one in drop if one != split_by], target),
        target,
        test_size=test_size,
        seed=seed,
        stratify=stratify,
        task=task,
        labels_as=labels_as,
        split_by=split_by,
    )
    return replace(dataset, sources=(Path(path).resolve(), Path(path).resolve()))


def load_split(
    train_path: str | Path,
    holdout_path: str | Path,
    target: str,
    *,
    seed: int = DEFAULT_SEED,
    task: str | None = None,
    labels_as: str | None = None,
    drop: Sequence[str] = (),
) -> TabularDataset:
    """Two CSVs the user split themselves; the holdout is sealed as it stands. ``drop``: as in
    ``load_csv``, where a column that only one of the files has can go too."""
    train, holdout = read_table(train_path), read_table(holdout_path)
    _refuse_unknown(drop, train, holdout)
    dataset = dataset_from_frames(
        _without(train, drop, target),
        _without(holdout, drop, target),
        target,
        seed=seed,
        task=task,
        labels_as=labels_as,
    )
    return replace(dataset, sources=(Path(train_path).resolve(), Path(holdout_path).resolve()))


def with_smaller_holdout(dataset: TabularDataset, n: int) -> TabularDataset:
    """The same dataset with its holdout cut to the first ``n`` rows, or to whole owners with
    about as many where the split goes by them.

    Both loaders shuffle rows with the fixed seed, so the first ``n`` is a random
    subset and the SAME subset for every candidate, which keeps the comparison
    paired. The winner is re-scored on the whole holdout at the end.
    """
    if n >= len(dataset.test_features) or n <= 0:
        return dataset
    kept = np.arange(dataset.n_test) < n
    if (whose := dataset.owners_of(dataset.test_features)) is not None:
        from iterate.core import together

        kept = together.of_some(whose, n)
    return replace(
        dataset,
        test_features=dataset.test_features[kept],
        test_target=dataset.test_target[kept],
    )


__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_TEST_SIZE",
    "LABELS_AS",
    "ExcelFileError",
    "LabelsAsError",
    "OwnAnswersError",
    "SplitByError",
    "TabularDataset",
    "dataset_from_frames",
    "describe_target",
    "load_csv",
    "load_split",
    "no_answer",
    "no_numbers",
    "read_table",
    "split_frame",
    "task_for_labels",
    "train_fingerprint",
    "why_not_labels",
    "with_smaller_holdout",
    "words_for_numbers",
]
