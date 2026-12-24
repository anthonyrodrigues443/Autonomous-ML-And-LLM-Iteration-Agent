"""How often a switch between two (model, setting) pairs that truly tie wins, under each
bar Tony weighed for it, replayed free on recorded runs.

    python -m evals.replay_switch RUN_DIR [RUN_DIR ...] [--json FILE]

A switch asks the best prompt at another pair, first on the holdout the best was judged
on and then, where it did not lose there, on training rows (Day 10 call 19, T1). Two
recorded runs that asked one model, at one call key, the same prompt are two fresh draws
of one pair: a switch between them changes nothing, so every switch a bar lets through
is a false one. In practice the prompt is the starting one: each run's baseline asks it
on the holdout, and its screen, search or session asks it on the training rows. Only
draws filed under one call key are paired.

For every ordered pair of draws, one the incumbent and one the switch, it counts the
switches each bar lets through:

- the holdout alone: higher on the holdout, as a prompt experiment is judged;
- (a) the holdout, then the training rows the session ranked and checked on
  (`order[:check]`);
- (b) the holdout, then a fresh chunk of the base's size after those rows
  (`order[check:check + base]`): no screen, search or session reads it, so neither draw
  was picked on it. Where the training rows hold no such chunk, (b) is (a);
- (b) stand-in: the holdout, then the check chunk alone (`order[base:check]`), a chunk of
  (b)'s size that recorded runs did answer, though their own checks read it;
- (c) the holdout, then the holdout and the rows of (a) pooled, as the screen's check
  pools its two chunks;

each with an equal score staying, and with an equal score going to the switch where it
is cheaper to serve at the tokens it measured on the holdout. A pass is won by a higher
score; a switch that loses the holdout makes no second pass. With three draws or more,
the best draw on the holdout is also taken as the incumbent, as a best prompt is: the
winner's curse. The real-pair table sets two settings of one model against each other
the same way.

A draw is one cache's own answers. A run started on a copy of another run's cache holds
that run's rows first, in the same order: those are the other run's draw, not its own.
The holdout's labels are sealed in a run folder, so a holdout pass is scored as its run
recorded it (`runs.baseline_json` in memory.db), and two passes are compared only where
they left out the same records. The pooled score rebuilds each holdout pass's counts
from its recorded precision, recall and accuracy, so (c) is measured on a two-label task
only.

No model is called and no key is read: the caches are opened read-only and no client is
built.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sqlite3
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evals.replay_screen import (
    Data,
    Model,
    _lookup,
    _prompts_yaml,
    _read_only,
    in_full,
    models_of,
)
from iterate.core import screen, slices
from iterate.core.prompt_runtime import (
    NO_REPLY,
    UNPARSEABLE,
    _answer_cap,
    _key,
    call_key_for,
    scorer_for,
)
from iterate.core.prompting import Prompt, render
from iterate.core.scoring import direction, split_name

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    Score = Callable[[Sequence[Any], Sequence[Any]], float]

BARS = ("holdout", "a", "b", "b_stand_in", "c")
SHORT = ("holdout alone", "(a)", "(b)", "(b) stand-in", "(c)")
TIES = ("stay", "cheaper")
_WHOLE = 0.8
_KEYS_PER_QUERY = 500
# Answers land in the order a pass's parallel calls finish, so two runs nobody copied
# share at most their first few calls, the probes, at a temperature of 0.
_COPIED = 50


@dataclass(frozen=True)
class Sample:
    """What a switch is judged on, as the session and the kernel read it: the training
    rows in the session's order up to the end of the fresh chunk, and the holdout."""

    data: Data
    holdout: list[dict[str, Any]]
    room: bool

    @property
    def fresh(self) -> tuple[int, int]:
        """(b)'s rows: the fresh chunk, or (a)'s where the training rows hold none."""
        if not self.room:
            return 0, self.data.check
        return self.data.check, self.data.check + self.data.base


def load_sample(runs: Sequence[Path]) -> Sample:
    """The rows from the first run folder holding the train.csv, holdout.csv and
    meta.json its session read."""
    import pandas as pd

    for run in runs:
        found = _prompts_yaml(run)
        if found is None:
            continue
        folder = found[1]
        if not all((folder / f).exists() for f in ("train.csv", "holdout.csv", "meta.json")):
            continue
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        frame = pd.read_csv(folder / "train.csv")
        target = str(meta["target"])
        truth = frame[target].tolist()
        kind = str(meta.get("sample_kind") or meta.get("task_kind") or "classification")
        order = slices.slice_order(truth, kind=kind)
        base = slices.base_size(order, truth, kind=kind)
        check = slices.check_size(base, len(frame))
        kept = order[: check + base]
        numeric = meta.get("numeric_range")
        data = Data(
            rows=frame.drop(columns=[target]).iloc[kept].to_dict(orient="records"),
            truth=[truth[i] for i in kept],
            prompt=Prompt.from_dict(meta["baseline_prompt"]),
            columns=[str(c) for c in meta["features"]],
            labels=meta.get("labels"),
            numeric=tuple(numeric) if numeric else None,
            metric=str(meta["metric"]),
            task_kind=str(meta.get("task_kind") or "classification"),
            median=meta.get("median"),
            base=base,
            check=check,
            source=str(folder),
        )
        holdout = pd.read_csv(folder / "holdout.csv").to_dict(orient="records")
        return Sample(data, holdout, room=len(frame) >= check + base)
    raise SystemExit("no run folder holds the train.csv, holdout.csv and meta.json a session read")


def _caches(runs: Sequence[Path]) -> list[Path]:
    return [c for run in runs if (c := run / ".iterate" / "prompt-answers.db").exists()]


def _common(x: Sequence[tuple[str, str]], y: Sequence[tuple[str, str]]) -> int:
    n = 0
    for a, b in zip(x, y, strict=False):
        if a != b:
            break
        n += 1
    return n


def seeded(caches: Sequence[Path]) -> dict[Path, set[str]]:
    """The keys each cache holds as a copy of another's: a run started on a copy of
    another run's cache holds that run's rows first, in the same order. A later cache
    that starts with every row of an earlier one (two or more), or with _COPIED of its
    rows, holds a copy; the rows stay the earlier cache's draw."""
    rows: dict[Path, list[tuple[str, str]]] = {}
    opened: dict[Path, float] = {}
    for cache in caches:
        try:
            conn = _read_only(cache)
            try:
                listed = conn.execute("SELECT key, value FROM answers ORDER BY rowid")
                rows[cache] = [(str(k), str(v)) for k, v in listed.fetchall()]
                try:
                    first = conn.execute("SELECT MIN(opened_at) FROM tuning_runs").fetchone()[0]
                except sqlite3.Error:
                    first = None
            finally:
                conn.close()
        except sqlite3.Error:
            continue
        opened[cache] = math.inf if first is None else float(first)
    copied: dict[Path, set[str]] = {cache: set() for cache in rows}
    ordered = sorted(rows, key=lambda c: (opened[c], str(c)))
    for i, later in enumerate(ordered):
        for earlier in ordered[:i]:
            n = _common(rows[earlier], rows[later])
            if n >= _COPIED or (n >= 2 and n == len(rows[earlier])):
                copied[later].update(k for k, _ in rows[later][:n])
    return copied


def recorded_scores(runs: Sequence[Path]) -> dict[tuple[str, ...], dict[str, float]]:
    """Every holdout pass a run kept as its baseline: its answers, and the scores the run
    recorded for them."""
    found: dict[tuple[str, ...], dict[str, float]] = {}
    for run in runs:
        db = run / ".iterate" / "memory.db"
        if not db.exists():
            continue
        try:
            conn = _read_only(db)
            try:
                kept = conn.execute("SELECT baseline_json FROM runs").fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            continue
        for (text,) in kept:
            try:
                doc = json.loads(text)
                answers = json.loads(doc["artifacts"]["answers.json"])
                values = doc["metrics"]["values"]
            except (TypeError, KeyError, ValueError):
                continue
            if isinstance(answers, list) and isinstance(values, dict):
                found.setdefault(
                    tuple(str(a) for a in answers), {str(k): float(v) for k, v in values.items()}
                )
    return found


def prices(caches: Sequence[Path]) -> dict[tuple[str, str], tuple[float, float]]:
    """Each (provider, model)'s price a million tokens in and out from any cache's
    ledger, a free model at nothing."""
    found: dict[tuple[str, str], tuple[float, float]] = {}
    queries = (
        "SELECT provider, scope, model, usd_per_1m_in, usd_per_1m_out, free FROM tuning_prices",
        "SELECT provider, NULL, model, usd_per_1m_in, usd_per_1m_out, 0 FROM tuning_runs",
    )
    for cache in caches:
        try:
            conn = _read_only(cache)
        except sqlite3.Error:
            continue
        try:
            for query in queries:
                try:
                    listed = conn.execute(query).fetchall()
                except sqlite3.Error:
                    continue
                for provider, scope, model, usd_in, usd_out, free in listed:
                    name = str(provider or str(scope or "").split("|", 1)[0])
                    if free:
                        found.setdefault((name, str(model)), (0.0, 0.0))
                    elif usd_in is not None and usd_out is not None:
                        found.setdefault((name, str(model)), (float(usd_in), float(usd_out)))
        finally:
            conn.close()
    return found


def _tokens(cache: Path, keys: list[str]) -> tuple[float, float] | None:
    got: list[tuple[int, int]] = []
    try:
        conn = _read_only(cache)
    except sqlite3.Error:
        return None
    try:
        for start in range(0, len(keys), _KEYS_PER_QUERY):
            chunk = keys[start : start + _KEYS_PER_QUERY]
            marks = ",".join("?" * len(chunk))
            listed = conn.execute(
                "SELECT prompt_tokens, completion_tokens FROM answer_tokens "
                f"WHERE key IN ({marks})",
                chunk,
            )
            got += [(int(i), int(o)) for i, o in listed.fetchall()]
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    if not got:
        return None
    return statistics.fmean(i for i, _ in got), statistics.fmean(o for _, o in got)


@dataclass(frozen=True)
class Draw:
    """One cache's answers of one pair to the starting prompt: on the holdout, with the
    scores its run recorded for them, and on the training rows in the session's order;
    and what one record costs to serve at the tokens it measured on the holdout."""

    pair: str
    run: str
    holdout: list[str]
    train: list[str]
    values: dict[str, float]
    cost: float | None = None

    def has(self, lo: int, hi: int) -> bool:
        return hi > lo and sum(a != NO_REPLY for a in self.train[lo:hi]) >= _WHOLE * (hi - lo)


def _setting(call: dict[str, Any] | None) -> str:
    from iterate.core.call_settings import CallSettings, label

    if not call:
        return "no recorded settings"
    settings = CallSettings.from_dict(call)
    return f"{label(settings)}, up to {settings.max_tokens:,} tokens"


def pairs_of(entry: Model, sample: Sample) -> list[tuple[str, str]]:
    """Each call key the model's recorded runs were sent at, once, with its name."""
    from iterate.core.call_settings import CallSettings

    provider = entry.scope.split("|", 1)[0]
    cap = _answer_cap(sample.data.labels, sample.data.numeric)
    found: dict[str, str] = {}
    for call in [*entry.calls, None]:
        settings = CallSettings.from_dict(call) if call else None
        filed = call_key_for(settings, provider=provider, model=entry.model, default_cap=cap)
        found.setdefault(json.dumps(filed, sort_keys=True), _setting(call))
    return list(found.items())


def draws_of(
    entry: Model,
    filed: str,
    name: str,
    sample: Sample,
    *,
    scores: dict[tuple[str, ...], dict[str, float]],
    copied: dict[Path, set[str]] | None,
    rates: dict[tuple[str, str], tuple[float, float]],
) -> list[Draw]:
    """Each cache's draw of the pair filed under ``filed``, where its holdout answers
    are a pass a run recorded. ``copied`` None reads a cache's copies too, for the
    real-pair table, where a copy is still a draw of its pair."""
    data = sample.data
    call = json.loads(filed)
    train = [render(data.prompt.user_template, row, data.columns) for row in data.rows]
    held = [render(data.prompt.user_template, row, data.columns) for row in sample.holdout]
    keys_train = [_key(entry.scope, entry.model, data.prompt, t, call) for t in train]
    keys_held = [_key(entry.scope, entry.model, data.prompt, t, call) for t in held]
    provider = entry.scope.split("|", 1)[0]
    rate = rates.get((provider, entry.model))
    found: list[Draw] = []
    for cache, run in zip(entry.caches, entry.runs, strict=True):
        skip = copied.get(cache, set()) if copied is not None else set()
        got = {k: v for k, v in _lookup(cache, keys_held + keys_train).items() if k not in skip}
        holdout = [got.get(k, NO_REPLY) for k in keys_held]
        values = scores.get(tuple(holdout))
        if values is None:
            continue
        cost = None
        measured = _tokens(cache, [k for k in keys_held if k in got])
        if rate is not None and measured is not None:
            cost = (measured[0] * rate[0] + measured[1] * rate[1]) / 1e6
        answers = [got.get(k, NO_REPLY) for k in keys_train]
        found.append(Draw(f"{entry.name} ({name})", run, holdout, answers, values, cost))
    return found


def _order(mine: float, theirs: float) -> int | None:
    if not (math.isfinite(mine) and math.isfinite(theirs)):
        return None
    return (theirs > mine) - (theirs < mine)


class Judge:
    """Each pass and each bar, the incumbent against the switch, on one sample."""

    def __init__(self, sample: Sample) -> None:
        data = sample.data
        self.sample = sample
        self.metric = in_full(data.metric, data.labels)
        self.score: Score = scorer_for(data.metric, data.task_kind, median=data.median)
        self.sign = 1.0 if direction(data.metric) == "maximize" else -1.0

    def scores(self, draw: Draw) -> dict[str, float]:
        """What the draw's run stored, under the names a run stores today."""
        labels = self.sample.data.labels
        return {in_full(name, labels): value for name, value in draw.values.items()}

    def held(self, draw: Draw) -> float:
        return self.sign * self.scores(draw).get(self.metric, math.nan)

    def rows(self, bar: str) -> tuple[int, int] | None:
        data = self.sample.data
        return {
            "holdout": None,
            "a": (0, data.check),
            "b": self.sample.fresh,
            "b_stand_in": (data.base, data.check),
            "c": (0, data.check),
        }[bar]

    def records(self, draw: Draw) -> tuple[list[str], list[str]] | None:
        """The holdout pass as (label, answer) records holding the counts its recorded
        precision, recall and accuracy fix, on a two-label task: all a pooled score
        needs of records whose labels are sealed. None where they cannot be rebuilt."""
        data = self.sample.data
        if data.task_kind != "classification" or not data.labels or len(data.labels) != 2:
            return None
        picked = split_name(self.metric)[1]
        no, yes = sorted(map(str, data.labels), key=lambda label: (label == picked, label))
        values = self.scores(draw)
        precision, recall = values.get(f"precision of {yes}"), values.get(f"recall of {yes}")
        if precision is None or recall is None or not {"accuracy", self.metric} <= set(values):
            return None
        answered = [a for a in draw.holdout if a != NO_REPLY]
        said_yes = sum(a == yes for a in answered)
        said_no = sum(a == no for a in answered)
        if recall <= 0:
            return None
        hit = round(precision * said_yes)
        rejected = round(values["accuracy"] * len(answered)) - hit
        yes_total = round(hit / recall)
        missed = said_no - rejected
        lost_yes = yes_total - hit - missed
        lost_no = len(answered) - said_yes - said_no - lost_yes
        counts = (hit, said_yes - hit, missed, rejected, lost_yes, lost_no)
        if min(counts) < 0:
            return None
        pattern = (
            (yes, yes),
            (no, yes),
            (yes, no),
            (no, no),
            (yes, UNPARSEABLE),
            (no, UNPARSEABLE),
        )
        truth = [t for (t, _), n in zip(pattern, counts, strict=True) for _ in range(n)]
        given = [g for (_, g), n in zip(pattern, counts, strict=True) for _ in range(n)]
        if not math.isclose(self.score(truth, given), self.held(draw), abs_tol=1e-9):
            return None
        return truth, given

    def joins(self, draw: Draw, bar: str) -> bool:
        """Whether the draw has what ``bar`` reads."""
        if not math.isfinite(self.held(draw)):
            return False
        rows = self.rows(bar)
        if rows is not None and not draw.has(*rows):
            return False
        return bar != "c" or self.records(draw) is not None

    def pairable(self, inc: Draw, sw: Draw, bar: str) -> bool:
        """Both draws have what ``bar`` reads, and their holdout passes left out the
        same records, so each recorded score is over the records both answered."""
        same = [a == NO_REPLY for a in inc.holdout] == [a == NO_REPLY for a in sw.holdout]
        return same and self.joins(inc, bar) and self.joins(sw, bar)

    def passes(self, inc: Draw, sw: Draw, bar: str) -> tuple[int | None, int | None]:
        """How the switch did on the holdout, and on the second pass where ``bar`` has
        one: 1 higher, 0 equal, -1 lower, None not comparable."""
        held = _order(self.held(inc), self.held(sw))
        rows = self.rows(bar)
        if rows is None:
            return held, None
        lo, hi = rows
        data = self.sample.data
        if bar != "c":
            (mine, theirs), n = screen.paired(
                [inc.train[lo:hi], sw.train[lo:hi]], data.truth[lo:hi], self.score
            )
            return held, _order(mine, theirs) if n else None
        kept = [
            i for i in range(lo, hi) if screen.usable(inc.train[i]) and screen.usable(sw.train[i])
        ]
        pooled: list[float] = []
        for draw in (inc, sw):
            rebuilt = self.records(draw)
            if rebuilt is None:
                return held, None
            truth, given = rebuilt
            pooled.append(
                self.score(
                    [*truth, *(str(data.truth[i]) for i in kept)],
                    [*given, *(draw.train[i] for i in kept)],
                )
            )
        return held, _order(*pooled)

    def switches(self, inc: Draw, sw: Draw, bar: str, ties: str) -> bool:
        """Whether ``bar`` switches from ``inc`` to ``sw``: each pass won by a higher
        score, or, with ``ties`` "cheaper", by an equal one where the switch serves
        cheaper; a switch that loses the holdout makes no second pass."""
        cheaper = (
            ties == "cheaper"
            and inc.cost is not None
            and sw.cost is not None
            and sw.cost < inc.cost
        )
        held, second = self.passes(inc, sw, bar)
        for order in (held, second) if bar != "holdout" else (held,):
            if order is None or order < 0 or (order == 0 and not cheaper):
                return False
        return True


def _tally(judge: Judge, pairs: Iterable[tuple[Draw, Draw]], bar: str) -> dict[str, int]:
    tally = {"pairs": 0, "stay": 0, "cheaper": 0}
    for inc, sw in pairs:
        if not judge.pairable(inc, sw, bar):
            continue
        tally["pairs"] += 1
        for ties in TIES:
            tally[ties] += judge.switches(inc, sw, bar, ties)
    return tally


def _group(draws: list[Draw], judge: Judge) -> dict[str, Any]:
    """One pair's draws: each bar's switches over every ordered pair, and with three
    complete draws or more, from the best on the holdout."""
    row: dict[str, Any] = {
        "pair": draws[0].pair,
        "runs": [d.run for d in draws],
        "draws": {bar: sum(judge.joins(d, bar) for d in draws) for bar in BARS},
    }
    for bar in BARS:
        row[bar] = _tally(judge, itertools.permutations(draws, 2), bar)
    whole = [d for d in draws if judge.joins(d, "a")]
    curse: dict[str, Any] = {}
    if len(whole) >= 3:
        best = max(whole, key=judge.held)
        curse = {
            "draws": len(whole),
            "incumbent": best.run,
            "lead": judge.held(best) - statistics.fmean(judge.held(d) for d in whole),
        }
        for bar in BARS:
            curse[bar] = _tally(judge, ((best, d) for d in whole if d is not best), bar)
    row["curse"] = curse
    return row


def _unique(draws: list[Draw]) -> list[Draw]:
    seen: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    kept: list[Draw] = []
    for d in draws:
        if (mark := (tuple(d.holdout), tuple(d.train))) not in seen:
            seen.add(mark)
            kept.append(d)
    return kept


def _real(entry_draws: list[list[Draw]], judge: Judge) -> list[dict[str, Any]]:
    """Every two settings of one model, each draw of one against each of the other."""
    rows: list[dict[str, Any]] = []
    data = judge.sample.data
    for mine, theirs in itertools.permutations(entry_draws, 2):
        for inc, sw in itertools.product(mine, theirs):
            row: dict[str, Any] = {
                "incumbent": f"{inc.pair} [{inc.run}]",
                "switch": f"{sw.pair} [{sw.run}]",
                "holdout_scores": (judge.held(inc), judge.held(sw)),
            }
            for name, (lo, hi) in (
                ("ranked_and_checked", (0, data.check)),
                ("check_chunk", (data.base, data.check)),
            ):
                (a, b), n = screen.paired(
                    [inc.train[lo:hi], sw.train[lo:hi]], data.truth[lo:hi], judge.score
                )
                row[name] = (a, b) if n else None
            for bar in BARS:
                row[bar] = (
                    {t: judge.switches(inc, sw, bar, t) for t in TIES}
                    if judge.pairable(inc, sw, bar)
                    else None
                )
            rows.append(row)
    return rows


def replay(runs: Sequence[Path]) -> dict[str, Any]:
    """Each bar's false switches on every pair two recorded runs or more drew, the
    winner's curse, and the real-pair table."""
    sample = load_sample(runs)
    data = sample.data
    judge = Judge(sample)
    caches = _caches(runs)
    copied = seeded(caches)
    scores = recorded_scores(runs)
    rates = prices(caches)
    groups: list[dict[str, Any]] = []
    real: list[dict[str, Any]] = []
    for entry in models_of(runs, data):
        settings: list[list[Draw]] = []
        for filed, name in pairs_of(entry, sample):
            kw: dict[str, Any] = {"scores": scores, "rates": rates}
            own = draws_of(entry, filed, name, sample, copied=copied, **kw)
            if len([d for d in own if judge.joins(d, "holdout")]) >= 2:
                groups.append({"provider": entry.scope.split("|", 1)[0], **_group(own, judge)})
            every = _unique(
                [
                    d
                    for d in draws_of(entry, filed, name, sample, copied=None, **kw)
                    if judge.joins(d, "a")
                ]
            )
            if every:
                settings.append(every)
        if len(settings) >= 2:
            real += _real(settings, judge)
    totals = {bar: {"pairs": 0, "stay": 0, "cheaper": 0} for bar in BARS}
    providers: dict[str, dict[str, dict[str, int]]] = {}
    for row in groups:
        mine = providers.setdefault(
            row["provider"], {bar: {"pairs": 0, "stay": 0, "cheaper": 0} for bar in BARS}
        )
        for bar in BARS:
            for k in totals[bar]:
                totals[bar][k] += row[bar][k]
                mine[bar][k] += row[bar][k]
    return {
        "data": data.source,
        "metric": data.metric,
        "holdout_records": len(sample.holdout),
        "base_records": data.base,
        "check_records": data.check,
        "fresh_rows": list(sample.fresh),
        "fresh_room": sample.room,
        "pairs": groups,
        "totals": totals,
        "providers": providers,
        "real": real,
    }


def _rate(stay: int, cheaper: int, n: int) -> str:
    if not n:
        return "-"
    return f"{stay} / {cheaper} of {n}"


def _pct(k: int, n: int) -> str:
    return f"{k} of {n} ({k / n:.0%})" if n else "none measured"


def _cell(value: float | None) -> str:
    return f"{value:.4f}" if value is not None and math.isfinite(value) else "-"


def _verdict(found: dict[str, bool] | None) -> str:
    if found is None:
        return "cannot"
    if found["stay"]:
        return "switch"
    return "switch on a tie" if found["cheaper"] else "stay"


def _measured(result: dict[str, Any]) -> list[str]:
    """What the recorded caches can and cannot measure, and why."""
    totals = result["totals"]
    lo, hi = result["fresh_rows"]
    lines: list[str] = []
    if not result["fresh_room"]:
        lines.append(
            f"(b): the training rows hold no fresh chunk past the first {result['check_records']}, "
            "so (b) is (a) here, as a live switch falls back."
        )
    elif not totals["b"]["pairs"]:
        lines.append(
            f"(b): cannot be measured. No recorded cache asked the starting prompt on training "
            f"rows {lo} to {hi} of the session's order: every screen, search and session ranks "
            f"and checks on the first {result['check_records']} and asks nothing past them. Only "
            "a run that switches asks that chunk. The stand-in judges the second pass on the "
            "check chunk, which has (b)'s size but was read by each run's own check."
        )
    if not totals["c"]["pairs"] and totals["a"]["pairs"]:
        lines.append(
            "(c): cannot be measured. The holdout's labels are sealed in a run folder, and the "
            "recorded scores rebuild a holdout pass's counts on a two-label task only."
        )
    short = [
        g["pair"] for g in result["pairs"] if g["draws"]["holdout"] >= 2 and g["draws"]["a"] < 2
    ]
    if short:
        lines.append(
            "The holdout alone, with fewer than two draws of their own on the rows (a) reads "
            "(a run seeded from another's cache holds that run's answers there, and a run "
            "whose check never asked the starting prompt has the base chunk only): "
            + "; ".join(short)
            + "."
        )
    lines.append(
        "The holdout pass: a run folder keeps each pass's answers and recorded scores, not "
        "the holdout's labels, so two passes are compared only where they left out the same "
        "records, as `_improves` then reads their recorded scores."
    )
    return lines


def table(result: dict[str, Any]) -> str:
    """The replay as markdown: the same-pair table, the winner's curse, the real pairs
    and what the caches can measure."""
    lo, hi = result["fresh_rows"]
    check = result["check_records"]
    base = result["base_records"]
    columns = (
        "holdout alone",
        f"(a) holdout, then the {check} ranked and checked",
        f"(b) holdout, then rows {lo} to {hi}",
        f"(b) stand-in: holdout, then rows {base} to {check}",
        f"(c) holdout, then pooled with the {check}",
    )
    lines = [
        f"Same pair, two draws or more ({result['metric']}; {result['holdout_records']} holdout "
        f"records; training rows in the session's order: {base} base, {check} ranked and "
        f"checked, the fresh chunk {lo} to {hi}). Each cell: switches with an equal score "
        "staying / with an equal score to the cheaper, of ordered pairs (incumbent, switch).",
        "",
        "| pair | draws: holdout, (a), (b), (c) | " + " | ".join(columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    for g in result["pairs"]:
        d = g["draws"]
        cells = [_rate(g[b]["stay"], g[b]["cheaper"], g[b]["pairs"]) for b in BARS]
        lines.append(
            f"| {g['pair']} | {d['holdout']}, {d['a']}, {d['b']}, {d['c']} | "
            + " | ".join(cells)
            + " |"
        )
    totals = result["totals"]
    lines += ["", "Every ordered pair of draws:"]
    for bar, name in zip(BARS, columns, strict=True):
        t = totals[bar]
        lines.append(
            f"- {name}: {_pct(t['stay'], t['pairs'])} with an equal score staying; "
            f"{_pct(t['cheaper'], t['pairs'])} with an equal score to the cheaper."
        )
    lines += [
        "",
        "| provider | " + " | ".join(SHORT) + " |",
        "|---|" + "---|" * len(SHORT),
    ]
    for name, found in result["providers"].items():
        cells = [_rate(found[b]["stay"], found[b]["cheaper"], found[b]["pairs"]) for b in BARS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    cursed = [g for g in result["pairs"] if g["curse"]]
    if cursed:
        lines += [
            "",
            "Winner's curse: the best draw on the holdout as the incumbent, every other draw "
            "as the switch.",
            "",
            "| pair | draws | incumbent | its lead on the holdout over the draws' mean | "
            + " | ".join(columns)
            + " |",
            "|---|---|---|---|" + "---|" * len(columns),
        ]
        for g in cursed:
            c = g["curse"]
            cells = [_rate(c[b]["stay"], c[b]["cheaper"], c[b]["pairs"]) for b in BARS]
            lines.append(
                f"| {g['pair']} | {c['draws']} | {c['incumbent']} | +{c['lead']:.4f} | "
                + " | ".join(cells)
                + " |"
            )
    if result["real"]:
        lines += [
            "",
            "Real pairs: two settings of one model on the starting prompt, each draw of one "
            "against each of the other (scores incumbent -> switch; a verdict with an equal "
            "score to the cheaper, 'switch on a tie' where only that tie rule switches).",
            "",
            f"| incumbent | switch | holdout | the {check} ranked and checked | rows {base} to "
            f"{check} | {' | '.join(SHORT)} |",
            "|---|---|---|---|---|" + "---|" * len(columns),
        ]
        for r in result["real"]:

            def pair(scores: tuple[float, float] | None) -> str:
                return f"{_cell(scores[0])} -> {_cell(scores[1])}" if scores else "-"

            lines.append(
                f"| {r['incumbent']} | {r['switch']} | {pair(r['holdout_scores'])} | "
                f"{pair(r['ranked_and_checked'])} | {pair(r['check_chunk'])} | "
                + " | ".join(_verdict(r[b]) for b in BARS)
                + " |"
            )
    lines += ["", "What these caches can and cannot measure:", ""]
    lines += [f"- {line}" for line in _measured(result)]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("runs", nargs="+", type=Path, help="recorded run folders")
    parser.add_argument("--json", type=Path, default=None, help="also write the replay here")
    args = parser.parse_args(argv)
    result = replay(sorted(args.runs, key=lambda p: p.name))
    print(table(result))
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
