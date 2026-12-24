"""The screen's choice, replayed free on recorded runs.

    python -m evals.replay_screen RUN_DIR [RUN_DIR ...] [--json FILE]

Each RUN_DIR is a recorded run's folder: its `.iterate/prompt-answers.db`, and, where the
run got that far, `.iterate/runs/*/prompts.yaml` with its scores and, beside it, the
`train.csv` and `meta.json` its session read. Every run replayed is on the same data
and starting prompt, read from the first run folder that holds them.

For every model a cache holds spend for, the starting prompt's answers on the training
rows are read under the keys the session files them by, in the session's order
(`core.slices`). The screen (`core.screen.run`) is replayed on them: every model on the
base sample, the top 2 on the check rows, and the choice. A record no cache answered is
a record left unanswered, so a model asked only by its probe is left out. Beside each
model it prints the holdout score of its starting prompt and of its tuned best, from the
prompts.yaml of each run that tuned it.

No model is called and no key is read: the caches are opened read-only and no client is
built.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from iterate.core import screen, slices
from iterate.core.prompt_runtime import NO_REPLY, _answer_cap, _key, call_key_for, scorer_for
from iterate.core.prompting import Prompt, render
from iterate.core.scoring import direction, full_name

if TYPE_CHECKING:
    from collections.abc import Sequence

_KEYS_PER_QUERY = 500


@dataclass(frozen=True)
class Data:
    """The data every replayed run shares, as its session read it."""

    rows: list[dict[str, Any]]
    truth: list[Any]
    prompt: Prompt
    columns: list[str]
    labels: list[str] | None
    numeric: tuple[float | None, float | None] | None
    metric: str
    task_kind: str
    median: float | None
    base: int
    check: int
    source: str


@dataclass
class Model:
    """One model across the recorded runs: the caches holding its spend, the scope its
    answers are filed under, the call settings its runs were sent with, and what each run
    that tuned it scored on the holdout."""

    scope: str
    model: str
    caches: list[Path] = field(default_factory=list)
    calls: list[dict[str, Any] | None] = field(default_factory=list)
    start: list[float] = field(default_factory=list)
    tuned: list[float] = field(default_factory=list)
    runs: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.scope.split('|', 1)[0]} {self.model}"


def _prompts_yaml(run: Path) -> tuple[dict[str, Any], Path] | None:
    import yaml

    found = sorted((run / ".iterate" / "runs").glob("*/prompts.yaml"))
    if not found:
        return None
    loaded = yaml.safe_load(found[0].read_text(encoding="utf-8"))
    return (loaded, found[0].parent) if isinstance(loaded, dict) else None


def load_data(runs: Sequence[Path]) -> Data:
    """The rows, truth and starting prompt from the first run folder holding the train.csv
    and meta.json its session read."""
    import pandas as pd

    for run in runs:
        found = _prompts_yaml(run)
        if found is None:
            continue
        folder = found[1]
        if not (folder / "train.csv").exists() or not (folder / "meta.json").exists():
            continue
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        frame = pd.read_csv(folder / "train.csv")
        target = str(meta["target"])
        truth = frame[target].tolist()
        kind = str(meta.get("sample_kind") or meta.get("task_kind") or "classification")
        order = slices.slice_order(truth, kind=kind)
        base = slices.base_size(order, truth, kind=kind)
        check = slices.check_size(base, len(frame))
        features = frame.drop(columns=[target])
        numeric = meta.get("numeric_range")
        return Data(
            rows=features.iloc[order[:check]].to_dict(orient="records"),
            truth=[truth[i] for i in order[:check]],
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
    raise SystemExit("no run folder holds the train.csv and meta.json a session read")


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def in_full(metric: str, labels: Sequence[Any] | None) -> str:
    """A recorded score's full name. A run before 0.8 kept "f1" for what is now "f1 of toxic"."""
    return full_name(metric, [str(label) for label in labels]) if labels else metric


def models_of(runs: Sequence[Path], data: Data) -> list[Model]:
    """Every (scope, model) a recorded cache holds spend for, in the order first met,
    with the settings and the holdout scores of each run that recorded them."""
    found: dict[tuple[str, str], Model] = {}
    for run in runs:
        cache = run / ".iterate" / "prompt-answers.db"
        if not cache.exists():
            continue
        try:
            conn = _read_only(cache)
            try:
                spent = conn.execute("SELECT DISTINCT scope, model FROM tuning_spend").fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            continue
        recorded = _prompts_yaml(run)
        doc = recorded[0] if recorded is not None else {}
        same = in_full(str(doc.get("metric")), data.labels) == in_full(data.metric, data.labels)
        same = same and _start_prompt(doc) in (None, data.prompt)
        for scope, model in spent:
            entry = found.setdefault((str(scope), str(model)), Model(str(scope), str(model)))
            entry.caches.append(cache)
            entry.runs.append(run.name)
            if not same or doc.get("model_under_test") != model:
                continue
            if doc.get("call") not in entry.calls:
                entry.calls.append(doc.get("call"))
            versions = doc.get("versions") or []
            if versions and versions[0].get("score") is not None:
                entry.start.append(float(versions[0]["score"]))
            best = doc.get("best_score_on_full_holdout")
            if best is None:
                best = next((v.get("score") for v in versions if v.get("best")), None)
            if best is not None:
                entry.tuned.append(float(best))
    return list(found.values())


def _start_prompt(doc: dict[str, Any]) -> Prompt | None:
    versions = doc.get("versions") or []
    if not versions:
        return None
    return Prompt(
        system=str(versions[0].get("system") or ""),
        user_template=str(versions[0].get("user_template") or ""),
    )


def answers_of(entry: Model, data: Data) -> tuple[list[str], dict[str, Any] | None]:
    """The model's recorded answers on the session's rows, NO_REPLY where no cache has
    one, under whichever recorded settings file the most of them. Where two caches
    answer the same record differently, the run folder first in order wins: by name, from
    the command line."""
    from iterate.core.call_settings import CallSettings

    rendered = [render(data.prompt.user_template, row, data.columns) for row in data.rows]
    provider = entry.scope.split("|", 1)[0]
    cap = _answer_cap(data.labels, data.numeric)
    best: tuple[int, list[str], dict[str, Any] | None] = (-1, [NO_REPLY] * len(rendered), None)
    for call in [*entry.calls, None]:
        settings = CallSettings.from_dict(call) if call else None
        filed = call_key_for(settings, provider=provider, model=entry.model, default_cap=cap)
        keys = [_key(entry.scope, entry.model, data.prompt, text, filed) for text in rendered]
        got: dict[str, str] = {}
        for cache in entry.caches:
            got.update(_lookup(cache, [k for k in keys if k not in got]))
        answers = [got.get(k, NO_REPLY) for k in keys]
        hits = sum(a != NO_REPLY for a in answers)
        if hits > best[0]:
            best = (hits, answers, call)
    return best[1], best[2]


def _lookup(cache: Path, keys: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not keys:
        return out
    try:
        conn = _read_only(cache)
    except sqlite3.Error:
        return out
    try:
        for start in range(0, len(keys), _KEYS_PER_QUERY):
            chunk = keys[start : start + _KEYS_PER_QUERY]
            marks = ",".join("?" * len(chunk))
            rows = conn.execute(f"SELECT key, value FROM answers WHERE key IN ({marks})", chunk)
            out.update((str(k), str(v)) for k, v in rows.fetchall())
    except sqlite3.Error:
        return out
    finally:
        conn.close()
    return out


def replay(runs: Sequence[Path]) -> dict[str, Any]:
    """The screen replayed on every model the runs recorded, and each model's scores."""
    data = load_data(runs)
    models = models_of(runs, data)
    recorded = {m.name: answers_of(m, data) for m in models}
    sign = 1.0 if direction(data.metric) == "maximize" else -1.0

    def asker(answers: list[str]) -> Any:
        by_row = {id(row): answer for row, answer in zip(data.rows, answers, strict=True)}

        def ask(prompt: Prompt, rows: Sequence[Any], **_: Any) -> list[str]:
            return [by_row.get(id(row), NO_REPLY) for row in rows]

        return ask

    entrants = [screen.Entrant(m.name, m.scope, asker(recorded[m.name][0])) for m in models]
    outcome = screen.run(
        entrants,
        data.prompt,
        data.rows,
        data.truth,
        base=data.base,
        check=data.check,
        score=scorer_for(data.metric, data.task_kind, median=data.median),
        sign=sign,
    )
    standings = {s.name: s for s in outcome.standings}
    rank = {s.name: i + 1 for i, s in enumerate(outcome.ranked)}
    by_tuned = sorted((m for m in models if m.tuned), key=lambda m: -max(sign * t for t in m.tuned))
    rows = []
    for m in models:
        s = standings[m.name]
        answers = recorded[m.name][0]
        rows.append(
            {
                "model": m.name,
                "runs": m.runs,
                "answered_base": sum(a != NO_REPLY for a in answers[: data.base]),
                "answered_check": sum(a != NO_REPLY for a in answers[data.base : data.check]),
                "screen_rank": rank.get(m.name),
                "score_first_chunk": s.first,
                "score_both_chunks": s.both,
                "left_out": s.left_out,
                "holdout_start": m.start,
                "holdout_tuned": m.tuned,
                "tuned_rank": next((i + 1 for i, t in enumerate(by_tuned) if t is m), None),
            }
        )
    chosen = outcome.chosen
    return {
        "data": data.source,
        "metric": data.metric,
        "base_records": data.base,
        "check_records": data.check,
        "paired_records": outcome.paired,
        "chosen": chosen.name if chosen is not None else None,
        "top_2": list(outcome.top2),
        "tuned_best": by_tuned[0].name if by_tuned else None,
        "models": rows,
    }


def _scores(values: Sequence[float]) -> str:
    return ", ".join(f"{v:.4f}" for v in values) if values else "-"


def table(result: dict[str, Any]) -> str:
    """The replay as a markdown table, one row per model, in the screen's order."""

    def cell(value: float | None) -> str:
        return f"{value:.4f}" if value is not None else "-"

    order = sorted(
        result["models"],
        key=lambda r: (r["screen_rank"] is None, r["screen_rank"] or 0, r["model"]),
    )
    lines = [
        f"Screen replayed on {result['base_records']} base and {result['check_records']} check "
        f"training records ({result['metric']}, compared on the {result['paired_records']} "
        f"every screened model answered): chooses {result['chosen']}; top 2 "
        f"{', '.join(result['top_2']) or '-'}; best after tuning {result['tuned_best'] or '-'}.",
        "",
        "| model | answered (base, check) | screen rank | first chunk | both chunks | "
        "holdout at the start | holdout tuned | tuned rank |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in order:
        rank = str(r["screen_rank"]) if r["screen_rank"] is not None else "left out"
        lines.append(
            f"| {r['model']} | {r['answered_base']}, {r['answered_check']} | {rank} | "
            f"{cell(r['score_first_chunk'])} | {cell(r['score_both_chunks'])} | "
            f"{_scores(r['holdout_start'])} | {_scores(r['holdout_tuned'])} | "
            f"{r['tuned_rank'] if r['tuned_rank'] is not None else '-'} |"
        )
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
