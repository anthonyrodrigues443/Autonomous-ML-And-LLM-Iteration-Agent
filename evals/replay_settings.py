"""How far one setting moves from itself, and how often each win rule picks a setting
that changes nothing, replayed free on recorded runs.

    python -m evals.replay_settings RUN_DIR [RUN_DIR ...] [--json FILE]

No recorded run asked one model at two settings. Two run folders that asked the same
model at the same setting, each with its own answer cache, are two fresh draws of that
setting: two "settings" that truly tie. Only draws filed under one call key are paired,
so two runs of one model at two settings are never taken for two draws. For every model with two draws or more:

- the same-setting spread: how far the two draws' scores differ on the base sample (100
  records on tweet_irony) and over both chunks (200), paired on the records both
  answered;
- the false-win rate of the two rules Tony weighed (Day 10 call 6), one draw as the
  starting setting and another as a challenger, every ordered pair:
  (a) the top-2 rule over every pair (`core.screen.run`): the higher score over both
      chunks wins, an equal score to the one ranked first;
  (b) the starting setting is kept unless the challenger beats it on each chunk alone;
- with three draws or more, the same over a pool of every draw, each draw in turn the
  starting one, and how much higher the chosen draw's base score is than the pool's mean
  there: the winner's curse a session's first rank starts with.

The data and starting prompt come from the first run folder that holds the train.csv and
meta.json its session read (`evals.replay_screen.load_data`). No model is called and no
key is read: the caches are opened read-only and no client is built.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evals.replay_screen import Data, Model, _lookup, load_data, models_of
from iterate.core import screen
from iterate.core.prompt_runtime import NO_REPLY, _answer_cap, _key, call_key_for, scorer_for
from iterate.core.prompting import Prompt, render
from iterate.core.scoring import direction

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass(frozen=True)
class Draw:
    """One run's answers of one model at one setting, on the session's rows, and the
    call key that setting is filed under."""

    model: str
    provider: str
    run: str
    answers: list[str]
    filed: str = ""

    def answered(self, lo: int, hi: int) -> int:
        return sum(a != NO_REPLY for a in self.answers[lo:hi])


def draws_of(entry: Model, data: Data) -> list[Draw]:
    """Each cache's own answers of ``entry`` at the setting its runs recorded, one draw
    a cache: never merged across caches, which would mix two draws into one."""
    from iterate.core.call_settings import CallSettings

    rendered = [render(data.prompt.user_template, row, data.columns) for row in data.rows]
    provider = entry.scope.split("|", 1)[0]
    cap = _answer_cap(data.labels, data.numeric)
    found: list[Draw] = []
    for cache, run in zip(entry.caches, entry.runs, strict=True):
        best: list[str] = []
        best_filed = ""
        for call in [*entry.calls, None]:
            settings = CallSettings.from_dict(call) if call else None
            filed = call_key_for(settings, provider=provider, model=entry.model, default_cap=cap)
            keys = [_key(entry.scope, entry.model, data.prompt, text, filed) for text in rendered]
            got = _lookup(cache, keys)
            answers = [got.get(k, NO_REPLY) for k in keys]
            if sum(a != NO_REPLY for a in answers) > sum(a != NO_REPLY for a in best):
                best, best_filed = answers, str(filed)
        if best:
            found.append(Draw(entry.model, provider, run, best, best_filed))
    return found


def _scorer(data: Data) -> tuple[Callable[[Sequence[Any], Sequence[Any]], float], float]:
    sign = 1.0 if direction(data.metric) == "maximize" else -1.0
    return scorer_for(data.metric, data.task_kind, median=data.median), sign


def _paired_gap(a: Draw, b: Draw, data: Data, lo: int, hi: int) -> tuple[float, int] | None:
    score, sign = _scorer(data)
    (x, y), n = screen.paired([a.answers[lo:hi], b.answers[lo:hi]], data.truth[lo:hi], score)
    if not n:
        return None
    return abs(sign * x - sign * y), n


def _entrant(draw: Draw, name: str, data: Data) -> screen.Entrant:
    by_row = {id(row): answer for row, answer in zip(data.rows, draw.answers, strict=True)}

    def ask(prompt: Prompt, rows: Sequence[Any], **_: Any) -> list[str]:
        return [by_row.get(id(row), NO_REPLY) for row in rows]

    return screen.Entrant(name, draw.provider, ask, serving_usd=1.0)


def rule_a(start: Draw, challengers: Sequence[Draw], data: Data) -> tuple[bool, float | None]:
    """Whether the top-2 rule over every draw chooses one that is not the starting one,
    and the chosen draw's base score; the starting draw is entered first, so an equal
    score keeps it."""
    score, sign = _scorer(data)
    entrants = [_entrant(start, "start", data)] + [
        _entrant(d, f"challenger {i}", data) for i, d in enumerate(challengers)
    ]
    out = screen.run(
        entrants,
        data.prompt,
        data.rows,
        data.truth,
        base=data.base,
        check=data.check,
        score=score,
        sign=sign,
    )
    chosen = out.chosen
    return (chosen is not None and chosen.name != "start"), (
        chosen.first if chosen is not None else None
    )


def rule_b(start: Draw, challengers: Sequence[Draw], data: Data) -> bool:
    """Whether a challenger beats the starting draw on each chunk alone, each chunk
    paired between the two."""
    score, _ = _scorer(data)
    for other in challengers:
        wins = 0
        for lo, hi in ((0, data.base), (data.base, data.check)):
            (mine, theirs), n = screen.paired(
                [start.answers[lo:hi], other.answers[lo:hi]], data.truth[lo:hi], score
            )
            if n and theirs > mine:
                wins += 1
        if wins == 2:
            return True
    return False


def _whole(draw: Draw, data: Data) -> bool:
    return draw.answered(0, data.base) >= 0.8 * data.base and (
        draw.answered(data.base, data.check) >= 0.8 * (data.check - data.base)
    )


def _row(entry: Model, draws: list[Draw], data: Data) -> dict[str, Any]:
    """One setting's draws: the spread, both rules' false wins and the pool."""
    first = [
        g
        for a, b in itertools.combinations(draws, 2)
        if (g := _paired_gap(a, b, data, 0, data.base))
    ]
    whole = [d for d in draws if _whole(d, data)]
    both = [
        g
        for a, b in itertools.combinations(whole, 2)
        if (g := _paired_gap(a, b, data, 0, data.check))
    ]
    pairs = list(itertools.permutations(whole, 2))
    wins_a = sum(rule_a(start, [other], data)[0] for start, other in pairs)
    wins_b = sum(rule_b(start, [other], data) for start, other in pairs)
    pool: dict[str, Any] = {}
    if len(whole) >= 3:
        curse: list[float] = []
        pool_a = pool_b = 0
        score, sign = _scorer(data)
        for i, start in enumerate(whole):
            rest = whole[:i] + whole[i + 1 :]
            won, chosen_first = rule_a(start, rest, data)
            pool_a += won
            pool_b += rule_b(start, rest, data)
            values, n = screen.paired(
                [d.answers[: data.base] for d in whole], data.truth[: data.base], score
            )
            if chosen_first is not None and n:
                curse.append(chosen_first - statistics.fmean(sign * v for v in values))
        pool = {
            "draws": len(whole),
            "false_wins_a": pool_a,
            "false_wins_b": pool_b,
            "starts": len(whole),
            "winners_curse_mean": statistics.fmean(curse) if curse else None,
        }
    return {
        "model": f"{entry.scope.split('|', 1)[0]} {entry.model}",
        "provider": entry.scope.split("|", 1)[0],
        "runs": [d.run for d in draws],
        "draws": len(draws),
        "draws_both_chunks": len(whole),
        "spread_100_max": max((g for g, _ in first), default=None),
        "spread_100_mean": statistics.fmean(g for g, _ in first) if first else None,
        "spread_200_max": max((g for g, _ in both), default=None),
        "spread_200_mean": statistics.fmean(g for g, _ in both) if both else None,
        "pairs_100": len(first),
        "pairs_200": len(both),
        "pairs": len(pairs),
        "false_wins_a": wins_a,
        "false_wins_b": wins_b,
        "pool": pool,
    }


def replay(runs: Sequence[Path]) -> dict[str, Any]:
    """The same-setting spread, both rules' false-win rates and the winner's curse, on
    every model two recorded runs or more asked at one setting."""
    data = load_data(runs)
    rows: list[dict[str, Any]] = []
    for entry in models_of(runs, data):
        groups: dict[str, list[Draw]] = {}
        for draw in draws_of(entry, data):
            if draw.answered(0, data.base) >= 0.8 * data.base:
                groups.setdefault(draw.filed, []).append(draw)
        rows += [_row(entry, draws, data) for draws in groups.values() if len(draws) >= 2]
    providers: dict[str, dict[str, Any]] = {}
    for row in rows:
        found = providers.setdefault(
            row["provider"],
            {
                "spread_100_max": 0.0,
                "spread_200_max": None,
                "pairs_100": 0,
                "pairs_200": 0,
                "pairs": 0,
                "a": 0,
                "b": 0,
            },
        )
        found["spread_100_max"] = max(found["spread_100_max"], row["spread_100_max"] or 0.0)
        if row["spread_200_max"] is not None:
            found["spread_200_max"] = max(found["spread_200_max"] or 0.0, row["spread_200_max"])
        found["pairs_100"] += row["pairs_100"]
        found["pairs_200"] += row["pairs_200"]
        found["pairs"] += row["pairs"]
        found["a"] += row["false_wins_a"]
        found["b"] += row["false_wins_b"]
    total = sum(r["pairs"] for r in rows)
    return {
        "data": data.source,
        "metric": data.metric,
        "base_records": data.base,
        "check_records": data.check,
        "models": rows,
        "providers": providers,
        "pairs": total,
        "false_wins_a": sum(r["false_wins_a"] for r in rows),
        "false_wins_b": sum(r["false_wins_b"] for r in rows),
    }


def table(result: dict[str, Any]) -> str:
    """The replay as a markdown table, one row per model, and a line per rule."""

    def cell(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "-"

    def rate(wins: int, n: int) -> str:
        return f"{wins} of {n}" + (f" ({wins / n:.0%})" if n else "")

    lines = [
        f"Same setting, two draws ({result['metric']}, {result['base_records']} base and "
        f"{result['check_records']} check training records):",
        "",
        "| model | draws (both chunks) | spread on 100, max / mean | spread on 200, max / "
        "mean | false wins, rule (a) | false wins, rule (b) | pool of every draw: (a), (b), "
        "winner's curse |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["models"]:
        pool = r["pool"]
        pooled = (
            f"{rate(pool['false_wins_a'], pool['starts'])}, "
            f"{rate(pool['false_wins_b'], pool['starts'])}, "
            f"+{cell(pool['winners_curse_mean'])}"
            if pool
            else "-"
        )
        lines.append(
            f"| {r['model']} | {r['draws']} ({r['draws_both_chunks']}) | "
            f"{cell(r['spread_100_max'])} / {cell(r['spread_100_mean'])} | "
            f"{cell(r['spread_200_max'])} / {cell(r['spread_200_mean'])} | "
            f"{rate(r['false_wins_a'], r['pairs'])} | {rate(r['false_wins_b'], r['pairs'])} | "
            f"{pooled} |"
        )
    n = result["pairs"]
    lines += [
        "",
        f"Every ordered pair of draws with both chunks: rule (a) chose the challenger "
        f"{rate(result['false_wins_a'], n)}, rule (b) {rate(result['false_wins_b'], n)}.",
        "",
        "| provider | spread on 100, max (pairs) | spread on 200, max (pairs) |",
        "|---|---|---|",
    ]
    for name, found in result["providers"].items():
        lines.append(
            f"| {name} | {cell(found['spread_100_max'])} ({found['pairs_100']}) | "
            f"{cell(found['spread_200_max'])} ({found['pairs_200']}) |"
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
