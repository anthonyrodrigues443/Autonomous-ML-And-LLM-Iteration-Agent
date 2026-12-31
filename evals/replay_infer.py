"""How often a run names the right column to predict, by code and by a model.

    python -m evals.replay_infer MODEL [--backend NAME] [--base-url URL]
                                 [--table FILE TARGET LINE ...] [--json FILE]

The 24 made-up tables of builder_cases.json, each with its columns shuffled in two orders and
with what its owner says they use the answers for. No model can know them, so they say what to
expect on a table of your own. ``--table`` adds one: its file, the right column, and the line
you would type. A model is asked as a run asks it, by the names and the kinds of the columns.

Beside the model's picks stand those of code alone, and how often code was sure and wrong: a
script goes by no guess, and at a terminal a sure pick skips the question in front.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from evals.builder import CASES, rows_of
from iterate.adapters.data.tabular import read_table
from iterate.core import columns, operating
from iterate.core.eval_builder import pick_target

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from iterate.llm.base import LLMClient

ORDERS = ("shuffled", "shuffled again")


@dataclass(frozen=True)
class Pick:
    """What one question brought. ``model`` is "" where it was not sure or gave no answer."""

    part: str
    table: str
    right: str
    model: str
    why: str
    seconds: float
    code: str
    sure: bool


def shuffled(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    return frame.iloc[:, np.random.default_rng(seed).permutation(frame.shape[1])]


def made_up() -> Iterator[tuple[str, str, pd.DataFrame, str, str]]:
    tables = json.loads(CASES.read_text(encoding="utf-8"))["tables"]
    for n, table in enumerate(tables):
        data, target = rows_of(table), str(table["target"])
        frame = pd.concat(
            [
                data.train_features.assign(**{target: data.train_target}),
                data.test_features.assign(**{target: data.test_target}),
            ],
            ignore_index=True,
        )
        for k, order in enumerate(ORDERS):
            line = str(table["use_where_a_miss_costs_more"])
            yield order, str(table["name"]), shuffled(frame, 100 * (k + 1) + n), target, line


def ask(
    client: LLMClient, part: str, table: str, frame: pd.DataFrame, right: str, line: str
) -> Pick:
    seen = columns.look(frame)
    by_code, began = columns.choose(seen, line), time.monotonic()
    name, why = pick_target(client, line, seen) or ("", "")
    seconds = time.monotonic() - began
    return Pick(part, table, right, name, why, seconds, by_code.target, by_code.sure)


def page(picks: Sequence[Pick]) -> list[str]:
    out = []
    for part in dict.fromkeys(pick.part for pick in picks):
        its = [pick for pick in picks if pick.part == part]
        sure = [pick for pick in its if pick.sure]
        out.append(
            f"{part}: the model {sum(p.model == p.right for p in its)} of {len(its)}, code alone "
            f"{sum(p.code == p.right for p in its)}. Code was sure of {len(sure)}, "
            f"{sum(p.code != p.right for p in sure)} of them wrong. Half of the questions took "
            f"under {statistics.median(p.seconds for p in its):.0f} s"
        )
    out += [
        f"  {p.part}, {p.table}: {p.model or 'no answer'}, it is {p.right}. {p.why}".rstrip()
        for p in picks
        if p.model != p.right
    ]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from iterate.llm.factory import api_key_for, build_client

    parser = argparse.ArgumentParser(prog="python -m evals.replay_infer")
    parser.add_argument("model")
    parser.add_argument("--backend", default="ollama")
    parser.add_argument("--base-url")
    parser.add_argument(
        "--table", nargs=3, action="append", default=[], metavar=("FILE", "TARGET", "LINE")
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    backend, url = args.backend, args.base_url
    yours = []
    for file, target, line in args.table:
        frame = read_table(Path(file))
        if target not in frame.columns:
            parser.error(f"{file} has no column {target}")
        yours.append(("your tables", Path(file).name, frame, target, line))
    inner = build_client(backend, model=args.model, base_url=url, api_key=api_key_for(backend))
    price, said = operating.harness_price(backend, inner.model, url)
    print(said or f"{inner.model}: no API fees")
    tally = operating.OperatingTally(operating.Harness.of(backend, inner.model, url, price=price))
    client: Any = operating.RoleClient(inner, operating.EVAL_BUILDER, tally)
    picks: list[Pick] = []
    for case in (*yours, *made_up()):
        picks.append(ask(client, *case))
        if args.json is not None:
            kept = {"model": inner.model, "picks": [asdict(pick) for pick in picks]}
            args.json.write_text(json.dumps(kept, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(page(picks)))
    spent = tally.totals()
    cost = "no price" if spent.usd is None else f"${spent.usd:.4f}"
    print(f"{spent.calls:,} calls, {spent.tokens_in:,} tokens in, {spent.tokens_out:,} out, {cost}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
