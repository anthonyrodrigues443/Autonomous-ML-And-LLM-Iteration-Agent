"""How well a model does the Eval Builder's jobs, on cases no prompt was written with.

    python -m evals.builder MODEL [--backend NAME] [--base-url URL] [--only PART ...]
                            [--examples DIR] [--jobs N] [--json FILE]

Three parts:

- screens: the whole first screen of 24 made-up tables. The owner of nine of them would say
  that a miss costs more, of nine that a false alarm does, and of six that neither does. Each
  owner is guessed twice, on two draws of the table's rows, and then says what they use the
  answers for, once so that a miss costs more and once so that a false alarm does. What the
  model takes a label for is printed beside what it stands for: that is for a person to judge.
- words: 84 sentences people typed at the pause, on the screens of five real tables. Each is
  held against what it may come to, by the rows and not by the words. "misread" changed the
  evals to something else, "not understood" changed nothing. For 18 of them nothing should
  change: a remark, a question, or a wish no evals can meet.
- kinds: the same sentences typed while a run goes. Does the Supervisor take those that ask
  for a change of the evals for one?

The cases stand in builder_cases.json. churn is in the repository. The other tables are not:
those missing from the examples folder are named and left out. A key is read where a run reads
it. A local model needs about an hour and a half.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from evals.replay_evals import EXAMPLES, TABLES
from iterate.adapters.compute.kernel import LocalKernel
from iterate.adapters.data.tabular import dataset_from_frames, load_csv
from iterate.core import evals, operating
from iterate.core.eval_builder import EvalBuilder
from iterate.core.eval_cells import Cells
from iterate.core.eval_words import Reading
from iterate.core.supervisor import Supervisor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from iterate.adapters.data.tabular import TabularDataset
    from iterate.llm.base import LLMClient

CASES = Path(__file__).with_name("builder_cases.json")
# The rows of a made-up table that train, and those held out.
TRAIN, HELD = 2_400, 800
PARTS = ("screens", "words", "kinds")
COSTS_MORE: dict[str, evals.Mistake] = {
    "missing the rarer one": "missed",
    "a false alarm": "false alarm",
    "neither": "neither",
}
SIDES = {
    "missed": "a miss costs more",
    "false alarm": "a false alarm costs more",
    "neither": "neither costs more",
}


@dataclass(frozen=True)
class Answer:
    """What a model made of one case. ``right`` is None where a person has to judge."""

    asks: str
    case: str
    right: bool | None
    got: str
    want: str = ""
    seconds: float = 0.0


# ─── The first screen ──────────────────────────────────────────────────────


def rows_of(table: dict[str, Any], seed: int = 0) -> TabularDataset:
    """A made-up table. Its columns are drawn one by one, and each pulls its rows towards the
    rarer label as strongly as the table says."""
    rng, n = np.random.default_rng(seed), TRAIN + HELD
    columns: dict[str, Any] = {}
    pull = np.zeros(n)
    for number in table["numbers"]:
        low, wide = number["low"], number["high"] - number["low"]
        middle = min(max((number["typical"] - low) / wide, 0.001), 0.999)
        x = rng.beta(max(0.8, 4 * middle), max(0.8, 4 * (1 - middle)), n)
        pull += number["pull"] * (x - x.mean()) / x.std()
        cells = low + x * wide
        whole = np.round(cells).astype(int)
        columns[number["name"]] = (
            whole if number["whole"] else np.round(cells, 2 if wide < 100 else 1)
        )
    for text in table["texts"]:
        shares = np.array([max(0.001, value["share"]) for value in text["values"]])
        drawn = rng.choice(len(shares), n, p=shares / shares.sum())
        pull += np.array([value["pull"] for value in text["values"]])[drawn]
        values = np.array([value["value"] for value in text["values"]], dtype=object)
        columns[text["name"]] = values[drawn]
    pull += rng.logistic(size=n)
    rarer = pull > np.quantile(pull, 1 - table["share_of_rarer"])
    labels = pd.Series(np.where(rarer, table["rarer"], table["common"]))
    if all(label.lstrip("-").isdigit() for label in (table["rarer"], table["common"])):
        labels = labels.astype(int)
    frame = pd.DataFrame(columns | {table["target"]: labels})
    train, held = frame.iloc[:TRAIN], frame.iloc[TRAIN:].reset_index(drop=True)
    return dataset_from_frames(train, held, table["target"])


def ask_screen(client: LLMClient, table: dict[str, Any]) -> list[Answer]:
    """The first screen of a table, a second guess on other rows of it, and both lines on what
    the answers are used for."""
    name, want = table["name"], COSTS_MORE[table["costs_more"]]
    look = evals.look_at(rows_of(table))
    code = evals.by_code(look)
    cells = Cells(look, LocalKernel)
    agent = EvalBuilder(client, python=cells)
    now, why = _tried(lambda: agent.write(look, code))
    cells.close()
    now, said = now or code, why
    if not why:
        its = [group for group in now.groups if group.by == "agent"]
        said = (
            f"{agent.calls} calls, {len(cells.ran)} cells of Python; of {len(now.groups)} groups "
            f"{len(its)} are its own pick and {sum(bool(g.name) for g in now.groups)} have a name"
        )
    out = [Answer("first screens it wrote", name, not why, said, seconds=agent.seconds)]
    means = () if now.notes is None else now.notes.means
    keys = {
        table["rarer"]: table["meaning_of_rarer"],
        table["common"]: table["meaning_of_common"],
    }
    out += [
        Answer("what a label stands for", f"{name}, {m.label}", None, m.words, keys[m.label])
        for m in means
    ]
    asks = f"its guess, where {SIDES[want]}"
    out.append(_weighed(asks, name, now if not why else None, want, why))
    other = evals.look_at(rows_of(table, seed=1))
    same = replace(evals.by_code(other), notes=evals.Notes(means=means))
    out.append(_decided(asks, f"{name}, other rows", want, client, same, other))
    for side, use in (
        ("missed", table["use_where_a_miss_costs_more"]),
        ("false alarm", table["use_where_a_false_alarm_costs_more"]),
    ):
        asks = f"your line on its use, where {SIDES[side]}"
        out.append(_decided(asks, name, side, client, now, look, f"I use it to {use}"))
    return out


def _tried(job: Callable[[], Any]) -> tuple[Any, str]:
    """What a job gives, or why it gave nothing."""
    try:
        return job(), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _decided(
    asks: str,
    case: str,
    want: str,
    client: LLMClient,
    now: evals.Evals,
    look: evals.Look,
    use: str = "",
) -> Answer:
    agent = EvalBuilder(client)
    new, why = _tried(lambda: agent.decide(now, look, use))
    return replace(_weighed(asks, case, new, want, why, use), seconds=agent.seconds)


def _weighed(
    asks: str, case: str, now: evals.Evals | None, want: str, why: str, use: str = ""
) -> Answer:
    if now is None:
        return Answer(asks, case, False, why, want)
    said = f"{now.mistake}, {now.main}: {now.why}"
    return Answer(asks, case, now.mistake == want, f"{use} -> {said}" if use else said, want)


# ─── What people type ──────────────────────────────────────────────────────


def asks_for(sentence: dict[str, Any]) -> str:
    """What a sentence is about: which mistake is worse, what a label means, another change, or
    nothing that these evals can do."""
    lines = [line for lines in sentence["readings"] for line in lines]
    if not lines:
        return "typed: nothing to change"
    if any(line.startswith("to say ") for line in lines):
        return "typed: which mistake is worse"
    if any(" means " in line for line in lines):
        return "typed: what a label means"
    return "typed: other changes"


def ask_words(client: LLMClient, sentence: dict[str, Any], screen: Screen) -> Answer:
    """One sentence, read as the pause reads it: by code, and by the model where code cannot."""
    typed, agent = sentence["typed"], EvalBuilder(client)
    by_code = evals.read_reply(typed, screen.now, screen.look)
    if isinstance(by_code, evals.Evals):
        reading, why = Reading(by_code), ""
    elif isinstance(by_code, str):
        reading, why = Reading(said=by_code), ""
    else:
        reading, why = _tried(lambda: agent.read(typed, screen.now, screen.look))
    wants = [screen.after(lines) for lines in sentence["readings"]]
    right = why == "" and any(screen.is_it(reading, want) for want in wants)
    got = why or screen.told(reading)
    if not right and not why and reading.evals is not None:
        got = f"misread: {got}"
    want = "   or   ".join("; ".join(lines) or "nothing" for lines in sentence["readings"])
    case = f"{sentence['id']} {typed!r}"
    return Answer(asks_for(sentence), case, right, got, want, agent.seconds)


@dataclass(frozen=True)
class Want:
    """What a sentence may come to: the evals after it, and what is said of the lines that
    cannot be done."""

    evals: evals.Evals
    refused: tuple[str, ...]


class Screen:
    """What was on the screen when the sentences on a table were typed."""

    def __init__(self, look: evals.Look, now: evals.Evals) -> None:
        self.look, self.now = look, now

    def after(self, lines: Sequence[str]) -> Want:
        """The evals after these lines, typed one after the other."""
        now, refused = self.now, []
        for line in lines:
            new = evals.read_line(line, now, self.look, self.now)
            if isinstance(new, evals.Evals):
                now = new
            else:
                refused.append(str(new))
        return Want(now, tuple(refused))

    def is_it(self, reading: Reading, want: Want) -> bool:
        if want.refused:
            # In code's words, or in the model's own.
            told = re.search(r"\b(?:few|fewer|enough)\b", reading.said) is not None
            if not told and not any(why in reading.said for why in want.refused):
                return False
            if reading.evals is None:
                return True
        now = reading.evals or self.now
        same = self._holds(now) == self._holds(want.evals)
        return same and (reading.read or reading.evals is not None)

    def _holds(self, now: evals.Evals) -> tuple[Any, ...]:
        """What evals hold a try to and watch, by the rows: two rules can pick the same ones."""
        frame = self.look.dataset.train_features

        def rows(rule: str) -> bytes:
            return self.look.rule(rule).mask(frame).tobytes() if rule else b""

        return (
            now.main,
            {(bar.label, rows(bar.group), bar.floor) for bar in now.bars},
            {(group.label, rows(group.rule)) for group in now.groups},
            {m.label for m in (now.notes or evals.Notes()).means if m.by == "you"},
        )

    def told(self, reading: Reading) -> str:
        if reading.evals is None:
            return f"nothing changed: {reading.said}"
        what = evals.read_as(self.now, reading.evals, self.look) or "the worse mistake stays"
        return " ".join(filter(None, [what, reading.said]))


def ask_kinds(client: LLMClient, sentence: dict[str, Any], main: str) -> Answer:
    """What the Supervisor takes a sentence for that is typed while a run goes."""
    began = time.monotonic()
    supervisor = Supervisor(client, metric=main)
    typed = sentence["typed"]
    kind, why = _tried(lambda: supervisor.route_message(typed, live_session=True, evals=True))
    changes = any(sentence["readings"])
    asks = "typed mid-run: " + ("asks for a change" if changes else "asks for none")
    right = kind == "evals" if changes else None
    took = time.monotonic() - began
    return Answer(asks, f"{sentence['id']} {typed!r}", right, why or kind, seconds=took)


# ─── The page ──────────────────────────────────────────────────────────────


def page(answers: Sequence[Answer]) -> list[str]:
    """Each question with how many were right, and under it the cases that were not."""
    out = []
    for asks in dict.fromkeys(answer.asks for answer in answers):
        its = [answer for answer in answers if answer.asks == asks]
        judged = [answer for answer in its if answer.right is not None]
        took = sorted(answer.seconds for answer in its)
        some = f", {took[0]:.0f} to {took[-1]:.0f} s each" if took[-1] >= 1 else ""
        if not judged:
            many = Counter(answer.got for answer in its)
            few = len(many) < len(its) / 2
            counts = ": " + ", ".join(f"{n} {got}" for got, n in many.most_common()) if few else ""
            out.append(f"{asks}: {len(its)}{counts}{some}")
            is_it = [f"   (it is: {a.want})" * bool(a.want) for a in its]
            out += (
                []
                if few
                else [f"  {a.case}: {a.got}{it}" for a, it in zip(its, is_it, strict=True)]
            )
            continue
        wrong = [answer for answer in judged if not answer.right]
        misread = sum(answer.got.startswith("misread: ") for answer in wrong)
        rest = f", {misread} misread, {len(wrong) - misread} not understood" if misread else ""
        out.append(f"{asks}: {len(judged) - len(wrong)} of {len(judged)}{rest}{some}")
        out += [
            f"  {a.case}\n      {a.got}" + f"\n      want: {a.want}" * bool(a.want) for a in wrong
        ]
    return out


def _work(
    client: LLMClient, cases: dict[str, Any], parts: Iterable[str], examples: Path
) -> list[Callable[[], list[Answer]]]:
    """Every case as a job of its own."""
    jobs: list[Callable[[], list[Answer]]] = []
    if "screens" in parts:
        jobs += [lambda table=table: ask_screen(client, table) for table in cases["tables"]]
    screens = dict[str, Screen]()
    if "words" in parts:
        there = {name for name in cases["screens"] if (examples / TABLES[name].path).exists()}
        if missing := [name for name in cases["screens"] if name not in there]:
            print(f"left out, not in {examples}: {', '.join(missing)}")
        for name in sorted(there):
            look = evals.look_at(load_csv(examples / TABLES[name].path, target=TABLES[name].target))
            screens[name] = Screen(look, evals.Evals.read(cases["screens"][name]))
        jobs += [
            lambda each=each: [ask_words(client, each, screens[each["table"]])]
            for each in cases["sentences"]
            if each["table"] in there
        ]
    if "kinds" in parts:
        main = {name: kept["main"] for name, kept in cases["screens"].items()}
        jobs += [
            lambda each=each: [ask_kinds(client, each, main[each["table"]])]
            for each in cases["sentences"]
        ]
    return jobs


def main(argv: Sequence[str] | None = None) -> int:
    from iterate.llm.factory import api_key_for, build_client

    parser = argparse.ArgumentParser(prog="python -m evals.builder")
    parser.add_argument("model")
    parser.add_argument("--backend", default="ollama")
    parser.add_argument("--base-url")
    parser.add_argument("--only", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--examples", type=Path, default=EXAMPLES)
    parser.add_argument("--jobs", type=int, default=1, help="cases at a time; 1 for a local model")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    backend, url = args.backend, args.base_url
    inner = build_client(backend, model=args.model, base_url=url, api_key=api_key_for(backend))
    price, line = operating.harness_price(backend, inner.model, url)
    print(line or f"{inner.model}: no API fees")
    tally = operating.OperatingTally(operating.Harness.of(backend, inner.model, url, price=price))
    client: Any = operating.RoleClient(inner, operating.EVAL_BUILDER, tally)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    answers: list[Answer] = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for done in pool.map(lambda job: job(), _work(client, cases, args.only, args.examples)):
            answers += done
            if args.json is not None:
                kept = {"model": inner.model, "answers": [asdict(answer) for answer in answers]}
                args.json.write_text(
                    json.dumps(kept, indent=1, ensure_ascii=False), encoding="utf-8"
                )
    print("\n".join(page(answers)))
    spent = tally.totals()
    cost = "no price" if spent.usd is None else f"${spent.usd:.4f}"
    print(f"{spent.calls:,} calls, {spent.tokens_in:,} tokens in, {spent.tokens_out:,} out, {cost}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
