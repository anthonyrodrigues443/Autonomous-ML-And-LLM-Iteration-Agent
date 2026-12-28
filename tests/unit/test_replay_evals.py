"""The check of the evals code writes, on small made-up tables: what it counts, the floors it
holds the counts to, and the tables it leaves out by name. No model is called."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from evals import replay_evals
from evals.replay_evals import Count
from iterate.core import evals, weak_spots
from tests.unit import evals_fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def first() -> weak_spots.First:
    return weak_spots.first_answers(fx.table())


def test_a_group_counts_when_the_base_misses_more_of_it_on_the_holdout() -> None:
    got = replay_evals.weak_on_the_holdout(fx.table())

    assert (got.hits, got.of) == (2, 2)
    watched = evals.by_code(evals.look_at(fx.table())).groups
    assert (watched[0].label, watched[0].words) == ("yes", "plan is year")
    assert [said.partition(":")[0] for said in got.said] == [
        f"y = {group.label}, {group.words}" for group in watched
    ]


def test_misses_dealt_out_again_stay_with_their_label(first: weak_spots.First) -> None:
    again = replay_evals._dealt_out(first, np.random.default_rng(1))

    assert (again.said != first.said).any()
    for label in ("yes", "no"):
        rows = first.truth == label
        assert again.missed()[rows].sum() == first.missed()[rows].sum()


def test_misses_of_a_number_dealt_out_again_stay_at_their_level() -> None:
    rng = np.random.default_rng(0)
    said = rng.normal(1000, 200, 500)
    truth = said + rng.normal(0, 1, 500) * said / 10
    first = weak_spots.First(said, truth, None, np.arange(500))

    again = replay_evals._dealt_out(first, rng)

    assert (again.said == first.said).all()
    level = replay_evals._levels(said)
    for at in range(weak_spots.LEVELS):
        assert sorted(again.missed()[level == at]) == pytest.approx(
            sorted(first.missed()[level == at])
        )
    assert not np.allclose(again.missed(), first.missed())


def test_a_planted_weakness_is_counted_where_it_comes_back(
    monkeypatch: pytest.MonkeyPatch, first: weak_spots.First
) -> None:
    asked: list[weak_spots.First] = []
    find = weak_spots.find

    def spy(dataset: fx.TabularDataset, one: weak_spots.First) -> list[weak_spots.Spot]:
        asked.append(one)
        return find(dataset, one)

    monkeypatch.setattr(weak_spots, "find", spy)

    got = replay_evals.planted(fx.table(), 5)

    assert got.of == 5
    assert got.hits >= 3
    real, *made = asked
    stay = first.truth == "no"
    for one in made:
        turned = (one.said != real.said).sum()
        assert turned
        assert (one.said == real.said)[~stay].all()
        assert (one.said[one.said != real.said] == "yes").all()


def test_no_group_counts_as_one_that_never_comes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weak_spots, "find", lambda dataset, first: [])

    assert replay_evals.planted(fx.table(), 3).hits == 0
    assert replay_evals.nothing_weak(fx.table(), 3) == Count(0, 3)


def test_only_better_models_are_counted_and_the_bar_throws_out_those_that_find_fewer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = fx.table()
    truth = dataset.test_target.to_numpy()
    # With scikit-learn 1.8 it finds 124 of the 182 and calls 30 more "yes": an f1 of 0.738.
    base = evals.answers_of(fx.base(dataset, "accuracy"))
    assert base is not None
    finds = int(((base == "yes") & (truth == "yes")).sum())

    def odds(*, lost: int, wrong: int) -> np.ndarray:
        found = fx.moved(base, truth, "yes", lost=lost) == "yes"
        out = np.where(found & (truth == "yes"), 1.0, 0.0)
        out[np.flatnonzero(truth == "no")[:wrong]] = 1
        return out

    models = [
        ("as many", odds(lost=0, wrong=20)),
        ("fewer", odds(lost=14, wrong=0)),
        ("worse", odds(lost=0, wrong=200)),
    ]
    monkeypatch.setattr(replay_evals, "_ordinary_models", lambda dataset, label: models)

    got = replay_evals.thrown_out(dataset)

    cuts = len(replay_evals.CUTS)
    assert (got.hits, got.of) == (cuts, 2 * cuts)
    assert got.said[0] == (
        f"fewer at 0.5: finds {finds - 14} of the 182 with y = yes, the base {finds}"
    )


def test_no_model_is_counted_where_code_picks_no_labels_f1(monkeypatch: pytest.MonkeyPatch) -> None:
    """As on a table where the base finds next to nothing."""
    picked = replace(evals.by_code(evals.look_at(fx.table())), main="f1_macro")
    monkeypatch.setattr(evals, "by_code", lambda look: picked)

    assert replay_evals.thrown_out(fx.table()) == Count(0, 0, ("the main score is f1_macro",))


@pytest.mark.parametrize(
    ("question", "at_the_floor", "past_it"),
    [
        ("holdout", Count(9, 10), Count(89, 100)),
        ("planted", Count(6, 10), Count(59, 100)),
        ("nothing", Count(1, 10), Count(11, 100)),
        ("thrown", Count(1, 20), Count(6, 100)),
    ],
)
def test_each_question_is_held_to_its_floor(
    question: str, at_the_floor: Count, past_it: Count
) -> None:
    said, kept = replay_evals.page({question: {"churn": at_the_floor}})
    assert kept
    assert said[0].endswith(" kept")

    said, kept = replay_evals.page({question: {"churn": past_it}})
    assert not kept
    assert said[0].endswith(" NOT KEPT")


def test_a_floor_holds_over_all_tables_together() -> None:
    _, kept = replay_evals.page({"holdout": {"churn": Count(17, 17), "phones": Count(1, 2)}})

    assert kept


def test_no_group_on_any_table_is_a_floor_not_kept() -> None:
    assert not replay_evals.page({"holdout": {"churn": Count(0, 0)}})[1]


def test_a_table_that_is_not_there_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert replay_evals.main(["heart", "adult", "--examples", str(tmp_path)]) == 1
    assert f"left out, not in {tmp_path}: heart, adult" in capsys.readouterr().out


def test_a_name_that_is_no_table_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        replay_evals.main(["chrun"])
    assert "no table is called chrun: churn, heart, adult" in capsys.readouterr().err


@pytest.mark.parametrize(("thrown", "code"), [(Count(0, 3), 0), (Count(1, 3), 1)])
def test_the_command_fails_where_a_floor_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, thrown: Count, code: int
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    fx.frame(1500).to_csv(tmp_path / "small.csv", index=False)
    monkeypatch.setattr(replay_evals, "TABLES", {"small": replay_evals.Table("small.csv", "y")})
    for name, count in {"planted": Count(2, 2), "nothing": Count(0, 2), "thrown": thrown}.items():
        made_up = replace(replay_evals.QUESTIONS[name], ask=lambda dataset, count=count: count)
        monkeypatch.setitem(replay_evals.QUESTIONS, name, made_up)
    monkeypatch.setattr(replay_evals.concurrent.futures, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    kept = tmp_path / "kept.json"

    assert replay_evals.main(["--examples", str(tmp_path), "--json", str(kept)]) == code

    counts = json.loads(kept.read_text())
    assert {name: counts[name]["small"]["of"] for name in counts} == {
        "holdout": 2,
        "planted": 2,
        "nothing": 2,
        "thrown": 3,
    }


def test_a_number_is_not_asked_what_only_labels_have(tmp_path: Path) -> None:
    number = fx.frame(300).assign(y=lambda frame: frame["z"])
    number.to_csv(tmp_path / "churn.csv", index=False)

    table = replay_evals.Table("churn.csv", "y")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(replay_evals.TABLES, "churn", table)
        assert replay_evals.ask("churn", "planted", tmp_path) is None
        assert replay_evals.ask("churn", "thrown", tmp_path) is None
        assert replay_evals.ask("churn", "holdout", tmp_path) is not None
