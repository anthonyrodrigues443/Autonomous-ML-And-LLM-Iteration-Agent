"""Machine prices at the start of a run: GCP's catalog and AWS's file fetched in a child
process at the lowest priority once a cache is a day old, by a run that may serve a model
on a machine, and a wall that prices from a refreshed cache from the next call on. No
network: the child's work runs here against stub clients, and the one real child only
sleeps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.cli import app
from iterate.core import prices, serving
from iterate.core.orchestrator import Orchestrator, RunResult
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from tests.unit.price_fixtures import live_price_row
from tests.unit.test_cli_run import (
    _GROQ_KEY,
    _QWEN,
    _prompt_run,
    _stub_run_orchestrator,
    _write_tiny_csv,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from iterate.schemas.serving import Host

pytestmark = pytest.mark.unit

runner = CliRunner(env={"COLUMNS": "1000"})
# Read before the shared fixture swaps it out for every test.
_START = prices._start_refresh
AWS_LINE = "prices: fetching the aws us-east-1 list in the background, about 300 MB"
GCP_LINE = "prices: fetching the gcp us-central1 list in the background, about 45 MB"
KEY = "AIza-a-test-key"


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[list[tuple[str, str]]]:
    """The jobs of each child a run starts; none runs."""
    seen: list[list[tuple[str, str]]] = []

    def start(jobs: Any) -> object:
        seen.append(list(jobs))
        return object()

    monkeypatch.setattr(prices, "_start_refresh", start)
    return seen


def _cache(cloud: str, region: str, *, days_old: int) -> Path:
    path = prices.write_cache(
        cloud, region, [h for h in prices.shipped().hosts if h.cloud == cloud], "u"
    )
    body = json.loads(path.read_text(encoding="utf-8"))
    body["date"] = (datetime.now(UTC).date() - timedelta(days=days_old)).isoformat()
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _fresh_aws() -> Host:
    """A box the refreshed list has and the shipped rows do not, under every shipped CPU."""
    shipped = next(h for h in prices.shipped().hosts if h.name == "t3.small")
    return shipped.model_copy(
        update={"name": "t3a.small", "usd_per_hour": 0.01, "read_on": prices.today()}
    )


def _land_aws_refresh() -> None:
    prices.write_cache(
        "aws", "us-east-1", [_fresh_aws()], prices.AWS_CSV_URL.format(region="us-east-1")
    )


# ─── what a run starts ───────────────────────────────────────────────────


def test_a_missing_or_day_old_cache_starts_the_fetch_and_a_fresh_one_does_not(
    started: list[list[tuple[str, str]]],
) -> None:
    logged: list[str] = []

    assert prices.refresh_aws_and_gcp_in_background(None, None, log=logged.append) is not None
    _cache("aws", "us-east-1", days_old=1)
    prices.refresh_aws_and_gcp_in_background(None, None, log=logged.append)
    assert started == [[("aws", "us-east-1")], [("aws", "us-east-1")]]
    assert logged == [AWS_LINE, AWS_LINE]

    _cache("aws", "us-east-1", days_old=0)
    assert prices.refresh_aws_and_gcp_in_background(None, None, log=logged.append) is None
    assert len(started) == 2
    assert len(logged) == 2


def test_gcp_is_fetched_first_with_a_key_and_left_to_its_shipped_rows_without_one(
    started: list[list[tuple[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[str] = []

    assert prices.refresh_aws_and_gcp_in_background(("gcp",), None, log=logged.append) is None
    assert started == []
    assert logged == []

    monkeypatch.setenv(prices.GCP_KEY_ENV, KEY)
    prices.refresh_aws_and_gcp_in_background(None, None, log=logged.append)
    assert started == [[("gcp", "us-central1"), ("aws", "us-east-1")]]
    assert logged == [GCP_LINE, AWS_LINE]


@pytest.mark.parametrize(
    ("clouds", "region", "jobs"),
    [
        (("aws",), "eu-west-1", [("aws", "eu-west-1")]),
        (("gcp",), "europe-west4", [("gcp", "europe-west4")]),
        (("azure",), "westeurope", None),
        (prices.CLOUDS, None, [("gcp", "us-central1"), ("aws", "us-east-1")]),
    ],
)
def test_only_the_clouds_a_run_prices_on_are_fetched_at_its_region(
    started: list[list[tuple[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    clouds: tuple[str, ...],
    region: str | None,
    jobs: list[tuple[str, str]] | None,
) -> None:
    monkeypatch.setenv(prices.GCP_KEY_ENV, KEY)

    prices.refresh_aws_and_gcp_in_background(clouds, region)

    assert started == ([jobs] if jobs else [])


def test_a_child_that_cannot_start_says_nothing_and_leaves_the_run_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prices, "_start_refresh", _START)
    monkeypatch.setattr(prices.sys, "executable", str(tmp_path / "no-python-here"))
    logged: list[str] = []

    assert prices.refresh_aws_and_gcp_in_background(("aws",), None, log=logged.append) is None
    assert logged == []


def test_the_run_never_waits_for_the_child_which_runs_at_the_lowest_priority_and_prints_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    spoke = tmp_path / "spoke"
    monkeypatch.setattr(prices, "_start_refresh", _START)
    monkeypatch.setattr(
        prices,
        "_REFRESH",
        "import pathlib, sys, time\n"
        "print('the child speaks', flush=True)\n"
        "print('the child speaks', file=sys.stderr, flush=True)\n"
        f"pathlib.Path({str(spoke)!r}).touch()\n"
        "time.sleep(60)\n",
    )
    logged: list[str] = []

    child = prices.refresh_aws_and_gcp_in_background(("aws",), None, log=logged.append)

    assert child is not None
    try:
        assert child.poll() is None
        assert logged == [AWS_LINE]
        deadline = time.monotonic() + 10
        while not spoke.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert spoke.exists()
        assert os.getpriority(os.PRIO_PROCESS, child.pid) >= 19
        assert os.getsid(child.pid) == child.pid
        assert "the child speaks" not in "".join(capfd.readouterr())
    finally:
        child.kill()
        child.wait(timeout=10)


def test_the_child_goes_on_where_the_run_has_the_lowest_priority_already() -> None:
    lowered = prices._LOWEST_PRIORITY
    asked = subprocess.run(
        [sys.executable, "-c", f"{lowered}{lowered}print('it goes on')"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert asked.stdout == "it goes on\n"


# ─── what the child does ─────────────────────────────────────────────────


def _cut_off_midway(request: httpx.Request) -> httpx.Response:
    def body() -> Iterator[bytes]:
        yield b'"FormatVersion","v1.0"\n"SKU","TermType","Instance Type"\n'
        yield b'"X","OnDemand","t3.small"\n'
        raise httpx.ReadError("the link dropped", request=request)

    return httpx.Response(200, content=body())


def test_the_child_goes_on_past_a_failed_list_and_leaves_each_cache_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(prices.GCP_KEY_ENV, KEY)
    gcp, aws = _cache("gcp", "us-central1", days_old=3), _cache("aws", "us-east-1", days_old=3)
    before = (gcp.read_bytes(), aws.read_bytes())
    real_aws, real_gcp = prices.refresh_aws, prices.refresh_gcp
    tried: list[str] = []

    def gcp_refused(region: str, *, key: str, **kw: Any) -> Path:
        tried.append(f"gcp {region}")
        return real_gcp(region, key=key)

    def aws_cut_off(region: str, **kw: Any) -> Path:
        tried.append(f"aws {region}")
        client = httpx.Client(transport=httpx.MockTransport(_cut_off_midway))
        return real_aws(region, client=client)

    monkeypatch.setattr(prices, "refresh_gcp", gcp_refused)
    monkeypatch.setattr(prices, "refresh_aws", aws_cut_off)

    prices._refresh_in_child(["gcp:us-central1", "aws:us-east-1"])

    assert tried == ["gcp us-central1", "aws us-east-1"]
    assert (gcp.read_bytes(), aws.read_bytes()) == before
    table = prices.load()
    assert {cloud: source.kind for cloud, source in table.sources.items()} == {
        "aws": "refreshed",
        "gcp": "refreshed",
    }


def test_the_child_leaves_gcp_alone_when_it_finds_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prices, "refresh_gcp", lambda *a, **kw: pytest.fail("GCP read with no key"))
    fetched: list[str] = []
    monkeypatch.setattr(prices, "refresh_aws", lambda region, **kw: fetched.append(region))

    prices._refresh_in_child(["gcp:us-central1", "aws:eu-west-1"])

    assert fetched == ["eu-west-1"]


# ─── what the wall reads ─────────────────────────────────────────────────


def test_a_cache_written_mid_run_prices_from_the_next_call_and_an_unchanged_one_is_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_load = prices.load
    loads: list[tuple[Any, ...]] = []

    def counted(*args: Any) -> Any:
        loads.append(args)
        return real_load(*args)

    monkeypatch.setattr(prices, "load", counted)
    api = live_price_row("anthropic", "claude-haiku-5-5")
    wall = serving.Wall(
        requests_per_hour=1000,
        prices=real_load(("aws",)).model_copy(update={"api_models": [api]}),
        reread=prices.reread(("aws",)),
    )
    facts = serving.facts_from_code(None, "LogisticRegression()", n_features=5)

    assert wall.price(facts).host == "aws t3.small"
    assert wall.price(facts).host == "aws t3.small"
    assert len(loads) == 1

    _land_aws_refresh()

    cheapest = wall.cheapest_machine(facts)
    assert cheapest is not None
    assert cheapest[0] == "aws t3a.small"
    assert wall.price(facts).host == "aws t3a.small"
    assert len(loads) == 2
    assert wall.prices.sources["aws"].kind == "refreshed"
    assert wall.prices.api("anthropic", "claude-haiku-5-5") == api


def _won_by(model: str) -> RunResult:
    def scored(experiment_id: str, value: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id=experiment_id,
            metrics=Metrics(values={"f1": value}, primary="f1", direction="maximize", n_samples=9),
        )

    best = Experiment(
        candidate=Candidate(description="winner", changes={"model": model}, rationale="r"),
        target="t",
        hypothesis="h",
        status="completed",
        result=scored("e1", 0.8),
    )
    return RunResult(
        baseline=scored("b", 0.7), history=[best], best=best, stopped_because="patience"
    )


def test_the_end_of_run_line_reads_a_list_that_landed_after_the_wall_was_built() -> None:
    wall = cli_module._build_wall(
        family="tabular",
        budget=None,
        requests_per_hour=1000,
        clouds=None,
        region=None,
        n_features=1,
        provider="ollama",
        model="",
        prompt_chars=0,
    )
    _land_aws_refresh()

    profile = cli_module._serving_profile(_won_by("sklearn.linear_model.LogisticRegression"), wall)

    assert profile is not None
    assert profile.chosen is not None
    assert profile.chosen.host.name == "t3a.small"
    assert profile.prices_as_of.startswith(f"aws refreshed {prices.today()} (us-east-1)")


def _land_aws_t3_small_at(usd_per_hour: float) -> None:
    shipped = next(h for h in prices.shipped().hosts if h.name == "t3.small")
    landed = shipped.model_copy(update={"usd_per_hour": usd_per_hour, "read_on": prices.today()})
    prices.write_cache("aws", "us-east-1", [landed], prices.AWS_CSV_URL.format(region="us-east-1"))


def _tabular_wall(budget: float | None) -> serving.Wall:
    return cli_module._build_wall(
        family="tabular",
        budget=budget,
        requests_per_hour=1000,
        clouds=("aws",),
        region=None,
        n_features=1,
        provider="ollama",
        model="",
        prompt_chars=0,
    )


def test_the_end_line_prices_the_winner_on_the_list_the_wall_held_it_on() -> None:
    won = _won_by("sklearn.linear_model.LogisticRegression")
    assert won.best is not None
    wall = _tabular_wall(16.0)
    assert wall.stamp(won.best) is None
    _land_aws_t3_small_at(0.03)

    profile = cli_module._serving_profile(won, wall, clouds=("aws",))

    assert profile is not None
    assert profile.chosen is not None
    assert profile.within_budget is True
    assert profile.chosen.usd_per_month <= 16.0
    assert profile.prices_as_of.startswith("aws shipped ")
    later = cli_module._serving_profile(won, _tabular_wall(16.0), clouds=("aws",))
    assert later is not None
    assert later.within_budget is False
    assert later.prices_as_of.startswith(f"aws refreshed {prices.today()}")


def test_every_price_the_end_of_a_run_makes_reads_the_table_the_end_line_read() -> None:
    wall = _tabular_wall(None)
    assert cli_module._serving_profile(_won_by("sklearn.linear_model.LogisticRegression"), wall)
    shipped = next(h for h in prices.shipped().hosts if h.name == "g4dn.xlarge")
    fresh = shipped.model_copy(update={"name": "g4dn.fresh", "usd_per_hour": 0.1})
    prices.write_cache("aws", "us-east-1", [fresh], "u")

    v0 = cli_module._v0_serving(
        wall, provider="ollama", model="gemma4:12b", prompt_chars=100, probe=None
    )

    assert v0 is not None
    assert v0["on"] == "aws g4dn.xlarge"


def test_the_starting_prompt_is_priced_from_a_list_that_landed_after_the_wall_was_built() -> None:
    asked: dict[str, Any] = {"provider": "ollama", "model": "gemma4:12b", "prompt_chars": 100}
    wall = cli_module._build_wall(
        family="prompt",
        budget=None,
        requests_per_hour=1000,
        clouds=("aws",),
        region=None,
        n_features=1,
        **asked,
    )
    before = cli_module._v0_serving(wall, probe=None, **asked)
    shipped = next(h for h in prices.shipped().hosts if h.name == "g4dn.xlarge")
    fresh = shipped.model_copy(update={"name": "g4dn.fresh", "usd_per_hour": 0.1})
    prices.write_cache("aws", "us-east-1", [fresh], "u")

    after = cli_module._v0_serving(wall, probe=None, **asked)

    assert before is not None
    assert after is not None
    assert (before["on"], after["on"]) == ("aws g4dn.xlarge", "aws g4dn.fresh")


def test_a_run_says_what_it_fetches_and_prices_its_winner_from_a_list_that_landed_mid_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[list[tuple[str, str]]]
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    out = tmp_path / "models" / "best_model.joblib"
    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LogisticRegression")
    stubbed = Orchestrator.run

    def lands_mid_run(self: Any) -> Any:
        _land_aws_refresh()
        return stubbed(self)

    monkeypatch.setattr(Orchestrator, "run", lands_mid_run)
    flags = ["--target", "churn", "--metric", "f1", "--spec", "--serving-budget", "1000"]

    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(data),
            *flags,
            "--memory",
            str(tmp_path / "m.db"),
            "--output",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert started == [[("aws", "us-east-1")]]
    assert AWS_LINE in [line.strip() for line in result.output.splitlines()]
    block = json.loads(out.with_name("best.json").read_text())["serving"]
    assert block["chosen"]["host"]["name"] == "t3a.small"
    assert block["prices_as_of"].startswith(f"aws refreshed {prices.today()} (us-east-1)")


@pytest.mark.parametrize(
    ("flags", "env", "jobs"),
    [
        pytest.param([*_QWEN, "--tuning-budget", "5"], _GROQ_KEY, [], id="api"),
        pytest.param(
            ["--target-backend", "ollama", "--target-model", "gemma4:12b"],
            None,
            [[("aws", "us-east-1")]],
            id="ollama",
        ),
    ],
)
def test_a_prompt_run_fetches_machine_prices_only_for_a_model_served_on_a_machine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    started: list[list[tuple[str, str]]],
    flags: list[str],
    env: dict[str, str] | None,
    jobs: list[list[tuple[str, str]]],
) -> None:
    from iterate.core import tuning

    monkeypatch.setattr(
        cli_module,
        "_probe_target",
        lambda *a, **kw: cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"), in_factor=1.0, cost="1 call."
        ),
    )

    result, _ = _prompt_run(tmp_path, monkeypatch, flags, env=env, answer="toxic")

    assert result.exit_code == 0, result.output
    assert started == jobs
    assert (AWS_LINE in result.output) == bool(jobs)


@pytest.mark.parametrize(
    ("flags", "env", "fetched"),
    [
        pytest.param([*_QWEN, "--tuning-budget", "5"], _GROQ_KEY, [], id="api"),
        pytest.param(
            ["--target-backend", "ollama", "--target-model", "gemma4:12b"],
            None,
            [None],
            id="ollama",
        ),
    ],
)
def test_azures_list_is_fetched_only_by_a_run_that_may_serve_a_model_on_a_machine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    started: list[list[tuple[str, str]]],
    flags: list[str],
    env: dict[str, str] | None,
    fetched: list[str | None],
) -> None:
    from iterate.core import tuning

    monkeypatch.setattr(
        cli_module,
        "_probe_target",
        lambda *a, **kw: cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"), in_factor=1.0, cost="1 call."
        ),
    )
    asked: list[str | None] = []
    monkeypatch.setattr(prices, "refresh_azure_in_background", asked.append)

    result, _ = _prompt_run(
        tmp_path, monkeypatch, [*flags, "--cloud", "azure"], env=env, answer="toxic"
    )

    assert result.exit_code == 0, result.output
    assert asked == fetched


def test_a_run_on_an_api_model_fetches_machine_prices_when_it_may_switch_to_ollama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[list[tuple[str, str]]]
) -> None:
    from tests.unit.test_cli_screen_choice import _run
    from tests.unit.test_cli_switch import _OLLAMA, _ByModel

    result, _, text = _run(
        tmp_path,
        monkeypatch,
        _OLLAMA,
        models=_ByModel(),  # type: ignore[arg-type]
        env={"ANTHROPIC_API_KEY": "sk-ant"},
        rows=60,
    )

    assert result.exit_code == 0, result.output
    assert "chosen: anthropic claude-haiku-4-5" in text
    assert started == [[("aws", "us-east-1")]]
