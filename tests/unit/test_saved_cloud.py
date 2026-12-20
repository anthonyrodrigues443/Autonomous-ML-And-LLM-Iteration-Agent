"""The user's own cloud, saved by `iterate setup`: a self-hosted winner is priced only
there, `--cloud all` compares every cloud for one run, and a run with no cloud saved or
passed compares AWS and GCP as before, with one line naming setup. No network: the
clouds' refreshes and the background Azure fetch are stubbed."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Any

import pytest
import typer
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate import userconfig
from iterate.cli import app
from iterate.core import prices, serving
from iterate.core.orchestrator import RunResult
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.serving import Host, HostCost, ServingFacts, ServingProfile
from iterate.userconfig import SavedProvider
from tests.unit.test_cli_run import _plain, _stub_run_orchestrator, _write_tiny_csv

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

runner = CliRunner(env={"COLUMNS": "1000"})
# ollama, no model, local, no installs, any provider, no GCP key: the questions before
# the cloud
BEFORE_CLOUD = "ollama\n\nlocal\nn\nany\n\n"
NUDGE = (
    "cloud: none saved, so AWS and GCP were compared; save yours with `iterate setup` to "
    "price only there"
)
QUESTION = "Cloud you serve models on"


def _save_cloud(cloud: str, region: str | None = None) -> None:
    values: dict[str, Any] = {"backend": "ollama", "cloud": cloud}
    if region is not None:
        values["region"] = region
    userconfig.save_user_config(values)


def _saved() -> tuple[Any, Any]:
    cfg = userconfig.load_user_config()
    return cfg.get("cloud"), cfg.get("region")


# ─── which clouds and which region ───────────────────────────────────────


@pytest.mark.parametrize("cloud", prices.CLOUDS)
def test_the_flag_wins_over_the_saved_cloud_which_wins_over_none(cloud: str) -> None:
    other = next(c for c in prices.CLOUDS if c != cloud)

    flagged = prices.in_use(cloud, None, (other, prices.DEFAULT_REGIONS[other]))
    saved = prices.in_use(None, None, (cloud, "r-1"))
    none = prices.in_use(None, None, None)

    assert (flagged.clouds, flagged.region, flagged.saved) == ((cloud,), None, False)
    assert (saved.clouds, saved.region, saved.saved, saved.region_saved) == (
        (cloud,),
        "r-1",
        True,
        True,
    )
    assert (none.clouds, none.region, none.saved) == (None, None, False)


def test_cloud_all_compares_every_cloud_whatever_is_saved() -> None:
    for saved in (None, ("gcp", "europe-west4")):
        every = prices.in_use("ALL", None, saved)
        assert (every.clouds, every.region, every.saved) == (prices.CLOUDS, None, False)


def test_the_saved_region_goes_only_with_the_saved_cloud() -> None:
    same = prices.in_use("aws", None, ("aws", "eu-west-1"))
    other = prices.in_use("gcp", None, ("aws", "eu-west-1"))

    assert (same.region, same.region_saved) == ("eu-west-1", True)
    assert (other.region, other.region_saved) == (None, False)


def test_region_works_with_a_saved_cloud_and_no_flag() -> None:
    found = prices.in_use(None, "eu-west-2", ("aws", "eu-west-1"))

    assert (found.clouds, found.region, found.saved, found.region_saved) == (
        ("aws",),
        "eu-west-2",
        True,
        False,
    )


@pytest.mark.parametrize(
    ("cloud", "saved", "says"),
    [
        ("all", ("aws", "us-east-1"), "--region needs one cloud"),
        (None, None, "--region needs --cloud, or a cloud saved by `iterate setup`"),
    ],
)
def test_region_is_refused_with_all_or_with_no_cloud(
    cloud: str | None, saved: tuple[str, str] | None, says: str
) -> None:
    with pytest.raises(ValueError, match=says):
        prices.in_use(cloud, "eu-west-1", saved)


def test_a_cloud_outside_the_list_is_refused() -> None:
    with pytest.raises(ValueError, match=r"--cloud must be aws \| gcp \| azure \| all"):
        prices.in_use("ibm", None, None)


@pytest.mark.parametrize("region", ["../../outside", "eu/west-1", "EU-WEST-1"])
def test_a_region_that_is_not_one_word_is_refused_before_it_names_a_cache_file(
    region: str,
) -> None:
    with pytest.raises(ValueError, match="--region has to be one word"):
        prices.in_use("aws", region, None)


def test_the_saved_cloud_is_read_with_its_region_or_the_default() -> None:
    assert prices.saved_cloud() is None
    _save_cloud("AWS")
    assert prices.saved_cloud() == ("aws", "us-east-1")
    _save_cloud("gcp", "europe-west4")
    assert prices.saved_cloud() == ("gcp", "europe-west4")


@pytest.mark.parametrize(
    ("values", "says"),
    [
        ({"cloud": "ibm"}, "cloud has to be one of aws | gcp | azure"),
        ({"cloud": "aws", "region": "eu west 1"}, "region has to be one word"),
    ],
)
def test_a_saved_cloud_or_region_that_cannot_be_used_names_the_file(
    values: dict[str, str], says: str
) -> None:
    with pytest.raises(userconfig.ConfigError, match=says) as caught:
        prices.saved_cloud(values)
    assert str(userconfig.config_path()) in str(caught.value)


def test_the_cloud_is_saved_under_its_own_comment_before_any_table() -> None:
    userconfig.save_user_config(
        {"backend": "ollama", "compute": "local", "cloud": "gcp", "region": "europe-west4"},
        allowed=["openai"],
        providers={"openai": SavedProvider("openai", api_key="sk-p")},
    )
    text = userconfig.config_path().read_text(encoding="utf-8")

    assert text.index("# your cloud") < text.index('cloud = "gcp"') < text.index("[prompt]")
    assert text.index("# where generated code runs") < text.index("# your cloud")
    assert _saved() == ("gcp", "europe-west4")
    userconfig.save_user_config({"backend": "ollama", "region": "europe-west4"})
    assert _saved() == (None, None)


# ─── a run ───────────────────────────────────────────────────────────────


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """The background Azure refresh, wired and never reaching the network."""
    seen: list[str | None] = []
    monkeypatch.setattr(
        prices, "refresh_azure_in_background", lambda region=None: seen.append(region)
    )
    return seen


def _run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *flags: str
) -> tuple[Any, dict[str, Any]]:
    """A spec table run whose winner is priced on machines; its output and best.json's
    serving block."""
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)
    out = tmp_path / "models" / "best_model.joblib"
    _stub_run_orchestrator(monkeypatch, best_model="sklearn.linear_model.LogisticRegression")
    base = ["run", "--data", str(data), "--target", "churn", "--metric", "f1", "--spec"]
    result = runner.invoke(
        app, [*base, "--memory", str(tmp_path / "m.db"), "--output", str(out), *flags]
    )
    assert result.exit_code == 0, result.output
    return result, json.loads(out.with_name("best.json").read_text())["serving"]


def _serving_lines(output: str) -> list[str]:
    lines = [line.strip() for line in output.splitlines()]
    first = next(i for i, line in enumerate(lines) if line.startswith("serving:"))
    return [line for line in lines[first:] if line][:8]


def _clouds(block: dict[str, Any]) -> list[str]:
    return [cost["host"]["cloud"] for cost in block["by_cloud"]]


def test_with_no_cloud_saved_the_run_compares_aws_and_gcp_and_nudges_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    result, block = _run(tmp_path, monkeypatch)
    lines = _serving_lines(result.output)

    assert sorted(_clouds(block)) == ["aws", "gcp"]
    assert any(line.startswith("also: ") for line in lines)
    assert (
        lines.index(NUDGE)
        == max(i for i, line in enumerate(lines) if line.startswith(("basis: ", "also: "))) + 1
    )
    assert result.output.count("none saved") == 1
    assert started == []


@pytest.mark.parametrize("cloud", prices.CLOUDS)
def test_a_saved_cloud_prices_only_there_with_no_also_line_and_no_nudge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None], cloud: str
) -> None:
    _save_cloud(cloud)

    result, block = _run(tmp_path, monkeypatch)

    assert _clouds(block) == [cloud]
    assert f"prices: {cloud} shipped" in _plain(result.output)
    assert "also:" not in result.output
    assert "none saved" not in result.output
    assert "no price list cached" not in result.output
    assert started == (["eastus"] if cloud == "azure" else [])


def test_the_flag_wins_over_the_saved_cloud_and_takes_none_of_its_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    _save_cloud("gcp", "europe-west4")

    result, block = _run(tmp_path, monkeypatch, "--cloud", "azure")

    assert _clouds(block) == ["azure"]
    assert started == [None]
    assert "none saved" not in result.output


def test_a_saved_region_reaches_the_prices_and_says_when_none_are_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    _save_cloud("azure", "westeurope")

    result, block = _run(tmp_path, monkeypatch)

    assert _clouds(block) == ["azure"]
    assert started == ["westeurope"]
    assert (
        "no price list cached for azure westeurope: the shipped eastus rows stand in; run "
        "`iterate prices refresh --cloud azure --region westeurope`"
    ) in _plain(result.output)


def test_a_cached_saved_region_is_what_the_run_prices_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    _save_cloud("aws", "eu-west-1")
    hosts = [h.model_copy(update={"usd_per_hour": 0.5}) for h in prices.shipped().hosts]
    prices.write_cache("aws", "eu-west-1", [h for h in hosts if h.cloud == "aws"], "u")

    result, block = _run(tmp_path, monkeypatch)

    assert _clouds(block) == ["aws"]
    assert block["chosen"]["host"]["usd_per_hour"] == pytest.approx(0.5)
    assert "prices: aws refreshed" in _plain(result.output)
    assert "(eu-west-1)" in _plain(result.output)


def test_cloud_all_compares_every_cloud_with_no_nudge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    _save_cloud("gcp")

    result, block = _run(tmp_path, monkeypatch, "--cloud", "all")

    assert sorted(_clouds(block)) == ["aws", "azure", "gcp"]
    assert "also:" in result.output
    assert "none saved" not in result.output
    assert started == [None]


def test_cloud_all_reads_no_saved_cloud_so_one_that_cannot_be_used_refuses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    _save_cloud("oracle")

    result, block = _run(tmp_path, monkeypatch, "--cloud", "all")

    assert sorted(_clouds(block)) == ["aws", "azure", "gcp"]
    assert "cannot be used" not in result.output
    assert started == [None]


def test_the_model_screen_prices_on_the_saved_cloud_and_region_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    from tests.unit.test_cli_screen import _screen, _screened

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    hosts = [h for h in prices.shipped().hosts if h.cloud == "azure"]
    prices.write_cache("azure", "westeurope", hosts, prices.AZURE_API_URL)
    walls: list[serving.Wall] = []
    real = cli_module._screen_free

    def spy(*args: Any, **kwargs: Any) -> Any:
        free = real(*args, **kwargs)
        walls.append(free.wall)
        return free

    monkeypatch.setattr(cli_module, "_screen_free", spy)

    result, _, text = _screen(
        tmp_path,
        monkeypatch,
        [],
        saved={
            "harness": {"backend": "ollama", "cloud": "azure", "region": "westeurope"},
            "allowed": ["ollama"],
        },
    )

    _screened(result, tmp_path)
    assert "chosen: ollama gemma4:12b" in text
    [wall] = walls
    assert list(wall.prices.sources) == ["azure"]
    assert (wall.prices.sources["azure"].kind, wall.prices.sources["azure"].region) == (
        "refreshed",
        "westeurope",
    )
    assert {h.cloud for h in wall.prices.hosts} == {"azure"}
    assert started == ["westeurope"]


def test_region_with_a_saved_cloud_and_no_flag_prices_that_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    _save_cloud("aws")

    result, block = _run(tmp_path, monkeypatch, "--region", "eu-west-1")

    assert _clouds(block) == ["aws"]
    assert "no price list cached for aws eu-west-1" in _plain(result.output)


@pytest.mark.parametrize(
    ("flags", "says"),
    [
        (["--cloud", "all", "--region", "eu-west-1"], "--region needs one cloud"),
        (["--region", "eu-west-1"], "--region needs --cloud, or a cloud saved by"),
        (["--cloud", "oracle"], "--cloud must be aws | gcp | azure | all"),
    ],
)
def test_a_run_refuses_a_region_with_no_one_cloud_before_anything_is_written(
    tmp_path: Path, flags: list[str], says: str
) -> None:
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)

    result = runner.invoke(app, ["run", "--data", str(data), "--target", "churn", *flags])

    assert result.exit_code != 0
    assert says in _plain(result.output)
    assert not (tmp_path / ".iterate").exists()


def test_a_run_refuses_its_cloud_flags_before_the_first_run_wizard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_module, "_offer_setup_on_a_first_run", lambda: pytest.fail("the wizard ran first")
    )
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)

    result = runner.invoke(
        app, ["run", "--data", str(data), "--target", "churn", "--region", "eu-west-1"]
    )

    assert result.exit_code != 0
    assert "--region needs --cloud" in _plain(result.output)


def test_a_saved_cloud_that_cannot_be_used_refuses_the_run(tmp_path: Path) -> None:
    _save_cloud("oracle")
    data = tmp_path / "d.csv"
    _write_tiny_csv(data)

    result = runner.invoke(app, ["run", "--data", str(data), "--target", "churn"])

    assert result.exit_code != 0
    assert "cloud has to be one of aws | gcp | azure, got 'oracle'" in _plain(result.output)


def test_a_cloud_the_first_run_wizard_saves_prices_that_same_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[str | None]
) -> None:
    monkeypatch.setattr(cli_module, "_offer_setup_on_a_first_run", lambda: _save_cloud("gcp"))

    result, block = _run(tmp_path, monkeypatch)

    assert _clouds(block) == ["gcp"]
    assert "none saved" not in result.output


@pytest.mark.parametrize(
    "saved",
    [
        pytest.param(None, id="none-saved"),
        pytest.param({"harness": {"backend": "ollama", "cloud": "aws", "region": "eu-west-1"}}),
    ],
)
def test_a_winner_priced_per_token_gets_no_cloud_line_saved_or_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: dict[str, Any] | None
) -> None:
    from iterate.core import tuning
    from tests.unit.test_cli_run import _GROQ_KEY, _QWEN, _prompt_run

    monkeypatch.setattr(
        cli_module,
        "_probe_target",
        lambda *a, **kw: cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"), in_factor=1.0, cost="1 call."
        ),
    )

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, "--tuning-budget", "5"],
        env=_GROQ_KEY,
        saved=saved,
        winner_prompt={"tokens_in_per_record": 1000, "tokens_out_per_record": 10},
        answer="toxic",
    )

    assert result.exit_code == 0, result.output
    said = _plain(result.output)
    assert "on groq qwen/qwen3.8-27b, prices: groq read live" in said
    assert "cloud:" not in said
    assert "no price list cached" not in said


# ─── the end lines, on their own ─────────────────────────────────────────


def _result() -> RunResult:
    best = Experiment(
        candidate=Candidate(description="winner", changes={"model": "m"}, rationale="r"),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(
            experiment_id="e1",
            metrics=Metrics(values={"f1": 0.8}, primary="f1", direction="maximize", n_samples=9),
        ),
    )
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(values={"f1": 0.7}, primary="f1", direction="maximize", n_samples=9),
    )
    return RunResult(baseline=baseline, history=[best], best=best, stopped_because="patience")


def _api_row() -> Host:
    return Host(
        cloud="anthropic",
        name="claude-haiku-5-5",
        kind="api",
        usd_per_1m_in=1.0,
        usd_per_1m_out=5.0,
        source="the page",
        read_on="2026-12-12",
    )


def _profile(host: Host) -> ServingProfile:
    return ServingProfile(
        requests_per_hour=1000,
        chosen=HostCost(host=host, usd_per_month=12.0),
        usd_per_1k_requests=0.016,
        prices_as_of="as of today",
    )


def _printed(capsys: pytest.CaptureFixture[str], **kwargs: Any) -> str:
    cli_module._render_summary(_result(), "f1", **kwargs)
    return " ".join(capsys.readouterr().out.split())


def test_the_nudge_follows_a_machine_price_only_when_nothing_was_saved_or_passed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gpu = next(h for h in prices.shipped().hosts if h.kind == "gpu")

    compared = _printed(capsys, serving=_profile(gpu), compared=True)
    named = _printed(capsys, serving=_profile(gpu), compared=False)
    api = _printed(capsys, serving=_profile(_api_row()), compared=True)
    unpriced = _printed(
        capsys,
        serving=ServingProfile(
            requests_per_hour=1000, prices_as_of="x", unpriced_because="no machine fits"
        ),
        compared=True,
    )

    assert NUDGE in compared
    assert "none saved" not in named
    assert "none saved" not in api
    assert "none saved" not in unpriced


def _wall(facts: ServingFacts, cloud: str, region: str) -> serving.Wall:
    table = serving.load_prices((cloud,), region)
    table = table.model_copy(update={"api_models": [_api_row()]})
    return serving.Wall(requests_per_hour=1000, prices=table, facts_of=lambda _: facts)


def test_a_saved_region_with_no_list_is_said_only_for_a_machine_from_another_region(
    capsys: pytest.CaptureFixture[str],
) -> None:
    machine = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 128})
    api = ServingFacts(
        family="prompt",
        provider="anthropic",
        model="claude-haiku-5-5",
        tokens_in=100.0,
        tokens_out=5.0,
    )

    def said(facts: ServingFacts, region: str, *, saved: bool) -> str:
        profile = cli_module._serving_profile(
            _result(),
            _wall(facts, "aws", region),
            clouds=("aws",),
            region=region,
            region_saved=saved,
        )
        assert profile is not None
        assert profile.chosen is not None
        return capsys.readouterr().out

    assert "no price list cached for aws eu-west-1" in said(machine, "eu-west-1", saved=True)
    assert said(machine, "us-east-1", saved=True) == ""
    assert said(api, "eu-west-1", saved=True) == ""
    assert "no price list cached for aws us-east-1" in said(api, "us-east-1", saved=False)


# ─── setup ───────────────────────────────────────────────────────────────


def _setup(answers: str) -> Any:
    result = runner.invoke(app, ["setup"], input=answers)
    assert result.exit_code == 0, result.output
    return result


def _cloud_summary(output: str) -> list[str]:
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("saved →"))
    return [line.strip() for line in lines[start + 1 : lines.index("keys")] if line.strip()]


AWS_LINE = "cloud: aws us-east-1, so a self-hosted model is priced only there"
NONE_LINE = "cloud: none saved, so runs compare AWS and GCP"


def test_setup_saves_aws_at_its_default_region_on_a_blank_and_names_the_refresh() -> None:
    result = _setup(f"{BEFORE_CLOUD}aws\n\n")

    assert _saved() == ("aws", "us-east-1")
    assert f"{QUESTION} (aws / gcp / azure; blank = compare AWS and GCP)" in result.output
    assert "Region (blank = us-east-1)" in result.output
    assert _cloud_summary(result.output) == [
        AWS_LINE,
        "no price list cached for aws us-east-1: the shipped us-east-1 rows stand in; run "
        "`iterate prices refresh --cloud aws --region us-east-1` for that region's prices",
    ]


def test_setup_saves_gcp_at_a_typed_region_and_says_the_refresh_needs_the_key() -> None:
    result = _setup(f"{BEFORE_CLOUD}GCP\neurope-west4\n")

    assert _saved() == ("gcp", "europe-west4")
    assert "Region (blank = us-central1)" in result.output
    assert _cloud_summary(result.output) == [
        "cloud: gcp europe-west4, so a self-hosted model is priced only there",
        "no price list cached for gcp europe-west4: the shipped us-central1 rows stand in; "
        "run `iterate prices refresh --cloud gcp --region europe-west4` for that region's "
        "prices; it needs the GCP key",
    ]


def test_setup_saves_azure_and_with_a_cache_gives_no_refresh_line() -> None:
    hosts = [h for h in prices.shipped().hosts if h.cloud == "azure"]
    prices.write_cache("azure", "westeurope", hosts, prices.AZURE_API_URL)

    result = _setup(f"{BEFORE_CLOUD}azure\nWestEurope\n")

    assert _saved() == ("azure", "westeurope")
    assert _cloud_summary(result.output) == [
        "cloud: azure westeurope, so a self-hosted model is priced only there"
    ]


def test_a_blank_with_nothing_saved_saves_no_cloud_and_asks_no_region() -> None:
    result = _setup(f"{BEFORE_CLOUD}\n")

    assert _saved() == (None, None)
    assert "Region" not in result.output
    assert _cloud_summary(result.output) == [NONE_LINE]


def test_blanks_keep_the_saved_cloud_and_region() -> None:
    _save_cloud("aws", "eu-west-1")

    result = _setup(f"{BEFORE_CLOUD}\n\n")

    assert _saved() == ("aws", "eu-west-1")
    assert (
        f"{QUESTION} (aws / gcp / azure, or none to compare AWS and GCP; blank = keep aws)"
        in result.output
    )
    assert "Region (blank = keep eu-west-1)" in result.output
    assert _cloud_summary(result.output)[0] == (
        "cloud: aws eu-west-1, so a self-hosted model is priced only there"
    )


def test_none_clears_a_saved_cloud_back_to_the_comparison() -> None:
    _save_cloud("gcp", "europe-west4")

    result = _setup(f"{BEFORE_CLOUD}none\n")

    assert _saved() == (None, None)
    assert "Region" not in result.output
    assert _cloud_summary(result.output) == [NONE_LINE]


def test_changing_the_cloud_drops_the_region_saved_for_the_old_one() -> None:
    _save_cloud("aws", "eu-west-1")

    result = _setup(f"{BEFORE_CLOUD}gcp\n\n")

    assert _saved() == ("gcp", "us-central1")
    assert "Region (blank = us-central1)" in result.output
    assert "eu-west-1" not in result.output.split(QUESTION)[-1]


def test_a_cloud_that_is_not_one_is_asked_again() -> None:
    result = _setup(f"{BEFORE_CLOUD}ibm\nall\naws\n\n")

    assert _saved() == ("aws", "us-east-1")
    assert result.output.count(QUESTION) == 3
    said = " ".join(result.output.split())
    assert "ibm is not one of aws, gcp, azure, or none" in said
    assert "all is not one of aws, gcp, azure, or none" in said


def test_a_region_that_is_not_one_word_is_asked_again() -> None:
    result = _setup(f"{BEFORE_CLOUD}gcp\nus central1\neurope_west4\n-x\neurope-west4\n")

    assert _saved() == ("gcp", "europe-west4")
    assert result.output.count("Region (blank = us-central1)") == 4
    said = " ".join(result.output.split())
    assert (
        "us central1 is not a region: one word of lowercase letters, digits and dashes, "
        "such as us-central1"
    ) in said
    assert "europe_west4 is not a region" in said
    assert "-x is not a region" in said


@pytest.mark.parametrize(
    ("answers", "asked"),
    [
        pytest.param("ollama\n\nlocal\nn\nany\n", False, id="ending-at-the-gcp-question"),
        pytest.param(BEFORE_CLOUD, True, id="ending-at-the-cloud-question"),
        pytest.param(f"{BEFORE_CLOUD}gcp\n", True, id="ending-at-the-region-question"),
    ],
)
def test_piped_answers_that_run_out_keep_the_saved_cloud_and_region(
    answers: str, asked: bool
) -> None:
    _save_cloud("azure", "westeurope")

    result = _setup(answers)

    assert _saved() == ("azure", "westeurope")
    assert (QUESTION in result.output) is asked
    assert _cloud_summary(result.output)[0] == (
        "cloud: azure westeurope, so a self-hosted model is priced only there"
    )


def test_a_saved_cloud_that_cannot_be_used_is_asked_as_if_none_were_saved() -> None:
    _save_cloud("oracle", "x y")

    result = _setup(f"{BEFORE_CLOUD}\n")

    assert f"{QUESTION} (aws / gcp / azure; blank = compare AWS and GCP)" in result.output
    assert _saved() == (None, None)


@pytest.mark.parametrize("at", [QUESTION, "Region"])
def test_ctrl_c_at_the_cloud_or_the_region_question_on_a_terminal_cancels_setup_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch, at: str
) -> None:
    from tests.unit.test_setup_gcp import _Terminal

    _save_cloud("azure", "westeurope")
    before = userconfig.config_path().read_bytes()
    monkeypatch.setattr(sys, "stdin", _Terminal())
    answers = ["ollama", "", "local", "any", "", "gcp"]
    asked: list[str] = []

    def prompt(text: str, default: Any = None, **kwargs: Any) -> str:
        asked.append(text)
        if text.startswith(at):
            raise typer.Abort()
        return answers.pop(0)

    monkeypatch.setattr(typer, "prompt", prompt)
    monkeypatch.setattr(typer, "confirm", lambda text, default=False: False)

    with pytest.raises(typer.Abort):
        cli_module.setup()

    assert asked[-1].startswith(at)
    assert userconfig.config_path().read_bytes() == before


# ─── prices refresh, prices show, iterate config ─────────────────────────


@pytest.fixture
def refreshed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, str | None]]:
    seen: list[tuple[str | None, str | None]] = []
    monkeypatch.setattr(
        prices,
        "refresh",
        lambda cloud, region, *, log, region_saved=False: seen.append((cloud, region)),
    )
    return seen


def test_a_refresh_with_a_saved_cloud_reads_only_it_at_its_region_and_says_so(
    refreshed: list[tuple[str | None, str | None]],
) -> None:
    _save_cloud("aws", "eu-west-1")

    result = runner.invoke(app, ["prices", "refresh"])

    assert result.exit_code == 0, result.output
    assert refreshed == [("aws", "eu-west-1")]
    assert result.output.splitlines()[0] == (
        "your cloud: aws eu-west-1 (saved by iterate setup), so only it is refreshed; "
        "--cloud all refreshes every cloud"
    )


@pytest.mark.parametrize(
    ("saved", "flags", "expected"),
    [
        pytest.param(None, [], (None, None), id="none-saved"),
        pytest.param(("aws", "eu-west-1"), ["--cloud", "all"], (None, None), id="all"),
        pytest.param(("aws", "eu-west-1"), ["--region", "eu-west-2"], ("aws", "eu-west-2")),
        pytest.param(("aws", "eu-west-1"), ["--cloud", "gcp"], ("gcp", None), id="another"),
        pytest.param(("aws", "eu-west-1"), ["--cloud", "aws"], ("aws", "eu-west-1"), id="same"),
    ],
)
def test_a_refresh_reads_the_flags_over_the_saved_cloud(
    refreshed: list[tuple[str | None, str | None]],
    saved: tuple[str, str] | None,
    flags: list[str],
    expected: tuple[str | None, str | None],
) -> None:
    if saved is not None:
        _save_cloud(*saved)

    result = runner.invoke(app, ["prices", "refresh", *flags])

    assert result.exit_code == 0, result.output
    assert refreshed == [expected]
    assert ("your cloud" in result.output) is (saved is not None and "--cloud" not in flags)


def test_a_refresh_refuses_a_region_with_cloud_all(
    refreshed: list[tuple[str | None, str | None]],
) -> None:
    result = runner.invoke(app, ["prices", "refresh", "--cloud", "all", "--region", "eastus"])

    assert result.exit_code != 0
    assert "--region needs one cloud" in _plain(result.output)
    assert refreshed == []


def test_a_first_refresh_reads_the_cloud_its_wizard_saved(
    monkeypatch: pytest.MonkeyPatch, refreshed: list[tuple[str | None, str | None]]
) -> None:
    monkeypatch.setattr(
        cli_module, "_offer_setup_on_a_first_run", lambda: _save_cloud("gcp", "europe-west4")
    )

    result = runner.invoke(app, ["prices", "refresh"])

    assert result.exit_code == 0, result.output
    assert refreshed == [("gcp", "europe-west4")]


def test_prices_show_names_the_saved_cloud_or_says_none_is_saved() -> None:
    none = runner.invoke(app, ["prices", "show"]).output.splitlines()
    _save_cloud("aws")
    saved = runner.invoke(app, ["prices", "show"]).output.splitlines()

    assert none[0] == "your cloud: none saved; runs compare AWS and GCP"
    assert saved[0] == "your cloud: aws us-east-1 (saved by iterate setup)"
    assert none[1:] == saved[1:] == prices.describe()


def test_prices_show_says_when_the_saved_cloud_cannot_be_used() -> None:
    _save_cloud("oracle")

    result = runner.invoke(app, ["prices", "show"])

    assert result.exit_code == 0, result.output
    assert result.output.startswith("your cloud: the saved one cannot be used: ")
    assert "aws us-east-1: shipped rows" in result.output


def test_config_shows_the_saved_cloud_and_region_or_none() -> None:
    userconfig.save_user_config({"backend": "ollama"})
    none = runner.invoke(app, ["config"]).output
    _save_cloud("gcp", "europe-west4")
    saved = runner.invoke(app, ["config"]).output
    _save_cloud("oracle")
    broken = runner.invoke(app, ["config"]).output

    block = none.split("machine prices")[1]
    assert "cloud:       none saved, so runs compare AWS and GCP" in block
    assert (
        "cloud:       gcp europe-west4, so a self-hosted model is priced only there"
        in saved.split("machine prices")[1]
    )
    assert "cloud:       cannot be used: " in broken.split("machine prices")[1]


def _broken_file(text: str) -> None:
    path = userconfig.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param([], (None, None), id="no-flag"),
        pytest.param(["--cloud", "aws"], ("aws", None), id="aws"),
        pytest.param(
            ["--cloud", "gcp", "--region", "europe-west4"], ("gcp", "europe-west4"), id="gcp-region"
        ),
    ],
)
@pytest.mark.parametrize(
    ("text", "says"),
    [
        pytest.param('backend = "ollama"\nmodel = \n', "is not valid TOML", id="bad-toml"),
        pytest.param(
            'backend = "ollama"\ncloud = "oracle"\n', "cloud has to be one of", id="oracle"
        ),
    ],
)
def test_a_refresh_with_a_saved_file_it_cannot_use_goes_on_from_its_flags_as_main_did(
    refreshed: list[tuple[str | None, str | None]],
    text: str,
    says: str,
    flags: list[str],
    expected: tuple[str | None, str | None],
) -> None:
    _broken_file(text)

    result = runner.invoke(app, ["prices", "refresh", *flags])

    assert result.exit_code == 0, result.output
    assert refreshed == [expected]
    first = result.output.splitlines()[0]
    assert first.startswith(
        "your cloud: the saved one cannot be used, so this refresh goes as if none were "
        f"saved: {userconfig.config_path()}"
    )
    assert says in first
    assert result.output.count("cannot be used") == 1


def test_a_refresh_with_a_saved_cloud_it_cannot_use_still_needs_a_cloud_for_region(
    refreshed: list[tuple[str | None, str | None]],
) -> None:
    _save_cloud("oracle")

    result = runner.invoke(app, ["prices", "refresh", "--region", "eu-west-1"])

    assert result.exit_code != 0
    assert "your cloud: the saved one cannot be used" in result.output
    assert "--region needs --cloud, or a cloud saved by" in _plain(result.output)
    assert refreshed == []


def test_a_refresh_with_cloud_all_reads_no_saved_cloud_and_says_nothing_of_one(
    refreshed: list[tuple[str | None, str | None]],
) -> None:
    _save_cloud("oracle")

    result = runner.invoke(app, ["prices", "refresh", "--cloud", "all"])

    assert result.exit_code == 0, result.output
    assert refreshed == [(None, None)]
    assert "your cloud" not in result.output


def test_a_refresh_names_a_region_from_the_flag_apart_from_the_saved_cloud(
    refreshed: list[tuple[str | None, str | None]],
) -> None:
    _save_cloud("aws", "us-east-1")

    result = runner.invoke(app, ["prices", "refresh", "--region", "eu-west-1"])

    assert result.exit_code == 0, result.output
    assert refreshed == [("aws", "eu-west-1")]
    assert result.output.splitlines()[0] == (
        "your cloud: aws (saved by iterate setup), at eu-west-1 from --region, so only it is "
        "refreshed; --cloud all refreshes every cloud"
    )


GCP_SHIPPED = (
    "gcp: shipped rows stand (4 machines, 2026-09-25), since no key is set; to read GCP "
    "live, save a free Google key with `iterate setup` or set GCP_PRICING_API_KEY"
)


@pytest.mark.parametrize(
    ("region", "flags", "note"),
    [
        pytest.param("us-central1", [], "", id="default-saved"),
        pytest.param("us-central1", ["--cloud", "gcp"], "", id="default-saved-cloud-named"),
        pytest.param(
            "europe-west4",
            [],
            " (iterate setup saved europe-west4; the shipped rows are us-central1)",
            id="another-saved",
        ),
        pytest.param(
            "europe-west4",
            ["--cloud", "gcp"],
            " (iterate setup saved europe-west4; the shipped rows are us-central1)",
            id="another-saved-cloud-named",
        ),
        pytest.param(
            "us-central1",
            ["--region", "europe-west4"],
            " (--region europe-west4 does not apply; the shipped rows are us-central1)",
            id="flag",
        ),
    ],
)
def test_a_gcp_refresh_with_no_key_names_the_region_by_where_it_came_from(
    monkeypatch: pytest.MonkeyPatch, region: str, flags: list[str], note: str
) -> None:
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    monkeypatch.setattr(prices, "refresh_gcp", lambda *a, **kw: pytest.fail("GCP read with no key"))
    _save_cloud("gcp", region)

    result = runner.invoke(app, ["prices", "refresh", *flags])

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == GCP_SHIPPED + note
