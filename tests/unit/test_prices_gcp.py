"""GCP prices: the SKU reduction on replies recorded from Google's catalog on 2026-12-12,
the walk page by page, the key kept out of everything but a header, and the shipped rows
standing with no key. No network: the catalog is a stub client serving the fixtures."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from typer.testing import CliRunner

from iterate import userconfig
from iterate.cli import app
from iterate.core import prices

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent.parent / "fixtures" / "gcp"
MARKER = "LEAKCHECK-q8Zr2v"
KEY = f"AIzaSy-{MARKER}-never-shown-77"
REFUSED_400 = {
    "error": {
        "code": 400,
        "message": f"API key not valid. Please pass a valid API key. {KEY}",
        "status": "INVALID_ARGUMENT",
        "details": [{"reason": "API_KEY_INVALID", "domain": "googleapis.com"}],
    }
}
REFUSED_403 = {
    "error": {
        "code": 403,
        "message": f"Cloud Billing API has not been used in project 123 before. {KEY}",
        "status": "PERMISSION_DENIED",
        "details": [{"reason": "SERVICE_DISABLED"}],
    }
}
REFUSED_401 = {
    "error": {
        "code": 401,
        "message": f"Request is missing required authentication credential. {KEY}",
        "status": "UNAUTHENTICATED",
    }
}
EXPIRED_400 = {
    "error": {
        "code": 400,
        "message": f"API key expired. Please renew the API key. {KEY}",
        "status": "INVALID_ARGUMENT",
        "details": [{"reason": "API_KEY_EXPIRED", "domain": "googleapis.com"}],
    }
}
OTHER_KEY_400 = {
    "error": {
        "code": 400,
        "message": f"Request names a key Google will not take here. {KEY}",
        "status": "INVALID_ARGUMENT",
        "details": [{"reason": "API_KEY_SOMETHING_NEW", "domain": "googleapis.com"}],
    }
}
runner = CliRunner()


@pytest.fixture(autouse=True)
def _own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _pages() -> list[dict[str, Any]]:
    return [json.loads((FIXTURES / f"skus-page-{n}.json").read_text()) for n in (1, 2, 3)]


def _skus() -> list[dict[str, Any]]:
    return [sku for page in _pages() for sku in page["skus"]]


def _without(*descriptions: str) -> list[dict[str, Any]]:
    return [sku for sku in _skus() if sku["description"] not in descriptions]


def _built(region: str = "us-central1", skus: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    hosts = prices.reduce_gcp(skus or _skus(), region=region, read_on="2026-12-12")
    return {h.name: h for h in hosts}


def _catalog(
    seen: list[httpx.Request] | None = None,
    answer: Callable[[httpx.Request], httpx.Response | None] | None = None,
) -> httpx.Client:
    """Google's catalog as recorded: page 1 with no token, each next page by its token."""
    pages = _pages()
    by_token = {"": pages[0]} | {
        pages[n]["nextPageToken"]: pages[n + 1] for n in range(len(pages) - 1)
    }

    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if answer is not None and (special := answer(request)) is not None:
            return special
        return httpx.Response(200, json=by_token[request.url.params.get("pageToken", "")])

    return httpx.Client(transport=httpx.MockTransport(handle))


def _near(expected: float) -> Any:
    """Within the six places a built price is rounded to."""
    return pytest.approx(expected, abs=1e-6)


# ─── the reduction, on the recorded replies ──────────────────────────────


def test_the_five_shipped_rows_are_what_a_refresh_builds_in_us_central1() -> None:
    built = _built()
    shipped = [h for h in prices.shipped().hosts if h.cloud == "gcp"]

    assert len(shipped) == 5
    for row in shipped:
        live = built[row.name]
        assert live.usd_per_hour == row.usd_per_hour, row.name
        assert live.source == row.source
        assert live.note is not None
        assert row.note is not None
        assert row.note.startswith(live.note), row.name
        assert (live.kind, live.vcpu, live.memory_gb, live.vram_gb) == (
            row.kind,
            row.vcpu,
            row.memory_gb,
            row.vram_gb,
        )
        assert live.resnet50_224_ms == row.resnet50_224_ms


def test_the_rebuild_is_the_sum_the_spec_measured() -> None:
    built = _built()

    assert built["e2-small"].usd_per_hour == _near(0.5 * 0.02181159 + 2 * 0.00292353)
    assert built["n2-standard-2"].usd_per_hour == _near(2 * 0.031611 + 8 * 0.004237)
    assert built["n1-standard-4 + T4"].usd_per_hour == _near(4 * 0.031611 + 15 * 0.004237 + 0.35)
    assert built["g2-standard-4"].usd_per_hour == _near(
        4 * 0.024988212 + 16 * 0.002927448 + 0.560040239
    )


def test_a2_highgpu_1g_is_about_three_dollars_sixty_seven() -> None:
    a2 = _built()["a2-highgpu-1g"]

    assert a2.usd_per_hour == _near(12 * 0.031611 + 85 * 0.004237 + 2.933908)
    assert f"{a2.usd_per_hour:.2f}" == "3.67"
    assert (a2.kind, a2.vcpu, a2.memory_gb, a2.vram_gb) == ("gpu", 12, 85, 40)


@pytest.mark.parametrize(
    ("name", "billed", "memory"), [("e2-micro", 0.25, 1), ("e2-small", 0.5, 2), ("e2-medium", 1, 4)]
)
def test_a_shared_core_e2_box_shows_two_vcpus_and_bills_a_part(
    name: str, billed: float, memory: float
) -> None:
    box = _built()[name]

    assert box.vcpu == 2
    assert box.memory_gb == memory
    assert box.usd_per_hour == _near(billed * 0.02181159 + memory * 0.00292353)
    assert f"2 vCPUs shown, {billed:g} billed" in (box.note or "")


def test_europe_west4_is_priced_from_the_netherlands_rates() -> None:
    built = _built("europe-west4")

    assert len(built) == len(prices.gcp_shapes())
    assert built["e2-small"].usd_per_hour == _near(0.5 * 0.02401338 + 2 * 0.00321816)
    assert built["g2-standard-4"].usd_per_hour == _near(
        4 * 0.02626386 + 16 * 0.003076895 + 0.588630286
    )
    assert {h.region for h in built.values()} == {"europe-west4"}
    assert all((h.note or "").startswith("europe-west4, on-demand") for h in built.values())


def test_every_family_in_the_shapes_table_gets_rows_in_us_central1() -> None:
    shapes = prices.gcp_shapes()
    built = _built()

    assert len(shapes) == 130
    assert set(built) == {s.name for s in shapes}
    assert {s.family for s in shapes} == {"e2", "n1", "n2", "n2d", "n4", "g2", "a2"}
    for shape in shapes:
        row = built[shape.name]
        assert row.cloud == "gcp"
        assert row.source == prices.GCP_SKUS_URL
        assert row.read_on == "2026-12-12"
        assert (row.usd_per_hour or 0) > 0
        assert (row.kind == "gpu") == bool(shape.gpu)


def test_the_shapes_table_names_its_source_and_date_and_holds_together() -> None:
    text = Path(prices.__file__).with_name(prices.GCP_SHAPES_FILE).read_text(encoding="utf-8")
    shapes = prices.gcp_shapes()

    assert "https://docs.cloud.google.com/compute/docs/general-purpose-machines" in text
    assert "https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines" in text
    assert "read 2026-12-12" in text
    assert len({s.name for s in shapes}) == len(shapes)
    assert all(0 < s.billed_vcpu <= s.vcpu for s in shapes)
    assert {(s.gpu, s.vram_gb) for s in shapes if s.gpu} == {("T4", 16), ("L4", 24), ("A100", 40)}
    assert [s.name for s in shapes if s.gpu == "L4"] == [
        f"g2-standard-{n}" for n in (4, 8, 12, 16, 32)
    ]


@pytest.mark.parametrize("family", ["n1", "n2", "n2d"])
def test_a_family_with_sustained_use_says_it_is_not_applied(family: str) -> None:
    rows = [h for h in _built().values() if h.name.startswith(f"{family}-")]
    off = {"n1": 30, "n2": 20, "n2d": 20}[family]

    assert rows
    for row in rows:
        assert f"up to {off}% off by sustained use, not applied" in (row.note or "")


def test_a_family_without_sustained_use_says_nothing_of_it() -> None:
    rows = [h for h in _built().values() if h.name.split("-")[0] in {"e2", "n4", "g2", "a2"}]

    assert rows
    assert not any("sustained use" in (row.note or "") for row in rows)


def _other_regions() -> list[dict[str, Any]]:
    page = json.loads((FIXTURES / "skus-us-west2-africa-south1.json").read_text())
    return list(page["skus"])


@pytest.mark.parametrize(
    ("region", "gpu_boxes", "not_offered"),
    [
        ("us-west2", {"n1-standard-4 + T4"}, ["L4", "A100"]),
        ("africa-south1", set(), ["T4", "L4", "A100"]),
    ],
)
def test_a_gpu_box_is_built_only_where_google_offers_its_gpu(
    region: str, gpu_boxes: set[str], not_offered: list[str]
) -> None:
    """The catalog prices the T4, L4 and A100 in both regions; Google offers only the
    T4 in us-west2 and none of the three in africa-south1."""
    logged: list[str] = []

    hosts = prices.reduce_gcp(_other_regions(), region=region, read_on="d", log=logged.append)

    assert {h.name for h in hosts if h.kind == "gpu"} == gpu_boxes
    assert len(hosts) == len(prices.gcp_shapes()) - 7 + len(gpu_boxes)
    assert logged == [
        f"gcp {region}: the {gpu} boxes dropped, Google offers no {gpu} in this region"
        for gpu in not_offered
    ]


def test_the_gpu_regions_table_names_its_source_and_offers_all_three_where_tested() -> None:
    text = Path(prices.__file__).with_name(prices.GCP_GPU_REGIONS_FILE).read_text(encoding="utf-8")
    offered = prices.gcp_gpu_regions()

    assert "https://docs.cloud.google.com/compute/docs/gpus/gpu-regions-zones" in text
    assert "read 2026-12-12" in text
    assert set(offered) == {s.gpu for s in prices.gcp_shapes() if s.gpu}
    assert {gpu: len(regions) for gpu, regions in offered.items()} == {
        "T4": 23,
        "L4": 18,
        "A100": 10,
    }
    for region in ("us-central1", "europe-west4"):
        assert all(region in regions for regions in offered.values())


# ─── what the reduction leaves out ───────────────────────────────────────


def test_look_alikes_alone_build_no_machine() -> None:
    plain = {
        f"{head} running in {place}"
        for head in prices.GCP_SKU_HEADS
        for place in ("Americas", "Netherlands")
    }
    lookalikes = [sku for sku in _skus() if sku["description"] not in plain]
    logged: list[str] = []

    assert len(lookalikes) >= 20
    for region in ("us-central1", "europe-west4"):
        hosts = prices.reduce_gcp(lookalikes, region=region, read_on="d", log=logged.append)
        assert hosts == []


@pytest.mark.parametrize(
    ("plain", "family"),
    [
        ("Nvidia Tesla A100 GPU running in Americas", "a2-"),
        ("Nvidia Tesla T4 GPU running in Americas", "n1-standard-4 + T4"),
        ("Nvidia L4 GPU running in Americas", "g2-"),
        ("N2 Instance Core running in Americas", "n2-"),
        ("N2D AMD Instance Ram running in Americas", "n2d-"),
        ("N4 Instance Ram running in Americas", "n4-"),
        ("E2 Instance Core running in Americas", "e2-"),
        ("N1 Predefined Instance Core running in Americas", "n1-"),
        ("G2 Instance Core running in Americas", "g2-"),
        ("A2 Instance Ram running in Americas", "a2-"),
    ],
)
def test_with_the_plain_sku_gone_no_look_alike_stands_in(plain: str, family: str) -> None:
    """The fixture keeps DWS, Spot, commitment, sole-tenant, reserved and custom SKUs of
    these, some on demand and cheaper. None may take the plain rate's place."""
    built = _built(skus=_without(plain))

    assert built
    assert not any(name.startswith(family) for name in built)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (("category", "usageType"), "Commit1Yr"),
        (("category", "resourceFamily"), "License"),
        (
            ("pricingInfo", 0, "pricingExpression", "tieredRates", 0, "unitPrice", "currencyCode"),
            "EUR",
        ),
    ],
)
def test_a_plain_name_on_a_rate_that_is_not_on_demand_usd_compute_is_not_read(
    field: tuple[Any, ...], value: str
) -> None:
    skus = copy.deepcopy(_skus())
    sku: Any = next(s for s in skus if s["description"] == "N4 Instance Core running in Americas")
    for step in field[:-1]:
        sku = sku[step]
    sku[field[-1]] = value

    assert not any(name.startswith("n4-") for name in _built(skus=skus))


def test_a_sku_of_another_region_is_not_read() -> None:
    virginia = next(
        s for s in _skus() if s["description"] == "E2 Instance Core running in Virginia"
    )
    built = _built(skus=[*_without("E2 Instance Core running in Americas"), virginia])

    assert not any(name.startswith("e2-") for name in built)


def test_a_family_missing_in_a_region_is_dropped_and_named() -> None:
    logged: list[str] = []
    hosts = prices.reduce_gcp(
        _without("N4 Instance Ram running in Netherlands"),
        region="europe-west4",
        read_on="d",
        log=logged.append,
    )

    names = {h.name for h in hosts}
    assert not any(name.startswith("n4-") for name in names)
    assert len(names) == len(prices.gcp_shapes()) - 24
    assert logged == ["gcp europe-west4: n4 dropped, no on-demand RAM rate in this region"]


def test_a_gpu_missing_in_a_region_drops_its_boxes_and_names_it() -> None:
    logged: list[str] = []
    hosts = prices.reduce_gcp(
        _without("Nvidia L4 GPU running in Americas"),
        region="us-central1",
        read_on="d",
        log=logged.append,
    )

    assert not any(h.name.startswith("g2-") for h in hosts)
    assert any(h.name == "n1-standard-4 + T4" for h in hosts)
    assert logged == ["gcp us-central1: the L4 boxes dropped, no on-demand L4 rate in this region"]


def _with_tiers(description: str, *tiers: tuple[float, int]) -> list[dict[str, Any]]:
    skus = copy.deepcopy(_skus())
    sku = next(s for s in skus if s["description"] == description)
    sku["pricingInfo"][0]["pricingExpression"]["tieredRates"] = [
        {"startUsageAmount": start, "unitPrice": {"currencyCode": "USD", "units": "0", "nanos": n}}
        for start, n in tiers
    ]
    return skus


def test_a_sku_with_tiers_is_priced_at_the_tier_from_zero() -> None:
    skus = _with_tiers("E2 Instance Core running in Americas", (100, 10_000_000), (0, 30_000_000))

    assert _built(skus=skus)["e2-standard-2"].usd_per_hour == _near(2 * 0.03 + 8 * 0.00292353)


def test_a_free_first_tier_with_others_skips_the_sku_and_says_so() -> None:
    logged: list[str] = []
    skus = _with_tiers("E2 Instance Core running in Americas", (0, 0), (1, 30_000_000))

    hosts = prices.reduce_gcp(skus, region="us-central1", read_on="d", log=logged.append)

    assert not any(h.name.startswith("e2-") for h in hosts)
    assert logged == [
        "gcp us-central1: E2 Instance Core running in Americas skipped, its first tier is not "
        "a paid USD rate",
        "gcp us-central1: e2 dropped, no on-demand core rate in this region",
    ]


def test_a_sku_in_another_unit_is_skipped_and_said() -> None:
    skus = copy.deepcopy(_skus())
    ram = next(s for s in skus if s["description"] == "N2 Instance Ram running in Americas")
    ram["pricingInfo"][0]["pricingExpression"]["usageUnit"] = "GiBy.mo"
    logged: list[str] = []

    hosts = prices.reduce_gcp(skus, region="us-central1", read_on="d", log=logged.append)

    assert not any(h.name.startswith("n2-") for h in hosts)
    assert logged[0] == (
        "gcp us-central1: N2 Instance Ram running in Americas skipped, priced per GiBy.mo, "
        "not per GiBy.h"
    )


def test_two_skus_giving_one_rate_keep_the_higher() -> None:
    skus = copy.deepcopy(_skus())
    core = next(s for s in skus if s["description"] == "N2 Instance Core running in Americas")
    dearer = copy.deepcopy(core)
    dearer["description"] = "N2 Instance Core running in Iowa"
    dearer["serviceRegions"] = ["us-central1"]
    dearer["pricingInfo"][0]["pricingExpression"]["tieredRates"][0]["unitPrice"]["nanos"] = (
        40_000_000
    )

    for order in ([*skus, dearer], [dearer, *skus]):
        assert _built(skus=order)["n2-standard-2"].usd_per_hour == _near(2 * 0.04 + 8 * 0.004237)


# ─── the walk: page by page, the key in a header only ────────────────────


def test_refresh_walks_every_page_by_its_token_and_reduces_each_as_it_comes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    seen: list[httpx.Request] = []
    real_rate = prices._gcp_rate

    def counted(sku: Any, region: str, log: Any) -> Any:
        events.append("sku")
        return real_rate(sku, region, log)

    def asked(request: httpx.Request) -> None:
        events.append(f"get {request.url.params.get('pageToken', '')}")

    monkeypatch.setattr(prices, "_gcp_rate", counted)
    logged: list[str] = []

    path = prices.refresh_gcp(key=KEY, client=_catalog(seen, asked), log=logged.append)

    tokens = [r.url.params.get("pageToken", "") for r in seen]
    assert tokens == ["", "MjA=", "NDA="]
    for request in seen:
        assert request.url.params["pageSize"] == "5000"
        assert request.url.params["currencyCode"] == "USD"
        assert request.headers["x-goog-api-key"] == KEY
        assert str(request.url).startswith(prices.GCP_SKUS_URL + "?")
    gets = [i for i, e in enumerate(events) if e.startswith("get")]
    assert events[gets[0] + 1 : gets[1]] == ["sku"] * 20
    assert events[gets[1] + 1 : gets[2]] == ["sku"] * 20
    assert [line for line in logged if line.startswith("gcp: page")] == [
        "gcp: page 1 (20 SKUs)",
        "gcp: page 2 (20 SKUs)",
        "gcp: page 3 (20 SKUs)",
    ]
    assert logged[-1] == (
        f"gcp us-central1: 130 machines from Google's Cloud Billing catalog, refreshed "
        f"{prices.today()}"
    )
    assert path == prices.cache_path("gcp", "us-central1")


def test_the_cache_is_read_by_load_and_shown_like_aws_and_azure() -> None:
    prices.refresh_gcp("europe-west4", key=KEY, client=_catalog())

    table = prices.load(("gcp",), "europe-west4")
    lines = prices.describe()

    assert len(table.hosts) == 130
    assert table.sources["gcp"].kind == "refreshed"
    assert table.provenance(("gcp",)) == f"gcp refreshed {prices.today()} (europe-west4)"
    assert (
        f"gcp europe-west4: 130 machines, refreshed {prices.today()} from {prices.GCP_SKUS_URL}"
        in lines
    )
    assert prices.load(("gcp",)).sources["gcp"].kind == "shipped"


def test_a_page_with_no_token_after_it_ends_the_walk() -> None:
    seen: list[httpx.Request] = []
    last = _pages()[0] | {"nextPageToken": ""}

    def one_page(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=last)

    prices.refresh_gcp(key=KEY, client=_catalog(seen, one_page))

    assert len(seen) == 1


def test_an_empty_page_before_the_end_is_walked_past() -> None:
    """Google may send a page with no SKUs before the end, and its JSON then has no
    `skus` at all; only an empty token ends the walk."""
    pages = _pages()
    seen: list[httpx.Request] = []

    def with_an_empty_page(request: httpx.Request) -> httpx.Response | None:
        token = request.url.params.get("pageToken", "")
        if token == "":
            return httpx.Response(200, json=pages[0] | {"nextPageToken": "EMPTY"})
        if token == "EMPTY":
            return httpx.Response(200, json={"nextPageToken": pages[0]["nextPageToken"]})
        return None

    logged: list[str] = []

    prices.refresh_gcp(key=KEY, client=_catalog(seen, with_an_empty_page), log=logged.append)

    assert [r.url.params.get("pageToken", "") for r in seen] == ["", "EMPTY", "MjA=", "NDA="]
    assert [line for line in logged if line.startswith("gcp: page")] == [
        "gcp: page 1 (20 SKUs)",
        "gcp: page 2 (0 SKUs)",
        "gcp: page 3 (20 SKUs)",
        "gcp: page 4 (20 SKUs)",
    ]
    cached = prices.read_cache("gcp", "us-central1")
    assert cached is not None
    assert len(cached.hosts) == 130


@pytest.mark.parametrize("page", [[], {"skus": {"one": 1}}, {"skus": "none"}])
def test_a_page_that_is_not_a_page_of_skus_stops_the_walk(page: Any) -> None:
    before = _old_cache()

    with pytest.raises(ValueError, match="page 1 of Google's catalog holds no list of SKUs"):
        prices.refresh_gcp(
            key=KEY, client=_catalog(answer=lambda r: httpx.Response(200, json=page))
        )

    assert prices.cache_path("gcp", "us-central1").read_text() == before


def test_a_region_that_prices_nothing_leaves_the_old_cache_and_writes_none() -> None:
    hosts = [h for h in prices.shipped().hosts if h.cloud == "gcp"]
    prices.write_cache("gcp", "nowhere-1", hosts, "old")
    before = prices.cache_path("gcp", "nowhere-1").read_bytes()

    for region in ("nowhere-1", "nowhere-2"):
        with pytest.raises(ValueError, match=f"gcp {region}: the catalog priced no machine"):
            prices.refresh_gcp(region, key=KEY, client=_catalog())

    assert prices.cache_path("gcp", "nowhere-1").read_bytes() == before
    assert not prices.cache_path("gcp", "nowhere-2").exists()


def test_a_walk_that_never_ends_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prices, "MAX_GCP_PAGES", 3)
    looping = _pages()[0] | {"nextPageToken": "again"}
    seen: list[httpx.Request] = []

    with pytest.raises(ValueError, match="more than 3 pages"):
        prices.refresh_gcp(
            key=KEY, client=_catalog(seen, lambda r: httpx.Response(200, json=looping))
        )

    assert len(seen) == 3
    assert not prices.cache_path("gcp", "us-central1").exists()


def test_a_redirect_is_never_followed_with_the_key() -> None:
    seen: list[httpx.Request] = []

    def moved(request: httpx.Request) -> httpx.Response | None:
        if request.url.host == "cloudbilling.googleapis.com":
            return httpx.Response(302, headers={"location": "https://elsewhere.test/skus"})
        return None

    client = _catalog(seen, moved)
    client.follow_redirects = True

    with pytest.raises(ValueError, match="answered HTTP 302"):
        prices.refresh_gcp(key=KEY, client=client)

    assert [r.url.host for r in seen] == ["cloudbilling.googleapis.com"]


# ─── refused keys and no network ─────────────────────────────────────────


def _old_cache() -> str:
    prices.write_cache("gcp", "us-central1", [], "old")
    return prices.cache_path("gcp", "us-central1").read_text()


@pytest.mark.parametrize(
    ("status", "body", "says"),
    [
        (400, REFUSED_400, "Google refused the key (HTTP 400): it is not a valid API key"),
        (401, REFUSED_401, "Google refused the key (HTTP 401): it is not a valid API key"),
        (
            403,
            REFUSED_403,
            "Google refused the key (HTTP 403): the Cloud Billing API must be enabled on the "
            "key's project, and the key restricted to that API",
        ),
        (
            400,
            EXPIRED_400,
            "Google refused the key (HTTP 400): it has expired; renew it or make a new one",
        ),
        (400, OTHER_KEY_400, "Google refused the key (HTTP 400)"),
    ],
    ids=["invalid", "unauthenticated", "api-not-enabled", "expired", "another-key-reason"],
)
def test_a_refused_key_says_so_plainly_and_the_cache_stands(
    status: int, body: dict[str, Any], says: str
) -> None:
    before = _old_cache()
    client = _catalog(answer=lambda r: httpx.Response(status, json=body))

    with pytest.raises(prices.GcpKeyRefusedError) as refused:
        prices.refresh_gcp(key=KEY, client=client)

    assert str(refused.value) == says
    assert MARKER not in str(refused.value)
    assert body["error"]["message"][:20] not in str(refused.value)
    assert prices.cache_path("gcp", "us-central1").read_text() == before


def test_a_bad_request_that_is_not_about_the_key_is_not_called_a_refusal() -> None:
    client = _catalog(answer=lambda r: httpx.Response(400, json={"error": {"message": "bad"}}))

    with pytest.raises(ValueError, match="answered HTTP 400") as failed:
        prices.refresh_gcp(key=KEY, client=client)

    assert not isinstance(failed.value, prices.GcpKeyRefusedError)


def test_a_network_error_part_way_leaves_what_was_cached() -> None:
    before = _old_cache()

    def cut(request: httpx.Request) -> httpx.Response | None:
        if request.url.params.get("pageToken"):
            raise httpx.ConnectError("connection reset", request=request)
        return None

    with pytest.raises(httpx.ConnectError):
        prices.refresh_gcp(key=KEY, client=_catalog(answer=cut))

    assert prices.cache_path("gcp", "us-central1").read_text() == before


def _key_in_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(prices.GCP_KEY_ENV, KEY)


def test_refresh_says_a_refused_key_in_one_line_with_where_it_came_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _key_in_env(monkeypatch)
    before = _old_cache()
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    client = _catalog(answer=lambda r: httpx.Response(403, json=REFUSED_403))
    monkeypatch.setattr(prices, "_gcp_client", lambda timeout: client)
    logged: list[str] = []

    with pytest.raises(ValueError, match="gcp: GcpKeyRefusedError") as stopped:
        prices.refresh("gcp", None, log=logged.append)

    assert (
        "gcp: not refreshed (GcpKeyRefusedError: Google refused the key (HTTP 403): the Cloud "
        "Billing API must be enabled on the key's project, and the key restricted to that "
        "API (the key from GCP_PRICING_API_KEY)); what was cached stands"
    ) in logged
    assert MARKER not in str(stopped.value)
    assert prices.cache_path("gcp", "us-central1").read_text() == before


def test_refresh_with_no_network_keeps_the_cache_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _key_in_env(monkeypatch)
    before = _old_cache()
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nodename nor servname provided", request=request)

    monkeypatch.setattr(
        prices, "_gcp_client", lambda timeout: httpx.Client(transport=httpx.MockTransport(down))
    )
    logged: list[str] = []

    with pytest.raises(ValueError, match="gcp: ConnectError"):
        prices.refresh("gcp", None, log=logged.append)

    assert (
        "gcp: not refreshed (ConnectError: nodename nor servname provided); what was cached stands"
    ) in logged
    assert prices.cache_path("gcp", "us-central1").read_text() == before


def test_a_key_with_a_space_from_the_environment_is_not_sent_to_setup_to_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GCP_PRICING_API_KEY is read before the saved key, so saving one with setup would
    change nothing; the line names where the key came from instead."""
    monkeypatch.setenv(prices.GCP_KEY_ENV, "AIzaFAKE badpart")
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    logged: list[str] = []

    with pytest.raises(ValueError, match="gcp: GcpKeyRefusedError"):
        prices.refresh("gcp", None, log=logged.append)

    assert (
        "gcp: not refreshed (GcpKeyRefusedError: the key holds a space or a sign no API key "
        "has (the key from GCP_PRICING_API_KEY)); what was cached stands"
    ) in logged
    assert not any("iterate setup" in line for line in logged)


@pytest.mark.parametrize("key", ["AIza has space", "AIza\nInjected: 1", "AIzaé", ""])
def test_a_key_no_api_key_could_be_is_never_sent(key: str) -> None:
    seen: list[httpx.Request] = []

    with pytest.raises(ValueError, match="key"):
        prices.refresh_gcp(key=key, client=_catalog(seen))

    assert prices.check_gcp_key(key, client=_catalog(seen)).outcome == "refused"
    assert seen == []


# ─── the key: in a header, and nowhere else ──────────────────────────────


def test_the_key_never_shows_in_a_url_a_log_an_error_the_cache_or_any_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    seen: list[httpx.Request] = []
    said: list[str] = []
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)

    _key_in_env(monkeypatch)
    monkeypatch.setattr(prices, "_gcp_client", lambda timeout: _catalog(seen))
    prices.refresh("gcp", None, log=said.append)
    shown = runner.invoke(app, ["prices", "show"]).output
    config_env = runner.invoke(app, ["config"]).output
    for status, body in ((400, REFUSED_400), (403, REFUSED_403)):

        def refusing(timeout: Any = None, s: int = status, b: Any = body) -> httpx.Client:
            return _catalog(seen, lambda r: httpx.Response(s, json=b))

        monkeypatch.setattr(prices, "_gcp_client", refusing)
        with pytest.raises(ValueError, match="Google refused the key") as refused:
            prices.refresh("gcp", None, log=said.append)
        said.append(str(refused.value))
        said.append(prices.check_gcp_key(KEY, client=refusing()).reason)
        said.append(prices.check_gcp_key(KEY).reason)
    monkeypatch.setattr(prices, "_gcp_client", lambda timeout: _catalog(seen))
    refreshed = runner.invoke(
        app, ["prices", "refresh", "--cloud", "gcp", "--region", "europe-west4"]
    )
    monkeypatch.delenv(prices.GCP_KEY_ENV)
    userconfig.save_user_config({"backend": "ollama", userconfig.GCP_PRICING_KEY: KEY})
    config_saved = runner.invoke(app, ["config"]).output

    caches = [p.read_text() for p in prices.cache_root().glob("*.json")]
    everything = [
        *(str(r.url) for r in seen),
        *said,
        shown,
        config_env,
        config_saved,
        refreshed.output,
        *caches,
        caplog.text,
        *capsys.readouterr(),
    ]
    assert len(seen) == 3 + 3 * 2 + 3
    assert all(r.headers[prices.GCP_KEY_HEADER] == KEY for r in seen)
    assert len(caches) == 2
    assert "gcp key:     AI…77 from GCP_PRICING_API_KEY" in config_env
    assert "gcp key:     AI…77 from the saved config" in config_saved
    for text in everything:
        assert MARKER not in text
        assert KEY not in text


def test_the_saved_key_is_owner_only_and_kept_by_a_save_that_leaves_it_out() -> None:
    userconfig.save_user_config({"backend": "ollama", userconfig.GCP_PRICING_KEY: KEY})
    userconfig.save_user_config({"backend": "groq", "api_key": "gsk-other"})

    path = userconfig.config_path()
    assert userconfig.load_user_config()[userconfig.GCP_PRICING_KEY] == KEY
    assert path.stat().st_mode & 0o077 == 0
    assert "# live GCP machine prices" in path.read_text()


def test_a_save_over_a_file_that_cannot_be_read_keeps_no_key_and_does_not_fail() -> None:
    path = userconfig.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{userconfig.GCP_PRICING_KEY} = "{KEY}"\nnot toml [', encoding="utf-8")

    userconfig.save_user_config({"backend": "ollama"}, allowed=None, providers={})

    assert userconfig.GCP_PRICING_KEY not in userconfig.load_user_config()


def test_the_key_is_read_from_the_environment_first_then_the_saved_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert prices.gcp_key() == (None, "")
    userconfig.save_user_config({"backend": "ollama", userconfig.GCP_PRICING_KEY: "  saved-k  "})
    assert prices.gcp_key() == ("saved-k", "the saved config")
    monkeypatch.setenv("GCP_PRICING_API_KEY", "env-k")
    assert prices.gcp_key() == ("env-k", "GCP_PRICING_API_KEY")
    monkeypatch.setenv("GCP_PRICING_API_KEY", "   ")
    assert prices.gcp_key() == ("saved-k", "the saved config")


def test_the_key_is_read_from_a_projects_env_file_and_never_from_google_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.config import Settings

    monkeypatch.setenv("GOOGLE_API_KEY", "gemini-key")
    dotenv = tmp_path / ".env"
    dotenv.write_text("GOOGLE_API_KEY=gemini-in-file\n", encoding="utf-8")
    assert prices.gcp_key(Settings(_env_file=dotenv)) == (None, "")

    dotenv.write_text("GCP_PRICING_API_KEY=from-dotenv\n", encoding="utf-8")
    assert prices.gcp_key(Settings(_env_file=dotenv)) == (
        "from-dotenv",
        "GCP_PRICING_API_KEY",
    )


def test_a_config_that_cannot_be_read_gives_no_key() -> None:
    path = userconfig.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not toml [", encoding="utf-8")

    assert prices.gcp_key() == (None, "")


# ─── the free check setup makes ──────────────────────────────────────────


def test_the_check_is_one_call_for_one_sku_with_the_key_in_the_header() -> None:
    seen: list[httpx.Request] = []

    check = prices.check_gcp_key(KEY, client=_catalog(seen))

    assert check == prices.KeyCheck("ok")
    assert len(seen) == 1
    assert dict(seen[0].url.params) == {"pageSize": "1"}
    assert seen[0].headers["x-goog-api-key"] == KEY
    assert MARKER not in str(seen[0].url)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, REFUSED_400),
        (401, REFUSED_401),
        (403, REFUSED_403),
        (400, EXPIRED_400),
        (400, OTHER_KEY_400),
    ],
    ids=["invalid", "unauthenticated", "api-not-enabled", "expired", "another-key-reason"],
)
def test_the_check_says_why_google_refused_without_the_key_or_the_reply(
    status: int, body: dict[str, Any]
) -> None:
    check = prices.check_gcp_key(
        KEY, client=_catalog(answer=lambda r: httpx.Response(status, json=body))
    )

    assert check.outcome == "refused"
    assert check.reason.startswith(f"Google refused the key (HTTP {status})")
    assert MARKER not in check.reason
    assert body["error"]["message"][:20] not in check.reason


def test_the_check_calls_a_reply_not_about_the_key_unreachable() -> None:
    for status in (400, 404, 429):
        reply = _catalog(answer=lambda r, s=status: httpx.Response(s, json={"error": {"code": s}}))
        assert prices.check_gcp_key(KEY, client=reply) == prices.KeyCheck(
            "unreachable", f"Google's catalog answered HTTP {status}"
        )


def test_the_check_with_no_network_or_a_server_error_is_unreachable() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    offline = httpx.Client(transport=httpx.MockTransport(down))
    broken = _catalog(answer=lambda r: httpx.Response(503, text="unavailable"))

    assert prices.check_gcp_key(KEY, client=offline) == prices.KeyCheck(
        "unreachable", "no answer from Google's catalog (ConnectTimeout)"
    )
    assert prices.check_gcp_key(KEY, client=broken) == prices.KeyCheck(
        "unreachable", "Google's catalog answered HTTP 503"
    )


# ─── no key: the shipped rows stand ──────────────────────────────────────


def test_with_no_key_refresh_reads_nothing_and_says_how_to_make_gcp_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    monkeypatch.setattr(prices, "refresh_gcp", lambda *a, **kw: pytest.fail("GCP read with no key"))
    logged: list[str] = []

    prices.refresh("gcp", "europe-west4", log=logged.append)

    assert logged[-1] == (
        "gcp: shipped rows stand (5 machines, 2026-12-22), since no key is set; to read GCP "
        "live, save a free Google key with `iterate setup` or set GCP_PRICING_API_KEY "
        "(--region europe-west4 does not apply; the shipped rows are us-central1)"
    )
    assert prices.load(("gcp",)).sources["gcp"].kind == "shipped"


def _a_cache_in(region: str) -> None:
    hosts = [h for h in prices.shipped().hosts if h.cloud == "gcp"]
    prices.write_cache("gcp", region, hosts, prices.GCP_SKUS_URL)


def test_with_no_key_only_the_cache_of_the_region_asked_is_said_to_stand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    _a_cache_in("us-central1")
    logged: list[str] = []

    prices.refresh("gcp", "europe-west4", log=logged.append)
    prices.refresh("gcp", None, log=logged.append)

    elsewhere, here = [line for line in logged if line.startswith("gcp")]
    assert elsewhere.startswith(
        "gcp: shipped rows stand (5 machines, 2026-12-22), since no key is set"
    )
    assert elsewhere.endswith(
        "(--region europe-west4 does not apply; the shipped rows are us-central1)"
    )
    assert here.startswith(
        f"gcp us-central1: the cache of {prices.today()} stands (5 machines), since no key is set"
    )
    assert prices.load(("gcp",), "europe-west4").sources["gcp"].kind == "shipped"


def test_prices_show_with_caches_in_two_regions_and_no_key_says_so_once() -> None:
    _a_cache_in("us-central1")
    _a_cache_in("europe-west4")

    lines = prices.describe()

    assert [line.split(":")[0] for line in lines if line.startswith("gcp")] == [
        "gcp europe-west4",
        "gcp us-central1",
        "gcp",
    ]
    assert sum(line.startswith("gcp: no key is set") for line in lines) == 1


def test_prices_show_with_no_key_names_iterate_setup_and_with_one_names_the_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    none = runner.invoke(app, ["prices", "show"]).output
    _key_in_env(monkeypatch)
    keyed = runner.invoke(app, ["prices", "show"]).output

    assert (
        "gcp us-central1: shipped rows (5 machines, 2026-12-22); to read GCP live, save a "
        "free Google key with `iterate setup` or set GCP_PRICING_API_KEY, then run "
        "`iterate prices refresh --cloud gcp`"
    ) in none
    assert (
        "gcp us-central1: shipped rows (5 machines, 2026-12-22); a key is set "
        "(GCP_PRICING_API_KEY), so run `iterate prices refresh --cloud gcp`"
    ) in keyed


def test_iterate_config_with_no_key_says_the_shipped_rows_stand() -> None:
    out = runner.invoke(app, ["config"]).output

    assert "machine prices" in out
    assert (
        "gcp key:     none, so GCP prices are the shipped rows; to read GCP live, save a free "
        "Google key with `iterate setup` or set GCP_PRICING_API_KEY"
    ) in out


# ─── the order and --region ──────────────────────────────────────────────


def _record_order(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    order: list[tuple[str, Any]] = []
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: order.append(("timm", None)))
    monkeypatch.setattr(
        prices, "refresh_azure", lambda region, **kw: order.append(("azure", region))
    )
    monkeypatch.setattr(
        prices,
        "refresh_gcp",
        lambda region, *, key, **kw: order.append(("gcp", (region, key == KEY))),
    )
    monkeypatch.setattr(prices, "refresh_aws", lambda region, **kw: order.append(("aws", region)))
    return order


def test_with_a_key_gcp_is_refreshed_after_azure_and_before_aws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _key_in_env(monkeypatch)
    order = _record_order(monkeypatch)

    prices.refresh(None, None, log=lambda line: None)

    assert order == [("timm", None), ("azure", None), ("gcp", (None, True)), ("aws", None)]


def test_region_applies_to_gcp_from_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    userconfig.save_user_config({"backend": "ollama", userconfig.GCP_PRICING_KEY: KEY})
    order = _record_order(monkeypatch)

    result = runner.invoke(app, ["prices", "refresh", "--cloud", "gcp", "--region", "europe-west4"])

    assert result.exit_code == 0, result.output
    assert order == [("timm", None), ("gcp", ("europe-west4", True))]
    assert "does not apply" not in result.output


def test_the_command_refreshes_gcp_end_to_end_from_the_recorded_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _key_in_env(monkeypatch)
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    monkeypatch.setattr(prices, "_gcp_client", lambda timeout: _catalog())

    result = runner.invoke(app, ["prices", "refresh", "--cloud", "gcp"])

    assert result.exit_code == 0, result.output
    assert "gcp: page 3 (20 SKUs)" in result.output
    assert "gcp us-central1: 130 machines from Google's Cloud Billing catalog" in result.output
    assert prices.read_cache("gcp", "us-central1") is not None
