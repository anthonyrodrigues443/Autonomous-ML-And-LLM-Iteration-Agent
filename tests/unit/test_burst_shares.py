"""The boxes that pay for a share of their CPU: the shipped table of shares, what one costs
once it is busy past its share, and the lines a run prints about it.

The boxes and their prices are real rows of the clouds' own lists, kept to the few that
decide an answer.
"""

from __future__ import annotations

import json
import logging
import math

import pytest
import typer

import iterate.cli as cli_module
from iterate.core import agent_loop, prices, serving
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.serving import Host, HostCost, Prices, ServingFacts, ServingProfile

pytestmark = pytest.mark.unit

# vCPUs, GB and dollars an hour: AWS us-east-1 and Google us-central1 as read 2026-12-22,
# Azure eastus as read 2026-09-26.
_REAL: dict[str, dict[str, tuple[int, float, float]]] = {
    "aws": {
        "t3a.micro": (2, 1, 0.0094),
        "t4g.small": (2, 2, 0.0168),
        "t3a.small": (2, 2, 0.0188),
        "t3.small": (2, 2, 0.0208),
        "t9g.small": (2, 2, 0.02083),
        "t2.small": (1, 2, 0.023),
        "t8i.small": (2, 2, 0.02496),
        "c6g.medium": (1, 2, 0.034),
        "t4g.large": (2, 8, 0.0672),
        "c6g.large": (2, 4, 0.068),
        "c6i.large": (2, 4, 0.085),
        "t2.xlarge": (4, 16, 0.1856),
        "t4g.2xlarge": (8, 32, 0.2688),
    },
    "gcp": {
        "e2-small": (2, 2, 0.016753),
        "e2-medium": (2, 4, 0.033506),
        "e2-highcpu-2": (2, 2, 0.04947),
        "n2-standard-2": (2, 8, 0.097118),
    },
    "azure": {
        "B1ms": (1, 2, 0.0207),
        "B2s": (2, 4, 0.0416),
        "D2pls_v6": (2, 4, 0.062),
    },
}


def _box(cloud: str, name: str, **changed: object) -> Host:
    """A real box, or a made-up one cheaper than all of them when the name is not listed."""
    vcpu, memory_gb, usd = _REAL[cloud].get(name, (2, 2, 0.001))
    row: dict[str, object] = {
        "cloud": cloud,
        "name": name,
        "kind": "cpu",
        "vcpu": vcpu,
        "memory_gb": memory_gb,
        "usd_per_hour": usd,
        "source": "s",
        "read_on": "2026-12-22",
    }
    return Host(**{**row, **changed})  # type: ignore[arg-type]


def _table(*boxes: Host) -> Prices:
    return prices.shipped().model_copy(update={"hosts": list(boxes)})


def _lists(*clouds: str) -> Prices:
    return _table(*(_box(cloud, name) for cloud in clouds for name in _REAL[cloud]))


def _takes(ms: float) -> ServingFacts:
    """A network that takes this long a request on two vCPUs."""
    return ServingFacts(
        family="vision",
        backbone="net",
        image_size=224,
        weights=5_000_000,
        multiply_adds=1_000_000_000,
        reference_ms=ms,
    )


def _cost(box: Host, ms: float, rate: int) -> HostCost:
    cost = serving._cost_on(box, _takes(ms), rate, prices.shipped().cpu_reference)
    assert cost is not None
    return cost


def _chosen(ms: float, rate: int, table: Prices) -> tuple[ServingProfile, HostCost]:
    profile = serving.profile(_takes(ms), rate, table)
    assert profile.chosen is not None
    return profile, profile.chosen


# ─── the table of shares ─────────────────────────────────────────────────


def test_every_share_is_the_one_its_cloud_publishes() -> None:
    sizes = {
        "nano": 0.05,
        "micro": 0.10,
        "small": 0.20,
        "medium": 0.20,
        "large": 0.30,
        "xlarge": 0.40,
        "2xlarge": 0.40,
    }
    billed = {"t3": 0.05, "t3a": 0.05, "t4g": 0.04}
    published = {
        ("aws", f"{family}.{size}"): (share, usd)
        for family, usd in billed.items()
        for size, share in sizes.items()
    }
    published |= {
        ("aws", f"{family}.{size}"): (sizes[size], usd)
        for family, usd in (("t8i", 0.06), ("t9g", 0.05))
        for size in ("nano", "micro", "small", "medium")
    }
    published |= {
        ("aws", f"t2.{size}"): (share, None)
        for size, share in (sizes | {"xlarge": 0.225, "2xlarge": 0.17}).items()
    }
    published |= {
        ("gcp", "e2-micro"): (0.125, None),
        ("gcp", "e2-small"): (0.25, None),
        ("gcp", "e2-medium"): (0.5, None),
        ("azure", "B1ls"): (0.05, None),
        ("azure", "B1s"): (0.10, None),
        ("azure", "B1ms"): (0.20, None),
        ("azure", "B2s"): (0.20, None),
        ("azure", "B2ms"): (0.30, None),
        ("azure", "B4ms"): (0.225, None),
        ("azure", "B8ms"): (0.17, None),
        ("azure", "B12ms"): (0.17, None),
        ("azure", "B16ms"): (0.17, None),
        ("azure", "B20ms"): (0.17, None),
    }

    table = prices.burst_shares()

    assert {key: (box.share, box.usd_per_vcpu_hour) for key, box in table.items()} == published
    assert all(0 < box.share <= 1 for box in table.values())
    # A name listed twice would hide its first row.
    assert len(list(prices._shipped_rows(prices.BURST_SHARES_FILE))) == len(table)


def test_googles_shares_are_the_vcpus_its_shapes_say_it_bills() -> None:
    shared = {s.name: s.billed_vcpu / s.vcpu for s in prices.gcp_shapes() if s.billed_vcpu < s.vcpu}

    assert shared == {
        name: box.share for (cloud, name), box in prices.burst_shares().items() if cloud == "gcp"
    }


def test_every_shipped_box_sold_by_its_share_is_in_the_table() -> None:
    hosts = prices.shipped().hosts

    assert all(prices.share_known(host) for host in hosts)
    assert {h.label for h in hosts if (h.cloud, h.name) in prices.burst_shares()} == {
        "aws t3.small",
        "azure B2s",
        "gcp e2-small",
    }


# ─── what each kind of box costs ─────────────────────────────────────────


@pytest.mark.parametrize("rate", [1, 1_000, 137_142, 137_143, 600_000])
def test_a_box_with_all_of_its_cpu_costs_its_hours_and_no_more(rate: int) -> None:
    cost = _cost(_box("aws", "c6i.large"), 26.25, rate)

    assert cost.capacity_per_hour == 137_142
    assert cost.instances == math.ceil(rate / 137_142)
    assert cost.usd_per_month == cost.instances * 0.085 * 730
    assert cost.extra_usd_per_month is None


@pytest.mark.parametrize(
    ("cloud", "name", "serves"),
    [
        ("gcp", "e2-small", 34_285),
        ("gcp", "e2-medium", 68_571),
        ("azure", "B2s", 27_428),
        # One vCPU, so half a worker, and a share of that.
        ("azure", "B1ms", 13_714),
        ("aws", "t2.small", 13_714),
    ],
)
def test_a_slowed_box_serves_its_share_and_the_rate_needs_more_of_them(
    cloud: str, name: str, serves: int
) -> None:
    box = _box(cloud, name)
    full, over = _cost(box, 26.25, serves), _cost(box, 26.25, serves + 1)

    assert full.capacity_per_hour == over.capacity_per_hour == serves
    assert (full.instances, over.instances) == (1, 2)
    assert over.usd_per_month == pytest.approx(2 * _REAL[cloud][name][2] * 730)
    assert over.extra_usd_per_month is None


def test_the_boxes_are_counted_from_the_whole_requests_one_of_them_serves() -> None:
    """At 700 ms an e2-small serves 1,285.7 requests an hour, which prints as 1,285, and
    seven times that is under the rate."""
    cost = _cost(_box("gcp", "e2-small"), 700, 9_000)

    assert cost.capacity_per_hour == 1_285
    assert (cost.label, round(cost.usd_per_month, 2)) == ("gcp e2-small x8", 97.84)


def test_a_billed_box_serves_the_rate_and_pays_for_the_time_past_its_share() -> None:
    box = _box("aws", "t4g.small")
    within, past = _cost(box, 26.25, 27_428), _cost(box, 26.25, 50_000)

    assert within.capacity_per_hour == past.capacity_per_hour == 137_142
    assert (within.instances, past.instances) == (1, 1)
    assert within.usd_per_month == 0.0168 * 730
    assert within.extra_usd_per_month is None
    # Two vCPUs busy 50,000 requests of the 137,142.9 they could serve, less a share of both.
    billed = 2 * 50_000 / (3600 / 0.02625) - 2 * 0.20
    assert past.extra_usd_per_month == pytest.approx(billed * 0.04 * 730)
    assert past.usd_per_month == pytest.approx(0.0168 * 730 + billed * 0.04 * 730)


def test_the_price_of_1000_requests_has_the_extra_charge_in_it() -> None:
    profile, chosen = _chosen(26.25, 50_000, _table(_box("aws", "t4g.small")))
    month = 50_000 * 730

    assert chosen.extra_usd_per_month is not None
    assert profile.usd_per_1k_requests == pytest.approx(chosen.usd_per_month / month * 1000)


def test_a_share_is_of_every_vcpu_the_box_has() -> None:
    cost = _cost(_box("aws", "t4g.2xlarge"), 26.25, 400_000)

    busy = 8 * 400_000 / (4 * 3600 / 0.02625)
    assert (cost.instances, cost.capacity_per_hour) == (1, 548_571)
    assert cost.extra_usd_per_month == pytest.approx((busy - 8 * 0.40) * 0.04 * 730)


def test_a_charge_that_would_print_as_nothing_is_not_counted() -> None:
    cost = _cost(_box("aws", "t4g.small"), 26.25, 27_429)

    assert cost.usd_per_month == 0.0168 * 730
    assert cost.extra_usd_per_month is None


def test_the_cheapest_number_of_billed_boxes_is_found_as_trying_every_number_finds_it() -> None:
    """A box can cost less than the share it brings, so the fewest is not always cheapest,
    and each of the three counts tried is the answer somewhere."""
    won_by = set()
    for name in ("t3a.micro", "t3a.small", "t3.small", "t4g.small", "t8i.small", "t4g.2xlarge"):
        vcpu, _, listed = _REAL["aws"][name]
        share = prices.burst_shares()["aws", name]
        assert share.usd_per_vcpu_hour is not None
        for hourly in (listed * 0.6, listed, listed * 1.7):
            box = _box("aws", name, usd_per_hour=hourly)
            for ms in (1.3, 5.8, 26.25, 333.0):
                for rate in (1, 999, 27_429, 50_000, 137_143, 600_000):
                    full = 3600 / (ms / 1000) * vcpu / 2
                    busy, brings = vcpu * rate / full, vcpu * share.share
                    fewest = max(1, math.ceil(rate / int(full)))
                    bills = {
                        n: 730
                        * (n * hourly + max(0.0, busy - n * brings) * share.usd_per_vcpu_hour)
                        for n in range(fewest, fewest + math.ceil(busy / brings) + 3)
                    }
                    cost = _cost(box, ms, rate)

                    assert cost.usd_per_month == pytest.approx(min(bills.values()), abs=0.01)
                    assert bills[cost.instances] == pytest.approx(cost.usd_per_month, abs=0.01)
                    if cost.instances == fewest:
                        won_by.add("the fewest")
                    else:
                        covers = cost.instances * brings >= busy
                        won_by.add("enough to cover it" if covers else "one under that")

    assert won_by == {"the fewest", "enough to cover it", "one under that"}


@pytest.mark.parametrize(("rate", "fewest"), [(100_000, 1), (137_000, 1), (260_000, 2)])
def test_boxes_that_cost_the_same_are_kept_to_the_fewest(rate: int, fewest: int) -> None:
    # At $0.02 an hour a t3.small costs what its share is worth, so every count ties.
    box = _box("aws", "t3.small", usd_per_hour=0.02)

    assert _cost(box, 26.25, rate).instances == fewest


def test_a_gpu_box_whose_name_reads_like_a_shared_one_is_priced_as_it_was() -> None:
    gpu = _box("aws", "t4", kind="gpu", vram_gb=16, usd_per_hour=0.5, resnet50_224_ms=10.7)
    _, chosen = _chosen(5.8, 3_000_000, _table(gpu))

    # resnet50's published 10.7 ms, by this network's part of its multiply-adds.
    seconds = 10.7 * 1_000_000_000 / 4_089_000_000 / 1000
    assert (chosen.label, chosen.capacity_per_hour) == ("aws t4 x3", int(3600 / seconds))
    assert chosen.usd_per_month == 3 * 0.5 * 730


# ─── what the real lists come to ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("ms", "rate", "clouds", "usd", "boxes", "extra"),
    [
        (5.8, 600_000, ("aws", "gcp"), 36.11, "gcp e2-highcpu-2", None),
        (5.8, 600_000, ("aws",), 49.64, "aws c6g.medium x2", None),
        (16.5, 600_000, ("aws", "gcp"), 108.34, "gcp e2-highcpu-2 x3", None),
        (26.25, 100_000, ("aws", "gcp"), 36.11, "gcp e2-highcpu-2", None),
        (26.25, 100_000, ("aws",), 43.17, "aws t4g.small", 30.90),
        (37.1, 200_000, ("aws", "gcp"), 108.34, "gcp e2-highcpu-2 x3", None),
        (37.1, 200_000, ("aws",), 122.12, "aws t4g.small x3", 85.33),
        (26.25, 50_000, ("aws", "gcp"), 21.88, "aws t4g.small", 9.61),
        (26.25, 20_000, ("aws", "gcp"), 12.23, "gcp e2-small", None),
        (26.25, 1_000, ("aws", "gcp"), 12.23, "gcp e2-small", None),
        (26.25, 20_000, ("azure",), 30.22, "azure B1ms x2", None),
        (26.25, 100_000, ("azure",), 45.26, "azure D2pls_v6", None),
    ],
)
def test_the_box_a_run_names_is_the_one_whose_bill_is_smallest(
    ms: float, rate: int, clouds: tuple[str, ...], usd: float, boxes: str, extra: float | None
) -> None:
    _, chosen = _chosen(ms, rate, _lists(*clouds))

    billed = chosen.extra_usd_per_month
    assert (chosen.label, round(chosen.usd_per_month, 2)) == (boxes, usd)
    assert (None if billed is None else round(billed, 2)) == extra


# ─── a name with no share on file ────────────────────────────────────────


@pytest.mark.parametrize(
    ("cloud", "name", "known"),
    [
        ("aws", "t4g.small", True),
        ("aws", "t5g.small", False),
        ("aws", "t1.micro", False),
        ("aws", "t3.4xlarge", False),
        ("aws", "trn1.2xlarge", True),
        ("aws", "tr.small", True),
        ("azure", "B2s", True),
        ("azure", "B2ats_v2", False),
        ("azure", "D2s_v5", True),
        ("azure", "Basic_A1", True),
        # Google's T2D has all of its CPU: only AWS's T boxes are sold by a share.
        ("gcp", "t2d-standard-1", True),
    ],
)
def test_only_a_t_box_of_aws_and_a_b_box_of_azure_need_a_share_on_file(
    cloud: str, name: str, known: bool
) -> None:
    assert prices.share_known(_box(cloud, name)) is known


def test_a_box_with_no_share_on_file_is_never_the_answer_and_never_the_floor() -> None:
    unread = [_box("aws", "t5g.small"), _box("azure", "B2ats_v2")]
    table = _table(*unread, _box("aws", "trn9.small", usd_per_hour=0.05))
    wall = serving.Wall(requests_per_hour=1_000, prices=table)

    profile, chosen = _chosen(5.8, 1_000, table)

    assert chosen.label == "aws trn9.small"
    assert [cost.label for cost in profile.by_cloud] == ["aws trn9.small"]
    assert "azure" not in profile.prices_as_of
    assert wall.cheapest_machine(_takes(5.8)) == ("aws trn9.small", pytest.approx(36.5))


def test_with_nothing_but_unread_shares_no_machine_fits_and_the_wall_refuses_nothing() -> None:
    table = _table(_box("aws", "t5g.small"), _box("azure", "B2ats_v2"))
    wall = serving.Wall(requests_per_hour=1_000, prices=table, budget=1.0)

    profile = serving.profile(_takes(5.8), 1_000, table)

    assert profile.chosen is None
    assert profile.unpriced_because == "no machine in the price table fits 1.0 GB"
    assert wall.price(_takes(5.8)).fits
    assert wall.cheapest_machine(_takes(5.8)) is None


# ─── a list an older version saved ───────────────────────────────────────


def test_a_list_0_7_0_saved_is_priced_by_the_shares_from_the_first_run() -> None:
    row = {
        "cloud": "aws",
        "name": "t4g.small",
        "kind": "cpu",
        "region": "us-east-1",
        "vcpu": 2,
        "memory_gb": 2.0,
        "vram_gb": None,
        "usd_per_hour": 0.0168,
        "usd_per_1m_in": None,
        "usd_per_1m_out": None,
        "resnet50_224_ms": None,
        "source": prices.AWS_CSV_URL.format(region="us-east-1"),
        "read_on": "2026-12-22",
        "note": "US East (N. Virginia), on-demand Linux, from AWS's own price list",
    }
    saved = {
        "cloud": "aws",
        "region": "us-east-1",
        "date": "2026-12-22",
        "url": prices.AWS_CSV_URL.format(region="us-east-1"),
        "hosts": [row, {**row, "name": "t5g.small", "usd_per_hour": 0.001}],
    }
    path = prices.cache_path("aws", "us-east-1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1), encoding="utf-8")

    profile, chosen = _chosen(26.25, 100_000, prices.load(("aws",)))

    assert profile.prices_as_of == "aws refreshed 2026-12-22 (us-east-1)"
    assert (chosen.label, round(chosen.usd_per_month, 2)) == ("aws t4g.small", 43.17)


def test_a_share_is_never_written_into_a_saved_list() -> None:
    path = prices.write_cache("aws", "us-east-1", [_box("aws", "t4g.small")], "u")

    (row,) = json.loads(path.read_text(encoding="utf-8"))["hosts"]
    assert set(row) == set(Host.model_fields)
    assert not any("share" in key or "vcpu_hour" in key for key in row)


# ─── what a run prints ───────────────────────────────────────────────────


def test_every_line_is_as_it_was_while_the_share_changes_nothing() -> None:
    table = _table(_box("gcp", "e2-small"), _box("aws", "t4g.small"), _box("azure", "B2s"))
    network = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 224})
    pipeline = serving.facts_from_code(None, "HistGradientBoostingClassifier()", n_features=19)
    dated = "prices: aws shipped 2026-12-22, azure shipped 2026-12-22, gcp shipped 2026-12-22"

    for rate in ("1,000", "20,000"):
        assert serving.profile(network, int(rate.replace(",", "")), table).render() == [
            f"serving: about $12.23 a month at {rate} requests an hour on gcp e2-small, {dated}",
            "  basis: resnet18 at 224 px",
            "  basis: 11.2M weights (43 MB), 1.81 billion multiply-adds an image",
            "  basis: one request takes about 26.3 ms, measured on an Apple M5 with two threads "
            "and taken as a 2-vCPU box",
            "  also: aws t4g.small $12.26, azure B2s $30.37",
        ]
    assert serving.profile(pipeline, 1_000, table).render() == [
        f"serving: about $12.23 a month at 1,000 requests an hour on gcp e2-small, {dated}",
        "  basis: boosting pipeline (HistGradientBoostingClassifier) on 19 features",
        "  basis: one row predicts in about 4.5 ms, measured on the corpus on an Apple M5 with "
        "two threads and taken as a 2-vCPU box, with a 2x margin",
        "  also: aws t4g.small $12.26, azure B2s $30.37",
    ]


def test_a_slowed_box_says_what_one_of_them_serves_when_the_rate_needs_more() -> None:
    table = _table(_box("gcp", "e2-small"), _box("gcp", "e2-highcpu-2"))
    profile, chosen = _chosen(26.25, 50_000, table)

    assert (chosen.label, round(chosen.usd_per_month, 2)) == ("gcp e2-small x2", 24.46)
    assert profile.basis[-1] == (
        "gcp e2-small is slowed to 25% of its CPU once it is busy all day, so one box serves "
        "about 34,285 requests an hour"
    )
    assert "one request takes about 26.3 ms" in profile.basis[-2]


def test_a_share_that_is_no_whole_percent_is_printed_in_full() -> None:
    profile, chosen = _chosen(26.25, 100_000, _table(_box("aws", "t2.xlarge")))

    assert chosen.label == "aws t2.xlarge x2"
    assert profile.basis[-1] == (
        "aws t2.xlarge is slowed to 22.5% of its CPU once it is busy all day, so one box serves "
        "about 61,714 requests an hour"
    )


def test_a_table_winner_gets_the_line_about_its_boxs_share_too() -> None:
    forest = serving.facts_from_code(None, "RandomForestClassifier()", n_features=12)
    profile = serving.profile(forest, 50_000, prices.shipped())
    chosen = profile.chosen

    assert chosen is not None
    assert (chosen.label, round(chosen.usd_per_month, 2)) == ("gcp e2-small x2", 24.46)
    assert profile.basis[-1].startswith("gcp e2-small is slowed to 25% of its CPU once it is ")


def test_a_slowed_box_says_nothing_of_it_when_as_many_are_needed_flat_out() -> None:
    """Its share is a fraction of what it serves here, and one box still covers the rate."""
    profile, chosen = _chosen(26.25, 34_285, _table(_box("gcp", "e2-small")))

    assert chosen.instances == 1
    assert not any("slowed" in line for line in profile.basis)


def test_a_billed_box_says_how_much_of_the_price_is_the_extra_charge() -> None:
    profile, _ = _chosen(26.25, 50_000, _lists("aws", "gcp"))

    assert profile.render()[0].startswith(
        "serving: about $21.88 a month at 50,000 requests an hour on aws t4g.small, prices: "
    )
    assert profile.basis[-1] == (
        "aws t4g.small pays for 20% of its CPU, and AWS bills the busy time past that at $0.04 "
        "a vCPU-hour: $9.61 of this price"
    )


@pytest.mark.parametrize(
    ("rate", "boxes", "usd", "said"),
    [
        (54_000, 2, 27.45, "; 2 boxes cost less than 1 with that charge"),
        (
            100_000,
            3,
            50.60,
            ": $9.43 of this price; 3 boxes cost less than 1 with a bigger charge",
        ),
    ],
)
def test_a_billed_box_says_when_more_boxes_cost_less_than_the_extra_charge(
    rate: int, boxes: int, usd: float, said: str
) -> None:
    table = _table(_box("aws", "t3a.small"), _box("aws", "c6i.large"))
    profile, chosen = _chosen(26.25, rate, table)

    assert (chosen.label, round(chosen.usd_per_month, 2)) == (f"aws t3a.small x{boxes}", usd)
    assert profile.basis[-1] == (
        "aws t3a.small pays for 20% of its CPU, and AWS bills the busy time past that at $0.05 "
        f"a vCPU-hour{said}"
    )


@pytest.mark.parametrize("rate", [1_000, 50_000, 600_000])
@pytest.mark.parametrize(
    ("cloud", "name"),
    [
        ("gcp", "e2-small"),
        ("aws", "t4g.small"),
        ("aws", "t2.small"),
        ("azure", "B1ms"),
        ("aws", "c6i.large"),
    ],
)
def test_the_time_a_request_takes_is_the_box_at_work_not_its_share(
    cloud: str, name: str, rate: int
) -> None:
    profile, _ = _chosen(26.25, rate, _table(_box(cloud, name)))

    assert profile.basis[0].startswith("one request takes about 26.3 ms, ")


# ─── how many boxes, in every message that names one ─────────────────────


def _wall(budget: float | None, rate: int = 600_000) -> serving.Wall:
    return serving.Wall(
        requests_per_hour=rate,
        prices=_lists("aws", "gcp"),
        budget=budget,
        facts_of=lambda _: _takes(16.5),
    )


def _finished() -> Experiment:
    metrics = Metrics(values={"f1": 0.9}, primary="f1", direction="maximize", n_samples=10)
    return Experiment(
        candidate=Candidate(description="a fine-tune", changes={"code": "x"}, rationale="r"),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(experiment_id="e", metrics=metrics),
    )


def test_the_price_line_says_how_many_boxes_the_price_is_for() -> None:
    profile, _ = _chosen(16.5, 600_000, _lists("aws", "gcp"))

    assert profile.render()[0].startswith(
        "serving: about $108.34 a month at 600,000 requests an hour on gcp e2-highcpu-2 x3, "
        "prices: "
    )


def test_the_other_clouds_line_says_how_many_boxes_each_price_is_for() -> None:
    profile, _ = _chosen(16.5, 600_000, _lists("aws", "gcp"))

    assert profile.render()[-1] == "  also: aws c6g.medium x6 $148.92"


def test_the_loop_says_how_many_boxes_an_experiment_over_the_budget_needs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    experiment = _finished()

    with caplog.at_level(logging.INFO, logger=agent_loop.log.name):
        agent_loop._hold_against_the_wall(experiment, _wall(20.0), 3, 20.0)

    assert [record.getMessage() for record in caplog.records] == [
        "agent loop: iteration 3 costs about $108 a month to serve on gcp e2-highcpu-2 x3, over "
        "the $20 a month serving budget; it cannot be the winner"
    ]


def test_a_refused_baseline_says_how_many_boxes_its_price_is_for() -> None:
    with pytest.raises(typer.BadParameter) as refused:
        cli_module._refuse_over_budget(
            _wall(20.0, rate=1_000_000),
            family="tabular",
            image_size=None,
            task_kind="classification",
            n_features=5,
            provider="ollama",
            model="",
            prompt_chars=0,
        )

    assert refused.value.message.startswith(
        "the baseline alone (the default boosting pipeline on 5 features) costs about $108.34 a "
        "month at 1,000,000 requests an hour on gcp e2-highcpu-2 x3, above your --serving-budget "
        "of $20"
    )


def test_one_box_is_named_with_no_count() -> None:
    assert _wall(None, rate=1_000).price(_takes(16.5)).host == "gcp e2-small"
    assert _wall(None).price(_takes(16.5)).host == "gcp e2-highcpu-2 x3"


# ─── the wall and the saved profile ──────────────────────────────────────


def test_the_wall_holds_a_network_to_what_its_boxes_would_be_billed() -> None:
    """At 600,000 requests an hour a 5.8 ms network runs one 2-vCPU box flat out: $12 a
    month if a shared box could do that, and $36.11 on the cheapest one that can."""
    wall = _wall(20.0)
    wall.facts_of = lambda _: _takes(5.8)
    experiment = _finished()

    stamped = wall.stamp(experiment)

    assert stamped is not None
    assert (stamped.fits, stamped.host) == (False, "gcp e2-highcpu-2")
    assert experiment.candidate.changes["over_budget"] == 36.11
    assert wall.price(_takes(5.8), budget=36.12).fits
    assert not wall.price(_takes(5.8), budget=36.11).fits


@pytest.mark.parametrize("rate", [1_000, 50_000])
def test_a_profile_reads_back_as_it_was_written_and_an_older_one_still_reads(rate: int) -> None:
    profile, chosen = _chosen(26.25, rate, _lists("aws", "gcp"))
    body = json.loads(profile.model_dump_json())
    older = json.loads(profile.model_dump_json())
    for cost in (older["chosen"], *older["by_cloud"]):
        del cost["extra_usd_per_month"]

    assert ServingProfile.model_validate(body) == profile
    assert body["chosen"]["extra_usd_per_month"] == chosen.extra_usd_per_month
    assert (chosen.extra_usd_per_month is None) == (rate == 1_000)
    read = ServingProfile.model_validate(older).chosen
    assert read is not None
    assert (read.usd_per_month, read.extra_usd_per_month) == (chosen.usd_per_month, None)
