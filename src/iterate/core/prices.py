"""Live prices: the clouds' own lists, fetched, reduced and cached, with the shipped
snapshot as the fallback that prints its date.

Three clouds, three truths, each fetched by `iterate prices refresh` and in the
background at the start of a run once its cache is a day old. AWS publishes its price
list per region as a file of some 300 MB, streamed line by line and reduced on the way
to a few kilobytes: on-demand, Linux, shared tenancy, current generation. Azure's retail
price API is open and small, so it is walked page by page, in a thread at the start of a
run; it carries no vCPU or memory, so specs are read from the SKU name through Azure's
own naming convention. GCP's Cloud Billing catalog needs a free API key and gives a rate
per vCPU, per GB of memory and per GPU, so each machine is built from a shapes table
shipped with the package. With no key the shipped GCP rows stand. At the start of a run
GCP's catalog and AWS's file are fetched in one child process at the lowest priority, so
AWS's reduce, which parses the whole file, yields to the run's own work. The cheapest boxes
pay for a share of their CPU, which no list says; a table shipped with the package does.
timm's published benchmark table gives every network's size at batch 1 and is fetched by the
command only.
Nothing here asks a model anything; every row keeps its source and the day it was read,
and `load` says per cloud whether the Pricer is reading a refreshed list or the shipped
one.
"""

from __future__ import annotations

import csv
import functools
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib import resources
from typing import TYPE_CHECKING, Any, Literal

import httpx

from iterate import userconfig
from iterate.config import get_settings
from iterate.schemas.serving import Host, Kind, Prices, Source

if TYPE_CHECKING:
    from pathlib import Path

PRICES_FILE = "serving_prices.json"
TIMM_FILE = "timm_sizes.csv"
# The day the shipped copy of timm's table was taken; the price table's own date moves
# with every row added to it.
TIMM_READ_ON = "2026-09-26"
AWS_CSV_URL = (
    "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.csv"
)
AZURE_API_URL = "https://prices.azure.com/api/retail/prices"
TIMM_CSV_URL = (
    "https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/"
    "benchmark-infer-fp32-nchw-pt240-cpu-i9_10940x-dynamo.csv"
)
DEFAULT_CLOUDS: tuple[str, ...] = ("aws", "gcp")
CLOUDS: tuple[str, ...] = ("aws", "gcp", "azure")
DEFAULT_REGIONS: dict[str, str] = {"aws": "us-east-1", "gcp": "us-central1", "azure": "eastus"}
ALL = "all"
REGION = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STALE_AFTER = timedelta(days=1)
TIMEOUT = httpx.Timeout(120.0, connect=15.0)
MAX_AZURE_PAGES = 200
# The one GPU with a published plain-PyTorch batch-1 number (NVIDIA's ResNet-50 v1.5
# README): 10.7 ms. Every other GPU prices one box with its capacity unsaid.
T4_RESNET50_224_MS = 10.7
# AWS's list carries a GPU count and, for most types, the GPU memory; the GPU model is
# read from the instance family. Only the T4 families get the published rate. A family
# not here (FPGAs, Gaudi, Inferentia, video cards) cannot be sized and is dropped.
AWS_GPU_FAMILIES: dict[str, tuple[str, float]] = {
    "g4dn": ("T4", 16),
    "g5": ("A10G", 24),
    "g6": ("L4", 24),
    "g6e": ("L40S", 48),
    "gr6": ("L4", 24),
    "p3": ("V100", 16),
    "p3dn": ("V100", 32),
    "p4d": ("A100", 40),
    "p4de": ("A100", 80),
    "p5": ("H100", 80),
}
# What AWS calls the families that are plain CPU boxes; every other family carries an
# accelerator of some kind, and a row with no GPU count in one of those is not a CPU box.
AWS_CPU_FAMILIES = frozenset(
    {"General purpose", "Compute optimized", "Memory optimized", "Storage optimized"}
)
# Azure's API carries no specs. Memory per vCPU follows the family letter, and the
# GPU follows the accelerator token in the name. Families not listed are dropped and
# counted, never guessed. The D v1 and v2 names carry a size code, not a vCPU count
# (D11_v2 is 2 vCPUs), so they are refused too.
AZURE_GB_PER_VCPU: dict[str, float] = {"D": 4.0, "DC": 4.0, "E": 8.0, "EC": 8.0, "F": 2.0}
AZURE_B_SERIES_GB: dict[str, float] = {
    "B1ls": 0.5,
    "B1s": 1,
    "B1ms": 2,
    "B2s": 4,
    "B2ms": 8,
    "B4ms": 16,
    "B8ms": 32,
    "B12ms": 48,
    "B16ms": 64,
    "B20ms": 80,
}
# (family, accelerator) -> (GPU, VRAM per GPU in GB, GB of memory per vCPU, the vCPU
# counts that carry a whole GPU)
AZURE_GPUS: dict[tuple[str, str], tuple[str, float, float, tuple[int, ...]]] = {
    ("NC", "T4"): ("T4", 16, 7.0, (4, 8, 16, 64)),
    ("NV", "A10"): ("A10", 24, 12.22, (36, 72)),
    ("NC", "A100"): ("A100", 80, 9.17, (24, 48, 96)),
    ("NC", "H100"): ("H100", 94, 8.0, (40, 80)),
}
_AZURE_SKU = re.compile(
    r"^Standard_(?P<family>[A-Z]+)(?P<vcpu>\d+)(?P<constrained>-\d+)?(?P<letters>[a-z]*)"
    r"(?:_(?P<accel>[A-Z][A-Za-z0-9]*?))?(?:_v(?P<version>\d+))?$"
)
_GB = re.compile(r"([\d.]+)\s*Gi?B", re.IGNORECASE)
GCP_SKUS_URL = "https://cloudbilling.googleapis.com/v1/services/6F81-5844-456A/skus"
GCP_SHAPES_FILE = "gcp_shapes.csv"
GCP_GPU_REGIONS_FILE = "gcp_gpu_regions.csv"
BURST_SHARES_FILE = "burst_shares.csv"
# How AWS and Azure name the boxes they sell by the share of their CPU.
_BURST_NAMES = {"aws": re.compile(r"t\d"), "azure": re.compile(r"B\d")}
GCP_KEY_ENV = "GCP_PRICING_API_KEY"
GCP_KEY_HEADER = "x-goog-api-key"
GCP_PAGE_SIZE = 5000
MAX_GCP_PAGES = 50
GCP_CHECK_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
GCP_LIVE_HOW = (
    "to read GCP live, save a free Google key with `iterate setup` or set GCP_PRICING_API_KEY"
)
# Each plain on-demand SKU by its name up to " running in <place>". Spot, DWS, commitment,
# sole-tenant, reserved and custom SKUs carry the same words, some of them on demand and
# cheaper, so only the whole head is matched.
GCP_SKU_HEADS: dict[str, tuple[str, str]] = {
    "E2 Instance Core": ("core", "e2"),
    "E2 Instance Ram": ("ram", "e2"),
    "N1 Predefined Instance Core": ("core", "n1"),
    "N1 Predefined Instance Ram": ("ram", "n1"),
    "N2 Instance Core": ("core", "n2"),
    "N2 Instance Ram": ("ram", "n2"),
    "N2D AMD Instance Core": ("core", "n2d"),
    "N2D AMD Instance Ram": ("ram", "n2d"),
    "N4 Instance Core": ("core", "n4"),
    "N4 Instance Ram": ("ram", "n4"),
    "G2 Instance Core": ("core", "g2"),
    "G2 Instance Ram": ("ram", "g2"),
    "A2 Instance Core": ("core", "a2"),
    "A2 Instance Ram": ("ram", "a2"),
    "Nvidia Tesla T4 GPU": ("gpu", "T4"),
    "Nvidia L4 GPU": ("gpu", "L4"),
    "Nvidia Tesla A100 GPU": ("gpu", "A100"),
}
_GCP_UNITS = {"core": "h", "ram": "GiBy.h", "gpu": "h"}
# Up to how much off an always-on box of the family gets by sustained use, from Google's
# sustained use discounts page (read 2026-12-12); a GPU on an N1 box gets N1's.
GCP_SUSTAINED_USE: dict[str, int] = {"n1": 30, "n2": 20, "n2d": 20}
_GCP_KEY_CHARS = re.compile(r"[!-~]+")

Log = Callable[[str], None]


def _quiet(_: str) -> None:
    return None


@dataclass(frozen=True)
class Cached:
    hosts: list[Host]
    date: str
    url: str
    region: str


@dataclass(frozen=True)
class InUse:
    """The clouds a self-hosted model is priced on, and the region. ``clouds`` None
    compares DEFAULT_CLOUDS. ``saved`` says the cloud came from `iterate setup`, and
    ``region_saved`` the region."""

    clouds: tuple[str, ...] | None
    region: str | None = None
    saved: bool = False
    region_saved: bool = False


@dataclass(frozen=True)
class TimmRow:
    model: str
    img_size: int
    param_count_m: float
    gmacs: float
    ms_batch1_cpu: float


@dataclass(frozen=True)
class GcpShape:
    """One machine of the shapes table. ``billed_vcpu`` is what it pays for, which on a
    shared-core E2 box is a part of the vCPUs it shows; ``vram_gb`` is per GPU."""

    name: str
    family: str
    vcpu: int
    billed_vcpu: float
    memory_gb: float
    gpu: str | None = None
    gpus: int = 0
    vram_gb: float | None = None


@dataclass(frozen=True)
class BurstShare:
    """What a box that pays for part of its CPU gets: ``share`` of all its vCPUs together,
    and what the cloud bills a vCPU-hour past it, None where it slows the box down to the
    share instead."""

    share: float
    usd_per_vcpu_hour: float | None = None


@dataclass(frozen=True)
class KeyCheck:
    """What one free call to Google's catalog said of a key: ``ok``, ``refused`` or
    ``unreachable``, with a plain reason for the last two. Never the key or the reply."""

    outcome: Literal["ok", "refused", "unreachable"]
    reason: str = ""


class GcpKeyRefusedError(ValueError):
    """Google refused the key. The message is plain and holds neither the key nor the
    reply's body."""


def today() -> str:
    return datetime.now(UTC).date().isoformat()


def cache_root() -> Path:
    return userconfig.cache_dir() / "prices"


def cache_path(cloud: str, region: str) -> Path:
    return cache_root() / f"{cloud}-{region}.json"


def timm_cache_path() -> Path:
    return cache_root() / "timm_sizes.json"


def shipped() -> Prices:
    """The snapshot shipped with this version of the package."""
    text = resources.files("iterate.core").joinpath(PRICES_FILE).read_text(encoding="utf-8")
    return Prices.model_validate_json(text)


def region_for(cloud: str, region: str | None) -> str:
    return region or DEFAULT_REGIONS[cloud]


def saved_cloud(config: Mapping[str, Any] | None = None) -> tuple[str, str] | None:
    """The cloud `iterate setup` saved and its region, the cloud's default when none is
    saved with it; None when no cloud is saved. ``config`` is the saved file, read here
    when not given. A cloud or a region the file holds that cannot be used is a
    ConfigError that names the file."""
    found = userconfig.load_user_config() if config is None else config
    cloud = str(found.get("cloud") or "").strip().lower()
    if not cloud:
        return None
    if cloud not in CLOUDS:
        raise userconfig.ConfigError(
            f"{userconfig.config_path()}: cloud has to be one of {' | '.join(CLOUDS)}, got "
            f"{found['cloud']!r}. Answer `iterate setup` again, or fix the file"
        )
    region = str(found.get("region") or "").strip()
    if region and not REGION.fullmatch(region):
        raise userconfig.ConfigError(
            f"{userconfig.config_path()}: region has to be one word of lowercase letters, "
            f"digits and dashes, got {found['region']!r}. Answer `iterate setup` again, or "
            "fix the file"
        )
    return cloud, region or DEFAULT_REGIONS[cloud]


def in_use(cloud: str | None, region: str | None, saved: tuple[str, str] | None) -> InUse:
    """The clouds and the region from --cloud and --region over the cloud setup saved:
    --cloud, then the saved cloud, then none, which compares DEFAULT_CLOUDS; --cloud all
    compares every cloud. The region is --region, then the saved one when the cloud in
    use is the saved cloud, then the cloud's default. Raises ValueError for a --cloud
    outside the list, for a --region with no one cloud to belong to, and for a --region
    that is not one word, since it names the cache file."""
    if region and not REGION.fullmatch(region):
        raise ValueError(
            f"--region has to be one word of lowercase letters, digits and dashes, got {region!r}"
        )
    if cloud is not None:
        name = cloud.strip().lower()
        if name == ALL:
            if region is not None:
                raise ValueError(
                    "--region needs one cloud, since each cloud names its regions; --cloud "
                    "all prices every cloud at its default region"
                )
            return InUse(CLOUDS)
        if name not in CLOUDS:
            raise ValueError(f"--cloud must be {' | '.join(CLOUDS)} | {ALL}, got {cloud!r}")
        if region is None and saved is not None and saved[0] == name:
            return InUse((name,), saved[1], region_saved=True)
        return InUse((name,), region)
    if saved is not None:
        return InUse((saved[0],), region or saved[1], saved=True, region_saved=region is None)
    if region is not None:
        raise ValueError(
            "--region needs --cloud, or a cloud saved by `iterate setup`, since each cloud "
            "names its regions"
        )
    return InUse(None)


def load(clouds: Sequence[str] | None = None, region: str | None = None) -> Prices:
    """The cache where it exists, the shipped file where it does not, and a source per
    cloud so the profile can say which it used. The shipped rows are for the default
    region, and the source says so even when another region was asked for."""
    base = shipped()
    hosts: list[Host] = []
    sources: dict[str, Source] = {}
    for cloud in clouds or DEFAULT_CLOUDS:
        where = region_for(cloud, region)
        cached = read_cache(cloud, where)
        if cached is not None:
            hosts.extend(cached.hosts)
            sources[cloud] = Source(
                kind="refreshed", date=cached.date, url=cached.url, region=where
            )
        else:
            hosts.extend(h for h in base.hosts if h.cloud == cloud)
            sources[cloud] = Source(
                kind="shipped", date=base.read_on(cloud), region=DEFAULT_REGIONS[cloud]
            )
    return base.model_copy(update={"hosts": hosts, "sources": sources})


def reread(
    clouds: Sequence[str] | None = None, region: str | None = None
) -> Callable[[], Prices | None]:
    """`load` for one run's clouds and region, read again only when a refresh has replaced
    one of their caches: the table on the first call and on the first call after each
    replacement, None on the calls between, which cost a stat per cloud."""
    seen: list[tuple[tuple[int, int, int] | None, ...]] = []

    def changed() -> Prices | None:
        wanted = clouds or DEFAULT_CLOUDS
        now = tuple(_stamp(cache_path(cloud, region_for(cloud, region))) for cloud in wanted)
        if seen and seen[0] == now:
            return None
        seen[:] = [now]
        return load(clouds, region)

    return changed


def _stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_ino, found.st_size, found.st_mtime_ns


# ─── the cache ───────────────────────────────────────────────────────────


def read_cache(cloud: str, region: str) -> Cached | None:
    path = cache_path(cloud, region)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        hosts = [Host.model_validate(row) for row in raw["hosts"]]
        date = str(raw["date"])
        datetime.fromisoformat(date)
        return Cached(hosts=hosts, date=date, url=str(raw["url"]), region=region)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_cache(cloud: str, region: str, hosts: Sequence[Host], url: str) -> Path:
    body = {
        "cloud": cloud,
        "region": region,
        "date": today(),
        "url": url,
        "hosts": [h.model_dump() for h in hosts],
    }
    return _write_atomic(cache_path(cloud, region), json.dumps(body, indent=1))


def _write_atomic(path: Path, text: str) -> Path:
    """A reader in another thread, or a run ending mid-write, sees the old file or the
    new one and never a truncated one. Each writer writes a part file of its own, so two
    writers of one list, a run's child and `iterate prices refresh` say, never move each
    other's half-written file into place, and a write that fails leaves no part file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}-{os.urandom(4).hex()}.part")
    try:
        part.write_text(text, encoding="utf-8")
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return path


def cache_age(cloud: str, region: str) -> timedelta | None:
    """How old the cache is, or None when there is none or its date cannot be read."""
    cached = read_cache(cloud, region)
    if cached is None:
        return None
    try:
        written = datetime.fromisoformat(cached.date).date()
    except ValueError:
        return None
    return datetime.now(UTC).date() - written


def is_stale(cloud: str, region: str) -> bool:
    """A day old, unreadable, or dated in the future: all of them call for a refresh."""
    age = cache_age(cloud, region)
    return age is None or age < timedelta(0) or age >= STALE_AFTER


# ─── AWS: a 300 MB file, streamed and reduced ────────────────────────────


def reduce_aws(rows: Iterable[Mapping[str, str]], *, region: str, read_on: str) -> list[Host]:
    """On-demand, Linux, shared tenancy, nothing pre-installed, current generation, priced
    by the hour in dollars; the cheapest row per instance type when there are several. A
    fraction of a GPU, or an accelerator that is not a GPU, cannot be sized and is dropped."""
    url = AWS_CSV_URL.format(region=region)
    best: dict[str, Host] = {}
    for r in rows:
        if (r.get("TermType"), r.get("Operating System"), r.get("Tenancy")) != (
            "OnDemand",
            "Linux",
            "Shared",
        ):
            continue
        if r.get("Pre Installed S/W") != "NA" or r.get("CapacityStatus") != "Used":
            continue
        if r.get("Unit") != "Hrs" or r.get("Currency", "USD") != "USD":
            continue
        if r.get("Current Generation") != "Yes" or not r.get("Instance Type"):
            continue
        try:
            price = float(r.get("PricePerUnit") or 0)
            vcpu = int(r.get("vCPU") or 0)
            accelerators = float(r.get("GPU") or 0)
        except ValueError:
            continue
        memory = _gb(r.get("Memory"))
        if price <= 0 or vcpu <= 0 or memory is None:
            continue
        name = str(r["Instance Type"])
        family_kind = r.get("Instance Family")
        if not accelerators and family_kind and family_kind not in AWS_CPU_FAMILIES:
            continue
        kind: Kind = "gpu" if accelerators else "cpu"
        vram: float | None = None
        rate: float | None = None
        if accelerators:
            if accelerators < 1:
                continue
            gpus = int(accelerators)
            known = AWS_GPU_FAMILIES.get(name.split(".")[0])
            if known is None:
                continue
            model, table_vram = known
            vram = _gb(r.get("GPU Memory")) or table_vram
            # The list gives the memory of all the GPUs together; one model runs on one.
            if gpus > 1 and vram > table_vram * 1.5:
                vram = vram / gpus
            if model == "T4":
                rate = T4_RESNET50_224_MS
        host = Host(
            cloud="aws",
            name=name,
            kind=kind,
            region=region,
            vcpu=vcpu,
            memory_gb=memory,
            vram_gb=vram,
            usd_per_hour=price,
            resnet50_224_ms=rate,
            source=url,
            read_on=read_on,
            note=f"{r.get('Location', region)}, on-demand Linux, from AWS's own price list",
        )
        if name not in best or price < (best[name].usd_per_hour or 0):
            best[name] = host
    return sorted(best.values(), key=lambda h: (h.usd_per_hour or 0, h.name))


def _stream_csv_rows(response: httpx.Response, *, skip: int = 5) -> Iterator[dict[str, str]]:
    """AWS's file opens with metadata lines before the header. The header is found by
    its first column, `SKU`, so an extra line of metadata does not shift every field."""
    lines = response.iter_lines()
    header: str | None = None
    for _ in range(skip + 5):
        line = next(lines, None)
        if line is None:
            return
        if line.lstrip('"').startswith("SKU"):
            header = line
            break
    if header is None:
        return
    yield from csv.DictReader(_chain(header, lines))


def _chain(first: str, rest: Iterator[str]) -> Iterator[str]:
    yield first
    yield from rest


def refresh_aws(
    region: str | None = None, *, client: httpx.Client | None = None, log: Log = _quiet
) -> Path:
    where = region_for("aws", region)
    url = AWS_CSV_URL.format(region=where)
    log(f"aws {where}: fetching AWS's own price list ({url}), about 300 MB, streamed")
    own = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    try:
        with own.stream("GET", url) as response:
            response.raise_for_status()
            hosts = reduce_aws(_stream_csv_rows(response), region=where, read_on=today())
    finally:
        if client is None:
            own.close()
    if not hosts:
        raise ValueError(f"aws {where}: the list reduced to no machines; the old cache stands")
    path = write_cache("aws", where, hosts, url)
    log(f"aws {where}: {len(hosts)} machines, refreshed {today()}")
    return path


# ─── Azure: an open API, specs from the SKU name ─────────────────────────


@dataclass(frozen=True)
class AzureSpec:
    vcpu: int
    memory_gb: float
    gpu: str | None = None
    vram_gb: float | None = None


def azure_specs(sku: str) -> AzureSpec | None:
    """What Azure's naming convention says about a SKU, or None for a family this table
    does not know, a size code that is not a vCPU count, or a fraction of a GPU."""
    found = _AZURE_SKU.match(sku)
    if found is None or found.group("constrained"):
        return None
    family, vcpu = found.group("family"), int(found.group("vcpu"))
    letters, accel = found.group("letters") or "", found.group("accel")
    version = found.group("version")
    if family == "B" and not version:
        memory = AZURE_B_SERIES_GB.get(f"B{vcpu}{letters}")
        return None if memory is None else AzureSpec(vcpu=vcpu, memory_gb=memory)
    if accel:
        gpu = AZURE_GPUS.get((family, accel))
        if gpu is None or vcpu not in gpu[3]:
            return None
        model, vram, per_vcpu, _ = gpu
        return AzureSpec(vcpu=vcpu, memory_gb=round(vcpu * per_vcpu, 1), gpu=model, vram_gb=vram)
    if family == "D" and version in (None, "2"):
        return None
    gb = AZURE_GB_PER_VCPU.get(family)
    if gb is None:
        return None
    if family.startswith("D") and "l" in letters:
        gb = 2.0
    if family == "F" and version == "6":
        gb = 8.0 if "m" in letters else 4.0
    return AzureSpec(vcpu=vcpu, memory_gb=vcpu * gb)


def reduce_azure(
    items: Iterable[Mapping[str, Any]], *, region: str, read_on: str
) -> tuple[list[Host], int]:
    """Linux, pay as you go, priced by the hour; Spot, Low Priority and Windows rows
    dropped; the cheapest meter per SKU. Returns the hosts and how many SKUs were dropped
    because the name could not be sized."""
    best: dict[str, float] = {}
    for item in items:
        sku = str(item.get("armSkuName") or "")
        name = str(item.get("skuName") or "")
        if not sku.startswith("Standard_") or item.get("type") != "Consumption":
            continue
        if item.get("unitOfMeasure") != "1 Hour" or "Windows" in str(item.get("productName")):
            continue
        if "Spot" in name or "Low Priority" in name:
            continue
        price = float(item.get("retailPrice") or 0)
        if price <= 0:
            continue
        best[sku] = min(best.get(sku, price), price)
    hosts: list[Host] = []
    unknown = 0
    for sku, price in best.items():
        spec = azure_specs(sku)
        if spec is None:
            unknown += 1
            continue
        hosts.append(
            Host(
                cloud="azure",
                name=sku.removeprefix("Standard_"),
                kind="gpu" if spec.gpu else "cpu",
                region=region,
                vcpu=spec.vcpu,
                memory_gb=spec.memory_gb,
                vram_gb=spec.vram_gb,
                usd_per_hour=price,
                resnet50_224_ms=T4_RESNET50_224_MS if spec.gpu == "T4" else None,
                source=AZURE_API_URL,
                read_on=read_on,
                note=f"{region}, pay as you go Linux, from Azure's retail price API; "
                "specs read from the SKU name",
            )
        )
    return sorted(hosts, key=lambda h: (h.usd_per_hour or 0, h.name)), unknown


def _azure_pages(client: httpx.Client, region: str) -> Iterator[list[dict[str, Any]]]:
    params = {
        "$filter": "serviceName eq 'Virtual Machines' and "
        f"armRegionName eq '{region}' and priceType eq 'Consumption'"
    }
    response = client.get(AZURE_API_URL, params=params)
    response.raise_for_status()
    page = response.json()
    yield list(page.get("Items") or [])
    for _ in range(MAX_AZURE_PAGES):
        link = page.get("NextPageLink")
        if not link:
            return
        response = client.get(link)
        response.raise_for_status()
        page = response.json()
        yield list(page.get("Items") or [])
    raise ValueError(f"azure {region}: more than {MAX_AZURE_PAGES} pages; stopping short")


def refresh_azure(
    region: str | None = None, *, client: httpx.Client | None = None, log: Log = _quiet
) -> Path:
    where = region_for("azure", region)
    own = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    items: list[dict[str, Any]] = []
    pages = 0
    try:
        for page in _azure_pages(own, where):
            items.extend(page)
            pages += 1
    finally:
        if client is None:
            own.close()
    hosts, unknown = reduce_azure(items, region=where, read_on=today())
    if not hosts:
        raise ValueError(f"azure {where}: the API gave no machines; the old cache stands")
    path = write_cache("azure", where, hosts, AZURE_API_URL)
    log(
        f"azure {where}: {len(hosts)} machines from Azure's retail price API, {pages} pages, "
        f"refreshed {today()}; {unknown} SKUs dropped, their names could not be sized"
    )
    return path


def refresh_azure_in_background(region: str | None = None) -> threading.Thread | None:
    """Started at the top of a run when the Azure cache is a day old: the run ends an hour
    later and prices against today. Silent, daemon, never blocks, and a failure leaves the
    old cache or the shipped rows in place."""
    where = region_for("azure", region)
    if not is_stale("azure", where):
        return None

    def work() -> None:
        try:
            refresh_azure(where)
        except Exception:
            return

    thread = threading.Thread(target=work, name="iterate-prices-azure", daemon=True)
    thread.start()
    return thread


# ─── GCP: a catalog read with a key, machines built from a shapes table ────


def gcp_key(settings: Any | None = None) -> tuple[str | None, str]:
    """The key GCP's catalog is read with and where it came from: GCP_PRICING_API_KEY in
    the environment or the project's .env, then the key `iterate setup` saved; (None, "")
    when there is neither. Never GOOGLE_API_KEY, which Gemini's library reads first."""
    found = getattr(
        settings if settings is not None else get_settings(), "gcp_pricing_api_key", None
    )
    if found and str(found).strip():
        return str(found).strip(), GCP_KEY_ENV
    try:
        saved = userconfig.load_user_config().get(userconfig.GCP_PRICING_KEY)
    except userconfig.ConfigError:
        return None, ""
    if saved and str(saved).strip():
        return str(saved).strip(), "the saved config"
    return None, ""


def gcp_cached() -> str | None:
    """What a run reads for GCP where a refresh cached it, in words: each region's cache
    and its date, else the shipped rows; None when there is no GCP cache."""
    root = cache_root()
    paths = sorted(root.glob("gcp-*.json")) if root.exists() else []
    found = [c for p in paths if (c := read_cache("gcp", p.stem.removeprefix("gcp-")))]
    if not found:
        return None
    each = " and ".join(f"{c.date} in {c.region}" for c in found)
    return (
        f"the {'caches' if len(found) > 1 else 'cache'} of {each}, else the shipped rows of "
        f"{shipped().read_on('gcp')}"
    )


def _shipped_rows(file: str) -> csv.DictReader[str]:
    """The rows of a table shipped beside the price file, whose # lines say where it was
    read."""
    text = resources.files("iterate.core").joinpath(file).read_text(encoding="utf-8")
    return csv.DictReader(line for line in text.splitlines() if line and not line.startswith("#"))


def gcp_shapes() -> list[GcpShape]:
    """The machines a GCP refresh prices, from the table shipped beside the price file."""
    return [
        GcpShape(
            name=r["name"],
            family=r["family"],
            vcpu=int(r["vcpu"]),
            billed_vcpu=float(r["billed_vcpu"]),
            memory_gb=float(r["memory_gb"]),
            gpu=r["gpu"] or None,
            gpus=int(r["gpus"] or 0),
            vram_gb=float(r["vram_gb"]) if r["vram_gb"] else None,
        )
        for r in _shipped_rows(GCP_SHAPES_FILE)
    ]


def gcp_gpu_regions() -> dict[str, frozenset[str]]:
    """The regions Google offers each GPU of the shapes table in, from the table shipped
    beside it, read from Google's GPU regions page."""
    return {r["gpu"]: frozenset(r["regions"].split()) for r in _shipped_rows(GCP_GPU_REGIONS_FILE)}


def reduce_gcp(
    skus: Iterable[Mapping[str, Any]], *, region: str, read_on: str, log: Log = _quiet
) -> list[Host]:
    """Every machine of the shapes table priced from the region's plain on-demand USD
    rates: billed vCPUs times the core rate, plus GB times the RAM rate, plus GPUs times
    the GPU's rate. A family or a GPU with no rate in the region gets no row, and so does
    a GPU Google does not offer there, and the log names it. Two SKUs giving one rate keep
    the higher, so the wall never under-prices. The SKUs are read once, as they come, so a
    walk never holds more than a page."""
    rates: dict[tuple[str, str], float] = {}
    for sku in skus:
        found = _gcp_rate(sku, region, log)
        if found is not None:
            part, name, price = found
            rates[part, name] = max(price, rates.get((part, name), price))
    hosts: list[Host] = []
    dropped: dict[str, None] = {}
    offered = gcp_gpu_regions()
    for shape in gcp_shapes():
        core, ram = rates.get(("core", shape.family)), rates.get(("ram", shape.family))
        gpu = rates.get(("gpu", shape.gpu)) if shape.gpu else 0.0
        if core is None or ram is None:
            what = " or ".join(p for p, r in (("core", core), ("RAM", ram)) if r is None)
            dropped[f"{shape.family} dropped, no on-demand {what} rate"] = None
        elif shape.gpu and region not in offered.get(shape.gpu, frozenset()):
            dropped[f"the {shape.gpu} boxes dropped, Google offers no {shape.gpu}"] = None
        elif gpu is None:
            dropped[f"the {shape.gpu} boxes dropped, no on-demand {shape.gpu} rate"] = None
        else:
            hosts.append(_gcp_host(shape, core, ram, gpu, region=region, read_on=read_on))
    for why in dropped:
        log(f"gcp {region}: {why} in this region")
    return sorted(hosts, key=lambda h: (h.usd_per_hour or 0, h.name))


def _gcp_rate(sku: Mapping[str, Any], region: str, log: Log) -> tuple[str, str, float] | None:
    """The part (core, ram or gpu), the family or GPU, and the dollars an hour one SKU
    gives in the region, or None when it is not a plain on-demand rate there."""
    description = str(sku.get("description") or "")
    head, running, _ = description.partition(" running in ")
    known = GCP_SKU_HEADS.get(head) if running else None
    category = sku.get("category") or {}
    if known is None or region not in (sku.get("serviceRegions") or ()):
        return None
    if category.get("resourceFamily") != "Compute" or category.get("usageType") != "OnDemand":
        return None
    part, name = known
    try:
        expression = sku["pricingInfo"][0]["pricingExpression"]
        unit = expression["usageUnit"]
        first = next(
            (t for t in expression["tieredRates"] if not float(t.get("startUsageAmount") or 0)),
            None,
        )
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        log(f"gcp {region}: {description} skipped, its price cannot be read")
        return None
    if unit != _GCP_UNITS[part]:
        log(f"gcp {region}: {description} skipped, priced per {unit}, not per {_GCP_UNITS[part]}")
        return None
    price = _usd(first.get("unitPrice")) if first is not None else None
    if price is None or price <= 0:
        log(f"gcp {region}: {description} skipped, its first tier is not a paid USD rate")
        return None
    return part, name, price


def _usd(price: Any) -> float | None:
    if not isinstance(price, Mapping) or price.get("currencyCode", "USD") != "USD":
        return None
    try:
        return int(price.get("units") or 0) + int(price.get("nanos") or 0) / 1e9
    except (TypeError, ValueError):
        return None


def _gcp_host(
    shape: GcpShape, core: float, ram: float, gpu: float, *, region: str, read_on: str
) -> Host:
    note = f"{region}, on-demand, from Google's Cloud Billing catalog"
    if shape.billed_vcpu != shape.vcpu:
        note += f"; a shared core: {shape.vcpu} vCPUs shown, {shape.billed_vcpu:g} billed"
    if off := GCP_SUSTAINED_USE.get(shape.family):
        note += (
            f"; an always-on box gets up to {off}% off by sustained use, not applied, so "
            "the wall never under-prices"
        )
    price = shape.billed_vcpu * core + shape.memory_gb * ram + shape.gpus * gpu
    return Host(
        cloud="gcp",
        name=shape.name,
        kind="gpu" if shape.gpu else "cpu",
        region=region,
        vcpu=shape.vcpu,
        memory_gb=shape.memory_gb,
        vram_gb=shape.vram_gb,
        usd_per_hour=round(price, 6),
        resnet50_224_ms=T4_RESNET50_224_MS if shape.gpu == "T4" else None,
        source=GCP_SKUS_URL,
        read_on=read_on,
        note=note,
    )


def _gcp_client(timeout: httpx.Timeout) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def _gcp_reply(client: httpx.Client, key: str, params: Mapping[str, str]) -> httpx.Response:
    # The key rides in a header, and httpx keeps a custom header on a redirect to
    # another host, so a redirect is answered, never followed.
    return client.get(
        GCP_SKUS_URL, params=params, headers={GCP_KEY_HEADER: key}, follow_redirects=False
    )


def _gcp_refusal(response: httpx.Response) -> str | None:
    """Why Google refused the key, in one plain line, or None when it did not. The body
    is read to tell a bad key from a bad request, and never repeated."""
    status = response.status_code
    if status == 403:
        return (
            "Google refused the key (HTTP 403): the Cloud Billing API must be enabled on "
            "the key's project, and the key restricted to that API"
        )
    body = response.text if status == 400 else ""
    if status == 401 or "API_KEY_INVALID" in body or "API key not valid" in body:
        return f"Google refused the key (HTTP {status}): it is not a valid API key"
    if "API_KEY_EXPIRED" in body or "API key expired" in body:
        return "Google refused the key (HTTP 400): it has expired; renew it or make a new one"
    if "API_KEY" in body or "API key" in body:
        return "Google refused the key (HTTP 400)"
    return None


def _gcp_pages(client: httpx.Client, key: str, log: Log) -> Iterator[Mapping[str, Any]]:
    """The SKUs page by page, each page let go before the next is asked for."""
    token = ""
    for number in range(1, MAX_GCP_PAGES + 1):
        params = {"pageSize": str(GCP_PAGE_SIZE), "currencyCode": "USD"}
        if token:
            params["pageToken"] = token
        response = _gcp_reply(client, key, params)
        if (refused := _gcp_refusal(response)) is not None:
            raise GcpKeyRefusedError(refused)
        if response.status_code != 200:
            raise ValueError(f"Google's catalog answered HTTP {response.status_code}")
        try:
            page = response.json()
        except ValueError:
            raise ValueError("Google's catalog answered with a page that is not JSON") from None
        # Protobuf's JSON leaves out an empty list, and Google may send an empty page
        # before the end (AIP-158), so only the token ends the walk.
        skus = page.get("skus", []) if isinstance(page, dict) else None
        if not isinstance(skus, list):
            raise ValueError(f"page {number} of Google's catalog holds no list of SKUs")
        log(f"gcp: page {number} ({len(skus):,} SKUs)")
        token = str(page.get("nextPageToken") or "")
        del page, response
        yield from skus
        del skus
        if not token:
            return
    raise ValueError(f"gcp: more than {MAX_GCP_PAGES} pages; stopping short")


def refresh_gcp(
    region: str | None = None,
    *,
    key: str,
    client: httpx.Client | None = None,
    log: Log = _quiet,
) -> Path:
    """Walk Google's catalog of Compute Engine SKUs and price the shapes table for the
    region. The key goes in a header only, so no URL, log line, error or cache holds it."""
    where = region_for("gcp", region)
    if not key:
        raise ValueError(f"gcp {where}: no key; {GCP_LIVE_HOW}")
    if not _GCP_KEY_CHARS.fullmatch(key):
        raise GcpKeyRefusedError("the key holds a space or a sign no API key has")
    log(
        f"gcp {where}: reading Google's Cloud Billing catalog ({GCP_SKUS_URL}), about 45 MB "
        f"in pages of {GCP_PAGE_SIZE:,} SKUs"
    )
    own = client or _gcp_client(TIMEOUT)
    try:
        hosts = reduce_gcp(_gcp_pages(own, key, log), region=where, read_on=today(), log=log)
    finally:
        if client is None:
            own.close()
    if not hosts:
        raise ValueError(
            f"gcp {where}: the catalog priced no machine in this region (is its name "
            "right?); the old cache stands"
        )
    path = write_cache("gcp", where, hosts, GCP_SKUS_URL)
    log(
        f"gcp {where}: {len(hosts)} machines from Google's Cloud Billing catalog, refreshed {today()}"
    )
    return path


def check_gcp_key(key: str, *, client: httpx.Client | None = None) -> KeyCheck:
    """One free call that asks Google's catalog for one SKU, to see whether it takes the
    key. No answer, or an answer that is not about the key, is ``unreachable``."""
    if not _GCP_KEY_CHARS.fullmatch(key):
        return KeyCheck(
            "refused", "a Google API key is one word of letters, digits and signs, with no spaces"
        )
    own = client or _gcp_client(GCP_CHECK_TIMEOUT)
    try:
        response = _gcp_reply(own, key, {"pageSize": "1"})
    except httpx.HTTPError as exc:
        return KeyCheck("unreachable", f"no answer from Google's catalog ({type(exc).__name__})")
    finally:
        if client is None:
            own.close()
    if (refused := _gcp_refusal(response)) is not None:
        return KeyCheck("refused", refused)
    if response.status_code != 200:
        return KeyCheck("unreachable", f"Google's catalog answered HTTP {response.status_code}")
    return KeyCheck("ok")


# ─── GCP and AWS at the start of a run: a child process at the lowest priority ──

_DOWNLOAD = {"gcp": "about 45 MB", "aws": "about 300 MB"}
# Lowered in the child before it imports anything: a preexec_fn is not safe in a process
# that runs threads, as a run does. A Mac refuses to lower what is at the lowest already.
_LOWEST_PRIORITY = (
    "import contextlib, os\n"
    "with contextlib.suppress(AttributeError, PermissionError):\n"
    "    os.nice(19)\n"
)
_REFRESH = "import sys\nfrom iterate.core import prices\nprices._refresh_in_child(sys.argv[1:])\n"


def refresh_aws_and_gcp_in_background(
    clouds: Sequence[str] | None, region: str | None, *, log: Log = _quiet
) -> subprocess.Popen[bytes] | None:
    """Started at the top of a run, beside Azure's thread: GCP's catalog and AWS's file,
    for the clouds the run prices on, each whose cache for the region is a day old or
    missing, GCP only with a key. One child process fetches them in turn at the lowest
    priority, since AWS's reduce parses the whole file and a thread here could not be set
    below the run's own work. Its output goes nowhere and a failure leaves what was
    cached. The run never waits for it, and a run that ends first leaves it to finish, so
    the next run reads what it fetched. ``log`` hears one line for each list it fetches.
    None when there is nothing to fetch or the child could not start."""
    jobs: list[tuple[str, str]] = []
    for cloud in ("gcp", "aws"):
        where = region_for(cloud, region)
        if cloud not in (clouds or DEFAULT_CLOUDS) or not is_stale(cloud, where):
            continue
        if cloud == "gcp" and gcp_key()[0] is None:
            continue
        jobs.append((cloud, where))
    if not jobs:
        return None
    child = _start_refresh(jobs)
    if child is not None:
        for cloud, where in jobs:
            log(f"prices: fetching the {cloud} {where} list in the background, {_DOWNLOAD[cloud]}")
    return child


def _start_refresh(jobs: Sequence[tuple[str, str]]) -> subprocess.Popen[bytes] | None:
    # -P keeps the working folder off the child's import path, so a folder there named
    # iterate cannot stand in for the package. A session of its own keeps the Ctrl-C a
    # terminal sends the run's whole process group, the run's graceful stop, off it.
    argv = [sys.executable, "-P", "-c", _LOWEST_PRIORITY + _REFRESH]
    try:
        return subprocess.Popen(
            [*argv, *(f"{cloud}:{where}" for cloud, where in jobs)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return None


def _refresh_in_child(jobs: Sequence[str]) -> None:
    """What the child runs: each ``cloud:region`` in turn, GCP with the key `gcp_key`
    finds, a failure leaving that list's cache as it was and the next list still fetched."""
    for job in jobs:
        cloud, _, region = job.partition(":")
        try:
            if cloud == "aws":
                refresh_aws(region)
            elif cloud == "gcp" and (key := gcp_key()[0]) is not None:
                refresh_gcp(region, key=key)
        except Exception:
            continue


# ─── the boxes that pay for a share of their CPU ─────────────────────────


@functools.cache
def burst_shares() -> Mapping[tuple[str, str], BurstShare]:
    """Each of them by cloud and name, from the table shipped beside the price file. Read
    when a price is worked out and never kept in a cached list, so a list an older version
    saved is priced by it too."""
    return {
        (r["cloud"], r["name"]): BurstShare(
            share=float(r["share"]),
            usd_per_vcpu_hour=float(r["usd_per_vcpu_hour"]) if r["usd_per_vcpu_hour"] else None,
        )
        for r in _shipped_rows(BURST_SHARES_FILE)
    }


def share_known(host: Host) -> bool:
    """False for an AWS T or an Azure B box the table does not list: it pays for a share
    of its CPU that was never read, so pricing it as a whole box would be too low."""
    named = _BURST_NAMES.get(host.cloud)
    return (
        host.kind != "cpu"
        or named is None
        or named.match(host.name) is None
        or (host.cloud, host.name) in burst_shares()
    )


# ─── timm: every network's size at batch 1 ───────────────────────────────


def reduce_timm(rows: Iterable[Mapping[str, str]]) -> list[TimmRow]:
    out: list[TimmRow] = []
    for r in rows:
        try:
            if int(r.get("infer_batch_size") or 1) != 1:
                continue
            row = TimmRow(
                model=str(r["model"]),
                img_size=int(r["infer_img_size"]),
                param_count_m=float(r["param_count"]),
                gmacs=float(r["infer_gmacs"]),
                ms_batch1_cpu=float(r["infer_step_time"]),
            )
        except (KeyError, ValueError):
            continue
        if row.img_size > 0 and row.ms_batch1_cpu > 0:
            out.append(row)
    return out


def refresh_timm(*, client: httpx.Client | None = None, log: Log = _quiet) -> Path:
    own = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    try:
        response = own.get(TIMM_CSV_URL)
        response.raise_for_status()
        rows = reduce_timm(csv.DictReader(response.text.splitlines()))
    finally:
        if client is None:
            own.close()
    if not rows:
        raise ValueError("timm: the table gave no networks; the old cache stands")
    body = {"date": today(), "url": TIMM_CSV_URL, "rows": [row.__dict__ for row in rows]}
    path = _write_atomic(timm_cache_path(), json.dumps(body))
    log(
        f"timm: {len(rows)} rows over {len(_by_name(rows))} networks from timm's published "
        f"table, refreshed {today()}"
    )
    return path


def timm_sizes() -> tuple[dict[str, list[TimmRow]], Source]:
    """Every network timm measured, by name, from the cache when it exists and the
    shipped copy when it does not, with where it came from."""
    path = timm_cache_path()
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            rows = [TimmRow(**row) for row in raw["rows"]]
            if rows:
                return _by_name(rows), Source(
                    kind="refreshed", date=str(raw["date"]), url=str(raw["url"])
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass
    text = resources.files("iterate.core").joinpath(TIMM_FILE).read_text(encoding="utf-8")
    rows = []
    for r in csv.DictReader(text.splitlines()):
        try:
            rows.append(
                TimmRow(
                    model=r["model"],
                    img_size=int(r["img_size"]),
                    param_count_m=float(r["param_count_m"]),
                    gmacs=float(r["gmacs"]),
                    ms_batch1_cpu=float(r["ms_batch1_cpu"]),
                )
            )
        except (KeyError, ValueError):
            continue
    return _by_name(rows), Source(kind="shipped", date=TIMM_READ_ON, url=TIMM_CSV_URL)


def _by_name(rows: Iterable[TimmRow]) -> dict[str, list[TimmRow]]:
    out: dict[str, list[TimmRow]] = {}
    for row in rows:
        if row.img_size > 0:
            out.setdefault(row.model, []).append(row)
    return out


# ─── the two commands ────────────────────────────────────────────────────


def refresh(cloud: str | None, region: str | None, *, log: Log, region_saved: bool = False) -> None:
    """`iterate prices refresh`: timm first, then the clouds smallest first (Azure's
    pages, GCP's 45 MB of pages, AWS's 300 MB file), so a failure on a big one never
    costs the small ones. GCP is read only with a key. ``region_saved`` says the region
    is the one `iterate setup` saved, not a --region flag."""
    wanted = (cloud,) if cloud else CLOUDS
    failures: list[str] = []

    def step(name: str, work: Callable[[], object]) -> None:
        try:
            work()
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            log(f"{name}: not refreshed ({type(exc).__name__}: {exc}); what was cached stands")

    log(f"timm: fetching timm's published table ({TIMM_CSV_URL})")
    step("timm", lambda: refresh_timm(log=log))
    if "azure" in wanted:
        step("azure", lambda: refresh_azure(region, log=log))
    if "gcp" in wanted:
        key, source = gcp_key()
        if key is not None:
            live: str = key

            def gcp() -> None:
                try:
                    refresh_gcp(region, key=live, log=log)
                except GcpKeyRefusedError as exc:
                    raise GcpKeyRefusedError(f"{exc} (the key from {source})") from None

            step("gcp", gcp)
        elif (cached := read_cache("gcp", region_for("gcp", region))) is not None:
            log(
                f"gcp {region_for('gcp', region)}: the cache of {cached.date} stands "
                f"({len(cached.hosts)} machines), since no key is set; {GCP_LIVE_HOW}"
            )
        else:
            rows = [h for h in shipped().hosts if h.cloud == "gcp"]
            note = ""
            if region and not region_saved:
                note = f" (--region {region} does not apply; the shipped rows are us-central1)"
            elif region and region != DEFAULT_REGIONS["gcp"]:
                note = f" (iterate setup saved {region}; the shipped rows are us-central1)"
            log(
                f"gcp: shipped rows stand ({len(rows)} machines, {shipped().read_on('gcp')}), "
                f"since no key is set; {GCP_LIVE_HOW}{note}"
            )
    if "aws" in wanted:
        step("aws", lambda: refresh_aws(region, log=log))
    if failures:
        raise ValueError("; ".join(failures))


def describe() -> list[str]:
    """`iterate prices show`: what the Pricer would read right now, per cloud and region."""
    base = shipped()
    lines: list[str] = []
    root = cache_root()
    for cloud in CLOUDS:
        rows = [h for h in base.hosts if h.cloud == cloud]
        cached_files = sorted(root.glob(f"{cloud}-*.json")) if root.exists() else []
        if not cached_files:
            default = DEFAULT_REGIONS[cloud]
            how = f"run `iterate prices refresh --cloud {cloud}`"
            if cloud == "gcp":
                key, key_from = gcp_key()
                how = (
                    f"a key is set ({key_from}), so {how}" if key else f"{GCP_LIVE_HOW}, then {how}"
                )
            lines.append(
                f"{cloud} {default}: shipped rows ({len(rows)} machines, "
                f"{base.read_on(cloud)}); {how}"
            )
            continue
        for path in cached_files:
            region = path.stem.removeprefix(f"{cloud}-")
            cached = read_cache(cloud, region)
            if cached is None:
                lines.append(f"{cloud} {region}: a cache that cannot be read; refresh it")
                continue
            lines.append(
                f"{cloud} {region}: {len(cached.hosts)} machines, refreshed {cached.date} "
                f"from {cached.url}"
            )
        if cloud == "gcp" and gcp_key()[0] is None:
            lines.append(
                f"gcp: no key is set, so a refresh leaves these as they are; {GCP_LIVE_HOW}"
            )
    sizes, source = timm_sizes()
    lines.append(
        f"timm: {sum(len(v) for v in sizes.values())} rows over {len(sizes)} networks, {source.kind} {source.date}"
    )
    lines.append(
        "api models: none stored; a prompt run reads its model's price live from the "
        "provider's own page (anthropic, openai, groq, together, deepseek) when it starts"
    )
    return lines


def _gb(value: str | None) -> float | None:
    if not value:
        return None
    found = _GB.search(value.replace(",", ""))
    return float(found.group(1)) if found else None


__all__ = [
    "ALL",
    "AWS_CSV_URL",
    "AZURE_API_URL",
    "CLOUDS",
    "DEFAULT_CLOUDS",
    "DEFAULT_REGIONS",
    "GCP_KEY_ENV",
    "GCP_LIVE_HOW",
    "GCP_SKUS_URL",
    "REGION",
    "TIMM_CSV_URL",
    "AzureSpec",
    "BurstShare",
    "Cached",
    "GcpKeyRefusedError",
    "GcpShape",
    "InUse",
    "KeyCheck",
    "TimmRow",
    "azure_specs",
    "burst_shares",
    "cache_path",
    "check_gcp_key",
    "describe",
    "gcp_cached",
    "gcp_gpu_regions",
    "gcp_key",
    "gcp_shapes",
    "in_use",
    "is_stale",
    "load",
    "read_cache",
    "reduce_aws",
    "reduce_azure",
    "reduce_gcp",
    "reduce_timm",
    "refresh",
    "refresh_aws",
    "refresh_aws_and_gcp_in_background",
    "refresh_azure",
    "refresh_azure_in_background",
    "refresh_gcp",
    "refresh_timm",
    "region_for",
    "reread",
    "saved_cloud",
    "share_known",
    "shipped",
    "timm_sizes",
    "write_cache",
]
