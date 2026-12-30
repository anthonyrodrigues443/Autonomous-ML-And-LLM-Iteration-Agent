"""The Pricer: what a run's winner costs to serve, from facts the run already has.

Pure arithmetic over the price table `load_prices` assembles, the clouds' cached lists
where a refresh exists and the shipped snapshot where not. It never reads an
abstract or asks a model, so it cannot invent a price, and it never imports torch, so
it runs on the host after every family. Three facts builders read the
winner: a table pipeline by the classes it named, an image recipe by its weights and
multiply-adds through the layer grammar, a prompt by its model and the tokens it used.
`profile` turns facts and a request rate into the cheapest machine or API, the monthly
cost, and a basis line for every number. `Wall` is the serving budget as a wall: it
prices what a run is about to brief, and what it just ran, and says which fit. The
objective stays the score; the wall only decides what is in the running.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from iterate.core import codegen, dossier, tuning
from iterate.schemas.serving import (
    CpuReference,
    Host,
    HostCost,
    Kind,
    Prices,
    ServingFacts,
    ServingProfile,
    money,
)
from iterate.targets import layers

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from iterate.core.prices import BurstShare
    from iterate.schemas.experiment import Experiment

log = logging.getLogger(__name__)

HOURS_PER_MONTH = 730
DEFAULT_REQUESTS_PER_HOUR = 1000
FLOAT_BYTES = 4
GB = 2**30
# A torch process serving one network keeps about this much beside the weights.
RUNTIME_GB = 1.0
# A local LLM at 4-bit: about 0.6 GB per billion weights, plus room for the context.
LLM_GB_PER_BILLION = 0.6
LLM_HEADROOM_GB = 2.0
# One request uses about two threads, so a bigger box serves one worker per two vCPUs.
THREADS_PER_REQUEST = 2

# Weights and multiply-adds per image at 224 px: torchvision's model table, read
# 2026-09-25, and the weights checked against the built network on torchvision 0.29.
BACKBONE_SIZES: dict[str, tuple[int, int]] = {
    "resnet18": (11_689_512, 1_814_000_000),
    "resnet50": (25_557_032, 4_089_000_000),
    "convnext_tiny": (28_589_128, 4_456_000_000),
}
REFERENCE_BACKBONE = "resnet50"
REFERENCE_SIZE = 224

# What a class name says about how the pipeline predicts, slowest family first, because
# the heaviest family named on the winning cell prices the winner.
ESTIMATOR_FAMILIES: dict[str, tuple[str, ...]] = {
    "tree_ensemble": ("RandomForest", "ExtraTrees", "Bagging", "DecisionTree"),
    "boosting": ("HistGradientBoosting", "GradientBoosting", "AdaBoost", "LGBM", "XGB", "CatBoost"),
    "nearest_neighbours": (
        "KNeighborsClassifier",
        "KNeighborsRegressor",
        "RadiusNeighborsClassifier",
        "RadiusNeighborsRegressor",
    ),
    "svm": ("SVC", "SVR", "NuSVC", "NuSVR"),
    "linear": (
        "LogisticRegression",
        "LinearRegression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "SGDClassifier",
        "SGDRegressor",
        "LinearSVC",
        "LinearSVR",
        "BayesianRidge",
        "Perceptron",
        "PassiveAggressive",
        "HuberRegressor",
        "QuantileRegressor",
        "PoissonRegressor",
        "GammaRegressor",
        "TweedieRegressor",
    ),
    "mlp": ("MLPClassifier", "MLPRegressor"),
}
_STACKS = ("Stacking", "Voting")
# `12b`, `7.5b`, and a mixture's `8x7b`, which is eight experts of 7B on disk.
_LLM_SIZE = re.compile(r"(?:(\d+)\s*x\s*)?(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
# The stage widths of `net.STAGES`, copied so this module never imports the vision
# runner; a test holds them equal. `drop_stages=N` leaves the head on the (N+1)th last.
STAGE_WIDTHS: dict[str, tuple[int, ...]] = {
    "resnet18": (64, 128, 256, 512),
    "resnet50": (256, 512, 1024, 2048),
    "convnext_tiny": (96, 192, 384, 768),
}
IMAGENET_CLASSES = 1000
FEATURES: dict[str, int] = {name: widths[-1] for name, widths in STAGE_WIDTHS.items()}


def load_prices(clouds: Sequence[str] | None = None, region: str | None = None) -> Prices:
    """The clouds' current lists where a refresh has cached them, the shipped snapshot
    where it has not, with a source per cloud so the line can say which."""
    from iterate.core import prices

    return prices.load(clouds, region)


# ─── facts: what the run knows about its winner ─────────────────────────────


def facts_from_code(
    cells: list[Mapping[str, Any]] | None, code: str | None, *, n_features: int | None
) -> ServingFacts:
    """A table winner, by the estimator classes on its last working cell."""
    named = _winning_components(cells, code)
    families = sorted({family for name in named if (family := estimator_family(name))})
    if not families:
        return ServingFacts(
            family="tabular",
            components=named,
            n_features=n_features,
            basis=["the winning code names no estimator this version prices"],
            unpriced_because="the winning code names no estimator this version prices",
        )
    heaviest = min(families, key=_family_rank)
    shape = f" on {n_features} features" if n_features else ""
    return ServingFacts(
        family="tabular",
        components=named,
        estimator_family=heaviest,
        n_features=n_features,
        basis=[f"{heaviest.replace('_', ' ')} pipeline ({', '.join(named)}){shape}"],
    )


def facts_from_recipe(recipe: Mapping[str, Any]) -> ServingFacts:
    """An image winner, by the recipe its SUBMITTED line carried."""
    if not recipe:
        why = "the winner left no recipe to price"
        return ServingFacts(family="vision", backbone="none", basis=[why], unpriced_because=why)
    if recipe.get("model"):
        # The agent's own network: as fit() prices it when fit() trains it, else from
        # timm's table when the name is there.
        name = str(recipe["model"])
        sized = facts_from_model_name(name, int(recipe.get("image_size") or REFERENCE_SIZE))
        if sized.unpriced_because:
            why = f"the winner is the agent's own network ({name}), and {sized.unpriced_because}"
            return ServingFacts(family="vision", backbone=name, basis=[why], unpriced_because=why)
        sized.basis[0] = f"the agent's own network: {sized.basis[0]}"
        return sized
    backbone = str(recipe.get("backbone") or "resnet18")
    size = int(recipe.get("image_size") or REFERENCE_SIZE)
    if backbone == "simple_cnn":
        return _stack_facts(backbone, layers.SIMPLE_CNN, size, "the plain CNN baseline")
    # The runner trains the stack whenever one is given, whatever the backbone says.
    stack = layers.parse(recipe.get("layers"))
    if stack is not None:
        return _stack_facts("layers_net", stack, size, f"your own stack {layers.text(stack)}")
    if backbone == "layers_net":
        why = "the recipe names a layer stack but carries none"
        return ServingFacts(family="vision", backbone=backbone, basis=[why], unpriced_because=why)
    if backbone not in BACKBONE_SIZES:
        why = f"{backbone} is not a backbone this version prices"
        return ServingFacts(family="vision", backbone=backbone, basis=[why], unpriced_because=why)
    weights, macs_224 = BACKBONE_SIZES[backbone]
    # torchvision's count includes the ImageNet classifier the served network replaces.
    weights -= (FEATURES[backbone] + 1) * IMAGENET_CLASSES
    macs = int(macs_224 * (size / REFERENCE_SIZE) ** 2)
    widths = STAGE_WIDTHS[backbone]
    dropped = min(int(recipe.get("drop_stages") or 0), len(widths) - 1)
    width = widths[len(widths) - 1 - dropped]
    what = (
        backbone if not dropped else f"{backbone} with {dropped} stage{'s'[: dropped > 1]} dropped"
    )
    head = layers.parse(recipe.get("head"), "head")
    if head is not None:
        weights += layers.count_weights(head, features=width)
        macs += layers.count_macs(head, size, "head", features=width)
        what += f"{' and' if dropped else ' with'} head {layers.text(head, 'head')}"
    facts = _sized_facts(backbone, size, weights, macs, what)
    if dropped:
        facts.basis.append(
            "the dropped stages are still counted, so the served network is smaller than this"
        )
    return facts


def _stack_facts(backbone: str, spec: layers.Spec, size: int, what: str) -> ServingFacts:
    return _sized_facts(
        backbone, size, layers.count_weights(spec), layers.count_macs(spec, size), what
    )


def _sized_facts(backbone: str, size: int, weights: int, macs: int, what: str) -> ServingFacts:
    return ServingFacts(
        family="vision",
        backbone=backbone,
        image_size=size,
        weights=weights,
        multiply_adds=macs,
        basis=[
            f"{what} at {size} px",
            f"{weights / 1e6:.1f}M weights ({_megabytes(weights * FLOAT_BYTES)}), "
            f"{macs / 1e9:.2f} billion multiply-adds an image",
        ],
    )


def _megabytes(size: int) -> str:
    mb = size / 2**20
    return f"{mb:.1f} MB" if mb < 10 else f"{mb:.0f} MB"


def facts_from_model_name(
    name: str, image_size: int, *, reference: CpuReference | None = None
) -> ServingFacts:
    """A network the Researcher names. One that `fit()` trains is priced as `fit()` prices
    it, so a network has one price whoever writes it. Any other is sized from timm's
    published batch-1 table: weights, multiply-adds, and a CPU latency scaled from timm's
    measurement relative to resnet50 measured on the reference box, then moved to this
    size by `_time_moved`. timm measured with torch.compile and a plain
    `load().predict()` runs eager, so the basis says a plain deployment can be slower."""
    from iterate.core import prices

    plain = name.lower()
    for prefix in ("hf-hub:timm/", "hf_hub:timm/", "timm/", "timm_", "torchvision.models."):
        plain = plain.removeprefix(prefix)
    # A pretrained tag (`resnet50.a1_in1k`) names weights, not a different network.
    plain = plain.split(".")[0]
    if plain in BACKBONE_SIZES:
        facts = facts_from_recipe({"backbone": plain, "image_size": image_size})
        facts.basis[0] += f", priced as fit()'s {plain} is"
        return facts
    sizes, source = prices.timm_sizes()
    rows = sizes.get(plain)
    if not rows:
        why = f"{name} is not in timm's published table, so its size is not known"
        return ServingFacts(family="vision", backbone=name, basis=[why], unpriced_because=why)
    row = min(rows, key=lambda r: abs(r.img_size - image_size))
    weights = int(row.param_count_m * 1e6)
    macs = int(row.gmacs * 1e9 * (image_size / row.img_size) ** 2)
    ref = reference or prices.shipped().cpu_reference
    anchor = _timm_anchor(sizes, ref)
    moved, how = _time_moved(ref, row.img_size, image_size)
    reference_ms = row.ms_batch1_cpu * moved * anchor if anchor else None
    sized = f"sized from timm's published table ({source.kind} {source.date})"
    if how and reference_ms is not None:
        sized += f" at {row.img_size} px, its time scaled to {image_size} px {how}"
    return ServingFacts(
        family="vision",
        backbone=plain,
        image_size=image_size,
        weights=weights,
        multiply_adds=macs,
        reference_ms=reference_ms,
        basis=[
            f"{plain} at {image_size} px, {sized}",
            f"{weights / 1e6:.1f}M weights ({_megabytes(weights * FLOAT_BYTES)}), "
            f"{macs / 1e9:.2f} billion multiply-adds an image",
        ],
    )


def _time_moved(ref: CpuReference, published: int, size: int) -> tuple[float, str]:
    """What moving timm's time from its published size to this one multiplies it by, and
    how, in words: down to a size under 224 px by the size curve, which keeps more of the
    time than pixel count does; up, or above 224 px, by pixel count, the dearer there."""
    if size == published:
        return 1.0, ""
    pixels = (size / published) ** 2
    if size > published or size >= REFERENCE_SIZE:
        return pixels, "by pixel count"
    curve = _size_curve(ref)
    if curve is None:
        return pixels, (
            "by pixel count, because the size curve of the networks measured here could not be read"
        )
    return (
        _on_curve(curve, size) / _on_curve(curve, published),
        "by the size curve of the networks measured here",
    )


def _size_curve(ref: CpuReference) -> dict[str, float] | None:
    """At each size under 224 px, the largest share of its 224 px row any network in the
    table has there; None when no network has a row both at 224 px and under it."""
    curve: dict[str, float] = {}
    for table in ref.backbone_ms.values():
        full = table.get(str(REFERENCE_SIZE))
        if full is None:
            continue
        for size, ms in table.items():
            if int(size) < REFERENCE_SIZE:
                curve[size] = max(curve.get(size, 0.0), ms / full)
    return {**curve, str(REFERENCE_SIZE): 1.0} if curve else None


def _on_curve(curve: Mapping[str, float], size: int) -> float:
    """The share of 224 px time at `size`: held under the smallest size measured, read
    between sizes as `_interpolate` reads a measured table, by pixel count above 224 px."""
    smallest = min(int(measured) for measured in curve)
    # `_interpolate` only takes ratios of its multiply-adds, so any count serves.
    return _interpolate(curve, 1, max(size, smallest))


def _timm_anchor(
    sizes: Mapping[str, Sequence[Any]], reference: CpuReference | None
) -> float | None:
    """How much slower the reference box is than timm's compiled i9 on resnet50 at 224 px:
    timm's per-model times are scaled by this before they price anything."""
    from iterate.core import prices

    ref = reference or prices.shipped().cpu_reference
    ours = ref.backbone_ms.get(REFERENCE_BACKBONE, {}).get(str(REFERENCE_SIZE))
    theirs = [r for r in sizes.get(REFERENCE_BACKBONE, []) if r.img_size == REFERENCE_SIZE]
    if ours is None or not theirs or theirs[0].ms_batch1_cpu <= 0:
        return None
    return float(ours) / float(theirs[0].ms_batch1_cpu)


def provider_for(backend: str, base_url: str | None) -> str:
    """The provider whose price list applies: a cloud alias as given, or the alias whose
    endpoint an explicit base URL points at, so `--backend openai-compatible` aimed at
    OpenAI prices as OpenAI."""
    from iterate.llm.factory import provider_name

    return provider_name(backend, base_url)


@dataclass(frozen=True)
class ProbeTokens:
    """The probe's one call on a training record, or the pass the serving wall held a
    setting at: its tokens in and out a record, the characters of the starting prompt
    (system and template) it was sent, and which call or pass that was."""

    tokens_in: float
    tokens_out: float
    prompt_chars: int
    source: str = "the probe's call on one training record"


def facts_from_prompt(
    prompt_json: str | None,
    *,
    provider: str,
    model: str,
    prompt_chars: int = 0,
    why_estimated: str = "every holdout answer came from the cache",
    probe: ProbeTokens | None = None,
) -> ServingFacts:
    """A prompt winner, by the model under test and the tokens it served per record.
    ``why_estimated`` says why there are no measured tokens to price, when there are
    none; the probe's call then sizes it, the prompt's own text added or taken away at
    4 characters a token, and with no probe the prompt's text alone does."""
    record: dict[str, Any] = {}
    if prompt_json:
        try:
            record = json.loads(prompt_json)
        except ValueError:
            record = {}
    # The winner's own text sizes the estimate; the caller's count is the fallback.
    own = len(str(record.get("system") or "")) + len(str(record.get("user_template") or ""))
    prompt_chars = own or prompt_chars
    measured = int(record.get("records_measured") or 0)
    tokens_in = record.get("tokens_in_per_record")
    tokens_out = record.get("tokens_out_per_record")
    parameters = _llm_parameters(model) if provider == "ollama" else None
    if provider == "ollama" and parameters is None:
        why = f"{model} runs locally and its size is not in its name, so no GPU can be sized"
        return ServingFacts(
            family="prompt", provider=provider, model=model, basis=[why], unpriced_because=why
        )
    if measured and tokens_in is not None and tokens_out is not None:
        if float(tokens_in) or float(tokens_out):
            return ServingFacts(
                family="prompt",
                provider=provider,
                model=model,
                tokens_in=float(tokens_in),
                tokens_out=float(tokens_out),
                records_measured=measured,
                parameters=parameters,
                basis=[
                    f"{float(tokens_in):.0f} tokens in and {float(tokens_out):.0f} out per "
                    f"record, measured on {measured} holdout records"
                ],
            )
        # A backend that sends no usage leaves zeros, and zero tokens is not a price.
        why_estimated = "the backend reported no token usage"
    elif int(record.get("records_unmetered") or 0):
        why_estimated = "the backend reported no token usage"
    if probe is not None and (probe.tokens_in or probe.tokens_out):
        grown = prompt_chars - probe.prompt_chars
        sized_in = max(1.0, probe.tokens_in + grown / tuning.CHARS_PER_TOKEN)
        if grown:
            what = (
                f"{probe.source}, with the {abs(grown):,} characters "
                f"the prompt {'gained' if grown > 0 else 'lost'} since at "
                f"{tuning.CHARS_PER_TOKEN:g} a token"
            )
        else:
            what = probe.source
        return ServingFacts(
            family="prompt",
            provider=provider,
            model=model,
            tokens_in=sized_in,
            tokens_out=float(probe.tokens_out),
            records_measured=0,
            parameters=parameters,
            basis=[
                f"about {sized_in:.0f} tokens in and {probe.tokens_out:.0f} out per record, "
                f"from {what}, because {why_estimated}"
            ],
        )
    guess_in = max(1.0, prompt_chars / tuning.CHARS_PER_TOKEN)
    added = ""
    if provider == "anthropic":
        guess_in = tuning.claude_tokens_in_at_most(guess_in)
        added = (
            f" at Claude's densest tokenizer, plus up to {tuning.CLAUDE_TOOL_PROMPT_AT_MOST} "
            "tokens of the tool prompt Anthropic adds to every call"
        )
    return ServingFacts(
        family="prompt",
        provider=provider,
        model=model,
        tokens_in=guess_in,
        tokens_out=8.0,
        records_measured=0,
        parameters=parameters,
        basis=[
            f"about {guess_in:.0f} tokens in and 8 out per record, estimated from the "
            f"prompt text{added}, because {why_estimated}"
        ],
    )


def baseline_facts(
    family: str,
    *,
    image_size: int | None = None,
    n_features: int | None = None,
    task: str = "classification",
    provider: str = "",
    model: str = "",
    prompt_chars: int = 0,
    probe: ProbeTokens | None = None,
) -> ServingFacts:
    """What the run's own baseline would cost to serve, from what is in hand before the
    run starts: the plain CNN at its size, the default boosting pipeline on the feature
    count, the starting prompt on the model under test as the probe measured it."""
    if family == "vision":
        return facts_from_recipe({"backbone": "simple_cnn", "image_size": image_size})
    if family == "prompt":
        return facts_from_prompt(
            None,
            provider=provider,
            model=model,
            prompt_chars=probe.prompt_chars if probe is not None else prompt_chars,
            why_estimated="no holdout record is measured before the run",
            probe=probe,
        )
    estimator = (
        "HistGradientBoostingRegressor"
        if task == "regression"
        else ("HistGradientBoostingClassifier")
    )
    return facts_from_code(None, f"{estimator}()", n_features=n_features)


def experiment_facts(
    experiment: Experiment,
    *,
    family: str,
    n_features: int | None = None,
    provider: str = "",
    model: str = "",
    prompt_chars: int = 0,
    probe: ProbeTokens | None = None,
) -> ServingFacts:
    """A finished experiment, by what it actually did: the recipe an image session
    submitted, the estimator classes a table session used, the tokens a prompt served per
    record, or the probe's where it served none. The same reading prices the winner at
    the end of the run. A prompt experiment that names the pair it ran at
    (``changes["pair"]``) is priced at that pair's provider and model, and the probe,
    another model's, no longer sizes it."""
    changes = experiment.candidate.changes
    if family == "vision":
        recipe = changes.get("recipe")
        return facts_from_recipe(recipe if isinstance(recipe, dict) else {})
    if family == "prompt":
        pair = changes.get("pair")
        if isinstance(pair, dict) and pair.get("model"):
            named = (str(pair.get("provider") or provider), str(pair["model"]))
            if named != (provider, model):
                provider, model, probe = named[0], named[1], None
        artifacts = experiment.result.artifacts if experiment.result is not None else {}
        return facts_from_prompt(
            artifacts.get(codegen.PROMPT_JSON),
            provider=provider,
            model=model,
            prompt_chars=prompt_chars,
            probe=probe,
        )
    cells = changes.get("cells")
    code = changes.get("code") or (
        f"{changes['model'].rsplit('.', 1)[-1]}()" if changes.get("model") else ""
    )
    return facts_from_code(cells if isinstance(cells, list) else None, code, n_features=n_features)


# ─── the wall ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Priced:
    """One thing held against the wall: its monthly cost on the cheapest machine or API
    that serves the rate, and whether that is within the budget. A thing the table cannot
    price has no cost here and is not refused: the wall acts on numbers it has."""

    usd_per_month: float | None
    fits: bool
    host: str = ""
    unpriced_because: str | None = None


class Refused(NamedTuple):
    """One thing the wall turned away: what it was, its monthly price, the budget it was
    held against, how far it got (`off the line`, `brief refused`, `trained`), and the
    network it would have served, "" when it names none."""

    what: str
    usd_per_month: float | None
    budget: float
    kind: str
    network: str = ""


@dataclass
class Wall:
    """The serving budget as a wall. One price table, one request rate, and `budget` in
    dollars a month, which is the only part that moves and only the user moves it: None
    means no wall, and everything fits. `facts_of` reads a finished experiment the way
    the end of the run reads the winner, so the two never disagree. `refused` keeps what
    the wall turned away this run, for the line that says so and for the Researcher to
    read. `reread`, when set, gives the table again once a refresh has replaced a cache,
    and every pricing takes its machine rows from then on. `held_on` keeps the table
    each finished experiment was held against, by its id, so the end of the run prices
    the winner on the list its verdict came from. Pricing never raises out of here: a
    row the arithmetic cannot take leaves the thing unpriced, and unpriced is never
    refused."""

    requests_per_hour: int
    prices: Prices
    budget: float | None = None
    facts_of: Callable[[Experiment], ServingFacts] | None = None
    refused: list[Refused] = field(default_factory=list)
    # Bumped by every typed budget and "no budget", one that repeats the standing number
    # included: a wait on the wall ends when the user answers, not when the number changes.
    moves: int = 0
    reread: Callable[[], Prices | None] | None = None
    held_on: dict[str, Prices] = field(default_factory=dict)

    def prices_now(self) -> Prices:
        """The table with the machine rows and their sources as the cache holds them now;
        the API rows are kept."""
        fresh = self.reread() if self.reread is not None else None
        if fresh is not None:
            self.prices = self.prices.model_copy(
                update={"hosts": fresh.hosts, "sources": fresh.sources}
            )
        return self.prices

    def price(self, facts: ServingFacts, *, budget: float | None = None) -> Priced:
        """`budget` overrides the wall's own, for work briefed under an earlier one."""
        limit = self.budget if budget is None else budget
        try:
            result = profile(facts, self.requests_per_hour, self.prices_now())
        except Exception as exc:
            log.warning("pricer: could not price %s", facts.family, exc_info=True)
            return Priced(None, True, unpriced_because=f"pricing failed: {exc}")
        if result.chosen is None:
            return Priced(None, True, unpriced_because=result.unpriced_because)
        usd = result.chosen.usd_per_month
        return Priced(usd, limit is None or usd <= limit, host=result.chosen.label)

    def price_recipe(self, recipe: Mapping[str, Any] | None) -> Priced:
        """The network an entry or a brief would train. None means no network is named
        and none is carried, so there is nothing to hold against the wall."""
        if recipe is None:
            return Priced(None, True)
        try:
            facts = facts_from_recipe(recipe)
        except Exception as exc:
            log.warning("pricer: could not read a recipe", exc_info=True)
            return Priced(None, True, unpriced_because=f"pricing failed: {exc}")
        return self.price(facts)

    def price_experiment(self, experiment: Experiment, *, budget: float | None = None) -> Priced:
        if self.facts_of is None:
            return Priced(None, True)
        try:
            facts = self.facts_of(experiment)
        except Exception as exc:
            log.warning("pricer: could not read an experiment", exc_info=True)
            return Priced(None, True, unpriced_because=f"pricing failed: {exc}")
        return self.price(facts, budget=budget)

    def stamp(self, experiment: Experiment, *, budget: float | None = None) -> Priced | None:
        """Hold a finished experiment against the wall (the budget it was briefed under,
        or the wall's own) and stamp `changes["over_budget"]` when it cannot be served.
        The stamp is what keeps it from ever becoming the best. Returns the price when
        it stamped, else None."""
        limit = self.budget if budget is None else budget
        if limit is None:
            return None
        result = experiment.result
        if result is None or not result.succeeded:
            return None
        priced = self.price_experiment(experiment, budget=limit)
        self.held_on[experiment.id] = self.prices
        if priced.usd_per_month is None or priced.fits:
            return None
        experiment.candidate.changes["over_budget"] = round(priced.usd_per_month, 2)
        self.record_refusal(
            experiment.candidate.description, priced.usd_per_month, "trained", limit
        )
        return priced

    def record_refusal(
        self,
        what: str,
        usd_per_month: float | None,
        kind: str,
        budget: float | None = None,
        network: str = "",
    ) -> None:
        limit = self.budget if budget is None else budget
        if limit is None:
            return
        entry = Refused(what, usd_per_month, limit, kind, network)
        if entry not in self.refused:
            self.refused.append(entry)

    def ruled_out(self) -> list[str]:
        """The networks refused under the budget standing now. One refused under another
        budget is not: the user has moved the wall since."""
        return sorted({r.network for r in self.refused if r.network and r.budget == self.budget})

    def cheapest_machine(self, facts: ServingFacts) -> tuple[str, float] | None:
        """The cheapest machine in the table that could hold these facts at all, for a
        month, so a refusal can say whether the budget is under everything the table
        has. None for an API, which has no machine."""
        if facts.family == "prompt" and facts.provider != "ollama":
            return None
        needed_gb = _memory_gb(facts)
        hosts = [
            h
            for h in _machines_for(facts, self.prices_now())
            if h.usd_per_hour is not None and _fits(h, needed_gb)
        ]
        if not hosts:
            return None
        host = min(hosts, key=lambda h: h.usd_per_hour or 0.0)
        return host.label, (host.usd_per_hour or 0.0) * HOURS_PER_MONTH


# ─── the profile ────────────────────────────────────────────────────────────


def profile(
    facts: ServingFacts, requests_per_hour: int, prices: Prices, *, budget: float | None = None
) -> ServingProfile:
    """The cheapest way to serve the winner at the rate, or why it cannot be priced. With
    a budget, the profile also says whether the price comes in under it."""
    if facts.unpriced_because:
        return _unpriced(facts, requests_per_hour, prices, facts.unpriced_because, budget)
    if facts.family == "prompt" and facts.provider != "ollama":
        return _within(_api_profile(facts, requests_per_hour, prices), budget)
    needed_gb = _memory_gb(facts)
    costs = [
        cost
        for host in _machines_for(facts, prices)
        if _fits(host, needed_gb)
        and (cost := _cost_on(host, facts, requests_per_hour, prices.cpu_reference)) is not None
    ]
    if not costs:
        return _unpriced(
            facts,
            requests_per_hour,
            prices,
            f"no machine in the price table fits {needed_gb:.1f} GB",
            budget,
        )
    # A machine with no benchmark rate cannot promise to cover the rate, so it is only
    # offered when no rated machine fits at all; then it prices one box and says so.
    rated = [cost for cost in costs if cost.capacity_per_hour is not None]
    costs = rated or costs
    cheapest_per_cloud: dict[str, HostCost] = {}
    for cost in sorted(costs, key=lambda cost: cost.usd_per_month):
        cheapest_per_cloud.setdefault(cost.host.cloud, cost)
    by_cloud = list(cheapest_per_cloud.values())
    chosen = by_cloud[0]
    per_1k = chosen.usd_per_month / (requests_per_hour * HOURS_PER_MONTH) * 1000
    return _within(
        ServingProfile(
            requests_per_hour=requests_per_hour,
            chosen=chosen,
            by_cloud=by_cloud,
            usd_per_1k_requests=per_1k,
            prices_as_of=prices.provenance(sorted({h.cloud for h in _machines_for(facts, prices)})),
            basis=[
                *facts.basis,
                *_capacity_basis(chosen, facts, prices.cpu_reference),
                *_share_basis(chosen, facts, requests_per_hour, prices.cpu_reference),
            ],
        ),
        budget,
    )


def _within(result: ServingProfile, budget: float | None) -> ServingProfile:
    if budget is None or result.chosen is None:
        return result
    return result.model_copy(
        update={
            "budget_usd_per_month": budget,
            "within_budget": result.chosen.usd_per_month <= budget,
        }
    )


def estimator_family(class_name: str) -> str | None:
    """The family a scikit-learn style class name belongs to, or None for a preprocessor."""
    for family, prefixes in ESTIMATOR_FAMILIES.items():
        if any(class_name.startswith(prefix) for prefix in prefixes):
            return family
    return None


def _winning_components(cells: list[Mapping[str, Any]] | None, code: str | None) -> list[str]:
    """The classes to price a table's winner by: those on its last working cell, or where that
    cell holds another kind of model than the answers were made with, as it does of a blend, the
    models that made them."""
    last = _last_named(cells, code)
    counted = [dossier.as_it_ran(dict(cell)) for cell in cells or []]
    ran = [cell for cell in counted if not (cell.get("error") or cell.get("timed_out"))]
    made = codegen.final_model("\n\n".join(str(cell.get("code") or "") for cell in ran)) or ""
    models = [name for name in re.findall(r"[A-Z]\w+", made) if estimator_family(name)]
    return models if models and _heaviest(models) != _heaviest(last) else last


def _heaviest(names: Sequence[str]) -> str | None:
    families = {family for name in names if (family := estimator_family(name))}
    return min(families, key=_family_rank) if families else None


def _last_named(cells: list[Mapping[str, Any]] | None, code: str | None) -> list[str]:
    """The classes on the last cell that ran without error and named an estimator, up to
    the last cell that wrote the predictions, since `code` joins every cell the session
    wrote, losers, dead ends and the exploring it did after submitting included."""
    considered = list(cells or [])
    wrote = [
        i
        for i, cell in enumerate(considered)
        if codegen.PREDICTIONS_CSV in str(cell.get("code") or "")
    ]
    if wrote:
        considered = considered[: wrote[-1] + 1]
    for cell in reversed(considered):
        if cell.get("error"):
            continue
        named = codegen.components_used(str(cell.get("code") or ""))
        if any(estimator_family(name) or name.startswith(_STACKS) for name in named):
            return named
    return codegen.components_used(code or "")


def _family_rank(family: str) -> int:
    return list(ESTIMATOR_FAMILIES).index(family)


def _llm_parameters(model: str) -> int | None:
    found = _LLM_SIZE.search(model)
    if found is None:
        return None
    experts = int(found.group(1) or 1)
    return int(experts * float(found.group(2)) * 1e9)


def _api_profile(facts: ServingFacts, rate: int, prices: Prices) -> ServingProfile:
    row = prices.api(facts.provider or "", facts.model or "")
    if row is None:
        return _unpriced(
            facts, rate, prices, f"no live price for {facts.model} on {facts.provider}"
        )
    tokens_in, tokens_out = facts.tokens_in or 0.0, facts.tokens_out or 0.0
    price_in, price_out = row.usd_per_1m_in or 0.0, row.usd_per_1m_out or 0.0
    per_request = tuning.per_call_usd(tokens_in, tokens_out, price_in, price_out)
    month = per_request * rate * HOURS_PER_MONTH
    return ServingProfile(
        requests_per_hour=rate,
        chosen=HostCost(host=row, usd_per_month=month),
        usd_per_1k_requests=per_request * 1000,
        prices_as_of=f"{row.cloud} read live {row.read_on}",
        basis=[*facts.basis, "rate limits are not modelled"],
    )


def _unpriced(
    facts: ServingFacts, rate: int, prices: Prices, why: str, budget: float | None = None
) -> ServingProfile:
    return ServingProfile(
        requests_per_hour=rate,
        prices_as_of=prices.provenance(),
        unpriced_because=why,
        basis=[line for line in facts.basis if line != why],
        budget_usd_per_month=budget,
    )


def _machines_for(facts: ServingFacts, prices: Prices) -> list[Host]:
    from iterate.core.prices import share_known

    kinds: tuple[Kind, ...]
    if facts.family == "tabular":
        kinds = ("cpu",)
    elif facts.family == "vision":
        kinds = ("cpu", "gpu")
    else:
        kinds = ("gpu",)
    return [host for kind in kinds for host in prices.machines(kind) if share_known(host)]


def _memory_gb(facts: ServingFacts) -> float:
    if facts.family == "prompt":
        billions = (facts.parameters or 0) / 1e9
        return billions * LLM_GB_PER_BILLION + LLM_HEADROOM_GB
    if facts.family == "vision":
        return (facts.weights or 0) * FLOAT_BYTES / GB + RUNTIME_GB
    # scikit-learn, numpy, pandas and a pickled forest do not live in half a gigabyte.
    return RUNTIME_GB


def _fits(host: Host, needed_gb: float) -> bool:
    room = host.vram_gb if host.kind == "gpu" else host.memory_gb
    return room is not None and room >= needed_gb


def _workers(host: Host) -> float:
    """How many requests a CPU box works on at once against the 2-thread reference: one
    worker per two vCPUs, and half a worker on a single vCPU."""
    return (host.vcpu or THREADS_PER_REQUEST) / THREADS_PER_REQUEST


def _burst(host: Host) -> BurstShare | None:
    """What a box that pays for a share of its CPU gets, None for one that pays for all of
    it."""
    from iterate.core.prices import burst_shares

    return burst_shares().get((host.cloud, host.name))


def _flat_out(host: Host, seconds: float) -> float:
    """Requests an hour with the whole box busy. The CPU rate was measured on two threads;
    a bigger box runs one worker per two vCPUs and a one-vCPU box half of one."""
    return 3600 / seconds * (_workers(host) if host.kind == "cpu" else 1.0)


def _boxes(rate: int, per_hour: float) -> int:
    """How many boxes the rate needs when each serves this many whole requests an hour."""
    return max(1, math.ceil(rate / max(1, int(per_hour))))


def _cost_on(host: Host, facts: ServingFacts, rate: int, ref: CpuReference) -> HostCost | None:
    assert host.usd_per_hour is not None
    seconds = _seconds_per_request(host, facts, ref)
    # No rate, or a zero from a stack with nothing to compute: one box, capacity unsaid.
    if not seconds:
        return HostCost(host=host, usd_per_month=host.usd_per_hour * HOURS_PER_MONTH)
    per_hour = full = _flat_out(host, seconds)
    burst = _burst(host)
    if burst is not None and burst.usd_per_vcpu_hour is None:
        per_hour = full * burst.share
    instances, extra = _boxes(rate, per_hour), 0.0
    if burst is not None and burst.usd_per_vcpu_hour is not None:
        instances, extra = _billed_past_share(host, burst, rate, full)
    return HostCost(
        host=host,
        instances=instances,
        capacity_per_hour=max(1, int(per_hour)),
        usd_per_month=instances * host.usd_per_hour * HOURS_PER_MONTH + extra,
        extra_usd_per_month=extra or None,
    )


def _billed_past_share(host: Host, burst: BurstShare, rate: int, full: float) -> tuple[int, float]:
    """How many boxes cost least when the cloud bills the CPU time past their shares, and
    what it bills a month. A box can cost less than the share it brings, so one more than
    the rate needs can be cheaper."""
    vcpus = _workers(host) * THREADS_PER_REQUEST
    busy = vcpus * rate / full

    def extra(boxes: int) -> float:
        past = max(0.0, busy - boxes * vcpus * burst.share)
        month = past * (burst.usd_per_vcpu_hour or 0.0) * HOURS_PER_MONTH
        # Under half a cent prints as $0.00.
        return month if month >= 0.005 else 0.0

    def bill(boxes: int) -> float:
        return round(boxes * (host.usd_per_hour or 0.0) * HOURS_PER_MONTH + extra(boxes), 2)

    # The bill moves in one straight line until the shares cover the busy time and only
    # rises after, so the least is at the fewest boxes or on either side of that point.
    fewest, covered = _boxes(rate, full), math.ceil(rate / (full * burst.share))
    boxes = min(fewest, max(fewest, covered - 1), max(fewest, covered), key=bill)
    return boxes, extra(boxes)


def _seconds_per_request(host: Host, facts: ServingFacts, ref: CpuReference) -> float | None:
    """One request's time on this machine, or None when nothing measured covers it."""
    if facts.family == "prompt":
        return None
    if facts.family == "tabular":
        if host.kind != "cpu" or facts.estimator_family is None:
            return None
        ms = ref.tabular_ms.get(facts.estimator_family)
        return None if ms is None else ms * ref.tabular_margin / 1000
    macs = facts.multiply_adds or 0
    if host.kind == "gpu":
        if host.resnet50_224_ms is None:
            return None
        _, reference_macs = BACKBONE_SIZES[REFERENCE_BACKBONE]
        return host.resnet50_224_ms * macs / reference_macs / 1000
    ms = _cpu_ms(facts, ref)
    return None if ms is None else ms / 1000


def _cpu_ms(facts: ServingFacts, ref: CpuReference) -> float | None:
    """The table's row for a pinned backbone, read between sizes by `_interpolate`; scaled
    by multiply-adds from resnet18's row for a stack the table does not have."""
    backbone, image_size = facts.backbone or "", facts.image_size or 0
    macs = facts.multiply_adds or 0
    if facts.reference_ms:
        return facts.reference_ms
    if backbone in ref.backbone_ms and backbone in BACKBONE_SIZES:
        return _interpolate(ref.backbone_ms[backbone], BACKBONE_SIZES[backbone][1], image_size)
    anchor = ref.backbone_ms.get("resnet18")
    if not anchor:
        return None
    nearest = min((int(s) for s in anchor), key=lambda s: abs(s - image_size))
    anchor_macs = BACKBONE_SIZES["resnet18"][1] * (nearest / REFERENCE_SIZE) ** 2
    return anchor[str(nearest)] * macs / anchor_macs


def _interpolate(table: Mapping[str, float], macs_224: int, size: int) -> float:
    """Linear in multiply-adds between the two measured sizes around the recipe's, and
    scaled outside the measured range from the nearest end."""
    points = sorted((int(measured), ms) for measured, ms in table.items())

    def macs_at(px: int) -> float:
        return macs_224 * (px / REFERENCE_SIZE) ** 2

    below = [(s, ms) for s, ms in points if s <= size]
    above = [(s, ms) for s, ms in points if s >= size]
    if below and above and below[-1][0] == above[0][0]:
        return below[-1][1]
    if below and above:
        (s0, ms0), (s1, ms1) = below[-1], above[0]
        return ms0 + (ms1 - ms0) * (macs_at(size) - macs_at(s0)) / (macs_at(s1) - macs_at(s0))
    edge_size, edge_ms = points[0] if above else points[-1]
    return edge_ms * macs_at(size) / macs_at(edge_size)


def _capacity_basis(chosen: HostCost, facts: ServingFacts, ref: CpuReference) -> list[str]:
    seconds = _seconds_per_request(chosen.host, facts, ref)
    if not seconds:
        if facts.family == "prompt":
            return [
                "one GPU box whose memory fits the weights; requests an hour not estimated, "
                "because tokens a second on that GPU was not measured"
            ]
        return ["capacity on this machine not estimated: no benchmark rate for it"]
    ms = 3600 / max(1, int(_flat_out(chosen.host, seconds))) * 1000
    if chosen.host.kind == "gpu":
        return [
            f"one request takes about {ms:.1f} ms, scaled by multiply-adds from the "
            f"published resnet50 rate for this GPU"
        ]
    workers = _workers(chosen.host)
    per_request = ms * workers
    if workers == 1:
        box = "taken as a 2-vCPU box"
    elif workers < 1:
        box = f"scaled to half a worker on {chosen.host.vcpu} vCPU"
    else:
        box = f"scaled to {workers:g} workers on {chosen.host.vcpu} vCPUs"
    if facts.family == "tabular":
        return [
            f"one row predicts in about {per_request / ref.tabular_margin:.1f} ms, measured "
            f"on the corpus on {ref.measured_on} and {box}, with a {ref.tabular_margin:g}x "
            "margin"
        ]
    if facts.reference_ms:
        return [
            f"one request takes about {per_request:.1f} ms, scaled from timm's compiled CPU "
            f"table relative to resnet50 measured on {ref.measured_on} and {box}; a plain "
            "deployment can be slower"
        ]
    table = ref.backbone_ms.get(facts.backbone or "")
    if table is None:
        how = "scaled by multiply-adds from resnet18 measured"
    elif str(facts.image_size) not in table:
        how = "interpolated between sizes measured"
    elif facts.backbone in ref.scaled_from_resnet50:
        how = "scaled from its share of resnet50's time, both measured"
    else:
        how = "measured"
    return [f"one request takes about {per_request:.1f} ms, {how} on {ref.measured_on} and {box}"]


def _share_basis(chosen: HostCost, facts: ServingFacts, rate: int, ref: CpuReference) -> list[str]:
    """One line when the box pays for a share of its CPU and that moved its price, else
    nothing."""
    burst = _burst(chosen.host)
    seconds = _seconds_per_request(chosen.host, facts, ref)
    if burst is None or not seconds:
        return []
    fewest = _boxes(rate, _flat_out(chosen.host, seconds))
    extra = chosen.extra_usd_per_month
    if chosen.instances == fewest and extra is None:
        return []
    box, share = chosen.host.label, f"{burst.share * 100:g}%"
    if burst.usd_per_vcpu_hour is None:
        return [
            f"{box} is slowed to {share} of its CPU once it is busy all day, so one box "
            f"serves about {chosen.capacity_per_hour:,} requests an hour"
        ]
    line = (
        f"{box} pays for {share} of its CPU, and {chosen.host.cloud.upper()} bills the busy "
        f"time past that at ${burst.usd_per_vcpu_hour:g} a vCPU-hour"
    )
    if extra is not None:
        line += f": ${extra:,.2f} of this price"
    if chosen.instances > fewest:
        charge = "that charge" if extra is None else "a bigger charge"
        line += f"; {chosen.instances} boxes cost less than {fewest} with {charge}"
    return [line]


__all__ = [
    "BACKBONE_SIZES",
    "DEFAULT_REQUESTS_PER_HOUR",
    "ESTIMATOR_FAMILIES",
    "FEATURES",
    "HOURS_PER_MONTH",
    "STAGE_WIDTHS",
    "THREADS_PER_REQUEST",
    "Priced",
    "ProbeTokens",
    "Refused",
    "Wall",
    "baseline_facts",
    "estimator_family",
    "experiment_facts",
    "facts_from_code",
    "facts_from_model_name",
    "facts_from_prompt",
    "facts_from_recipe",
    "load_prices",
    "money",
    "profile",
    "provider_for",
]
