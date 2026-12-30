"""The Pricer: facts in, a serving profile out, every number with its basis.

Runs on a fake snapshot so the arithmetic is checked to the cent, without torch and, but
for one test, without the shipped prices, which have their own.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from iterate.core import serving, tuning
from iterate.core.prices import shipped
from iterate.schemas.serving import (
    CpuReference,
    Host,
    HostCost,
    Prices,
    ServingFacts,
    ServingProfile,
)
from iterate.targets import layers

pytestmark = pytest.mark.unit


def _host(**overrides: object) -> Host:
    base: dict[str, object] = {
        "cloud": "gcp",
        "name": "small",
        "kind": "cpu",
        "vcpu": 2,
        "memory_gb": 2,
        "usd_per_hour": 0.01,
        "source": "s",
        "read_on": "2026-09-25",
    }
    return Host(**{**base, **overrides})  # type: ignore[arg-type]


def _prices() -> Prices:
    return Prices(
        snapshot_date="2026-09-25",
        hosts=[
            _host(),
            _host(cloud="aws", usd_per_hour=0.02),
            _host(cloud="azure", memory_gb=4, usd_per_hour=0.04),
            _host(
                cloud="aws",
                name="t4",
                kind="gpu",
                vcpu=4,
                memory_gb=16,
                vram_gb=16,
                usd_per_hour=0.5,
                resnet50_224_ms=10.0,
            ),
            _host(
                cloud="gcp",
                name="l4",
                kind="gpu",
                vcpu=4,
                memory_gb=16,
                vram_gb=24,
                usd_per_hour=0.7,
            ),
        ],
        api_models=[
            Host(
                cloud="openai",
                name="mini",
                kind="api",
                usd_per_1m_in=0.15,
                usd_per_1m_out=0.6,
                source="s",
                read_on="2026-09-25",
            ),
        ],
        cpu_reference=CpuReference(
            measured_on="a test box",
            backbone_ms={
                "resnet18": {"64": 6.0, "128": 12.0, "224": 24.0},
                "resnet50": {"224": 50.0},
            },
            tabular_ms={"linear": 2.0, "boosting": 4.0, "tree_ensemble": 10.0},
            tabular_margin=2.0,
        ),
    )


# ─── the schema refuses parts that disagree ─────────────────────────────


def test_an_image_winner_names_its_backbone() -> None:
    with pytest.raises(ValidationError, match="backbone"):
        ServingFacts(family="vision")


def test_an_image_winner_has_weights_and_multiply_adds_together() -> None:
    with pytest.raises(ValidationError, match="both weights"):
        ServingFacts(family="vision", backbone="resnet18", weights=10)


def test_a_prompt_winner_names_provider_and_model() -> None:
    with pytest.raises(ValidationError, match="provider and model"):
        ServingFacts(family="prompt", model="m")


def test_a_table_winner_has_no_backbone() -> None:
    with pytest.raises(ValidationError, match="no backbone"):
        ServingFacts(family="tabular", backbone="resnet18")


def test_an_api_row_has_token_prices_and_no_hourly_price() -> None:
    with pytest.raises(ValidationError, match="per million"):
        Host(cloud="openai", name="m", kind="api", source="s", read_on="d")
    with pytest.raises(ValidationError, match="no hourly"):
        Host(
            cloud="openai",
            name="m",
            kind="api",
            usd_per_1m_in=1,
            usd_per_1m_out=1,
            usd_per_hour=1,
            source="s",
            read_on="d",
        )


def test_a_machine_row_has_an_hourly_price_and_memory_and_a_gpu_has_vram() -> None:
    with pytest.raises(ValidationError, match="hourly price and its memory"):
        Host(cloud="aws", name="m", kind="cpu", usd_per_hour=1, source="s", read_on="d")
    with pytest.raises(ValidationError, match="VRAM"):
        _host(kind="gpu")


def test_api_rows_do_not_hide_among_machines() -> None:
    api = Host(
        cloud="openai",
        name="m",
        kind="api",
        usd_per_1m_in=1,
        usd_per_1m_out=1,
        source="s",
        read_on="d",
    )
    with pytest.raises(ValidationError, match="api_models"):
        Prices(
            snapshot_date="d",
            hosts=[api],
            api_models=[],
            cpu_reference=CpuReference(measured_on="x", backbone_ms={}, tabular_ms={}),
        )


def test_a_profile_is_priced_or_says_why() -> None:
    with pytest.raises(ValidationError, match="says why"):
        ServingProfile(requests_per_hour=1, prices_as_of="d")
    with pytest.raises(ValidationError, match="says why"):
        ServingProfile(
            requests_per_hour=1,
            prices_as_of="d",
            unpriced_because="x",
            chosen=HostCost(host=_host(), usd_per_month=1),
        )


# ─── the arithmetic ──────────────────────────────────────────────────────


def test_an_api_model_costs_tokens_times_price() -> None:
    facts = ServingFacts(
        family="prompt",
        provider="openai",
        model="mini",
        tokens_in=180,
        tokens_out=4,
        records_measured=200,
    )
    profile = serving.profile(facts, 1000, _prices())

    per_request = (180 * 0.15 + 4 * 0.6) / 1e6
    assert profile.chosen is not None
    assert profile.chosen.host.name == "mini"
    assert profile.usd_per_1k_requests == pytest.approx(per_request * 1000)
    assert profile.chosen.usd_per_month == pytest.approx(per_request * 1000 * 730)
    assert "rate limits are not modelled" in profile.basis


def test_an_api_request_is_priced_by_the_tuning_spend_arithmetic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[float, ...]] = []

    def per_call(*given: float, rate: float = 1.0) -> float:
        seen.append((*given, rate))
        return 0.5

    monkeypatch.setattr(tuning, "per_call_usd", per_call)
    facts = ServingFacts(
        family="prompt", provider="openai", model="mini", tokens_in=180, tokens_out=4
    )
    profile = serving.profile(facts, 1000, _prices())

    assert seen == [(180, 4, 0.15, 0.6, 1.0)]
    assert profile.usd_per_1k_requests == pytest.approx(500)
    assert profile.chosen is not None
    assert profile.chosen.usd_per_month == pytest.approx(0.5 * 1000 * 730)


def test_instances_round_up_to_cover_the_rate() -> None:
    facts = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 224})
    # 24 ms a request is 150,000 an hour on one box.
    profile = serving.profile(facts, 400_000, _prices())

    assert profile.chosen is not None
    assert profile.chosen.host.name == "small"
    assert profile.chosen.instances == 3
    assert profile.chosen.capacity_per_hour == 150_000
    assert profile.chosen.usd_per_month == pytest.approx(3 * 0.01 * 730)


def test_a_machine_with_no_rate_prices_one_box_and_says_so() -> None:
    facts = serving.facts_from_prompt(
        json.dumps(
            {"tokens_in_per_record": 100, "tokens_out_per_record": 4, "records_measured": 10}
        ),
        provider="ollama",
        model="gemma4:12b",
    )
    profile = serving.profile(facts, 1000, _prices())

    assert facts.parameters == 12_000_000_000
    assert profile.chosen is not None
    assert profile.chosen.host.name == "t4"
    assert profile.chosen.capacity_per_hour is None
    assert profile.chosen.usd_per_month == pytest.approx(0.5 * 730)
    assert any("not estimated" in line for line in profile.basis)


def test_a_model_too_big_for_every_machine_is_unpriced_with_the_reason() -> None:
    facts = serving.facts_from_prompt(None, provider="ollama", model="llama:70b")
    profile = serving.profile(facts, 1000, _prices())

    assert profile.chosen is None
    assert profile.unpriced_because is not None
    assert "fits 44.0 GB" in profile.unpriced_because


def test_the_cheapest_per_cloud_is_listed_and_the_cheapest_of_all_is_chosen() -> None:
    facts = serving.facts_from_code(None, "HistGradientBoostingClassifier()", n_features=5)
    profile = serving.profile(facts, 1000, _prices())

    assert profile.chosen is not None
    assert [cost.host.cloud for cost in profile.by_cloud] == ["gcp", "aws", "azure"]
    assert profile.by_cloud[0] is profile.chosen
    lines = profile.render()
    assert lines[0].startswith(
        "serving: about $7.30 a month at 1,000 requests an hour on gcp small"
    )
    assert lines[-1] == "  also: aws small $14.60, azure small $29.20"


def test_a_gpu_rate_scales_by_multiply_adds_from_the_reference_network() -> None:
    prices = _prices()
    t4 = next(host for host in prices.hosts if host.name == "t4")
    reference = serving.facts_from_recipe({"backbone": "resnet50", "image_size": 224})
    half = serving.facts_from_recipe({"backbone": "resnet50", "image_size": 112})

    # resnet50 at 224 px IS the reference network, so the T4 row's 10 ms applies as is;
    # a quarter of the multiply-adds takes a quarter of the time.
    on_reference = serving._cost_on(t4, reference, 1000, prices.cpu_reference)
    on_half = serving._cost_on(t4, half, 1000, prices.cpu_reference)
    assert on_reference is not None
    assert on_half is not None
    assert on_reference.capacity_per_hour == 360_000
    assert on_half.capacity_per_hour == pytest.approx(4 * 360_000, rel=0.01)


def test_cpu_latency_interpolates_between_measured_sizes_and_scales_past_them() -> None:
    ref = _prices().cpu_reference
    inside = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 96})
    past = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 320})

    between = serving._cpu_ms(inside, ref)
    beyond = serving._cpu_ms(past, ref)
    assert between is not None
    assert 6.0 < between < 12.0
    assert beyond == pytest.approx(24.0 * (320 / 224) ** 2)


def test_a_stack_the_table_has_no_row_for_scales_from_resnet18() -> None:
    facts = serving.facts_from_recipe({"backbone": "simple_cnn", "image_size": 64})
    profile = serving.profile(facts, 1000, _prices())

    assert profile.chosen is not None
    assert any("scaled by multiply-adds" in line for line in profile.basis)


# ─── facts from what the run knows ───────────────────────────────────────


def test_a_pretrained_backbone_is_sized_from_the_table_and_the_image_size() -> None:
    facts = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 128})

    weights, macs_224 = serving.BACKBONE_SIZES["resnet18"]
    # torchvision's count carries the 1,000-class ImageNet classifier; the served network
    # replaces it with the run's own final layer.
    assert facts.weights == weights - (512 + 1) * 1000
    assert facts.multiply_adds == int(macs_224 * (128 / 224) ** 2)
    assert facts.basis[0] == "resnet18 at 128 px"


def test_a_custom_head_adds_its_weights_to_the_backbone() -> None:
    plain = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 224})
    headed = serving.facts_from_recipe(
        {"backbone": "resnet18", "image_size": 224, "head": [("linear", 512), ("dropout", 0.5)]}
    )

    assert plain.weights is not None
    assert headed.weights is not None
    assert headed.weights - plain.weights == (512 + 1) * 512
    assert "with head linear(512) dropout(0.5)" in headed.basis[0]


def test_a_layer_stack_is_sized_by_the_grammar() -> None:
    spec = [("conv", 32), ("pool",), ("conv", 64), ("linear", 256)]
    facts = serving.facts_from_recipe({"backbone": "layers_net", "image_size": 64, "layers": spec})

    parsed = layers.parse(spec)
    assert parsed is not None
    assert facts.weights == layers.count_weights(parsed)
    assert facts.multiply_adds == layers.count_macs(parsed, 64)


@pytest.mark.parametrize(
    ("recipe", "why"),
    [
        ({"model": "hf_hub:timm/vit_base"}, "the agent's own network"),
        ({"backbone": "layers_net", "image_size": 64}, "carries none"),
        ({"backbone": "resnet101", "image_size": 64}, "not a backbone this version prices"),
    ],
)
def test_an_image_winner_the_pricer_cannot_size_says_why(
    recipe: dict[str, object], why: str
) -> None:
    facts = serving.facts_from_recipe(recipe)
    profile = serving.profile(facts, 1000, _prices())

    assert profile.chosen is None
    assert profile.unpriced_because is not None
    assert why in profile.unpriced_because


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("RandomForestClassifier", "tree_ensemble"),
        ("HistGradientBoostingRegressor", "boosting"),
        ("LGBMClassifier", "boosting"),
        ("KNeighborsRegressor", "nearest_neighbours"),
        ("SVC", "svm"),
        ("LinearSVC", "linear"),
        ("RidgeClassifier", "linear"),
        ("MLPClassifier", "mlp"),
        ("OneHotEncoder", None),
        ("StandardScaler", None),
    ],
)
def test_estimator_class_names_map_to_a_family(name: str, family: str | None) -> None:
    assert serving.estimator_family(name) == family


def test_the_last_working_cell_that_names_an_estimator_prices_a_table_winner() -> None:
    cells = [
        {"code": "m = RandomForestClassifier().fit(X_train, y_train)", "error": None},
        {"code": "m = HistGradientBoostingClassifier().fit(X_train, y_train)", "error": None},
        {"code": "m = KNeighborsClassifier().fit(X_train, y_train)", "error": "NameError"},
    ]
    facts = serving.facts_from_code(cells, "", n_features=12)

    assert facts.estimator_family == "boosting"
    assert facts.components == ["HistGradientBoostingClassifier"]
    assert facts.basis == ["boosting pipeline (HistGradientBoostingClassifier) on 12 features"]


def test_the_heaviest_family_on_the_winning_cell_prices_it() -> None:
    code = "p = Pipeline([('a', LogisticRegression()), ('b', RandomForestClassifier())])"
    facts = serving.facts_from_code(None, code, n_features=3)

    assert facts.estimator_family == "tree_ensemble"


def test_a_table_winner_with_no_known_estimator_is_unpriced() -> None:
    facts = serving.facts_from_code([{"code": "print(1)", "error": None}], "print(1)", n_features=1)
    profile = serving.profile(facts, 1000, _prices())

    assert profile.chosen is None
    assert profile.unpriced_because == "the winning code names no estimator this version prices"


def test_prompt_tokens_come_from_the_record_when_measured() -> None:
    record = json.dumps(
        {"tokens_in_per_record": 180.5, "tokens_out_per_record": 4, "records_measured": 200}
    )
    facts = serving.facts_from_prompt(record, provider="openai", model="mini")

    assert (facts.tokens_in, facts.tokens_out, facts.records_measured) == (180.5, 4.0, 200)
    assert facts.basis == ["180 tokens in and 4 out per record, measured on 200 holdout records"]


def test_prompt_tokens_are_estimated_from_the_text_when_every_answer_was_cached() -> None:
    record = json.dumps({"records_measured": 0})
    facts = serving.facts_from_prompt(record, provider="openai", model="mini", prompt_chars=400)

    assert facts.tokens_in == 100.0
    assert facts.records_measured == 0
    assert "estimated from the prompt text" in facts.basis[0]


@pytest.mark.parametrize(
    ("system", "tokens_in", "said"),
    [
        ("s" * 300, 400.0, "from the probe's call on one training record, because"),
        ("s" * 700, 500.0, "with the 400 characters the prompt gained since at 4 a token"),
        ("", 325.0, "with the 300 characters the prompt lost since at 4 a token"),
    ],
)
def test_a_winner_that_served_no_measured_record_is_sized_from_the_probes_call(
    system: str, tokens_in: float, said: str
) -> None:
    """The probe's call sized the starting prompt; a winner served only from the cache
    adds or drops its own text at 4 characters a token, and keeps the probe's answer."""
    probe = serving.ProbeTokens(tokens_in=400.0, tokens_out=12.0, prompt_chars=300)
    record = json.dumps({"system": system, "user_template": "", "records_measured": 0})

    facts = serving.facts_from_prompt(record, provider="openai", model="mini", probe=probe)

    assert (facts.tokens_in, facts.tokens_out, facts.records_measured) == (tokens_in, 12.0, 0)
    assert said in facts.basis[0]
    assert facts.basis[0].endswith("because every holdout answer came from the cache")


def test_a_starting_prompt_sized_from_a_settings_pass_says_so() -> None:
    probe = serving.ProbeTokens(
        tokens_in=198.8,
        tokens_out=30.0,
        prompt_chars=300,
        source="the chosen setting's pass on 100 training records",
    )

    facts = serving.baseline_facts("prompt", provider="openai", model="mini", probe=probe)

    assert (facts.tokens_in, facts.tokens_out) == (198.8, 30.0)
    assert facts.basis == [
        "about 199 tokens in and 30 out per record, from the chosen setting's pass on 100 "
        "training records, because no holdout record is measured before the run"
    ]


def test_a_winner_measured_on_the_holdout_is_priced_from_that_and_not_the_probe() -> None:
    probe = serving.ProbeTokens(tokens_in=400.0, tokens_out=12.0, prompt_chars=300)
    record = json.dumps(
        {"tokens_in_per_record": 180.5, "tokens_out_per_record": 4, "records_measured": 200}
    )

    facts = serving.facts_from_prompt(record, provider="openai", model="mini", probe=probe)

    assert (facts.tokens_in, facts.tokens_out) == (180.5, 4.0)


def test_a_probe_with_no_tokens_leaves_the_text_estimate() -> None:
    probe = serving.ProbeTokens(tokens_in=0.0, tokens_out=0.0, prompt_chars=300)

    facts = serving.facts_from_prompt(
        None, provider="openai", model="mini", prompt_chars=400, probe=probe
    )

    assert (facts.tokens_in, facts.tokens_out) == (100.0, 8.0)


def test_a_local_model_with_no_size_in_its_name_is_unpriced() -> None:
    facts = serving.facts_from_prompt(None, provider="ollama", model="mymodel")
    profile = serving.profile(facts, 1000, _prices())

    assert facts.parameters is None
    assert profile.chosen is None
    assert profile.unpriced_because is not None
    assert "size is not in its name" in profile.unpriced_because


def test_a_provider_with_no_public_price_is_unpriced() -> None:
    facts = serving.facts_from_prompt(None, provider="groq", model="llama-3.3-70b-versatile")
    profile = serving.profile(facts, 1000, _prices())

    assert profile.unpriced_because == "no live price for llama-3.3-70b-versatile on groq"
    assert profile.render() == [
        "serving: not priced: no live price for llama-3.3-70b-versatile on groq"
    ]


def test_the_profile_round_trips_through_json() -> None:
    facts = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 128})
    profile = serving.profile(facts, 1000, _prices())

    again = ServingProfile.model_validate_json(profile.model_dump_json())
    assert again == profile
    assert again.render() == profile.render()


# ─── what review found, kept out for good ────────────────────────────────


def test_a_machine_with_no_rate_is_offered_only_when_no_rated_machine_fits() -> None:
    """At a high rate the rated boxes need many instances, and an unrated box would
    look cheaper while promising nothing. It stays out until nothing rated fits."""
    facts = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 224})
    profile = serving.profile(facts, 2_000_000, _prices())

    assert profile.chosen is not None
    assert profile.chosen.capacity_per_hour is not None
    assert all(cost.capacity_per_hour is not None for cost in profile.by_cloud)


def test_zero_reported_tokens_are_not_a_measurement() -> None:
    """A backend that sends no usage leaves zeros, and zero tokens is not a price."""
    record = json.dumps(
        {
            "system": "s" * 400,
            "user_template": "{input}",
            "tokens_in_per_record": 0.0,
            "tokens_out_per_record": 0.0,
            "records_measured": 50,
        }
    )
    facts = serving.facts_from_prompt(record, provider="openai", model="mini")

    assert facts.records_measured == 0
    assert facts.tokens_in == pytest.approx(407 / 4)
    assert "the backend reported no token usage" in facts.basis[0]


def test_answers_whose_replies_carried_no_usage_are_named_as_the_reason() -> None:
    """The shape submit() writes: nothing measured, and records answered fresh."""
    record = json.dumps(
        {
            "system": "s" * 400,
            "user_template": "{input}",
            "tokens_in_per_record": None,
            "tokens_out_per_record": None,
            "records_measured": 0,
            "records_unmetered": 50,
        }
    )
    facts = serving.facts_from_prompt(record, provider="openai", model="mini")

    assert facts.records_measured == 0
    assert "the backend reported no token usage" in facts.basis[0]


def test_the_cached_answer_estimate_reads_the_winners_own_prompt() -> None:
    record = json.dumps({"system": "x" * 800, "user_template": "{input}", "records_measured": 0})
    facts = serving.facts_from_prompt(record, provider="openai", model="mini", prompt_chars=40)

    assert facts.tokens_in == pytest.approx(807 / 4)


def test_cells_after_the_one_that_wrote_the_predictions_do_not_price_the_winner() -> None:
    cells = [
        {
            "code": "m = HistGradientBoostingClassifier().fit(X_train, y_train)\n"
            "pd.Series(m.predict(X_holdout)).to_csv('predictions.csv', index=False)",
            "error": None,
        },
        {
            "code": "m2 = RandomForestClassifier().fit(X_train, y_train)\nprint(m2.score(X, y))",
            "error": None,
        },
    ]
    facts = serving.facts_from_code(cells, "", n_features=5)

    assert facts.estimator_family == "boosting"


def test_a_blend_is_priced_by_all_the_models_that_make_its_answers() -> None:
    """Three live winners averaged a booster with a logistic regression, which stood alone on
    the last cell: the last page called them a linear pipeline."""
    fit = "m = HistGradientBoostingClassifier().fit(Xa, ya)\nph = m.predict_proba(Xh)[:, 1]"
    blend = (
        "lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xa, ya)\n"
        "both = (ph + lr.predict_proba(Xh)[:, 1]) / 2\n"
        "pd.Series((both >= 0.5).astype(int)).to_csv('predictions.csv', index=False)"
    )
    cells = [{"code": fit, "error": None}, {"code": blend, "error": None}]

    facts = serving.facts_from_code(cells, "", n_features=19)

    assert facts.estimator_family == "boosting"
    assert facts.components == ["HistGradientBoostingClassifier", "LogisticRegression"]


def test_a_cell_that_wrote_the_answers_and_then_failed_is_priced_by_its_model() -> None:
    write = "pd.Series({}.predict(Xh)).to_csv('predictions.csv', index=False)"
    cells = [
        {"code": f"m = HistGradientBoostingClassifier().fit(Xa, ya)\n{write.format('m')}"},
        {"code": "rf = RandomForestClassifier().fit(Xa, ya)"},
        {"code": f"{write.format('rf')}\nprint(rf.x)", "error": "AttributeError: x", "counts": 1},
    ]

    assert serving.facts_from_code(cells, "", n_features=3).estimator_family == "tree_ensemble"


@pytest.mark.parametrize("name", ["QuantileTransformer", "KNeighborsTransformer", "SGDOneClassSVM"])
def test_a_preprocessor_that_shares_a_prefix_with_an_estimator_is_not_one(name: str) -> None:
    assert serving.estimator_family(name) is None


def test_dropped_stages_narrow_the_head_and_are_said_out_loud() -> None:
    whole = serving.facts_from_recipe(
        {"backbone": "resnet18", "image_size": 224, "head": [("linear", 256)]}
    )
    cut = serving.facts_from_recipe(
        {"backbone": "resnet18", "image_size": 224, "drop_stages": 1, "head": [("linear", 256)]}
    )

    assert whole.weights is not None
    assert cut.weights is not None
    # The head starts from the kept stage's width, 256, instead of the last stage's 512.
    assert whole.weights - cut.weights == (512 + 1) * 256 - (256 + 1) * 256
    assert cut.basis[0] == "resnet18 with 1 stage dropped and head linear(256) at 224 px"
    assert "served network is smaller than this" in cut.basis[-1]


@pytest.mark.parametrize(
    ("table", "box"),
    [
        pytest.param(_prices(), "gcp small", id="all-of-its-cpu"),
        pytest.param(shipped(), "gcp e2-small", id="a-share-of-its-cpu"),
    ],
)
def test_a_stack_with_nothing_to_compute_prices_one_box_instead_of_dividing_by_zero(
    table: Prices, box: str
) -> None:
    facts = serving.facts_from_recipe(
        {"backbone": "layers_net", "image_size": 64, "layers": [("pool",)]}
    )
    profile = serving.profile(facts, 1000, table)

    assert profile.chosen is not None
    assert profile.chosen.label == box
    assert profile.chosen.capacity_per_hour is None


def test_a_mixture_model_is_sized_by_all_its_experts() -> None:
    facts = serving.facts_from_prompt(None, provider="ollama", model="mixtral:8x7b")

    assert facts.parameters == 56_000_000_000


def test_a_recipe_with_layers_prices_the_stack_whatever_the_backbone_says() -> None:
    facts = serving.facts_from_recipe(
        {"backbone": "resnet18", "image_size": 64, "layers": [("conv", 16), ("linear", 8)]}
    )

    assert facts.backbone == "layers_net"
    assert facts.basis[0].startswith("your own stack conv(16) linear(8)")


def test_an_empty_recipe_is_unpriced_rather_than_priced_as_a_default() -> None:
    profile = serving.profile(serving.facts_from_recipe({}), 1000, _prices())

    assert profile.unpriced_because == "the winner left no recipe to price"


@pytest.mark.parametrize(
    ("backend", "base_url", "provider"),
    [
        ("openai", None, "openai"),
        ("openai-compatible", "https://api.openai.com/v1", "openai"),
        ("openai-compatible", "https://API.together.xyz/v1/", "together"),
        ("openai-compatible", "http://10.0.0.5:8000/v1", "openai-compatible"),
        ("vllm", None, "vllm"),
    ],
)
def test_the_provider_is_the_cloud_the_base_url_points_at(
    backend: str, base_url: str | None, provider: str
) -> None:
    assert serving.provider_for(backend, base_url) == provider


def test_the_reference_table_refuses_a_backbone_with_no_size() -> None:
    with pytest.raises(ValidationError, match="no measured size"):
        CpuReference(measured_on="x", backbone_ms={"resnet18": {}}, tabular_ms={})


def test_a_one_box_machine_says_the_rate_is_not_estimated_on_its_own_line() -> None:
    facts = serving.facts_from_prompt(None, provider="ollama", model="gemma4:12b")
    line = serving.profile(facts, 1000, _prices()).render()[0]

    assert line.startswith("serving: about $365.00 a month for one aws t4 (whether it serves 1,000")


def test_the_basis_says_interpolated_when_the_size_was_not_measured() -> None:
    facts = serving.facts_from_recipe({"backbone": "resnet18", "image_size": 96})
    profile = serving.profile(facts, 1000, _prices())

    assert any("interpolated between sizes measured" in line for line in profile.basis)


# ─── the wall (Sprint 5 Day 3) ───────────────────────────────────────────────


def _resnet18() -> ServingFacts:
    return serving.facts_from_recipe({"backbone": "resnet18", "image_size": 64})


def test_the_wall_prices_facts_against_the_table_and_says_whether_they_fit() -> None:
    prices = _prices()
    priced = serving.profile(_resnet18(), 1000, prices).chosen
    assert priced is not None
    wall = serving.Wall(requests_per_hour=1000, prices=prices, budget=priced.usd_per_month)
    assert wall.price(_resnet18()) == serving.Priced(priced.usd_per_month, True, host="gcp small")
    wall.budget = priced.usd_per_month - 0.01
    assert wall.price(_resnet18()).fits is False
    assert wall.price_recipe({"backbone": "resnet18", "image_size": 64}).fits is False
    # The budget a brief was judged under outranks the wall's current one.
    assert wall.price(_resnet18(), budget=1000.0).fits is True


def test_no_budget_means_everything_fits_and_an_unpriced_thing_is_never_refused() -> None:
    wall = serving.Wall(requests_per_hour=1000, prices=_prices())
    assert wall.price(_resnet18()).fits
    wall.budget = 0.5
    unpriced = wall.price(serving.facts_from_recipe({}))
    assert unpriced.usd_per_month is None
    assert unpriced.fits
    assert unpriced.unpriced_because == "the winner left no recipe to price"
    # None means nothing named and nothing carried: nothing to hold against the wall.
    assert wall.price_recipe(None) == serving.Priced(None, True)


def test_a_pricing_failure_leaves_the_thing_unpriced_and_never_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*a: object, **kw: object) -> None:
        raise ZeroDivisionError("a bad row")

    monkeypatch.setattr(serving, "profile", boom)
    wall = serving.Wall(requests_per_hour=1000, prices=_prices(), budget=1.0)
    priced = wall.price(_resnet18())
    assert (priced.usd_per_month, priced.fits) == (None, True)
    assert priced.unpriced_because == "pricing failed: a bad row"
    assert wall.price_recipe({"backbone": "resnet18", "layers": 42}).fits  # a recipe it cannot read


def test_a_profile_with_a_budget_says_which_side_of_it_the_price_falls() -> None:
    prices = _prices()
    within = serving.profile(_resnet18(), 1000, prices, budget=1000.0)
    assert within.within_budget is True
    assert within.budget_usd_per_month == 1000.0
    assert "on gcp small, within the $1,000 serving budget, prices:" in within.render()[0]
    over = serving.profile(_resnet18(), 1000, prices, budget=1.0)
    assert over.within_budget is False
    assert "on gcp small, over the $1 serving budget, prices:" in over.render()[0]
    cents = serving.profile(_resnet18(), 1000, prices, budget=12.5)
    assert "the $12.50 serving budget, " in cents.render()[0]
    plain = serving.profile(_resnet18(), 1000, prices)
    assert plain.within_budget is None
    assert plain.budget_usd_per_month is None
    assert "budget" not in plain.render()[0]
    unpriced = serving.profile(serving.facts_from_recipe({}), 1000, prices, budget=5.0)
    assert unpriced.within_budget is None
    assert unpriced.budget_usd_per_month == 5.0


def test_within_budget_has_to_agree_with_the_price_and_needs_a_budget() -> None:
    prices = _prices()
    priced = serving.profile(_resnet18(), 1000, prices, budget=1000.0)
    with pytest.raises(ValidationError, match="disagrees"):
        ServingProfile(**{**priced.model_dump(), "within_budget": False})
    plain = serving.profile(_resnet18(), 1000, prices)
    with pytest.raises(ValidationError, match="needs a budget"):
        ServingProfile(**{**plain.model_dump(), "within_budget": True})


def test_the_baseline_of_each_family_is_priced_from_what_is_in_hand() -> None:
    vision = serving.baseline_facts("vision", image_size=64)
    assert (vision.backbone, vision.image_size) == ("simple_cnn", 64)
    assert vision.basis[0] == "the plain CNN baseline at 64 px"
    table = serving.baseline_facts("tabular", n_features=12)
    assert table.estimator_family == "boosting"
    assert table.basis == ["boosting pipeline (HistGradientBoostingClassifier) on 12 features"]
    numbers = serving.baseline_facts("tabular", n_features=3, task="regression")
    assert numbers.components == ["HistGradientBoostingRegressor"]
    prompt = serving.baseline_facts("prompt", provider="openai", model="mini", prompt_chars=400)
    assert (prompt.provider, prompt.model) == ("openai", "mini")
    assert (prompt.tokens_in, prompt.records_measured) == (100.0, 0)


def test_a_finished_experiment_is_read_by_what_it_actually_did() -> None:
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

    def finished(changes: dict[str, object], artifacts: dict[str, str] | None = None) -> Experiment:
        metrics = Metrics(values={"f1": 0.9}, primary="f1", direction="maximize", n_samples=10)
        return Experiment(
            candidate=Candidate(description="d", changes=changes, rationale="r"),
            target="t",
            hypothesis="h",
            status="completed",
            result=ExperimentResult(experiment_id="e", metrics=metrics, artifacts=artifacts or {}),
        )

    image = serving.experiment_facts(
        finished({"recipe": {"backbone": "resnet50", "image_size": 96}}), family="vision"
    )
    assert (image.backbone, image.image_size) == ("resnet50", 96)
    cells = [
        {
            "code": "m = LogisticRegression().fit(X, y)\npd.DataFrame(p).to_csv('predictions.csv')",
            "error": None,
        }
    ]
    table = serving.experiment_facts(
        finished({"cells": cells, "code": "x"}), family="tabular", n_features=4
    )
    assert (table.estimator_family, table.n_features) == ("linear", 4)
    spec = serving.experiment_facts(
        finished({"model": "sklearn.ensemble.RandomForestClassifier"}), family="tabular"
    )
    assert spec.estimator_family == "tree_ensemble"
    record = json.dumps(
        {
            "system": "s",
            "user_template": "u",
            "tokens_in_per_record": 120,
            "tokens_out_per_record": 6,
            "records_measured": 50,
        }
    )
    prompt = serving.experiment_facts(
        finished({"code": "x"}, {"prompt.json": record}),
        family="prompt",
        provider="openai",
        model="mini",
    )
    assert (prompt.tokens_in, prompt.tokens_out, prompt.records_measured) == (120.0, 6.0, 50)


def test_the_cheapest_machine_that_could_hold_the_facts_and_the_list_of_refusals() -> None:
    wall = serving.Wall(requests_per_hour=1000, prices=_prices(), budget=5.0)
    assert wall.cheapest_machine(_resnet18()) == ("gcp small", pytest.approx(7.3))
    # A network too big for the small boxes lands on the one that holds it, not the cheapest.
    big = ServingFacts(
        family="vision", backbone="x", image_size=64, weights=int(2.5 * 2**30 / 4), multiply_adds=1
    )
    assert wall.cheapest_machine(big) == ("azure small", pytest.approx(0.04 * 730))
    api = serving.baseline_facts("prompt", provider="openai", model="mini", prompt_chars=40)
    assert wall.cheapest_machine(api) is None  # an API has no machine floor to quote
    wall.record_refusal("convnext_tiny", 98.0, "off the line")
    wall.record_refusal("convnext_tiny", 98.0, "off the line")
    wall.record_refusal("resnet50", 40.0, "brief refused", budget=20.0)
    assert wall.refused == [
        serving.Refused("convnext_tiny", 98.0, 5.0, "off the line"),
        serving.Refused("resnet50", 40.0, 20.0, "brief refused"),
    ]


def test_a_finished_experiment_over_the_budget_it_was_briefed_under_is_stamped() -> None:
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

    metrics = Metrics(values={"f1": 0.9}, primary="f1", direction="maximize", n_samples=10)
    exp = Experiment(
        candidate=Candidate(
            description="a fine-tune",
            changes={"recipe": {"backbone": "resnet18", "image_size": 64}},
            rationale="r",
        ),
        target="t",
        hypothesis="h",
        status="completed",
        result=ExperimentResult(experiment_id="e", metrics=metrics),
    )
    prices = _prices()
    chosen = serving.profile(_resnet18(), 1000, prices).chosen
    assert chosen is not None
    price = chosen.usd_per_month
    wall = serving.Wall(
        requests_per_hour=1000,
        prices=prices,
        budget=price - 1,
        facts_of=lambda e: serving.facts_from_recipe(e.candidate.changes["recipe"]),
    )
    # Briefed under a budget that covered it: the wall's later, lower budget does not apply.
    assert wall.stamp(exp, budget=price + 1) is None
    assert "over_budget" not in exp.candidate.changes
    assert wall.stamp(exp) is not None
    assert exp.candidate.changes["over_budget"] == round(price, 2)
    assert wall.refused == [serving.Refused("a fine-tune", price, price - 1, "trained")]
    # A lifted wall stamps nothing, and neither does a failed experiment.
    wall.budget = None
    assert wall.stamp(exp) is None
    failed = exp.model_copy(update={"result": ExperimentResult(experiment_id="f", error="boom")})
    wall.budget = price - 1
    assert wall.stamp(failed) is None


# ─── the wall remembers what it refused (v0.7 Day 4) ─────────────────────


def test_the_wall_rules_out_the_networks_it_refused_under_the_budget_standing_now() -> None:
    wall = serving.Wall(requests_per_hour=1000, prices=_prices(), budget=20.0)
    assert (wall.moves, wall.ruled_out()) == (0, [])
    wall.record_refusal("swap to convnext_tiny", 37.0, "off the line", network="convnext_tiny")
    wall.record_refusal("train at 128 px", 25.0, "off the line", network="resnet18")
    wall.record_refusal("convnext_tiny at 128 px", 49.0, "brief refused", network="convnext_tiny")
    wall.record_refusal("a stack from zero", 30.0, "off the line")
    wall.record_refusal("resnet50", 40.0, "brief refused", budget=10.0, network="resnet50")
    assert wall.refused[0] == serving.Refused(
        "swap to convnext_tiny", 37.0, 20.0, "off the line", "convnext_tiny"
    )
    assert wall.refused[3].network == ""
    assert wall.ruled_out() == ["convnext_tiny", "resnet18"]
    # A moved wall has refused nothing yet; a lifted one refuses nothing at all.
    wall.budget = 80.0
    assert wall.ruled_out() == []
    wall.budget = 10.0
    assert wall.ruled_out() == ["resnet50"]
    wall.budget = None
    assert wall.ruled_out() == []


@pytest.mark.parametrize(
    "name",
    [
        "timm_efficientnet_b0",
        "TIMM_EfficientNet_B0",
        "timm/efficientnet_b0",
        "hf_hub:timm/efficientnet_b0.ra_in1k",
        "hf-hub:timm/efficientnet_b0",
    ],
)
def test_every_way_a_timm_name_is_written_sizes_the_same_network(name: str) -> None:
    plain = serving.facts_from_model_name("efficientnet_b0", 64)
    facts = serving.facts_from_model_name(name, 64)
    assert facts.unpriced_because is None
    assert (facts.backbone, facts.weights, facts.multiply_adds) == (
        "efficientnet_b0",
        plain.weights,
        plain.multiply_adds,
    )


def test_an_own_network_is_sized_at_the_size_its_recipe_trains_at() -> None:
    at_64 = serving.facts_from_recipe({"model": "timm_efficientnet_b0", "image_size": 64})
    at_224 = serving.facts_from_recipe({"model": "efficientnet_b0"})
    assert (at_64.image_size, at_224.image_size) == (64, 224)
    assert at_64.multiply_adds is not None
    assert at_224.multiply_adds is not None
    assert at_64.multiply_adds < at_224.multiply_adds
