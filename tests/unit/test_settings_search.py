"""The settings search's rules on fake models: one screen over every (model, setting)
pair, the starting settings answered by the model screen read with no call, the top-2
check, a tie to the cheaper to serve, the climb above high, the money and time rules per
setting with the dearest left out first, a cut probe raised once, the serving wall per
setting, each pass at its own price, and a search that never refuses a run."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import call_settings, settings_search, tuning
from iterate.core.call_settings import AskedSettings, CallSettings, ModelRules
from iterate.core.prompt_runtime import NO_REPLY, AskStats, scorer_for
from iterate.core.prompting import Prompt

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

pytestmark = pytest.mark.unit

PROMPT = Prompt(system="say yes or no", user_template="{input}")
TRUTH = ["yes" if i % 2 == 0 else "no" for i in range(20)]
ROWS = [{"text": f"record {i}"} for i in range(20)]
ACCURACY = scorer_for("accuracy", "classification")
THINKS = ModelRules(
    efforts=("low", "medium", "high", "xhigh", "max"), thinking_off="disabled", levels_known=True
)
CANNOT = ModelRules(
    efforts=("low", "medium", "high", "xhigh", "max"), thinking_off="cannot", levels_known=True
)
OFF = CallSettings(max_tokens=64, temperature=None, thinking="disabled")
LOW = CallSettings(
    max_tokens=512, temperature=None, effort="low", thinking="adaptive", tool="auto", strict=True
)


def _right(i: int) -> str:
    return TRUTH[i]


def _wrong_on(*indexes: int) -> Callable[[int], str]:
    def answer(i: int) -> str:
        if i in indexes:
            return "no" if TRUTH[i] == "yes" else "yes"
        return TRUTH[i]

    return answer


@dataclass
class _World:
    """Every (model, label) as the fake hooks answer it: how it answers record i, what a
    call of it costs, what its probe finds, and the rules each check applies."""

    answers: dict[str, Callable[[int], str]] = field(default_factory=dict)
    usd: dict[str, float] = field(default_factory=dict)
    cut: dict[str, int] = field(default_factory=dict)
    refused: set[str] = field(default_factory=set)
    not_carried: dict[str, str] = field(default_factory=dict)
    slow: dict[str, float] = field(default_factory=dict)
    serving: dict[str, float] = field(default_factory=dict)
    out: dict[str, int] = field(default_factory=dict)
    probe_out: dict[str, int] = field(default_factory=dict)
    shares: dict[str, tuning.ScreenShare] = field(default_factory=dict)
    budget_wall: float | None = None
    calls: dict[str, int] = field(default_factory=dict)
    asked: dict[str, int] = field(default_factory=dict)
    spent: dict[str, float] = field(default_factory=dict)
    probed: list[str] = field(default_factory=list)
    admitted: list[tuple[str, float | None]] = field(default_factory=list)
    cached: dict[tuple[str, int], str] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)

    def key(self, setting: Any) -> str:
        return f"{setting.model.name}/{setting.label}"


class _Ask:
    """One setting's ask: answers from the world, files each answer in the cache, counts
    each call and its price on the model, and keeps the price each pass was admitted at."""

    def __init__(self, world: _World, setting: Any) -> None:
        self.world, self.setting = world, setting

    def __call__(
        self,
        prompt: Prompt,
        rows: Sequence[dict[str, Any]],
        *,
        stats: Any = None,
        strict: bool = True,
        cached_only: bool = False,
        after: int = 0,
        call_usd: float | None = None,
    ) -> list[str]:
        world, key = self.world, self.world.key(self.setting)
        model = self.setting.model.name
        if not cached_only:
            world.admitted.append((key, call_usd))
        out: list[str] = []
        for row in rows:
            i = int(str(row["text"]).split()[-1])
            hit = world.cached.get((key, i))
            if hit is not None or cached_only:
                out.append(hit or NO_REPLY)
                if stats is not None and hit is not None:
                    stats.served_prompt_tokens += 100
                    stats.served_completion_tokens += world.out.get(key, 30)
                    stats.served_records += 1
                continue
            answer = world.answers.get(key, _right)(i)
            world.cached[key, i] = answer
            world.calls[model] = world.calls.get(model, 0) + 1
            world.asked[key] = world.asked.get(key, 0) + 1
            world.spent[model] = world.spent.get(model, 0.0) + world.usd.get(key, 0.001)
            if stats is not None:
                stats.calls += 1
                stats.served_prompt_tokens += 100
                stats.served_completion_tokens += world.out.get(key, 30)
                stats.served_records += 1
            out.append(answer)
        return out


class _Hooks:
    def __init__(self, world: _World) -> None:
        self.world = world

    def probe(self, setting: Any) -> settings_search.Probed:
        world, key = self.world, self.world.key(setting)
        world.probed.append(f"{key}@{setting.settings.max_tokens}")
        model = setting.model.name
        world.calls[model] = world.calls.get(model, 0) + 1
        world.spent[model] = world.spent.get(model, 0.0) + world.usd.get(key, 0.001)
        world.cached[key, 0] = world.answers.get(key, _right)(0)
        if key in world.refused:
            return settings_search.Probed(
                setting.settings, 0.0, 1.0, 0.1, 1, why=f"{key} refuses the effort it sends"
            )
        if setting.settings.max_tokens <= world.cut.get(key, 0):
            return settings_search.Probed(setting.settings, 0.0, 1.0, 0.1, 1, cut=True)
        return settings_search.Probed(
            settings=setting.settings,
            answer=30.0,
            in_factor=1.0,
            seconds=world.slow.get(key, 0.1),
            calls=1,
            call_usd=world.usd.get(key, 0.001),
            tokens=(100, world.probe_out.get(key, 30)),
            probe=f"probe of {key}",
        )

    def asker(self, setting: Any) -> Callable[..., list[str]]:
        return _Ask(self.world, setting)

    def carried(self, setting: Any, probed: Any) -> str | None:
        return self.world.not_carried.get(self.world.key(setting))

    def too_slow(self, setting: Any, seconds_a_call: float, *, alone: bool) -> str | None:
        return f"at {seconds_a_call:.0f} s a record it is too slow" if seconds_a_call > 10 else None

    def serving(
        self, setting: Any, tokens_in: float, tokens_out: float
    ) -> tuple[float | None, str, str | None]:
        usd = self.world.serving.get(self.world.key(setting), 10.0) * tokens_out / 30
        wall = self.world.budget_wall
        over = f"serves for about ${usd:,.2f} a month" if wall is not None and usd > wall else None
        return usd, "api", over

    def spend(self, setting: Any) -> tuple[int, int, int, float | None]:
        model = setting.model.name
        calls = self.world.calls.get(model, 0)
        return calls, 100 * calls, 30 * calls, self.world.spent.get(model, 0.0)

    def share(self, setting: Any) -> tuning.ScreenShare:
        name = setting.name
        found = self.world.shares.get(self.world.key(setting))
        if found is not None:
            return found
        return tuning.ScreenShare(name, 0.0, 0.0, 0.0, 0.0, free=setting.starting)

    def guess_seconds(self, setting: Any) -> tuning.SettingTime:
        return tuning.SettingTime(setting.name, 0.0 if setting.from_screen else 60.0, 30.0)

    def say(self, line: str) -> None:
        self.world.lines.append(line)


def _model(
    name: str,
    rules: ModelRules = THINKS,
    starting: CallSettings = OFF,
    *,
    from_screen: bool = True,
    asked: AskedSettings | None = None,
    free: bool = False,
) -> settings_search.Model:
    return settings_search.Model(
        name=name,
        provider=name.split(" ", 1)[0],
        scope=name.split(" ", 1)[0],
        rules=rules,
        starting=starting,
        asked=asked or AskedSettings(),
        think_cap=512,
        free=free,
        from_screen=from_screen,
        call_usd=0.001,
    )


def _screened(world: _World, *models: settings_search.Model) -> None:
    """Each model's starting setting answered by the model screen: its base and check
    rows in the cache, as the screen left them."""
    for model in models:
        key = f"{model.name}/{call_settings.label(model.starting)}"
        if not model.from_screen:
            continue
        for i in range(20):
            world.cached[key, i] = world.answers.get(key, _right)(i)


def _search_or_none(
    world: _World, *models: settings_search.Model, **kw: Any
) -> settings_search.Found | None:
    _screened(world, *models)
    return settings_search.search(
        list(models),
        _Hooks(world),
        prompt=PROMPT,
        rows=ROWS,
        truth=TRUTH,
        base=10,
        check=20,
        score=ACCURACY,
        **kw,
    )


def _search(world: _World, *models: settings_search.Model, **kw: Any) -> settings_search.Found:
    found = _search_or_none(world, *models, **kw)
    assert found is not None
    return found


def _names(found: settings_search.Found) -> list[str]:
    return [s.name for s in found.ranked]


# ─── one screen over every pair ──────────────────────────────────────────────


def test_the_starting_settings_the_screen_answered_are_read_with_no_call() -> None:
    world = _World(answers={"a m/effort low": _wrong_on(1, 2), "b m/effort low": _wrong_on(3, 4)})
    a, b = _model("a m"), _model("b m")
    found = _search(world, a, b)
    assert world.asked.get("a m/thinking off", 0) == world.asked.get("b m/thinking off", 0) == 0
    assert found.by_name["a m (thinking off)"].from_screen
    assert not any(p.endswith("thinking off@64") for p in world.probed)


def test_every_pair_of_both_models_is_compared_on_the_records_every_pair_answered() -> None:
    world = _World(answers={"a m/effort high": lambda i: NO_REPLY if i == 5 else TRUTH[i]})
    found = _search(world, _model("a m"), _model("b m"))
    assert found.outcome.paired == 9
    assert {s.compared for s in found.outcome.standings if s.left_out is None} == {9}
    assert len(found.ranked) == 8


def test_the_top_2_are_checked_on_the_next_chunk_and_the_higher_over_both_wins() -> None:
    world = _World(
        answers={
            "a m/thinking off": _wrong_on(1, 2, 3),
            "a m/effort medium": _wrong_on(15, 16, 17, 18),
            "a m/effort high": _wrong_on(4),
            "b m/thinking off": _wrong_on(1, 2, 3, 4),
            "b m/effort low": _wrong_on(1, 2, 3, 4),
            "b m/effort medium": _wrong_on(1, 2, 3, 4),
            "b m/effort high": _wrong_on(1, 2, 3, 4),
            "a m/effort low": _wrong_on(1, 2),
        }
    )
    found = _search(world, _model("a m"), _model("b m"))
    out = found.outcome
    # medium is right on every base record and high misses one; over both chunks medium
    # misses four and high one, so high wins.
    assert out.checked
    assert found.chosen.name == "a m (effort high)"
    assert out.top2 == ("a m (effort high)", "a m (effort medium)")


def test_an_equal_score_goes_to_the_cheaper_to_serve() -> None:
    world = _World(serving={"a m/thinking off": 50.0, "a m/effort low": 5.0})
    found = _search(world, _model("a m"))
    assert found.chosen.name == "a m (effort low)"
    assert found.outcome.tie is not None


def test_an_equal_score_at_an_equal_price_goes_to_the_one_ranked_first() -> None:
    found = _search(_World(), _model("a m"))
    assert found.chosen.name == "a m (thinking off)"


def test_the_search_flips_the_model_when_the_runner_up_wins_at_another_setting() -> None:
    world = _World(
        answers={
            "a m/thinking off": _wrong_on(1),
            "a m/effort low": _wrong_on(1),
            "a m/effort medium": _wrong_on(1),
            "a m/effort high": _wrong_on(1),
            "b m/thinking off": _wrong_on(1, 2),
        }
    )
    found = _search(world, _model("a m"), _model("b m"))
    assert found.chosen.model.name == "b m"
    assert found.searched == ("a m", "b m")


# ─── the climb above high ────────────────────────────────────────────────────


def test_xhigh_is_tried_only_while_high_leads_and_max_only_while_xhigh_does() -> None:
    world = _World(
        answers={
            "a m/thinking off": _wrong_on(1, 2, 3),
            "a m/effort low": _wrong_on(1, 2, 3),
            "a m/effort medium": _wrong_on(1, 2),
            "a m/effort high": _wrong_on(1),
        }
    )
    found = _search(world, _model("a m"))
    names = [s.name for s in found.settings]
    assert "a m (effort xhigh)" in names
    assert "a m (effort max)" in names
    assert any(
        "a m (effort xhigh) leads its model, so effort max is tried" in line for line in world.lines
    )
    assert any(
        "a m (effort high) leads its model, so effort xhigh is tried" in line
        for line in world.lines
    )


def test_xhigh_is_not_tried_when_a_level_below_high_leads() -> None:
    world = _World(answers={"a m/effort high": _wrong_on(1), "a m/effort xhigh": _wrong_on()})
    found = _search(world, _model("a m"))
    assert all(not s.above_high for s in found.settings)
    assert not any("xhigh" in p for p in world.probed)


def test_the_climb_stops_at_xhigh_when_xhigh_does_not_lead() -> None:
    world = _World(
        answers={
            "a m/thinking off": _wrong_on(1, 2),
            "a m/effort low": _wrong_on(1, 2),
            "a m/effort medium": _wrong_on(1, 2),
            "a m/effort xhigh": _wrong_on(1, 2, 3),
        }
    )
    found = _search(world, _model("a m"))
    names = [s.name for s in found.settings]
    assert "a m (effort xhigh)" in names
    assert "a m (effort max)" not in names


def test_a_start_over_the_serving_budget_does_not_lead_its_model_for_the_climb() -> None:
    """thinking off is right on every record but serves over the budget at its pass:
    high, the best under it, leads the model, so xhigh is tried."""
    world = _World(
        answers={
            "a m/effort low": _wrong_on(1, 2, 3),
            "a m/effort medium": _wrong_on(1, 2),
            "a m/effort high": _wrong_on(1),
        },
        serving={"a m/thinking off": 900.0},
        budget_wall=100.0,
    )
    found = _search(world, _model("a m"))
    assert (
        "settings search: a m (effort high) leads its model, so effort xhigh is tried"
        in world.lines
    )
    assert "a m (effort xhigh)" in [s.name for s in found.settings]


def test_no_climb_where_high_was_left_out() -> None:
    world = _World(refused={"a m/effort high"})
    found = _search(world, _model("a m"))
    assert all(not s.above_high for s in found.settings)
    assert "a m (effort high)" in found.left_out


# ─── money and time per setting ──────────────────────────────────────────────


def _share(name: str, alone: float) -> tuning.ScreenShare:
    return tuning.ScreenShare(name, 0.0, alone / 2, 0.0, alone / 2)


def test_the_dearest_setting_is_left_out_first_with_its_figure() -> None:
    world = _World(
        shares={
            "a m/thinking off": tuning.ScreenShare("a m (thinking off)", 0, 0, 0, 1.0, free=True),
            "a m/effort low": _share("a m (effort low)", 1.0),
            "a m/effort medium": _share("a m (effort medium)", 2.0),
            "a m/effort high": _share("a m (effort high)", 6.0),
        }
    )
    found = _search(world, _model("a m"), budget=5.0)
    assert set(found.left_out) == {"a m (effort high)"}
    assert found.left_out["a m (effort high)"].startswith("needs about $6.00 for its probe")
    assert not any(p.startswith("a m/effort high") for p in world.probed)
    assert any("a m (effort high) left out: needs about $6.00" in line for line in world.lines)


def test_a_setting_the_money_left_cannot_carry_at_its_probed_price_is_left_out_named() -> None:
    world = _World(not_carried={"a m/effort medium": "a --tuning-budget of about $9 would"})
    found = _search(world, _model("a m"))
    assert found.left_out["a m (effort medium)"] == "a --tuning-budget of about $9 would"
    assert "a m/effort medium@1024" in world.probed
    assert not any(key == "a m/effort medium" for key, _ in world.admitted)


def test_a_slow_setting_is_left_out_by_the_time_rule_before_its_pass() -> None:
    world = _World(slow={"a m/effort high": 128.0})
    found = _search(world, _model("a m"))
    assert found.left_out["a m (effort high)"] == "at 128 s a record it is too slow"
    assert not any(key == "a m/effort high" for key, _ in world.admitted)


def test_the_search_never_refuses_a_run_the_starting_setting_is_always_in() -> None:
    world = _World(refused={"a m/effort low", "a m/effort medium", "a m/effort high"})
    found = _search(world, _model("a m"))
    assert found.chosen.name == "a m (thinking off)"
    assert found.chosen.starting


def test_each_pass_is_admitted_at_its_own_probes_price() -> None:
    world = _World(
        usd={"a m/effort low": 0.002, "a m/effort medium": 0.004, "a m/effort high": 0.01}
    )
    _search(world, _model("a m"))
    firsts = dict(world.admitted)
    assert firsts["a m/effort low"] == pytest.approx(0.002)
    assert firsts["a m/effort medium"] == pytest.approx(0.004)
    assert firsts["a m/effort high"] == pytest.approx(0.01)


def test_a_starting_setting_on_a_pinned_run_is_paid_and_admitted_at_its_own_average() -> None:
    world = _World()
    _search(world, _model("a m", from_screen=False))
    assert ("a m/thinking off", 0.001) in world.admitted


# ─── the cap ────────────────────────────────────────────────────────────────


def test_a_probe_cut_at_its_cap_is_asked_once_more_at_four_times_the_room() -> None:
    world = _World(cut={"a m/effort medium": 1024})
    found = _search(world, _model("a m"))
    assert world.probed.count("a m/effort medium@1024") == 1
    assert world.probed.count("a m/effort medium@4096") == 1
    medium = found.by_name["a m (effort medium)"]
    assert medium.settings.max_tokens == 4096
    assert medium.raised
    assert any("asked once more with room for 4,096" in line for line in world.lines)


def test_a_setting_cut_again_is_left_out_alone() -> None:
    world = _World(cut={"a m/effort medium": 10_000})
    found = _search(world, _model("a m"))
    assert found.left_out["a m (effort medium)"] == (
        "it thinks past the room iterate gives: its probe was cut at 1,024 tokens and again at "
        "4,096"
    )
    assert {s.name for s in found.ranked} == {
        "a m (thinking off)",
        "a m (effort low)",
        "a m (effort high)",
    }


def test_a_pinned_cap_is_not_raised_on_a_cut() -> None:
    world = _World(cut={"a m/effort medium": 300})
    found = _search(world, _model("a m", asked=AskedSettings(max_tokens=300)))
    assert "the room --target-max-tokens pins" in found.left_out["a m (effort medium)"]
    assert not any(p.endswith("@1200") for p in world.probed)


def test_a_cap_is_never_raised_after_a_pass() -> None:
    world = _World(answers={"a m/effort low": lambda i: NO_REPLY if i > 3 else TRUTH[i]})
    found = _search(world, _model("a m"))
    assert "a m (effort low)" in found.left_out
    assert world.probed.count("a m/effort low@512") == 1
    assert not any(p.startswith("a m/effort low@2048") for p in world.probed)


def test_a_refused_setting_is_left_out_with_why() -> None:
    world = _World(refused={"a m/effort medium"})
    found = _search(world, _model("a m"))
    assert found.left_out["a m (effort medium)"] == "a m/effort medium refuses the effort it sends"


# ─── the serving wall per setting ────────────────────────────────────────────


def test_a_setting_over_the_serving_budget_is_left_out_before_its_check() -> None:
    """Over at its probe and at its pass: asked its first pass, priced there, and never
    asked the check rows."""
    world = _World(serving={"a m/effort high": 900.0}, budget_wall=100.0)
    found = _search(world, _model("a m"))
    assert found.left_out["a m (effort high)"] == "serves for about $900.00 a month"
    assert [key for key, _ in world.admitted].count("a m/effort high") == 1
    assert world.asked["a m/effort high"] == 9
    assert found.by_name["a m (effort high)"].first_pass_in


def test_a_setting_its_probe_prices_inside_the_budget_is_held_to_it_again_at_its_pass() -> None:
    """The probe's one record wrote 30 tokens, the pass 300 a record: priced from its
    own pass, the setting serves over the budget and is left out before its check."""
    world = _World(out={"a m/effort high": 300}, budget_wall=50.0)
    found = _search(world, _model("a m"))
    assert found.left_out["a m (effort high)"] == "serves for about $100.00 a month"
    assert any(key == "a m/effort high" for key, _ in world.admitted)
    assert "a m (effort high)" not in {s.name for s in found.ranked}
    assert world.asked["a m/effort high"] == 9
    assert found.by_name["a m (effort high)"].first_pass_in


def test_a_setting_its_probe_prices_over_the_budget_is_kept_when_its_pass_serves_under_it() -> None:
    """The probe's one record wrote 600 tokens, the pass 30 a record: priced from its own
    pass the setting serves for $10 a month under a $100 budget, so it stays in, and
    chosen, the price it carries is its pass's, not its probe's $200."""
    best = _wrong_on(1, 2)
    world = _World(
        answers={
            "a m/thinking off": best,
            "a m/effort medium": best,
            "a m/effort high": best,
        },
        probe_out={"a m/effort low": 600},
        budget_wall=100.0,
    )
    for model in (_model("a m"), _model("a m", from_screen=False)):
        world.cached.clear()
        found = _search(world, model)
        low = found.by_name["a m (effort low)"]
        assert "a m (effort low)" not in found.left_out
        assert found.chosen is low
        assert low.serving_usd == pytest.approx(10.0)
        assert world.asked["a m/effort low"] >= 9


def test_prepare_holds_no_setting_to_the_serving_budget_at_its_probe() -> None:
    """The model screen's thinking entrant is prepared alone before the screen: its probe
    over the budget leaves it in and unpriced, and its first pass prices it."""
    world = _World(probe_out={"a m/effort low": 600}, budget_wall=100.0)
    setting = settings_search.Setting(_model("a m", from_screen=False), LOW)
    left: dict[str, str] = {}
    ask = settings_search.Ask(setting, _Hooks(world), left)
    assert ask.prepare() is None
    assert left == {}
    assert setting.serving_usd is None
    assert not setting.first_pass_in
    stats = AskStats()
    ask(PROMPT, ROWS[:10], stats=stats, strict=False)
    assert setting.first_pass_in
    assert setting.serving_usd == pytest.approx(10.0)
    assert left == {}


def test_a_setting_left_out_at_its_probe_never_has_its_first_pass_in() -> None:
    world = _World(refused={"a m/effort medium"}, not_carried={"a m/effort high": "dear"})
    found = _search(world, _model("a m"))
    assert not found.by_name["a m (effort medium)"].first_pass_in
    assert not found.by_name["a m (effort high)"].first_pass_in
    assert found.by_name["a m (effort low)"].first_pass_in


def test_a_starting_setting_is_priced_from_its_pass_and_never_left_out_by_the_wall() -> None:
    world = _World(serving={"a m/thinking off": 900.0}, budget_wall=100.0)
    found = _search(world, _model("a m"))
    start = found.by_name["a m (thinking off)"]
    assert start.serving_usd == pytest.approx(900.0)
    assert "a m (thinking off)" not in found.left_out


def test_a_starting_setting_over_the_budget_at_its_pass_ranks_behind_every_setting_under_it() -> (
    None
):
    """thinking off scores best, but its pass serves for $900 a month over $100: it stays
    in, ranked last, and the top 2 checked are the two best under the budget."""
    world = _World(
        answers={
            "a m/effort low": _wrong_on(1),
            "a m/effort medium": _wrong_on(1, 2),
            "a m/effort high": _wrong_on(1, 2, 3),
        },
        serving={"a m/thinking off": 900.0},
        budget_wall=100.0,
    )
    for model in (_model("a m"), _model("a m", from_screen=False)):
        world.cached.clear()
        world.asked.clear()
        found = _search(world, model)
        start = found.by_name["a m (thinking off)"]
        assert "a m (thinking off)" not in found.left_out
        assert start.over == "serves for about $900.00 a month"
        assert found.outcome.top2 == ("a m (effort low)", "a m (effort medium)")
        assert found.chosen.name == "a m (effort low)"
        assert _names(found)[-1] == "a m (thinking off)"
        assert world.asked.get("a m/thinking off", 0) == (0 if model.from_screen else 10)


def test_with_one_setting_under_the_budget_it_is_chosen_with_no_check() -> None:
    """The start serves over the budget and the others are left out at their passes:
    the one setting left under it is chosen, and no check row is asked of the start."""
    world = _World(
        answers={"a m/thinking off": _right, "a m/effort low": _wrong_on(1, 2)},
        serving={"a m/thinking off": 900.0, "a m/effort medium": 900.0, "a m/effort high": 900.0},
        budget_wall=100.0,
    )
    found = _search(world, _model("a m", from_screen=False))
    assert found.chosen.name == "a m (effort low)"
    assert not found.stands
    assert not found.outcome.checked
    assert world.asked["a m/thinking off"] == 10
    assert world.asked["a m/effort low"] == 9


# ─── the lines ───────────────────────────────────────────────────────────────


def test_the_start_line_names_the_settings_the_rows_the_money_and_the_minutes() -> None:
    world = _World(
        shares={
            "a m/effort low": tuning.ScreenShare("a m (effort low)", 0.01, 0.1, 0.1, 0.5),
            "a m/effort medium": tuning.ScreenShare("a m (effort medium)", 0.01, 0.2, 0.2, 0.5),
            "a m/effort high": tuning.ScreenShare("a m (effort high)", 0.01, 0.4, 0.4, 0.5),
        }
    )
    _search(world, _model("a m"), _model("b m", rules=ModelRules()), budget=10.0)
    assert world.lines[0] == (
        "settings search: 5 settings of a m and b m on the same 10 records, the top 2 on 10 "
        "more: about $0.73 to $1.33 and about 4 to 6 minutes"
    )


def test_the_start_lines_most_counts_every_level_above_high_it_may_climb_to() -> None:
    climbs = {
        "a m/effort xhigh": tuning.ScreenShare("a m (effort xhigh)", 0.01, 0.8, 0.8, 0.5),
        "a m/effort max": tuning.ScreenShare("a m (effort max)", 0.01, 1.6, 1.6, 0.5),
    }
    world = _World(shares=climbs)
    _search(world, _model("a m"), budget=100.0)
    # The least is the settings up to high, all free here; the most adds both climbs'
    # probes and passes, and their check rows as the two dearest.
    assert world.lines[0].endswith("about $0.00 to $4.82 and about 4 to 6 minutes")


def test_a_search_of_one_provider_names_it_once() -> None:
    world = _World()
    _search(
        world,
        _model("anthropic claude-opus-5-5", CANNOT, LOW),
        _model("anthropic claude-sonnet-5-5"),
    )
    assert world.lines[0].startswith(
        "settings search: 7 settings of anthropic claude-opus-5-5 and claude-sonnet-5-5 on the "
        "same 10 records"
    )


def test_a_model_with_one_setting_makes_nothing_searchable() -> None:
    assert not settings_search.searchable(
        [_model("a m", ModelRules(), CallSettings(max_tokens=64))]
    )
    assert settings_search.searchable([_model("a m")])


def test_the_same_setting_spread_is_said_by_provider_in_the_metric_it_was_measured_in() -> None:
    assert settings_search.spread_words("anthropic", "f1") == (
        "a setting of anthropic moved from itself by up to 0.039 f1 on 100 tweet_irony records "
        f"(4 pairs) and 0.002 on 200 (1 pair), on {settings_search.SPREAD_SOURCE}"
    )
    assert settings_search.spread("groq") is None
    assert "not measured yet" in settings_search.spread_words("groq", "f1")


def test_a_spread_measured_in_another_metric_is_never_said_as_this_runs() -> None:
    assert settings_search.spread("anthropic", "rmse") is None
    assert settings_search.spread_words("anthropic", "rmse") == (
        "how far a setting of anthropic moves from itself is not measured in rmse"
    )


def test_on_pass_is_told_each_setting_and_its_chunk() -> None:
    world = _World()
    told: list[tuple[str, str]] = []
    _search(world, _model("a m"), on_pass=lambda s, standing, chunk: told.append((s.name, chunk)))
    assert ("a m (thinking off)", "first") in told
    assert ("a m (effort high)", "first") in told
    assert [chunk for _, chunk in told].count("check") == 2


# ─── what the money leaves the run, and what a pass spent ────────────────────


def test_a_climb_the_money_left_cannot_carry_is_left_out_before_its_probe() -> None:
    world = _World(
        answers={
            "a m/thinking off": _wrong_on(1, 2, 3),
            "a m/effort low": _wrong_on(1, 2, 3),
            "a m/effort medium": _wrong_on(1, 2),
            "a m/effort high": _wrong_on(1),
        },
        usd={"a m/effort high": 0.1},
        shares={"a m/effort xhigh": _share("a m (effort xhigh)", 3.0)},
    )
    found = _search(world, _model("a m"), budget=5.0, spent=1.0)
    # high's probe and pass spent $1.00 of what was left: $2 more cannot carry xhigh's $3.
    assert found.left_out["a m (effort xhigh)"].startswith("needs about $3.00 for its probe")
    assert not any("xhigh" in p for p in world.probed)
    assert "a m (effort max)" not in [s.name for s in found.settings]
    assert any(
        "a m (effort high) leads its model, but effort xhigh is left out: needs about $3.00" in line
        for line in world.lines
    )


def test_a_climb_the_money_carries_is_tried() -> None:
    world = _World(
        answers={
            "a m/thinking off": _wrong_on(1, 2),
            "a m/effort low": _wrong_on(1, 2),
            "a m/effort medium": _wrong_on(1),
        },
        shares={"a m/effort xhigh": _share("a m (effort xhigh)", 3.0)},
    )
    found = _search(world, _model("a m"), budget=5.0, spent=1.0)
    assert "a m (effort xhigh)" in [s.name for s in found.ranked]


def test_where_the_money_leaves_only_the_starting_setting_one_line_says_it_stands() -> None:
    world = _World(
        shares={
            "a m/thinking off": tuning.ScreenShare("a m (thinking off)", 0, 0, 0, 1.0, free=True),
            "a m/effort low": _share("a m (effort low)", 4.0),
            "a m/effort medium": _share("a m (effort medium)", 5.0),
            "a m/effort high": _share("a m (effort high)", 6.0),
        }
    )
    found = _search(world, _model("a m", from_screen=False), budget=2.0)
    assert found.stands
    assert set(found.left_out) == {"a m (effort low)", "a m (effort medium)", "a m (effort high)"}
    assert world.lines[0].startswith("settings search: a m (effort low) left out: needs about $")
    assert world.lines[-1] == (
        "settings search: every other setting was left out, so a m goes on at the setting it "
        "starts at"
    )
    assert not any(line.startswith("settings search: 4 settings") for line in world.lines)
    assert world.probed == []
    assert world.asked == {}


class _StopsAfter(_Ask):
    """Asks ``n`` records of a pass, then the money check stops the run."""

    def __init__(self, world: _World, setting: Any, n: int) -> None:
        super().__init__(world, setting)
        self.n = n

    def __call__(self, prompt: Prompt, rows: Sequence[dict[str, Any]], **kw: Any) -> list[str]:
        from iterate.core.prompt_runtime import TuningBudgetSpent

        if kw.get("cached_only"):
            return super().__call__(prompt, rows, **kw)
        super().__call__(prompt, rows[: self.n], **kw)
        raise TuningBudgetSpent("the tuning budget of $1 cannot pay for another call")


class _StopsHigh(_Hooks):
    def asker(self, setting: Any) -> Callable[..., list[str]]:
        if setting.label == "effort high":
            return _StopsAfter(self.world, setting, 4)
        return super().asker(setting)


def test_a_pass_the_money_stops_part_way_keeps_the_calls_it_made() -> None:
    world = _World(usd={"a m/effort high": 0.01})
    model = _model("a m")
    _screened(world, model)
    found = settings_search.search(
        [model],
        _StopsHigh(world),
        prompt=PROMPT,
        rows=ROWS,
        truth=TRUTH,
        base=10,
        check=20,
        score=ACCURACY,
    )
    assert found is not None
    high = found.by_name["a m (effort high)"]
    # Record 0 was the probe's: records 1 to 3 were billed before the stop.
    assert (high.calls, high.probe_calls) == (3, 1)
    assert high.usd == pytest.approx(0.03)
    assert "a m (effort high)" in found.left_out


# ─── a setting probed once, the climb's lead, a slow pass ────────────────────


def test_a_setting_in_the_top_2_is_probed_once_and_its_check_pass_asks_no_probe() -> None:
    world = _World(
        cut={"a m/effort medium": 1024},
        answers={
            "a m/thinking off": _wrong_on(1),
            "a m/effort low": _wrong_on(1),
            "a m/effort high": _wrong_on(1),
        },
    )
    found = _search(world, _model("a m"))
    assert found is not None
    assert found.outcome.checked
    assert "a m (effort medium)" in found.outcome.top2
    assert world.probed.count("a m/effort medium@1024") == 1
    assert world.probed.count("a m/effort medium@4096") == 1


def test_the_climbs_lead_leaves_out_a_setting_the_screen_left_out() -> None:
    """low leaves records unanswered and is left out by the 1-in-5 rule; its gaps must
    not unpair the lead, which high holds among the settings still in."""
    world = _World(
        answers={
            "a m/thinking off": _wrong_on(5, 6, 7),
            "a m/effort low": lambda i: TRUTH[i] if i <= 3 else NO_REPLY,
            "a m/effort medium": _wrong_on(5, 6),
            "a m/effort high": _wrong_on(1),
        }
    )
    found = _search(world, _model("a m"))
    assert found is not None
    assert "a m (effort low)" in found.left_out
    assert "a m (effort xhigh)" in [s.name for s in found.settings]


def test_a_setting_whose_pass_runs_past_the_session_is_left_out_before_its_check() -> None:
    class _SlowPass(_Hooks):
        def too_slow(self, setting: Any, seconds_a_call: float, *, alone: bool) -> str | None:
            if not alone and setting.label == "effort high":
                return "its pass took too long a record"
            return super().too_slow(setting, seconds_a_call, alone=alone)

    world = _World(
        answers={
            "a m/thinking off": _wrong_on(1),
            "a m/effort low": _wrong_on(1),
            "a m/effort medium": _wrong_on(1),
        }
    )
    model = _model("a m")
    _screened(world, model)
    found = settings_search.search(
        [model],
        _SlowPass(world),
        prompt=PROMPT,
        rows=ROWS,
        truth=TRUTH,
        base=10,
        check=20,
        score=ACCURACY,
    )
    assert found is not None
    assert found.left_out["a m (effort high)"] == "its pass took too long a record"
    assert found.chosen.name != "a m (effort high)"


# ─── the model screen's thinking setting (call 10) and a search that chose nothing ──


def _with_low(
    world: _World,
    name: str,
    *,
    checked: bool = False,
    left_out: str | None = None,
    **kw: Any,
) -> settings_search.Model:
    """A model the model screen asked at thinking off and at effort low: low's base rows
    (and its check rows where the screen checked it) in the cache."""
    seen = settings_search.Screened(
        LOW, probe=f"probe of {name}/effort low", call_usd=0.002, checked=checked, left_out=left_out
    )
    model = dataclasses.replace(_model(name, **kw), screened=(seen,))
    if left_out is None:
        key = f"{name}/effort low"
        for i in range(20 if checked else 10):
            world.cached[key, i] = world.answers.get(key, _right)(i)
    return model


def test_a_thinking_setting_the_screen_asked_is_read_from_the_cache_with_no_probe() -> None:
    world = _World(answers={"a m/effort low": _wrong_on(1)})
    found = _search(world, _with_low(world, "a m", checked=True))
    low = found.by_name["a m (effort low)"]
    assert low.from_screen
    assert low.screened
    assert low.call_usd == pytest.approx(0.002)
    assert not any(p.startswith("a m/effort low@") for p in world.probed)
    assert world.asked.get("a m/effort low", 0) == 0


def test_a_thinking_setting_the_screen_left_out_stays_out_with_its_reason_unprobed() -> None:
    world = _World()
    model = _with_low(world, "a m", left_out="in the model screen, it is too slow")
    found = _search(world, model)
    assert found.left_out["a m (effort low)"] == "in the model screen, it is too slow"
    assert not any("effort low" in p for p in world.probed)
    assert not any("a m (effort low) left out" in line for line in world.lines)


def test_a_thinking_setting_the_screen_kept_keeps_the_search_going() -> None:
    """Every setting the search would probe is refused, but the screen's own thinking
    setting is still in: the search compares the pairs, and does not stand."""
    world = _World(
        refused={"a m/effort medium", "a m/effort high"},
        answers={"a m/thinking off": _wrong_on(1, 2), "a m/effort low": _wrong_on(1)},
    )
    found = _search(world, _with_low(world, "a m"))
    assert not found.stands
    assert found.chosen.name == "a m (effort low)"


def test_every_other_setting_refused_at_its_probe_stands_with_no_check() -> None:
    world = _World(refused={"a m/effort low", "a m/effort medium", "a m/effort high"})
    model = _model("a m", from_screen=False)
    found = _search(world, model)
    assert found.stands
    assert set(found.left_out) == {"a m (effort low)", "a m (effort medium)", "a m (effort high)"}
    # The starting setting's pass was asked its base rows, and no check after it.
    assert world.asked["a m/thinking off"] == 10
    assert world.lines[-1] == (
        "settings search: every other setting was left out, so a m goes on at the setting it "
        "starts at"
    )
    assert found.outcome.standings == []


def test_after_a_screen_the_one_line_says_the_model_screens_choice_stands() -> None:
    world = _World(
        refused={f"{m}/effort {e}" for m in ("a m", "b m") for e in ("low", "medium", "high")}
    )
    found = _search(world, _model("a m"), _model("b m"))
    assert found.stands
    assert world.lines[-1] == (
        "settings search: every other setting was left out, so the model screen's choice stands"
    )
    assert world.asked.get("a m/thinking off", 0) == world.asked.get("b m/thinking off", 0) == 0


def test_every_other_setting_left_out_in_its_pass_stands_with_no_check() -> None:
    """Each other setting leaves half its records unanswered once its probe is in: left
    out in its pass, so the search stands and asks no check rows."""

    def gaps(i: int) -> str:
        return NO_REPLY if i % 2 else TRUTH[i]

    world = _World(answers={f"a m/effort {e}": gaps for e in ("low", "medium", "high")})
    found = _search(world, _model("a m", from_screen=False))
    assert found.stands
    assert set(found.left_out) == {"a m (effort low)", "a m (effort medium)", "a m (effort high)"}
    assert all(found.by_name[name].calls for name in found.left_out)
    assert world.asked["a m/thinking off"] == 10
    assert world.lines[-1] == (
        "settings search: every other setting was left out, so a m goes on at the setting it "
        "starts at"
    )


def test_a_search_whose_only_other_pass_the_money_stops_part_way_stands() -> None:
    world = _World(usd={"a m/effort high": 0.01})
    model = _model(
        "a m",
        ModelRules(efforts=("high",), thinking_off="disabled", levels_known=True),
        from_screen=False,
    )
    found = settings_search.search(
        [model],
        _StopsHigh(world),
        prompt=PROMPT,
        rows=ROWS,
        truth=TRUTH,
        base=10,
        check=20,
        score=ACCURACY,
    )
    assert found is not None
    assert found.stands
    assert found.chosen.name == "a m (thinking off)"
    assert found.by_name["a m (effort high)"].calls == 3
    assert "a m (effort high)" in found.left_out


def test_the_screens_thinking_setting_left_out_and_the_rest_by_money_stands_before_a_probe() -> (
    None
):
    world = _World(
        shares={
            "a m/effort medium": _share("a m (effort medium)", 5.0),
            "a m/effort high": _share("a m (effort high)", 6.0),
        }
    )
    model = _with_low(world, "a m", left_out="in the model screen, it is too slow")
    found = _search(world, model, budget=2.0)
    assert found.stands
    assert world.probed == []
    assert world.asked == {}
    said = [line for line in world.lines if "left out" in line and "settings search: a m" in line]
    # The screen's own reason is not said again; the money's are, in the pool's order.
    assert [line.split(" left out")[0] for line in said] == [
        "settings search: a m (effort medium)",
        "settings search: a m (effort high)",
    ]
