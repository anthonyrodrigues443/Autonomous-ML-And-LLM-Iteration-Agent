"""The settings search's term in the estimate: its dollars and its minutes, low and high,
and whether a setting's seconds a record fit one experiment in a session."""

from __future__ import annotations

import pytest

from iterate.core.tuning import (
    ScreenShare,
    SettingTime,
    fits_session,
    minutes,
    screen_span,
    screen_whole,
    search_span,
)

pytestmark = pytest.mark.unit


def test_the_span_holds_every_pass_and_the_check_rows_of_the_two_cheapest_to_dearest() -> None:
    shares = [
        ScreenShare("start", 0.0, 0.0, 0.0, 1.0, free=True),
        ScreenShare("low", 0.01, 0.1, 0.1, 1.0),
        ScreenShare("medium", 0.01, 0.2, 0.2, 1.0),
        ScreenShare("high", 0.01, 0.4, 0.4, 1.0),
    ]
    times = [
        SettingTime("start", 0.0, 10.0),
        SettingTime("low", 60.0, 30.0),
        SettingTime("medium", 120.0, 60.0),
        SettingTime("high", 240.0, 120.0),
    ]
    (low, high), (fast, slow) = search_span(shares, times, retried=1.4)
    assert low == pytest.approx(0.73 + 0.0 + 0.1)
    assert high == pytest.approx((0.73 + 0.2 + 0.4) * 1.4)
    assert fast == pytest.approx(420 + 10 + 30)
    assert slow == pytest.approx((420 + 60 + 120) * 1.4)


def test_a_setting_the_screen_answered_costs_nothing_and_takes_no_time() -> None:
    shares = [ScreenShare("a", 0, 0, 0, 1, free=True), ScreenShare("b", 0, 0, 0, 1, free=True)]
    times = [SettingTime("a", 0, 0), SettingTime("b", 0, 0)]
    assert search_span(shares, times) == ((0.0, 0.0), (0.0, 0.0))


def test_the_model_screen_checks_two_models_so_its_span_takes_one_check_of_each() -> None:
    """Haiku 5.5 screened twice and Sonnet 5.5 once: the check goes to two models, so the
    least is Haiku's cheaper check and Sonnet's, never Haiku's two."""
    shares = [
        ScreenShare("haiku", 0.0, 0.05, 0.0005, 1.0, group="haiku"),
        ScreenShare("haiku (effort low)", 0.0, 0.05, 0.0006, 1.0, group="haiku"),
        ScreenShare("sonnet", 0.0, 0.1, 0.011, 1.0, group="sonnet"),
    ]
    low, high = screen_span(shares)
    assert low == pytest.approx(0.2 + 0.0005 + 0.011)
    assert high == pytest.approx(0.2 + 0.0006 + 0.011)
    # Ungrouped, as the settings search's own pairs are, two settings of one model may be
    # its top 2.
    loose = [ScreenShare(s.name, s.probe, s.screen, s.check, s.rest) for s in shares]
    assert screen_span(loose)[0] == pytest.approx(0.2 + 0.0005 + 0.0006)


def test_the_screens_whole_holds_the_check_rows_of_the_two_dearest_models() -> None:
    shares = [
        ScreenShare("sonnet", 0.0, 0.1, 0.5, 1.0, group="sonnet"),
        ScreenShare("sonnet (effort low)", 0.0, 0.1, 0.4, 1.0, group="sonnet"),
        ScreenShare("haiku", 0.0, 0.05, 0.01, 1.0, group="haiku"),
    ]
    assert screen_whole(shares) == pytest.approx(0.25 + 0.5 + 0.01 + 1.0)


def test_one_setting_alone_has_no_span() -> None:
    assert search_span([ScreenShare("a", 0.1, 1, 1, 1)], [SettingTime("a", 9, 9)]) == (
        (0.0, 0.0),
        (0.0, 0.0),
    )


@pytest.mark.parametrize(
    ("each", "calls", "fits"),
    [(1.2, 1500, True), (1.2, 1501, False), (128.0, 600, False), (0.5, 3600, True)],
)
def test_a_settings_seconds_fit_one_experiment_in_a_session(
    each: float, calls: int, fits: bool
) -> None:
    assert fits_session(each, calls, 1800.0) is fits


@pytest.mark.parametrize(
    ("span", "said"),
    [
        ((10.0, 40.0), "under a minute"),
        ((10.0, 61.0), "about 1 to 2 minutes"),
        ((600.0, 900.0), "about 10 to 15 minutes"),
        ((120.0, 120.0), "about 2 minutes"),
        ((50.0, 60.0), "about 1 minute"),
    ],
)
def test_minutes_are_said_as_a_reader_says_them(span: tuple[float, float], said: str) -> None:
    assert minutes(span) == said
