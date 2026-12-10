"""The screen's rules on fake models: paired records, the one-in-five rule, the top-2 check
on the check rows, the winner over both chunks, the tie order, one survivor, a provider's
spend limit and the tuning budget running out mid-screen."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from iterate.core import screen
from iterate.core.prompt_runtime import (
    NO_REPLY,
    UNPARSEABLE,
    PassTooBig,
    ProviderSpendLimit,
    TuningBudgetSpent,
    scorer_for,
)
from iterate.core.prompting import Prompt

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

pytestmark = pytest.mark.unit

PROMPT = Prompt(system="say yes or no", user_template="{input}")
TRUTH = ["yes" if i % 2 == 0 else "no" for i in range(20)]
ROWS = [{"text": f"record {i}"} for i in range(20)]
ACCURACY = scorer_for("accuracy", "classification")


class _Model:
    """A model under test as the screen meets it: ``answer(i)`` for record i, or the
    error ``fails(i)`` returns. Keeps each record it was asked, and what it cached."""

    def __init__(
        self,
        answer: Callable[[int], str],
        *,
        fails: Callable[[int], BaseException | None] | None = None,
    ) -> None:
        self.answer = answer
        self.fails = fails
        self.asked: list[int] = []
        self.cached: dict[int, str] = {}

    def __call__(
        self,
        prompt: Prompt,
        rows: Sequence[dict[str, Any]],
        *,
        stats: Any = None,
        strict: bool = True,
        cached_only: bool = False,
    ) -> list[str]:
        out: list[str] = []
        for row in rows:
            i = int(str(row["text"]).split()[-1])
            if cached_only:
                out.append(self.cached.get(i, NO_REPLY))
                continue
            if i in self.cached:
                out.append(self.cached[i])
                continue
            if self.fails is not None and (error := self.fails(i)) is not None:
                raise error
            self.asked.append(i)
            self.cached[i] = self.answer(i)
            out.append(self.cached[i])
        return out


def _right(i: int) -> str:
    return TRUTH[i]


def _wrong_on(*indexes: int) -> Callable[[int], str]:
    def answer(i: int) -> str:
        if i in indexes:
            return "no" if TRUTH[i] == "yes" else "yes"
        return TRUTH[i]

    return answer


def _entrant(name: str, model: _Model, *, serving: float | None = 10.0, scope: str = "") -> Any:
    return screen.Entrant(name, scope or name, model, serving_usd=serving)


def _chosen(out: screen.Outcome) -> str | None:
    return out.chosen.name if out.chosen is not None else None


def _run(entrants: list[Any], *, base: int = 10, check: int = 20, **kw: Any) -> screen.Outcome:
    return screen.run(entrants, PROMPT, ROWS, TRUTH, base=base, check=check, score=ACCURACY, **kw)


# ─── paired records and the score ─────────────────────────────────────────────


def test_models_are_compared_on_the_records_every_model_answered_usably() -> None:
    a = _Model(lambda i: NO_REPLY if i == 0 else _wrong_on(1)(i))
    b = _Model(lambda i: UNPARSEABLE if i == 1 else TRUTH[i])
    c = _Model(_wrong_on(2))
    out = _run([_entrant("a", a), _entrant("b", b), _entrant("c", c)])
    by = {s.name: s for s in out.standings}
    # Records 0 and 1 are left out for every model: 8 of the first 10 compared.
    assert out.paired == 8
    assert {s.compared for s in by.values()} == {8}
    assert by["a"].first == pytest.approx(1.0)
    assert by["b"].first == pytest.approx(1.0)
    assert by["c"].first == pytest.approx(7 / 8)
    assert by["a"].unanswered == 1
    assert by["b"].unanswered == 1


def test_the_score_is_the_sessions_own_metric_over_the_paired_records() -> None:
    f1 = scorer_for("f1", "classification")
    answers = [["yes", "no", "yes", NO_REPLY], ["yes", "yes", "no", "no"]]
    truth = ["yes", "no", "no", "no"]
    scores, n = screen.paired(answers, truth, f1)
    assert n == 3
    assert scores == [f1(truth[:3], answers[0][:3]), f1(truth[:3], answers[1][:3])]


def test_models_each_out_by_the_one_in_five_rule_leave_none_to_choose() -> None:
    a = _Model(lambda i: NO_REPLY if i % 2 else TRUTH[i])
    b = _Model(lambda i: NO_REPLY if i % 2 == 0 else TRUTH[i])
    out = _run([_entrant("a", a), _entrant("b", b)], more_money=None, base=10, check=10)
    # Each left half unanswered: both out by the one-in-five rule.
    assert out.chosen is None
    assert [s.name for s in out.left_out] == ["a", "b"]


def test_no_record_every_model_answered_leaves_out_the_one_with_most_unanswered() -> None:
    """Five models, each inside the one-in-five rule, miss different records, so no record
    is answered by all of them. No score is ever ranked by its serving price: the one
    with the most unanswered goes until some record is."""
    gaps = {"cheap-but-wrong": (0, 1), "b": (2, 3), "c": (4, 5), "d": (6, 7), "e": (8, 9)}

    def gappy(missing: tuple[int, ...], right: bool) -> _Model:
        wrong = _wrong_on(*range(20))
        return _Model(lambda i: NO_REPLY if i in missing else (TRUTH[i] if right else wrong(i)))

    entrants = [
        _entrant(name, gappy(missing, name != "cheap-but-wrong"), serving=1.0 if i == 0 else 9.0)
        for i, (name, missing) in enumerate(gaps.items())
    ]
    out = _run(entrants, base=10, check=10)
    left = {s.name: s.left_out for s in out.left_out}
    # Each left 2 of 10, so the last in candidate order goes.
    assert left == {
        "e": "no record was answered usably by every model, and it left the most unanswered "
        "(2 of the 10 records it was asked)",
    }
    assert out.paired == 2
    assert [(s.name, s.first) for s in out.ranked] == [
        ("b", 1.0),
        ("c", 1.0),
        ("d", 1.0),
        ("cheap-but-wrong", 0.0),
    ]
    assert _chosen(out) == "b"


def test_a_metric_lower_is_better_reads_as_it_reads_and_ranks_the_lower_first() -> None:
    numbers = [float(i % 5) for i in range(20)]
    rmse = scorer_for("rmse", "regression", median=2.0)
    close = _Model(lambda i: str(numbers[i] + 0.1))
    far = _Model(lambda i: str(numbers[i] + 1.0))
    out = screen.run(
        [_entrant("far", far), _entrant("close", close)],
        PROMPT,
        ROWS,
        numbers,
        base=10,
        check=20,
        score=rmse,
        sign=-1.0,
    )
    assert _chosen(out) == "close"
    assert out.chosen.first == pytest.approx(0.1)
    assert out.chosen.both == pytest.approx(0.1)


# ─── the one-in-five rule ─────────────────────────────────────────────────────


def test_more_than_one_record_in_five_unanswered_leaves_a_model_out() -> None:
    three = _Model(lambda i: UNPARSEABLE if i < 3 else TRUTH[i])
    out = _run([_entrant("good", _Model(_right)), _entrant("three", three)])
    left = {s.name: s.left_out for s in out.left_out}
    assert left["three"] == (
        "it left 3 of the 10 records it was asked unanswered (refused, unusable or never "
        "answered), more than 1 in 5"
    )
    assert _chosen(out) == "good"


def test_one_record_in_five_unanswered_keeps_a_model() -> None:
    two = _Model(lambda i: NO_REPLY if i < 2 else TRUTH[i])
    out = _run([_entrant("good", _Model(_wrong_on(5))), _entrant("two", two)])
    assert not out.left_out
    # Compared on the 8 both answered, it is right on all of them: it ranks first.
    assert [s.name for s in out.ranked] == ["two", "good"]


def test_a_model_that_cannot_be_asked_is_left_out_and_the_rest_go_on() -> None:
    broken = _Model(_right, fails=lambda i: RuntimeError("no client"))
    out = _run(
        [
            _entrant("broken", broken),
            _entrant("a", _Model(_right)),
            _entrant("b", _Model(_wrong_on(0))),
        ]
    )
    assert out.left_out[0].name == "broken"
    assert out.left_out[0].left_out == "it could not be asked (RuntimeError: no client)"
    assert _chosen(out) == "a"


# ─── the top-2 check ──────────────────────────────────────────────────────────


def test_only_the_top_2_are_asked_on_the_check_rows() -> None:
    a, b, c = _Model(_right), _Model(_wrong_on(0)), _Model(_wrong_on(0, 1))
    out = _run([_entrant("c", c), _entrant("a", a), _entrant("b", b)])
    assert sorted(a.asked) == list(range(20))
    assert sorted(b.asked) == list(range(20))
    assert sorted(c.asked) == list(range(10))
    assert out.top2 == ("a", "b")
    assert [s.checked for s in out.standings] == [True, True, False]


def test_the_winner_is_the_higher_score_over_both_chunks() -> None:
    # First on the base rows, but wrong on four check rows; second wrong once on each.
    lead = _Model(_wrong_on(12, 13, 14, 15))
    steady = _Model(_wrong_on(3, 16))
    out = _run([_entrant("lead", lead), _entrant("steady", steady)])
    by = {s.name: s for s in out.standings}
    assert by["lead"].first == pytest.approx(1.0)
    assert by["steady"].first == pytest.approx(0.9)
    assert by["lead"].both == pytest.approx(16 / 20)
    assert by["steady"].both == pytest.approx(18 / 20)
    assert by["steady"].compared_both == 20
    assert _chosen(out) == "steady"
    assert out.top2 == ("steady", "lead")


def test_the_check_rows_the_session_has_none_of_leave_the_base_rows_to_decide() -> None:
    a, b = _Model(_right), _Model(_wrong_on(4))
    out = _run([_entrant("b", b), _entrant("a", a)], base=10, check=10)
    assert sorted(a.asked) == list(range(10))
    assert out.check_rows == out.base_rows == 10
    assert _chosen(out) == "a"


def test_a_top_2_model_left_out_on_the_check_rows_leaves_the_other_first_and_no_third() -> None:
    """The top 2 are fixed by the base rows, as the session's best() fixes its own: the
    third is never asked the check rows the notice gave the top 2."""
    flaky = _Model(lambda i: NO_REPLY if i >= 10 else TRUTH[i])
    a, c = _Model(_wrong_on(1)), _Model(_wrong_on(1, 2))
    out = _run([_entrant("flaky", flaky), _entrant("a", a), _entrant("c", c)])
    assert [s.name for s in out.left_out] == ["flaky"]
    assert sorted(c.asked) == list(range(10))
    assert out.top2 == ("a", "c")
    assert out.dropped == ("flaky",)
    assert out.checked is False


def test_a_model_left_out_on_the_check_rows_is_taken_out_of_the_pairing() -> None:
    """Once a model is left out, the others are scored again on the records they all
    answered, so the count and the scores printed are of the models shown."""
    flaky = _Model(lambda i: NO_REPLY if i in (0, 1) or i >= 10 else TRUTH[i])
    a, c = _Model(_wrong_on(3)), _Model(_wrong_on(0, 4))
    out = _run([_entrant("flaky", flaky), _entrant("a", a), _entrant("c", c)])
    by = {s.name: s for s in out.standings}
    assert out.paired == 10
    assert by["a"].first == pytest.approx(0.9)
    assert by["c"].first == pytest.approx(0.8)


# ─── ties ─────────────────────────────────────────────────────────────────────


def test_an_equal_score_goes_to_the_cheaper_to_serve() -> None:
    dear, cheap = _Model(_right), _Model(_right)
    out = _run([_entrant("dear", dear, serving=50.0), _entrant("cheap", cheap, serving=5.0)])
    assert _chosen(out) == "cheap"
    assert out.tie == "an equal score over both chunks goes to the cheaper to serve"


def test_an_equal_score_and_price_goes_to_the_one_ranked_first_then_candidate_order() -> None:
    out = _run([_entrant("first", _Model(_right)), _entrant("second", _Model(_right))])
    assert _chosen(out) == "first"
    assert out.tie == (
        "an equal score over both chunks goes to the cheaper to serve, and at an equal price "
        "to the one ranked first"
    )


def test_an_equal_score_with_neither_priced_goes_to_the_one_ranked_first() -> None:
    out = _run(
        [
            _entrant("first", _Model(_right), serving=None),
            _entrant("second", _Model(_right), serving=None),
        ]
    )
    assert _chosen(out) == "first"
    assert out.tie == (
        "an equal score over both chunks goes to the cheaper to serve, and with neither priced "
        "to the one ranked first"
    )


def test_an_unpriced_model_is_never_the_cheaper() -> None:
    out = _run(
        [_entrant("unpriced", _Model(_right), serving=None), _entrant("priced", _Model(_right))]
    )
    assert _chosen(out) == "priced"


def test_a_base_tie_ranks_the_cheaper_first_for_the_check() -> None:
    a, b, c = _Model(_right), _Model(_right), _Model(_right)
    out = _run(
        [
            _entrant("a", a, serving=30.0),
            _entrant("b", b, serving=10.0),
            _entrant("c", c, serving=20.0),
        ]
    )
    assert out.top2 == ("b", "c")
    assert sorted(a.asked) == list(range(10))


def test_cost_never_beats_a_higher_score() -> None:
    better, cheaper = _Model(_right), _Model(_wrong_on(0))
    out = _run(
        [_entrant("cheaper", cheaper, serving=0.01), _entrant("better", better, serving=9e9)]
    )
    assert _chosen(out) == "better"
    assert out.tie is None


# ─── one survivor ─────────────────────────────────────────────────────────────


def test_one_model_is_chosen_with_nothing_asked() -> None:
    only = _Model(_right)
    out = _run([_entrant("only", only)])
    assert only.asked == []
    assert out.asked is False
    assert _chosen(out) == "only"


# ─── money and the provider's spend limit ─────────────────────────────────────


def _limit(at: int) -> Callable[[int], BaseException | None]:
    return lambda i: (
        ProviderSpendLimit("the provider says its spend limit is reached") if i == at else None
    )


def test_a_providers_spend_limit_leaves_out_its_models_and_the_screen_goes_on() -> None:
    first = _Model(_right, fails=_limit(4))
    sibling = _Model(_right)
    other = _Model(_wrong_on(0))
    out = _run(
        [
            _entrant("p1 a", first, scope="p1"),
            _entrant("p1 b", sibling, scope="p1"),
            _entrant("p2 c", other, scope="p2"),
        ]
    )
    left = {s.name: s.left_out for s in out.left_out}
    assert set(left) == {"p1 a", "p1 b"}
    assert "its provider's spend limit stopped the screen" in str(left["p1 b"])
    assert sibling.asked == []
    assert _chosen(out) == "p2 c"


def test_a_spend_limit_in_the_check_leaves_the_other_of_the_top_2_first() -> None:
    top = _Model(_right, fails=_limit(15))
    second, third = _Model(_wrong_on(1)), _Model(_wrong_on(1, 2))
    out = _run(
        [_entrant("top", top, scope="p1"), _entrant("second", second), _entrant("third", third)]
    )
    assert [s.name for s in out.left_out] == ["top"]
    assert out.top2 == ("second", "third")
    assert sorted(third.asked) == list(range(10))
    assert out.dropped == ("top",)


def test_a_spend_limit_that_takes_both_of_the_top_2_leaves_the_next_first() -> None:
    top = _Model(_right, fails=_limit(15))
    second, third = _Model(_wrong_on(1)), _Model(_wrong_on(1, 2))
    out = _run(
        [
            _entrant("top", top, scope="p1"),
            _entrant("second", second, scope="p1"),
            _entrant("third", third),
        ]
    )
    assert out.dropped == ("top", "second")
    assert _chosen(out) == "third"
    assert sorted(third.asked) == list(range(10))
    assert out.checked is False


def _broke(
    at: int, kind: type[TuningBudgetSpent] = PassTooBig
) -> Callable[[int], BaseException | None]:
    spent = [False]

    def fails(i: int) -> BaseException | None:
        if i == at and not spent[0]:
            return kind("the tuning budget of $1 cannot pay for this pass")
        return None

    return fails


def test_money_out_with_no_one_to_ask_chooses_among_the_models_already_screened() -> None:
    a, b = (
        _Model(_wrong_on(0)),
        _Model(_right, fails=lambda i: TuningBudgetSpent("no money") if i == 0 else None),
    )
    c = _Model(_right)
    out = _run([_entrant("a", a), _entrant("b", b), _entrant("c", c)])
    left = {s.name: s.left_out for s in out.left_out}
    assert left["b"] == "not screened whole: the tuning budget ran out (no money)"
    assert left["c"] == "not screened: the tuning budget ran out first (no money)"
    assert c.asked == []
    assert out.stopped == "no money"
    assert _chosen(out) == "a"


def test_a_first_pass_the_budget_cannot_pay_for_leaves_that_model_out_alone() -> None:
    """Tony's call on 2026-12-10: a dear model whose screen does not fit what is left is
    left out, and a cheaper model after it is still screened; nobody is asked for more."""
    dear = _Model(
        _right,
        fails=lambda i: (
            PassTooBig("the tuning budget of $1 cannot pay for this pass") if i == 0 else None
        ),
    )
    cheap, after = _Model(_wrong_on(0)), _Model(_wrong_on(0, 1))
    asked: list[str] = []
    out = _run(
        [_entrant("cheap", cheap), _entrant("dear", dear), _entrant("after", after)],
        more_money=lambda why: asked.append(why) or False,
    )
    left = {s.name: s.left_out for s in out.left_out}
    assert left == {
        "dear": "the tuning budget of $1 cannot pay for this pass; the screen goes on without it"
    }
    assert sorted(after.asked) == list(range(20))
    assert dear.asked == []
    assert asked == []
    assert out.stopped is None
    assert out.top2 == ("cheap", "after")
    assert out.checked is True


def test_a_check_pass_the_budget_cannot_pay_for_still_ends_the_screen() -> None:
    a = _Model(_wrong_on(12, 13, 14), fails=lambda i: PassTooBig("no money") if i == 10 else None)
    b = _Model(_wrong_on(3))
    out = _run([_entrant("b", b), _entrant("a", a)])
    assert not out.left_out
    assert out.stopped == "no money"


def test_money_out_still_checks_the_top_2_when_both_are_free() -> None:
    """Tony's call on 2026-12-10: checking costs nothing for two local models, so the
    money running out does not cut their check."""
    one, two = _Model(_right), _Model(_wrong_on(0))
    broke = _Model(_right, fails=lambda i: TuningBudgetSpent("no money") if i == 0 else None)
    out = _run(
        [
            _entrant("paid", broke),
            screen.Entrant("one", "local", one, serving_usd=10.0, free=True),
            screen.Entrant("two", "local", two, serving_usd=10.0, free=True),
        ]
    )
    assert out.stopped == "no money"
    assert sorted(one.asked) == sorted(two.asked) == list(range(20))
    assert out.checked is True
    assert out.top2 == ("one", "two")


def test_money_out_skips_the_check_when_one_of_the_top_2_is_paid() -> None:
    local, paid = _Model(_right), _Model(_wrong_on(0))
    broke = _Model(_right, fails=lambda i: TuningBudgetSpent("no money") if i == 0 else None)
    out = _run(
        [
            screen.Entrant("local", "local", local, serving_usd=10.0, free=True),
            _entrant("paid", paid),
            _entrant("broke", broke),
        ]
    )
    assert out.stopped == "no money"
    assert sorted(local.asked) == sorted(paid.asked) == list(range(10))
    assert out.checked is False


def test_money_out_on_a_terminal_asks_and_a_raise_asks_the_pass_again() -> None:
    cut = [True]

    def fails(i: int) -> BaseException | None:
        if i == 5 and cut[0]:
            return TuningBudgetSpent("the tuning budget of $1 cannot pay for another call")
        return None

    asked: list[str] = []

    def more(why: str) -> bool:
        asked.append(why)
        cut[0] = False
        return True

    a, b = _Model(_right, fails=fails), _Model(_wrong_on(0))
    out = _run([_entrant("a", a), _entrant("b", b)], more_money=more)
    assert asked == ["the tuning budget of $1 cannot pay for another call"]
    # The records answered before the cut came from the cache: each asked once.
    assert sorted(a.asked) == list(range(20))
    assert out.stopped is None
    assert _chosen(out) == "a"


def test_money_out_in_the_check_compares_the_top_2_on_what_both_have() -> None:
    a = _Model(_wrong_on(12, 13, 14), fails=lambda i: PassTooBig("no money") if i == 10 else None)
    b = _Model(_wrong_on(3))
    out = _run([_entrant("b", b), _entrant("a", a)])
    by = {s.name: s for s in out.standings}
    assert out.stopped == "no money"
    # b's check was never asked: the two are compared on the base rows alone.
    assert by["a"].compared_both == 10
    assert _chosen(out) == "a"


def test_a_free_model_is_screened_before_the_money_can_run_out() -> None:
    """A stored money stop refuses every later call, so a free model listed after a
    paid one is asked first and kept; candidate order still breaks a tie."""
    paid = _Model(_right, fails=lambda i: TuningBudgetSpent("no money") if i == 0 else None)
    local = _Model(_wrong_on(0))
    seen: list[str] = []
    out = _run(
        [
            _entrant("paid", _Model(_right)),
            _entrant("broke", paid),
            screen.Entrant("local", "local", local, serving_usd=10.0, free=True),
        ],
        on_pass=lambda standing, chunk: seen.append(standing.name),
    )
    assert seen[0] == "local"
    assert sorted(local.asked) == list(range(10))
    assert out.stopped == "no money"
    assert [s.name for s in out.ranked] == ["paid", "local"]


def test_the_top_2_are_checked_only_when_both_were_asked_the_check_rows() -> None:
    assert _run([_entrant("a", _Model(_right)), _entrant("b", _Model(_wrong_on(0)))]).checked
    no_rows = _run(
        [_entrant("a", _Model(_right)), _entrant("b", _Model(_wrong_on(0)))], base=10, check=10
    )
    assert no_rows.checked is False
    assert no_rows.chosen is not None
    assert no_rows.chosen.both == pytest.approx(1.0)


def test_money_out_in_the_first_pass_compares_the_top_2_head_to_head_unchecked() -> None:
    a, b = _Model(_right), _Model(_wrong_on(4))
    c = _Model(_right, fails=lambda i: TuningBudgetSpent("no money") if i == 0 else None)
    out = _run([_entrant("a", a), _entrant("b", b), _entrant("c", c)])
    by = {s.name: s for s in out.standings}
    assert out.stopped == "no money"
    assert out.checked is False
    assert sorted(a.asked) == sorted(b.asked) == list(range(10))
    assert (by["a"].both, by["a"].compared_both) == (pytest.approx(1.0), 10)
    assert out.tie is None


def test_three_of_twelve_unanswered_is_more_than_one_in_five() -> None:
    three = _Model(lambda i: UNPARSEABLE if i < 3 else TRUTH[i])
    out = _run([_entrant("good", _Model(_right)), _entrant("three", three)], base=12, check=12)
    assert [s.name for s in out.left_out] == ["three"]


def test_the_one_in_five_rule_counts_every_record_a_model_was_asked_over_both_chunks() -> None:
    """3 unanswered of the 20 asked is under 1 in 5, though 3 of the 10 check rows."""
    patchy = _Model(lambda i: NO_REPLY if i in (10, 11, 12) else TRUTH[i])
    out = _run([_entrant("patchy", patchy), _entrant("good", _Model(_wrong_on(0)))])
    by = {s.name: s for s in out.standings}
    assert not out.left_out
    assert (by["patchy"].asked, by["patchy"].unanswered) == (20, 3)


def test_a_model_alone_after_the_base_pass_is_not_asked_the_check_rows() -> None:
    good = _Model(_right)
    three = _Model(lambda i: UNPARSEABLE if i < 3 else TRUTH[i])
    out = _run([_entrant("good", good), _entrant("three", three)])
    assert _chosen(out) == "good"
    assert sorted(good.asked) == list(range(10))


def test_with_no_check_rows_no_check_pass_is_reported() -> None:
    seen: list[tuple[str, str]] = []
    out = _run(
        [_entrant("a", _Model(_right)), _entrant("b", _Model(_wrong_on(0)))],
        base=10,
        check=10,
        on_pass=lambda standing, chunk: seen.append((standing.name, chunk)),
    )
    assert seen == [("a", "first"), ("b", "first")]
    assert [s.checked for s in out.standings] == [False, False]


def test_money_out_in_the_check_asks_the_other_top_2_model_nothing_more() -> None:
    a = _Model(_wrong_on(12, 13, 14), fails=lambda i: PassTooBig("no money") if i == 10 else None)
    b = _Model(_wrong_on(3))
    out = _run([_entrant("b", b), _entrant("a", a)])
    assert out.stopped == "no money"
    assert sorted(b.asked) == list(range(10))


def test_a_check_cut_by_money_keeps_what_it_answered_before_the_cut() -> None:
    b = _Model(_right)
    a = _Model(_wrong_on(3), fails=lambda i: PassTooBig("no money") if i == 15 else None)
    out = _run([_entrant("a", a), _entrant("b", b)])
    by = {s.name: s for s in out.standings}
    assert out.stopped == "no money"
    assert by["a"].compared_both == 15
    assert out.checked is False


def test_a_stop_by_hand_is_not_caught() -> None:
    a = _Model(_right, fails=lambda i: KeyboardInterrupt() if i == 3 else None)
    with pytest.raises(KeyboardInterrupt):
        _run([_entrant("a", a), _entrant("b", _Model(_right))])


def test_every_model_is_asked_on_its_passes_in_candidate_order() -> None:
    seen: list[tuple[str, str]] = []
    out = _run(
        [_entrant("a", _Model(_right)), _entrant("b", _Model(_wrong_on(0)))],
        on_pass=lambda standing, chunk: seen.append((standing.name, chunk)),
    )
    assert seen == [("a", "first"), ("b", "first"), ("a", "check"), ("b", "check")]
    assert out.paired == 10


class _Counted(_Model):
    """A Groq model whose pass replies say how many requests its key has left today:
    ``left`` in turn, one per pass."""

    def __init__(self, answer: Callable[[int], str], left: list[int]) -> None:
        super().__init__(answer)
        self.left = iter(left)

    def __call__(self, prompt: Prompt, rows: Sequence[dict[str, Any]], **kw: Any) -> list[str]:
        got = super().__call__(prompt, rows, **kw)
        if kw.get("stats") is not None:
            kw["stats"].requests_left = next(self.left)
        return got


def test_each_model_keeps_the_fewest_requests_left_its_passes_said() -> None:
    """The run's line for Groq's daily limit reads this, after the screen's calls."""
    first = _Counted(_right, [40, 30])
    second = _Counted(_wrong_on(1), [30, 45])
    out = _run([_entrant("a", first), _entrant("b", second)])
    left = {s.name: s.requests_left for s in out.standings}
    assert left == {"a": 30, "b": 30}
