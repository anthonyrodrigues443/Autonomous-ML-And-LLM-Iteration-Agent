"""Tests for the Researcher specialist.

The load-bearing property is provenance: a citation this agent reports must be one
a source actually returned. Everything else here degrades gracefully, but an
invented DOI in a tool advertising "literature-aware proposals" would be the worst
bug the project could ship, so most of these tests attack that one guarantee.

No network: the paper sources are fakes, and the LLM is a scripted fake.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from iterate.adapters.research import Paper
from iterate.core import vision_levers as vl
from iterate.core.researcher import (
    CATALOG_CITATION,
    Findings,
    Researcher,
    Suggestion,
    _catalog_listing,
    credited,
    standing_in,
    taken_up,
    takes_up,
)
from iterate.core.scoring import direction
from iterate.prompts import PROMPTS
from iterate.schemas.llm import ChatResponse, ToolCall
from iterate.targets import layers as arch

pytestmark = pytest.mark.unit

_PAPERS = [
    Paper(
        "TabNet",
        "doi:10.1609/aaai.v35i8.16826",
        "attentive tabular learning",
        2021,
        1586,
        "openalex",
    ),
    Paper("CatBoost", "doi:10.5555/catboost", "ordered target statistics", 2018, 900, "openalex"),
    Paper("SMOTE variants", "arXiv:1106.1813", "oversampling for imbalance", 2011, 0, "arxiv"),
]


class _FakeSource:
    name = "fake"

    def __init__(self, papers: list[Paper] | None = None, *, boom: bool = False) -> None:
        self._papers = papers if papers is not None else list(_PAPERS)
        self._boom = boom
        self.queries: list[str] = []
        self.limits: list[int] = []

    def search(self, query: str, *, limit: int = 5) -> list[Paper]:
        self.queries.append(query)
        self.limits.append(limit)
        if self._boom:
            raise RuntimeError("network down")
        return self._papers[:limit]


class _FakeLLM:
    """Replies in order. A plain string means 'no tool call' (the retry path)."""

    def __init__(self, replies: list[Any]) -> None:
        self._replies = list(replies)
        self.calls = 0

    @property
    def model(self) -> str:
        return "fake"

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None) -> ChatResponse:  # type: ignore[no-untyped-def]
        self.calls += 1
        reply = self._replies.pop(0) if self._replies else "nothing"
        if isinstance(reply, str):
            return ChatResponse(model="fake", content=reply, tool_calls=[])
        name, args = reply
        return ChatResponse(
            model="fake",
            content="",
            tool_calls=[ToolCall(id="call-1", name=name, arguments=args)],
        )


def _queries(*qs: str) -> tuple[str, dict[str, Any]]:
    return ("plan_queries", {"queries": list(qs)})


def _suggest(*items: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return ("suggest_techniques", {"suggestions": list(items)})


def _researcher(llm: _FakeLLM, source: _FakeSource | None = None) -> Researcher:
    return Researcher(llm, metric="f1", direction="maximize", sources=[source or _FakeSource()])


def test_a_full_pass_returns_grounded_suggestions() -> None:
    llm = _FakeLLM(
        [
            _queries("tabular imbalance boosting", "target encoding cardinality"),
            _suggest(
                {
                    "technique": "target-encode high-cardinality columns",
                    "rationale": "16 categoricals",
                    "paper": 2,
                }
            ),
        ]
    )
    findings = _researcher(llm).research(profile="Rows: 5634. 16 categorical.")
    assert len(findings.suggestions) == 1
    assert findings.suggestions[0].citation == "doi:10.5555/catboost"
    assert findings.queries == ["tabular imbalance boosting", "target encoding cardinality"]
    assert bool(findings) is True


# ─── the citation guarantee ──────────────────────────────────────────────────


def test_every_citation_traces_to_a_fetched_paper() -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(
                {"technique": "a", "rationale": "r", "paper": 1},
                {"technique": "b", "rationale": "r", "paper": 3},
            ),
        ]
    )
    findings = _researcher(llm).research(profile="p")
    fetched = {p.identifier for p in _PAPERS}
    assert findings.citations
    assert all(c in fetched for c in findings.citations)


def test_an_out_of_range_index_drops_the_suggestion() -> None:
    """The model cannot cite a paper it was not shown, so a bad index yields no
    suggestion rather than a suggestion with an empty or invented citation."""
    llm = _FakeLLM([_queries("q"), _suggest({"technique": "a", "rationale": "r", "paper": 99})])
    assert _researcher(llm).research(profile="p").suggestions == []


def test_a_non_numeric_index_drops_the_suggestion() -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest({"technique": "a", "rationale": "r", "paper": "doi:10.1234/made-up"}),
        ]
    )
    assert _researcher(llm).research(profile="p").suggestions == []


def test_the_model_cannot_smuggle_a_citation_through_another_field() -> None:
    """Even if the model writes a DOI into the technique text, the CITATION is
    still resolved from the index — the identifier never comes from model text."""
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest({"technique": "use doi:10.9999/fake", "rationale": "r", "paper": 1}),
        ]
    )
    findings = _researcher(llm).research(profile="p")
    assert findings.suggestions[0].citation == _PAPERS[0].identifier
    assert "10.9999" not in findings.suggestions[0].citation


# ─── degradation ─────────────────────────────────────────────────────────────


def test_no_queries_means_no_search_and_no_findings() -> None:
    source = _FakeSource()
    llm = _FakeLLM(["prose", "prose"])  # never emits the tool, even after the nudge
    assert _researcher(llm, source).research(profile="p").suggestions == []
    assert source.queries == []


def test_a_dead_network_yields_empty_findings_not_an_exception() -> None:
    llm = _FakeLLM([_queries("q")])
    findings = _researcher(llm, _FakeSource(boom=True)).research(profile="p")
    assert findings.suggestions == []
    assert findings.queries == ["q"]


def test_no_papers_found_skips_the_second_call_entirely() -> None:
    llm = _FakeLLM([_queries("q"), _suggest({"technique": "a", "rationale": "r", "paper": 1})])
    findings = _researcher(llm, _FakeSource([])).research(profile="p")
    assert findings.suggestions == []
    assert llm.calls == 1  # the suggestion call is never made


def test_the_retry_nudge_recovers_a_missing_tool_call() -> None:
    llm = _FakeLLM(
        [
            "I think you should try boosting.",
            _queries("q"),
            _suggest({"technique": "a", "rationale": "r", "paper": 1}),
        ]
    )
    assert _researcher(llm).research(profile="p").suggestions


def test_malformed_suggestion_rows_are_skipped_individually() -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            (
                "suggest_techniques",
                {
                    "suggestions": [
                        "not-a-dict",
                        {"technique": "", "paper": 1},
                        {"technique": "ok", "rationale": "r", "paper": 1},
                    ]
                },
            ),
        ]
    )
    findings = _researcher(llm).research(profile="p")
    assert [s.technique for s in findings.suggestions] == ["ok"]


def test_papers_are_deduped_across_overlapping_queries() -> None:
    """Queries attack one problem from several angles, so they overlap by design."""
    llm = _FakeLLM(
        [
            _queries("q1", "q2", "q3"),
            _suggest({"technique": "a", "rationale": "r", "paper": 1}),
        ]
    )
    findings = _researcher(llm).research(profile="p")
    assert findings.papers_seen == len(_PAPERS)


def test_render_is_one_line_per_suggestion() -> None:
    findings = Findings(
        suggestions=[
            Suggestion("target encoding", "16 categoricals", "doi:1"),
            Suggestion("class weights", "27% positive", "doi:2"),
        ]
    )
    assert len(findings.render().splitlines()) == 2
    assert "<doi:1>" in findings.render()


# ─── one suggestion prompt per family ────────────────────────────────────────


class _RecordingLLM(_FakeLLM):
    def __init__(self) -> None:
        super().__init__(
            [_queries("q one", "q two"), _suggest({"technique": "t", "rationale": "r", "paper": 1})]
        )
        self.sent: list[tuple[list[Any], list[Any]]] = []

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None) -> ChatResponse:  # type: ignore[no-untyped-def]
        self.sent.append((list(messages), list(tools or [])))
        return super().chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)


def _suggestion_call(family: str, **research: Any) -> tuple[str, str]:
    """(every message, the tool) one suggestion call sends, as text."""
    llm = _RecordingLLM()
    Researcher(
        llm, metric="f1", direction="maximize", family=family, sources=[_FakeSource()]
    ).research(profile="120 rows, 8 columns", tried=["one-hot encoding"], **research)
    messages, tools = llm.sent[1]
    return (
        json.dumps([[m.role, m.content] for m in messages], ensure_ascii=False),
        json.dumps([[t.name, t.description, t.parameters] for t in tools], sort_keys=True),
    )


@pytest.mark.parametrize(
    "table_only", ["tabular-applicable", "columns this dataset does not have", "THIS dataset"]
)
def test_a_prompt_run_is_not_asked_for_table_techniques(table_only: str) -> None:
    messages, _ = _suggestion_call("prompt")
    assert table_only not in messages


@pytest.mark.parametrize(
    "table_only", ["target-encode", "modelling move", "class balance or row count"]
)
def test_a_prompt_runs_suggest_tool_does_not_describe_a_modelling_move(table_only: str) -> None:
    _, tool = _suggestion_call("prompt")
    assert table_only not in tool


def test_a_prompt_run_is_asked_for_changes_to_the_prompt() -> None:
    messages, tool = _suggestion_call("prompt")
    assert "only the PROMPT can change" in messages
    assert "optimizing 'f1' (maximize)" in messages
    assert "an edit a prompt writer could" in tool
    assert '"suggest_techniques"' in tool


def test_no_researcher_prompt_speaks_of_mistakes_it_is_not_shown() -> None:
    assert "mistakes" not in json.dumps(PROMPTS["researcher"])
    messages, tool = _suggestion_call("prompt")
    assert "Judge applicability against the task below, not against how" in messages
    assert "THIS task \\u2014 the labels or the kind of text being read." in tool


# Digests of what main 6485be3 sends. Only a deliberate rewording of the table or
# image pair may change them. The image digest was recomputed once, for the v0.6 hold's
# PR E, which teaches the image pair to suggest a layer stack; the table digest is
# untouched since 6485be3 and is the proof that rewording did not reach the table pair.
_TABLE_CALL_ON_MAIN = "7a7976476f0f298724187c0fec556809dd2f53a63e902c1bd901ceebb9b254b2"
_IMAGE_CALL_ON_MAIN = "a300345dc2b798eccb706d6f039a60718d3acb54258ee34a92366efd4dfa985b"


@pytest.mark.parametrize(
    ("family", "sent_by_main"),
    [
        ("tabular", _TABLE_CALL_ON_MAIN),
        ("vision", _IMAGE_CALL_ON_MAIN),
        ("a-family-with-no-pair", _TABLE_CALL_ON_MAIN),
    ],
)
def test_table_and_image_runs_send_the_suggestion_call_main_sent(
    family: str, sent_by_main: str
) -> None:
    messages, tool = _suggestion_call(family)
    assert hashlib.sha256((messages + tool).encode()).hexdigest() == sent_by_main


# ─── crediting: under-attribution is the safe failure ────────────────────────


def test_a_brief_that_takes_up_a_suggestion_is_credited() -> None:
    findings = Findings(
        suggestions=[Suggestion("target-encode high-cardinality columns", "r", "doi:1")]
    )
    brief = (
        "next: categorical-encoding: target-encode the high-cardinality columns like PaymentMethod."
    )
    assert credited(findings, brief) == ["doi:1"]


def test_a_brief_that_ignores_the_research_is_not_credited() -> None:
    """A pass the supervisor read and ignored must not stamp a citation — an
    unearned citation is no better than an invented one."""
    findings = Findings(
        suggestions=[Suggestion("target-encode high-cardinality columns", "r", "doi:1")]
    )
    brief = "next: imbalance-or-threshold: train with class_weight balanced."
    assert credited(findings, brief) == []


def test_crediting_needs_more_than_one_shared_word() -> None:
    findings = Findings(suggestions=[Suggestion("gradient boosting ensembles", "r", "doi:1")])
    assert credited(findings, "next: use gradient descent tuning.") == []


# A move, and an idea it is a try of. The moves are ones the Supervisor wrote in recorded runs.
_CLASS_WEIGHTS = (
    "class balance 73/27, metric f1, keep the best pipeline and train with class_weight=balanced "
    "to address the minority class."
)
_THRESHOLD = (
    "class balance 73/27, metric f1, keep the best pipeline and tune the decision threshold on "
    "validation to improve the f1 score on the minority class."
)
_TARGET_ENCODING = (
    "product has 535 unique values, replace onehotencoder with targetencoder to reduce "
    "dimensionality and capture information from high-cardinality features."
)
_XGBOOST = "replace histgradientboostingclassifier with xgbclassifier, same preprocessing"
_SAMPLING = (
    "implement Weighted-Hybrid-Sampling (WHS) to balance the 'Churn' classes before training."
)


@pytest.mark.parametrize(
    ("idea", "move"),
    [
        (
            "Train with class-weighted loss (or equivalent weighting) inside each fold",
            _CLASS_WEIGHTS,
        ),
        ("apply cost-sensitive learning, so a missed leaver costs more", _CLASS_WEIGHTS),
        ("SMOTE oversampling of the minority class", "apply smote to the training split alone"),
        (
            "Tune the positive-class decision threshold on out-of-fold validation predictions to "
            "maximize F1 for Churn=1, rather than relying on the default 0.5 threshold.",
            _THRESHOLD,
        ),
        (
            "apply regularized target encoding to the high-cardinality categorical features",
            _TARGET_ENCODING,
        ),
        (
            "Implement tree-boosting (XGBoost) with specific handling for imbalanced classes",
            _XGBOOST,
        ),
        ("Train a gradient-boosted tree model (such as LightGBM, XGBoost, or CatBoost)", _XGBOOST),
        (
            "create interaction features between tenure and contract type",
            "tenure and contract both tell a lot, add an interaction feature of tenure and "
            "contract type so long contracts stand out",
        ),
        (
            _SAMPLING,
            "apply weighted-hybrid-sampling (whs), since the minority class is 27%",
        ),
        (
            "quantile-encode the high-cardinality categorical features with additive smoothing",
            "quantile-encode product and cpu with additive smoothing",
        ),
        ("bands of tenure", "cut tenure into bands of tenure of one year each"),
        ("polynomial features", "add polynomialfeatures of degree 2 on the numeric columns"),
        (
            "Target-encode the high-cardinality columns with smoothed out-of-fold target means",
            "replace those three one-hot columns with smoothed out-of-fold target means",
        ),
        (
            "Rebalance with a class-weighted scheme and fit a tree ensemble (gradient boosting "
            "or random forest)",
            "average the best with one class_weight=balanced randomforest",
        ),
    ],
)
def test_a_move_that_does_what_an_idea_says_is_a_try_of_it(idea: str, move: str) -> None:
    assert takes_up(idea, move)


@pytest.mark.parametrize(
    ("idea", "move"),
    [
        # A false paper in a recorded run: two shared words, and another technique.
        (
            _SAMPLING,
            _THRESHOLD,
        ),
        # What the column is like is no technique.
        (
            "quantile-encode the high-cardinality categorical features with additive smoothing",
            _TARGET_ENCODING,
        ),
        (
            "apply regularized target encoding to the high-cardinality categorical features",
            "high-cardinality categorical variables (e.g., product, cpu, gpu) are numerous, keep "
            "the best pipeline and remove 'laptop_id' to reduce noise",
        ),
        (
            "apply regularized target encoding to the high-cardinality categorical features",
            "frequency-encode the high-cardinality categorical features to capture target signal",
        ),
        (
            "Train a CatBoost classifier on the categorical features directly",
            "one-hot encode categoricals, median-impute, fit histgradientboostingclassifier; "
            "nothing else",
        ),
        ("Train a CatBoost classifier on the categorical features directly", _XGBOOST),
        ("tune a boosted tree on more rounds, as CatBoost does", "tune the boosted tree's rounds"),
        ("Try a gradient-boosted tree model", "fit histgradientboostingclassifier"),
        ("create interaction features between tenure and contract type", "tenure over charges"),
        ("add an interaction of tenure and Contract", "add an interaction of tenure and charges"),
        ("Compare class-imbalance-aware ensembles and tune the decision threshold", _THRESHOLD),
        ("Apply automatic feature crossing for the categorical features.", _TARGET_ENCODING),
        # Three words of nine.
        (
            "group customers who share payment contract tenure and internet service habits, then "
            "fit every segment alone",
            "add the ratio of tenure and monthlycharges by contract and payment",
        ),
        # One word that tells something is not enough.
        ("bin the numeric columns into quantiles", "quantile-transform the most skewed column"),
        ("", _THRESHOLD),
        # What a move goes without is no step of it.
        ("train with class weights", "fit the default model with no class weighting"),
        ("tune the decision threshold", "answer by predict(), without threshold tuning"),
    ],
)
def test_a_move_that_only_shares_words_with_an_idea_is_no_try_of_it(idea: str, move: str) -> None:
    assert not takes_up(idea, move)


def test_an_idea_told_by_short_column_names_alone_is_known_again() -> None:
    """A live list said "not tried yet" of the one idea it held, which two tries had measured."""
    pair = "create an interaction feature between 'Cpu' and 'Gpu'"
    order = "add an interaction feature between 'Cpu' and 'Gpu' to the best pipeline"
    assert takes_up(pair, order)
    assert not takes_up(pair, "add an interaction feature between 'Cpu' and 'Ram'")
    assert not takes_up(pair, "add an interaction feature between Inches and ScreenResolution")
    assert takes_up("an interaction of the Cpu and the Gpu for all", "add Cpu x Gpu as interaction")
    three = "feature engineering of interaction terms between Cpu, Ram, and Memory"
    assert takes_up(three, "add the interaction of Cpu, Ram and Memory")
    assert not takes_up(three, "add the interaction of Cpu and Ram")
    assert not takes_up(three, "Interaction Feature: Inches_x_Memory")
    assert not takes_up("log-transform the engine size", "log-transform the wheel size")
    assert not takes_up("bin the loan term", "bin the loan amount")


_MEANS = "target-encode Product and Cpu with regularized, smoothed out-of-fold target means"
_QUANTILES = "try a quantile-based target encoder for the rare Cpu levels"


def test_a_move_is_a_try_of_the_nearest_of_two_ideas_for_one_step() -> None:
    """A live run said the encoder by quantiles was tried, where the plain means had been."""
    ideas = [_MEANS, _QUANTILES, "train with class weights"]
    plain = "replace the one-hot columns of product with smoothed out-of-fold target means"
    assert taken_up(ideas, plain) == [_MEANS]
    assert taken_up(ideas, "encode cpu by a quantile-based target encoder") == [_QUANTILES]
    assert taken_up(ideas, "use target encoding") == [_MEANS]
    # Nothing in the words tells which of the two it is.
    both = ["target-encode the city", "target-encode the town"]
    assert taken_up(both, "use target encoding") == both
    assert taken_up(both, "use target encoding of the town") == both[1:]
    # Alike in what they are, and not in how it is done.
    how = ["target-encode the city, smoothed by counts", "target-encode the city, out of folds"]
    assert taken_up(how, "target-encode the city with means out of the folds") == how[1:]
    # A live try of the first was told as one of the second, whose opening words are few.
    shrunk = (
        "Regularized (shrinkage) out-of-fold target encoding of Cpu, Gpu, Product and Weight, "
        "blending each level's mean price toward the global mean by its count"
    )
    for_trees = (
        "Use a target encoder designed for tree-based regressors (e.g. a gradient-boosted model "
        "fed with target-encoded Cpu, Gpu, Memory and ScreenResolution instead of one-hot columns)"
    )
    move = "out-of-fold, count-shrunk target encoding of Cpu, Gpu, Product and Weight"
    assert taken_up([for_trees, shrunk], move) == [shrunk]
    findings = Findings([Suggestion(idea, "r", f"doi:{idea[:3]}") for idea in ideas])
    assert credited(findings, plain) == ["doi:tar"]


_WEIGHTED = "Rebalance with a class-weighted scheme and fit a tree ensemble (gradient boosting"


@pytest.mark.parametrize(
    ("idea", "code", "stands"),
    [
        (f"{_WEIGHTED} or random forest)", "m = HGBClassifier(class_weight='balanced')", True),
        (f"{_WEIGHTED} or random forest)", "m = LogisticRegression(class_weight=w)", False),
        ("train with class weights", "m = HGBClassifier(class_weight='balanced')", True),
        ("train with class weights", "m = HGBClassifier(class_weight=None)", False),
        ("train with class weights", "m = fit(x)  # no class_weight yet", False),
        ("train with class weights", "print('class_weight next')", False),
        ("SMOTE oversampling of the rare label", "Xa, ya = SMOTE().fit_resample(Xa, ya)", True),
        ("target-encode the city", "enc = TargetEncoder(smooth='auto')", True),
        ("add splines of the age", "enc = SplineTransformer()", False),
        ("combine several models in an ensemble", "m = VotingClassifier(models)", False),
        ("fit gradient boosting, and read its SHAP values", "m = HGBClassifier().fit(X, y)", False),
    ],
)
def test_a_session_can_take_a_suggestion_up_that_nobody_ordered(
    idea: str, code: str, stands: bool
) -> None:
    assert standing_in([idea], code, tuned=False) == ([idea] if stands else [])


def test_a_threshold_stands_in_code_only_where_the_answers_are_cut_by_one() -> None:
    idea, code = "tune the decision threshold", "threshold = 0.5\nm = HGBClassifier().fit(Xa, ya)"
    assert standing_in([idea], code, tuned=False) == []
    assert standing_in([idea], "m = HGBClassifier()", tuned=True) == [idea]


def test_code_does_not_tell_which_of_two_ideas_for_one_step_it_is() -> None:
    code = "enc = TargetEncoder().fit(Xa, ya)"
    assert standing_in([_MEANS, "add splines"], code, tuned=False) == [_MEANS]
    assert standing_in([_MEANS, _QUANTILES], code, tuned=False) == [_MEANS]
    assert standing_in([_MEANS, "target-encode the city"], code, tuned=False) == []


def test_a_move_on_another_lever_only_speaks_of_a_step() -> None:
    weights, forest = "train with class weights", "random forest with class weights"
    move = "average the best with a class_weight balanced randomforest"
    assert takes_up(weights, move, lever="imbalance-or-threshold")
    assert takes_up(weights, move)
    assert not takes_up(weights, move, lever="ensembling")
    # A model can come under any lever.
    assert takes_up(forest, move, lever="ensembling")
    assert taken_up([weights, forest], move, lever="ensembling") == [forest]


def test_an_idea_to_replace_a_step_is_no_try_of_the_step_it_does_away_with() -> None:
    """A live run was told that its try of target means had tried this one, and that nobody had
    tried target means."""
    quantiles = (
        "Replace mean target encoding of the high-cardinality columns (Cpu, Gpu) with a "
        "quantile-based target encoder"
    )
    move = "smoothed out-of-fold target encoding of cpu and gpu"
    assert not takes_up(quantiles, move)
    assert takes_up(quantiles, "a quantile target encoder for cpu and gpu")
    assert taken_up([quantiles, _MEANS], move) == [_MEANS]
    assert takes_up("Swap the target encoding for a frequency encoding", "frequency-encode cpu")
    assert not takes_up("Replace the target encoding with a min-hash encoder", move)
    # What it does away with is no step here, so the whole of it says what it is.
    assert not takes_up("Replace missing charges with tenure", "drop tenure")
    sizes = "Replace the raw Memory text with its size in GB"
    assert not takes_up(sizes, "parse Ram to its size in GB")
    assert takes_up(sizes, "parse the Memory text into its size in GB")
    # "Swap in" names the new one first.
    assert takes_up("Swap in CatBoost for the random forest", "a CatBoostClassifier")
    assert not takes_up("Swap in CatBoost for the random forest", "a RandomForestClassifier")


@pytest.mark.parametrize(
    "quantiles",
    [
        "Replace the mean target encoder with a quantile encoder (median-oriented, with additive "
        "smoothing toward the global quantile) on the high-cardinality categoricals",
        "Replace mean target encoding of Cpu, Gpu, Product and Weight with a quantile "
        "(median-leaning) target encoder using additive smoothing toward the global median",
        "quantile encoding with additive smoothing for high-cardinality features",
    ],
)
def test_a_quantile_encoder_is_no_try_of_target_means(quantiles: str) -> None:
    """The ideas of three live runs. The list told the means as tried, and no try had them."""
    ideas = [quantiles, "Regularized target encoding for high-cardinality features"]
    for move in (
        "a quantile target encoder for Cpu and Gpu",
        "quantile-encode Cpu and Gpu by the median price",
        "replace the smoothed target encoding of Cpu and Gpu with a quantile-based target encoder",
    ):
        assert taken_up(ideas, move) == ideas[:1]
    assert taken_up(ideas, "smoothed target encoding of Cpu and Gpu") == ideas[1:]


def test_an_idea_is_not_cut_inside_a_bracket() -> None:
    idea = "Regularized (smoothed, cross-fitted) target encoding of the product"
    assert takes_up(idea, "target-encode product, cpu and gpu")
    assert not takes_up(idea, "product and cpu by smoothed, cross-fitted frequencies")


def test_no_findings_credits_nothing() -> None:
    assert credited(None, "next: anything") == []
    assert credited(Findings(), "next: anything") == []


def test_the_research_cache_records_the_query_that_produced_it(tmp_path: Path) -> None:
    """The filename is a hash, so before this the question was written down nowhere.
    Auditing "why did it search for that" meant inferring the question from the
    answers — for a tool whose pitch is literature awareness."""
    import json

    from iterate.adapters.research.papers import Paper, _Cache

    cache = _Cache(tmp_path)
    paper = Paper(
        title="T", identifier="arXiv:1", abstract="a", year=2024, cited_by=3, source="arxiv"
    )

    cache.put("arxiv", "few-shot example selection", 5, [paper])
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())

    assert saved["query"] == "few-shot example selection"
    assert saved["source"] == "arxiv"
    assert saved["fetched_at"]
    assert len(saved["papers"]) == 1
    assert cache.get("arxiv", "few-shot example selection", 5) == [paper]


def test_a_pre_v05_cache_file_is_still_readable(tmp_path: Path) -> None:
    """A format change must not silently invalidate every cached search and send a
    run back to the network for results it already has."""
    import hashlib
    import json

    from iterate.adapters.research.papers import _Cache

    key = hashlib.sha256(b"arxiv|5|legacy").hexdigest()[:20]
    (tmp_path / f"arxiv-{key}.json").write_text(
        json.dumps(
            [
                {
                    "title": "T",
                    "identifier": "i",
                    "abstract": "a",
                    "year": 2024,
                    "cited_by": 1,
                    "source": "arxiv",
                }
            ]
        )
    )

    assert _Cache(tmp_path).get("arxiv", "legacy", 5) is not None


# ─── an image suggestion may not invent a network (v0.6 hold, PR E) ──────────


_STACK_PAPERS = [
    Paper(
        "A small CNN for land cover",
        "doi:10.1000/stack",
        "Our network stacks a convolution of 32 filters and one of 64 filters, each "
        "followed by pooling, then dropout of 0.3 and a fully connected layer of 256 "
        "units, trained from scratch on 27000 tiles.",
        2022,
        40,
        "openalex",
    )
]
# The same claim with no width anywhere, which is how an abstract normally reads. The
# numbers it does carry are the ones a 12B invents, so membership alone would pass them.
_NO_WIDTH_PAPERS = [
    Paper(
        "A small CNN for land cover",
        "doi:10.1000/nowidth",
        "Our network stacks several convolutional blocks with pooling and dropout, "
        "followed by a fully connected layer, on 64x64 tiles across 10 land cover "
        "classes, with a dropout rate of 0.3, batches of 32 and 256 epochs.",
        2022,
        40,
        "openalex",
    )
]


def _vision_suggestion(technique: str, papers: list[Paper] | None = None) -> list[Suggestion]:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest({"technique": technique, "rationale": "r", "paper": 1}),
        ]
    )
    researcher = Researcher(
        llm,
        metric="accuracy",
        direction="maximize",
        family="vision",
        sources=[_FakeSource(list(papers if papers is not None else _STACK_PAPERS))],
    )
    return researcher.research(profile="27000 images, 10 classes").suggestions


@pytest.mark.parametrize(
    ("technique", "kept"),
    [
        ("train conv(32) pool conv(64) pool dropout(0.3) linear(256) from zero", True),
        # One width the abstract never states: the stack is all this said, so it goes.
        ("train conv(32) pool conv(128) pool dropout(0.3) linear(256) from zero", False),
        # No stack written out at all: this check does not touch it.
        ("fine-tune timm efficientnet_b0 on all layers at 128 px", True),
    ],
)
def test_an_image_stack_survives_only_when_the_abstract_states_every_number(
    technique: str, kept: bool
) -> None:
    """The lever ladder opens a layer class on a finding, and a 12B copies the example it
    is shown. A network it made up, with a real paper against it, is the failure to stop."""
    assert [s.technique for s in _vision_suggestion(technique)] == ([technique] if kept else [])


@pytest.mark.parametrize(
    ("technique", "left"),
    [
        (
            "use timm vit_small_patch16_224 with a linear(768) dropout(0.2) classifier",
            "use timm vit_small_patch16_224 with a linear dropout classifier",
        ),
        (
            "fine-tune timm resnet50 on all layers, with a head of linear(512) dropout(0.5)",
            "fine-tune timm resnet50 on all layers, with a head of linear dropout",
        ),
    ],
)
def test_an_unstated_head_costs_the_stack_and_not_the_model_the_paper_names(
    technique: str, left: str
) -> None:
    """What the abstract check guards is the STACK. A paper that names a real model and
    sketches a head is a backbone or own-model finding, and dropping it whole would throw
    the model name and its citation away for the sake of two numbers nobody can use."""
    kept = _vision_suggestion(technique)
    assert [s.technique for s in kept] == [left]
    assert arch.found_strict(kept[0].technique) is None


def test_an_abstract_that_states_no_width_at_all_states_no_stack() -> None:
    """Measured on gemma4:12b: given an abstract with no width in it, the model invents a
    stack anyway, out of the example the prompt shows it, and the numbers it invents are
    the ones an image abstract carries for other reasons. Set membership alone kept that
    invented stack 5 times out of 5, so the abstract has to state widths at all."""
    invented = "conv(32) pool conv(64) dropout(0.3) linear(256) from zero"
    assert _vision_suggestion(invented, list(_NO_WIDTH_PAPERS)) == []
    assert [s.technique for s in _vision_suggestion(invented)] == [invented]


def test_a_table_run_is_never_checked_against_the_abstract() -> None:
    """Image family only: "conv(32)" in a tabular technique is not a network this harness
    would ever build, and the check must not quietly drop a table suggestion."""
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(
                {"technique": "conv(32) pool conv(999) linear(7)", "rationale": "r", "paper": 1}
            ),
        ]
    )
    findings = Researcher(
        llm, metric="f1", direction="maximize", sources=[_FakeSource(list(_STACK_PAPERS))]
    ).research(profile="p")
    assert len(findings.suggestions) == 1


# ─── v0.7 Day 4: the Researcher and the Pricer go back and forth ─────────────


_MONEY_WORDS = ("$", "budget", "cost", "price", "dollar", "serving", "month", "afford", "cheap")


class _Recorder(_FakeLLM):
    def __init__(self, replies: list[Any]) -> None:
        super().__init__(replies)
        self.sent: list[list[Any]] = []

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None) -> ChatResponse:  # type: ignore[no-untyped-def]
        self.sent.append(list(messages))
        return super().chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)


def _catalog(*names: Any) -> tuple[str, dict[str, Any]]:
    return ("name_models", {"models": list(names)})


def _image_researcher(llm: _FakeLLM, source: _FakeSource | None = None) -> Researcher:
    return Researcher(
        llm,
        metric="accuracy",
        direction="maximize",
        family="vision",
        sources=[source or _FakeSource()],
    )


_NO_MODEL = {"technique": "random crops and flips", "rationale": "r", "paper": 1}


def test_the_ruled_out_names_reach_every_call_and_no_money_word_does() -> None:
    """The Researcher is told which networks are out and nothing about why: the price is
    the wall's to judge, and a money word in the question tilts the search."""
    llm = _Recorder([_queries("q"), _suggest(_NO_MODEL), _catalog("efficientnet_b0")])
    _image_researcher(llm).research(
        profile="27000 images, 10 classes, 64x64 px",
        tried=["resnet18 64px all layers, 3 epochs"],
        ruled_out=["resnet18", "convnext_tiny"],
        round=2,
    )
    assert len(llm.sent) == 3  # the queries, the papers, the catalog
    assert "The library catalog" in llm.sent[2][-1].content
    for messages in llm.sent:
        text = "\n".join(m.content for m in messages)
        assert "ruled out this run, do not suggest these: resnet18, convnext_tiny" in text
        assert [w for w in _MONEY_WORDS if w in text.lower()] == []


def test_a_network_fit_builds_from_zero_is_never_named_as_ruled_out() -> None:
    llm = _Recorder([_queries("q"), _suggest(_NO_MODEL)])
    _image_researcher(llm).research(profile="p", ruled_out=["layers_net", "resnet50"])
    sent = llm.sent[1][-1].content
    assert "do not suggest these: resnet50\n" in sent
    assert "layers_net" not in sent


@pytest.mark.parametrize(
    ("family", "sent_by_main"),
    [("tabular", _TABLE_CALL_ON_MAIN), ("vision", _IMAGE_CALL_ON_MAIN)],
)
def test_no_ruled_out_names_on_the_first_round_send_the_bytes_main_sent(
    family: str, sent_by_main: str
) -> None:
    messages, tool = _suggestion_call(family, ruled_out=(), round=1)
    assert hashlib.sha256((messages + tool).encode()).hexdigest() == sent_by_main


@pytest.mark.parametrize(("round_", "limit"), [(1, 4), (2, 8), (3, 12)])
def test_a_later_round_fetches_more_papers_a_query(round_: int, limit: int) -> None:
    source = _FakeSource()
    llm = _FakeLLM(
        [_queries("q1", "q2"), _suggest({"technique": "a", "rationale": "r", "paper": 1})]
    )
    _researcher(llm, source).research(profile="p", round=round_)
    assert source.limits == [limit, limit]


def test_a_bigger_fetch_misses_the_cache_a_smaller_one_filled(tmp_path: Path) -> None:
    """The search is cached by (source, limit, query), so the same query at a bigger
    limit goes back to the source instead of handing round one's papers back."""
    from iterate.adapters.research.papers import _Cache

    cache = _Cache(tmp_path)
    cache.put("openalex", "transfer learning land cover", 4, [_PAPERS[0]])
    assert cache.get("openalex", "transfer learning land cover", 4) == [_PAPERS[0]]
    assert cache.get("openalex", "transfer learning land cover", 8) is None


_RANKED = [
    Paper(f"Title {chr(65 + i)}", f"doi:10.1/{i}", "abstract", 2020, 1000 - i, "openalex")
    for i in range(12)
]


def test_a_later_round_shows_the_papers_no_earlier_pass_showed_first() -> None:
    """Ranked by citations alone, the bigger fetch would put round one's most-cited papers
    straight back on top."""
    llm = _Recorder(
        [
            _queries("q"),
            _suggest({"technique": "a", "rationale": "r", "paper": 1}),
            _queries("q"),
            _suggest({"technique": "b", "rationale": "r", "paper": 1}),
        ]
    )
    researcher = _researcher(llm, _FakeSource(list(_RANKED)))
    assert researcher.research(profile="p").citations == ["doi:10.1/0"]
    assert researcher.research(profile="p", round=2).citations == ["doi:10.1/4"]
    listing = llm.sent[3][-1].content
    assert listing.index("Title E") < listing.index("Title A")


def test_the_first_round_ranks_by_citations_however_often_it_runs() -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest({"technique": "a", "rationale": "r", "paper": 1}),
            _queries("q"),
            _suggest({"technique": "b", "rationale": "r", "paper": 1}),
        ]
    )
    researcher = _researcher(llm, _FakeSource(list(_RANKED)))
    researcher.research(profile="p")
    assert researcher.research(profile="p").citations == ["doi:10.1/0"]


def test_a_dry_later_round_keeps_only_catalog_names_not_ruled_out_or_tried() -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(_NO_MODEL),
            _catalog(
                "timm/efficientnet_b0",
                "not_a_real_net",
                "resnet18",
                "convnext_large",
                "hf_hub:timm/mobilenetv3_small_100.lamb_in1k",
                "test_vit",
                "deit_tiny_patch16_224",
            ),
        ]
    )
    findings = _image_researcher(llm).research(
        profile="27000 images, 10 classes",
        tried=["resnet18 64px all layers, 3 epochs"],
        ruled_out=["convnext_large"],
        round=2,
    )
    assert findings.suggestions[-1].technique == "random crops and flips"  # catalog lines first
    kept = [s for s in findings.suggestions if s.citation == CATALOG_CITATION]
    assert [vl.models_named(s.technique) for s in kept] == [
        ["efficientnet_b0"],
        ["mobilenetv3_small_100"],
        ["deit_tiny_patch16_224"],
    ]


def test_a_paper_that_names_a_new_network_is_enough() -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(
                {
                    "technique": "fine-tune timm efficientnet_b0 on all layers",
                    "rationale": "r",
                    "paper": 1,
                }
            ),
            _catalog("mobilenetv3_small_100"),
        ]
    )
    findings = _image_researcher(llm).research(profile="p", ruled_out=["convnext_large"], round=2)
    assert llm.calls == 2
    assert CATALOG_CITATION not in findings.citations


@pytest.mark.parametrize("named", ["convnext_large", "efficientnet_b0"])
def test_a_paper_naming_only_a_ruled_out_or_tried_network_is_dry(named: str) -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(
                {"technique": f"fine-tune timm {named} on all layers", "rationale": "r", "paper": 1}
            ),
            _catalog("mobilenetv3_small_100"),
        ]
    )
    findings = _image_researcher(llm).research(
        profile="p",
        tried=["own code: efficientnet_b0, 64px, 3 epochs"],
        ruled_out=["convnext_large"],
        round=2,
    )
    assert findings.citations[0] == CATALOG_CITATION


@pytest.mark.parametrize(("family", "round_"), [("vision", 1), ("tabular", 2), ("prompt", 2)])
def test_the_catalog_is_asked_only_on_a_later_image_round(family: str, round_: int) -> None:
    llm = _FakeLLM([_queries("q"), _suggest(_NO_MODEL), _catalog("efficientnet_b0")])
    findings = Researcher(
        llm, metric="accuracy", direction="maximize", family=family, sources=[_FakeSource()]
    ).research(profile="p", round=round_)
    assert llm.calls == 2
    assert CATALOG_CITATION not in findings.citations


@pytest.mark.parametrize(
    ("replies", "source"),
    [
        ([_queries("q"), _catalog("efficientnet_b0")], _FakeSource([])),
        (["prose", "prose", _catalog("efficientnet_b0")], _FakeSource()),
    ],
)
def test_a_later_round_with_no_papers_at_all_still_asks_the_catalog(
    replies: list[Any], source: _FakeSource
) -> None:
    """The case this pass exists for: on this machine the papers seldom name a network."""
    findings = _image_researcher(_FakeLLM(replies), source).research(profile="p", round=2)
    assert findings.citations == [CATALOG_CITATION]


def test_a_catalog_finding_cites_the_catalog_in_the_harness_words() -> None:
    """The model wrote no finding, so none of its words ride on the line the lever ladder
    reads, and nothing on the line reads as a paper."""
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(_NO_MODEL),
            (
                "name_models",
                {"models": [{"model": "efficientnet_b0", "why": "beats resnet50 at 224 px"}]},
            ),
        ]
    )
    findings = _image_researcher(llm).research(profile="p", round=2)
    line = findings.render().splitlines()[0]
    assert line.endswith(f"<{CATALOG_CITATION}>")
    assert vl.models_named(line) == ["efficientnet_b0"]
    assert "224" not in line
    assert "resnet50" not in line
    assert not findings.citations[0].startswith(("doi:", "arXiv:"))


def test_a_catalog_pass_that_fails_leaves_the_paper_findings() -> None:
    llm = _FakeLLM([_queries("q"), _suggest(_NO_MODEL), "prose", "prose"])
    findings = _image_researcher(llm).research(profile="p", round=2)
    assert [s.technique for s in findings.suggestions] == ["random crops and flips"]


def test_the_catalog_is_shown_one_family_a_line_without_excluded_names() -> None:
    """All 1,101 names are 20 kB of a 12B's context; a line a family is a fifth of it."""
    listing = _catalog_listing({"efficientnet_b0", "resnet18"})
    lines = listing.splitlines()
    names = [n for line in lines for n in line.split(", ")]
    assert len(listing) < 6000
    assert all(len(line.split(", ")) <= 2 for line in lines)
    assert all(n in vl.CATALOG for n in names)
    assert "efficientnet_b0" not in names
    assert "resnet18" not in names
    assert [n for n in names if n.startswith("test_")] == []


def test_merge_keeps_what_came_first_and_adds_only_what_is_new() -> None:
    first = Findings(
        suggestions=[Suggestion("a", "r", "doi:1"), Suggestion("b", "r", "doi:2")],
        queries=["q1"],
        papers_seen=4,
    )
    later = Findings(
        suggestions=[
            Suggestion("A", "other words", "doi:1"),
            Suggestion("c", "r", CATALOG_CITATION),
            Suggestion("c", "r", CATALOG_CITATION),
        ],
        queries=["q1", "q2"],
        papers_seen=8,
    )
    merged = first.merge(later)
    assert [s.technique for s in merged.suggestions] == ["a", "b", "c"]
    assert merged.queries == ["q1", "q2"]
    assert merged.papers_seen == 12
    assert first.merge(Findings()) == first


def test_a_catalog_citation_is_credited_only_to_the_brief_that_took_the_name_up() -> None:
    findings = Findings(
        suggestions=[
            Suggestion("fine-tune timm efficientnet_b0 on all layers", "r", "doi:1"),
            Suggestion(
                "fine-tune mobilenetv3_small_100, pretrained, all layers",
                "from the library catalog, not a paper",
                CATALOG_CITATION,
            ),
        ]
    )
    brief = (
        "next: own-model: write torch code for mobilenetv3_small_100 with pretrained "
        "weights, all layers, at 64 px"
    )
    assert credited(findings, brief, networks=True) == [CATALOG_CITATION]


def test_a_network_finding_is_not_credited_to_a_brief_that_names_another_or_none() -> None:
    """Every depth or own-model brief shares two words with "fine-tune ... on all layers",
    so the words alone would stamp the paper on work it never touched."""
    findings = Findings(
        suggestions=[Suggestion("fine-tune timm efficientnet_b0 on all layers", "r", "doi:1")]
    )
    assert (
        credited(
            findings,
            "next: fine-tune-depth: keep the recipe and fine-tune all layers",
            networks=True,
        )
        == []
    )
    assert (
        credited(
            findings,
            "next: own-model: fine-tune deit_tiny_patch16_224 on all layers",
            networks=True,
        )
        == []
    )
    assert credited(
        findings, "next: own-model: fine-tune efficientnet_b0 on all layers", networks=True
    ) == ["doi:1"]


def test_a_table_or_prompt_technique_keeps_the_credit_it_had_before_day_4() -> None:
    """The network rule is for image runs. A slash in a table or prompt technique is not a
    model id, and its credit is read by its steps and its words."""
    for technique, brief in [
        (
            "k-fold/out-of-fold target encoding for high-cardinality categoricals",
            "next: categorical-encoding: out-of-fold target encoding of the high-cardinality "
            "categoricals",
        ),
        (
            "add chain-of-thought/self-consistency to the instructions",
            "next: add chain-of-thought reasoning to the instructions",
        ),
    ]:
        findings = Findings(suggestions=[Suggestion(technique, "r", "doi:1")])
        assert credited(findings, brief) == ["doi:1"]
        assert credited(findings, brief, networks=True) == ["doi:1"]


def test_the_catalog_never_spends_a_slot_on_a_fit_backbone_or_an_unsized_network() -> None:
    """A fit() backbone opens no own-model entry and a network timm never sized can only
    be refused as not priced: either would spend a round on nothing the wall can pass."""
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(_NO_MODEL),
            _catalog("resnet50", "convnext_tiny", "vit_small_patch16_dinov3", "efficientnet_b3"),
        ]
    )
    findings = _image_researcher(llm).research(
        profile="27000 images, 10 classes", tried=[], ruled_out=["convnext_large"], round=2
    )
    kept = [s for s in findings.suggestions if s.citation == CATALOG_CITATION]
    assert [vl.models_named(s.technique) for s in kept] == [["efficientnet_b3"]]
    listed = {n.strip() for line in _catalog_listing(set()).splitlines() for n in line.split(",")}
    assert listed.isdisjoint(vl.FIT_BACKBONES)


def test_a_later_round_is_told_the_models_already_tried_and_never_keeps_one() -> None:
    llm = _Recorder(
        [_queries("q"), _suggest(_NO_MODEL), _catalog("efficientnet_b3", "efficientnet_b0")]
    )
    findings = _image_researcher(llm).research(  # type: ignore[arg-type]
        profile="27000 images, 10 classes",
        tried=["resnet18 64px all layers, 3 epochs"],
        ruled_out=["convnext_large"],
        round=2,
        tried_models={"efficientnet_b3"},
    )
    kept = [s for s in findings.suggestions if s.citation == CATALOG_CITATION]
    assert [vl.models_named(s.technique) for s in kept] == [["efficientnet_b0"]]
    text = "\n".join(m.content for m in llm.sent[-1])
    assert "do not suggest these: convnext_large, efficientnet_b3" in text


def test_a_paper_naming_only_what_the_wall_cannot_price_still_gets_the_catalog() -> None:
    llm = _FakeLLM(
        [
            _queries("q"),
            _suggest(
                {"technique": "fine-tune google/vit-base-patch16-224", "rationale": "r", "paper": 1}
            ),
            _catalog("efficientnet_b0"),
        ]
    )
    findings = _image_researcher(llm).research(
        profile="27000 images, 10 classes", tried=[], ruled_out=[], round=2
    )
    assert findings.citations[0] == CATALOG_CITATION


def test_each_version_of_a_family_is_its_own_catalog_line() -> None:
    listing = _catalog_listing(set())
    families = {line.split(",")[0].strip()[:12] for line in listing.splitlines()}
    assert any(f.startswith("mobilenetv2") for f in families)
    assert any(f.startswith("mobilenetv3") for f in families)


# ─── the goal follows the metric's direction ─────────────────────────────────


class _AnswersEveryCall(_FakeLLM):
    """Answers whichever tool a call offers and keeps every message it was sent."""

    def __init__(self) -> None:
        super().__init__([])
        self.sent: list[str] = []

    def chat(self, messages, *, tools=None, temperature=None, max_tokens=None) -> ChatResponse:  # type: ignore[no-untyped-def]
        self.sent.extend(m.content for m in messages)
        name = (tools or [])[0].name
        args = {
            "plan_queries": {"queries": ["q one"]},
            "suggest_techniques": {"suggestions": [_NO_MODEL]},
            "name_models": {"models": ["efficientnet_b0"]},
            "choose_setup": {"metric": "accuracy", "why": "w"},
        }[name]
        return ChatResponse(
            model="fake", content="", tool_calls=[ToolCall(id="c", name=name, arguments=args)]
        )


def _sent_on_a_run(family: str, metric: str) -> list[str]:
    """Every message a run's Researcher sends: a first round, then a later one, which on
    an image run also asks the catalog."""
    llm = _AnswersEveryCall()
    researcher = Researcher(
        llm, metric=metric, direction=direction(metric), family=family, sources=[_FakeSource()]
    )
    researcher.research(profile="120 rows", tried=["one-hot encoding"])
    researcher.research(profile="120 rows", tried=["one-hot encoding"], round=2)
    return llm.sent


_LOWER_IS_BETTER = [
    ("tabular", "rmse"),
    ("tabular", "mae"),
    ("tabular", "log_loss"),
    ("prompt", "mae"),
    ("prompt", "rmse"),
    ("vision", "rmse"),
    ("vision", "mae"),
    ("vision", "log_loss"),
]
_HIGHER_IS_BETTER = [
    ("tabular", "f1"),
    ("tabular", "accuracy"),
    ("prompt", "f1"),
    ("prompt", "accuracy"),
    ("vision", "accuracy"),
    ("vision", "f1"),
]


@pytest.mark.parametrize(("family", "metric"), _LOWER_IS_BETTER)
def test_a_metric_where_lower_is_better_is_never_asked_to_be_raised(
    family: str, metric: str
) -> None:
    sent = _sent_on_a_run(family, metric)
    assert [m for m in sent if "raise" in m.lower()] == []
    goals = [m for m in sent if "Goal:" in m]
    assert len(goals) == 4  # the queries and the papers, on both rounds
    assert all(f"Goal: lower '{metric}' on this dataset." in m for m in goals)
    asked = {
        "tabular": "searching for techniques that could lower it.",
        "vision": f"fine-tuned on these images to lower '{metric}' (minimize);",
    }
    if family in asked:
        assert sum(asked[family] in m for m in sent) == 2


@pytest.mark.parametrize(("family", "metric"), _HIGHER_IS_BETTER)
def test_a_metric_where_higher_is_better_is_still_asked_to_be_raised(
    family: str, metric: str
) -> None:
    sent = _sent_on_a_run(family, metric)
    goals = [m for m in sent if "Goal:" in m]
    assert len(goals) == 4
    assert all(f"Goal: raise '{metric}' on this dataset." in m for m in goals)
    assert [m for m in sent if "lower" in m.lower()] == []
    asked = {
        "tabular": "searching for techniques that could raise it.",
        "vision": f"fine-tuned on these images to raise '{metric}' (maximize);",
    }
    if family in asked:
        assert sum(asked[family] in m for m in sent) == 2


@pytest.mark.parametrize("family", ["tabular", "prompt", "vision"])
def test_the_pass_that_chooses_the_metric_names_no_direction(family: str) -> None:
    """Before a metric is chosen its direction is unknown, and the pass may choose rmse."""
    llm = _AnswersEveryCall()
    Researcher(llm, family=family, sources=[_FakeSource()]).research(
        profile="120 rows",
        choose_setup=True,
        allowed_metrics=["accuracy", "rmse"],
        suggest=family != "vision",
        allow_without_papers=family == "vision",
    )
    text = "\n".join(llm.sent).lower()
    assert "raise" not in text
    assert "lower" not in text
    said = "what improves that score" if family == "vision" else "goal: improve"
    assert said in text


def test_no_researcher_prompt_writes_a_direction_of_its_own() -> None:
    """The verb comes from the metric, so no template may carry raise or lower itself."""
    words = re.compile(r"\b(raise[sd]?|lower(s|ed)?)\b", re.IGNORECASE)
    texts = {k: v for k, v in PROMPTS["researcher"].items() if isinstance(v, str)}
    assert {k: words.findall(v) for k, v in texts.items() if words.search(v)} == {}
    assert PROMPTS["researcher"]["verbs"] == {
        "maximize": "raise",
        "minimize": "lower",
        "no_metric": "improve",
    }


def test_an_idea_to_use_a_model_of_its_own_does_not_stand_in_the_code_of_the_usual_one() -> None:
    usual = (
        "from sklearn.ensemble import (\n    HistGradientBoostingClassifier,\n"
        "    RandomForestClassifier,\n)\n"
        "model = HistGradientBoostingClassifier(random_state=42).fit(Xa, ya)"
    )
    catboost = "Use CatBoost, which encodes the categories natively with ordered target statistics"
    for idea in (
        catboost,
        "Tune XGBoost, random forest and logistic regression, then combine them in a soft vote",
        "Average the gradient boosting model with a logistic regression",
        "Average the boosted model with a random forest",
    ):
        assert standing_in([idea], usual, tuned=False) == [], idea

    code = f"{usual}\nother = CatBoostClassifier().fit(Xa, ya)"
    assert standing_in([catboost], code, tuned=False) == [catboost]
    # One of two is enough where the idea leaves the choice.
    either = "Swap in XGBoost or CatBoost"
    assert standing_in([either], code, tuned=False) == [either]


_USUAL = "model = HistGradientBoostingClassifier(random_state=42).fit(Xa, ya)"
_FOREST = (
    "from sklearn.ensemble import RandomForestClassifier\n"
    "model = RandomForestClassifier().fit(Xa, ya)"
)


@pytest.mark.parametrize(
    ("idea", "code", "stands"),
    [
        ("Soft-voting ensemble of random forest and gradient boosting", _FOREST, False),
        ("Gradient boosted trees (XGBoost or LightGBM) with early stopping", _USUAL, False),
        (
            "Gradient boosted trees (XGBoost or LightGBM)",
            "model = LGBMClassifier().fit(Xa, ya)",
            True,
        ),
        ("Replace gradient boosting with a random forest or extra trees", _USUAL, False),
        ("Use a gradient-boosted tree model such as LightGBM or CatBoost", _USUAL, False),
        ("Target encoding with XGBoost or CatBoost", f"enc = TargetEncoder()\n{_USUAL}", False),
        # A live idea of claude-haiku-5-5, and a try that weighed the classes by itself.
        (
            "Rebalance the training set with a class-weighted scheme and fit a tree ensemble "
            "(gradient boosting or random forest), then compare recall",
            _USUAL.replace("random_state=42", "class_weight='balanced'"),
            True,
        ),
        (
            "Use LightGBM",
            "import lightgbm as lgb\nmodel = lgb.train(params, lgb.Dataset(Xa, ya))",
            True,
        ),
        (
            "Use a random forest",
            "from sklearn.ensemble import RandomForestClassifier as RF\nmodel = RF().fit(Xa, ya)",
            True,
        ),
    ],
)
def test_an_idea_stands_where_the_code_has_what_it_names(
    idea: str, code: str, stands: bool
) -> None:
    assert standing_in([idea], code, tuned=False) == [idea] * stands
