"""A free-text answer's cap, sized from the training answers: twice the longest at one
token a byte, and room for the answer tool's call, between 64 and 512. The room to think
is kept where the model thinks or calls the tool itself, --target-max-tokens wins, and
label and number runs ask as they did."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from iterate import cli as cli_module
from iterate.core.call_settings import (
    LEVEL_CAPS,
    THINK_CAP,
    THINK_CAP_FREE_TEXT,
    AskedSettings,
    CallSettings,
    ModelRules,
    level_cap,
)
from iterate.core.prompt_runtime import UNPARSEABLE, AskStats, answer_bytes, ask, cap_from_answers
from iterate.core.prompting import Prompt
from iterate.schemas.llm import ChatResponse, ToolCall, Usage
from tests.unit.test_cli_run import (
    _GROQ_KEY,
    _QWEN,
    _ProbeClient,
    _prompt_run,
    _prompts_yaml,
    _row,
    _said,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

# CLINC150's intents, the longest of all 150 among them.
_INTENTS = ["balance", "pin_change", "replacement_card_duration", "restaurant_reservation"]
# More intents than the answer tool can list, so a run's answers are free text: the
# longest, intent_number_10 to 59, is 16 characters, 18 bytes, and so 68 tokens.
_MANY = 60
_SIZED = 68


def _intent(i: int) -> str:
    return f"intent_number_{i % _MANY}"


def _toxic(i: int) -> str:
    return "toxic" if i % 3 == 0 else "clean"


@pytest.fixture(autouse=True)
def _the_probe_answers_without_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """As in test_cli_run: the probe answers 16 tokens for nothing, unless a test hands
    `_prompt_run` a probe client, which puts the real probe back."""
    from iterate.core import tuning

    def stubbed(*args: Any, **kwargs: Any) -> Any:
        return cli_module._Probe(
            answer=tuning.AnswerSize(16.0, "the probe's reply"),
            in_factor=1.0,
            cost="The probe made 1 call.",
        )

    monkeypatch.setattr(cli_module, "_probe_target", stubbed)


# ─── The size ────────────────────────────────────────────────────────────


def test_the_cap_is_twice_the_longest_training_answer_and_room_for_the_tool_call() -> None:
    cap = cap_from_answers(_INTENTS)
    # "replacement_card_duration" is 25 characters, 27 bytes with its quotes: 2 x 27 + 32.
    assert (cap.tokens, cap.longest_chars, cap.longest_bytes) == (86, 25, 27)
    assert not cap.at_ceiling


@pytest.mark.parametrize(
    "longest",
    [
        "replacement_card_duration",
        "4111222233334444",
        "清空我的购物车",
        "thanks 🙂 a lot",
        'say "hi" \\ then\nbye',
        "the customer asks to move a booked table to a later time " * 3,
    ],
    ids=["ascii", "digits", "multi-byte", "emoji", "escapes", "long label"],
)
def test_the_cap_never_falls_below_the_longest_answers_count(longest: str) -> None:
    """One token a byte, as JSON writes the answer with every character outside ASCII
    escaped, is never under the answer's UTF-8 bytes and quotes, however the model writes
    such a character, so no tokenizer whose tokens hold a byte each counts more: the cap
    holds that and the tool call's room on top."""
    cap = cap_from_answers(["no", longest, "yes"])
    assert cap.longest_bytes == answer_bytes(longest)
    assert answer_bytes(longest) >= len(longest.encode("utf-8")) + 2
    assert answer_bytes(longest) >= len(json.dumps(longest, ensure_ascii=False).encode("utf-8"))
    assert cap.tokens >= cap.longest_bytes + 32
    assert cap.tokens <= 512


def test_a_multi_byte_character_counts_at_its_escape() -> None:
    assert answer_bytes("清空") == len('"\\u6e05\\u7a7a"') == 14
    assert answer_bytes("🙂") == len('"\\ud83d\\ude42"') == 14
    assert answer_bytes("é") == 8
    assert cap_from_answers(["清空"]).tokens == 64


def test_the_cap_stays_between_a_labels_64_and_512() -> None:
    assert cap_from_answers(["a"]).tokens == 64
    longest = cap_from_answers(["x" * 400])
    assert (longest.tokens, longest.at_ceiling) == (512, True)
    assert cap_from_answers([]).tokens == 512


# ─── The room to think ───────────────────────────────────────────────────


def test_free_text_levels_keep_their_room_to_think() -> None:
    """Only the answer's part of each level's room shrinks: what is left to think is the
    same as with 512 for the answer."""
    think_cap = THINK_CAP_FREE_TEXT - (512 - 86)
    rooms = {
        level: level_cap(level, rules=ModelRules(), asked=AskedSettings(), think_cap=think_cap)
        for level in ("low", "medium", "high", "xhigh", "on")
    }
    assert rooms == {"low": 1622, "medium": 3670, "high": 7766, "xhigh": 15958, "on": 3670}
    for level, room in rooms.items():
        before = level_cap(
            level, rules=ModelRules(), asked=AskedSettings(), think_cap=THINK_CAP_FREE_TEXT
        )
        assert before is not None
        assert room is not None
        assert room - 86 == before - 512


def test_label_number_and_unsized_free_text_levels_are_unchanged() -> None:
    def rooms(think_cap: int) -> list[int | None]:
        return [
            level_cap(level, rules=ModelRules(), asked=AskedSettings(), think_cap=think_cap)
            for level in ("low", "medium", "high", "xhigh")
        ]

    assert rooms(THINK_CAP) == [*LEVEL_CAPS.values(), 4096]
    assert rooms(THINK_CAP_FREE_TEXT) == [2048, 4096, 8192, 16384]


# ─── How a run asks ──────────────────────────────────────────────────────


def _dataset(tmp_path: Path, label: Any, rows: int = 300, metric: str | None = None) -> Any:
    from iterate.adapters.data.tabular import load_csv

    lines = ["text,label"] + [f"comment {i},{label(i)}" for i in range(rows)]
    path = tmp_path / "data.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    task = "regression" if metric == "rmse" else "classification"
    return load_csv(path, target="label", task=task)


def _asking(
    tmp_path: Path,
    *,
    label: Any = _intent,
    rules: ModelRules | None = None,
    max_tokens: int | None = None,
    metric: str = "f1",
) -> Any:
    from iterate.llm import factory

    return cli_module._asking_for(
        _dataset(tmp_path, label, metric=metric),
        under_test=factory.Provider("groq", base_url="https://api.groq.com/openai/v1"),
        backend="groq",
        model="m",
        task="name the intent",
        prompt_file=None,
        metric=metric,
        max_tokens=max_tokens,
        effort=None,
        rules=rules or ModelRules(),
    )


_THINKS_FIRST = ModelRules(
    efforts=("low", "medium", "high"), thinking_off="cannot", temperature="never", levels_known=True
)
_BETWEEN_TOOLS = ModelRules(efforts=("low", "medium", "high"), thinking_off="between_tools")


def test_a_free_text_run_asks_at_the_sized_cap(tmp_path: Path) -> None:
    asking = _asking(tmp_path)
    assert asking.settings == CallSettings(max_tokens=_SIZED)
    assert asking.think_cap == 2048 - (512 - _SIZED)
    # The cap a cache key leaves out stays Day 7's.
    assert asking.default_cap == 512


@pytest.mark.parametrize("rules", [_THINKS_FIRST, _BETWEEN_TOOLS], ids=["thinks", "between"])
def test_a_model_that_writes_before_its_answer_keeps_its_room_to_think(
    tmp_path: Path, rules: ModelRules
) -> None:
    asking = _asking(tmp_path, rules=rules)
    assert asking.settings.tool == "auto"
    assert asking.settings.max_tokens == 2048 - 512 + _SIZED


def test_a_model_moved_to_tool_auto_by_its_probe_keeps_its_room_to_think(tmp_path: Path) -> None:
    asking = _asking(tmp_path, rules=ModelRules(thinking_off="disabled", levels_known=True))
    assert asking.settings.max_tokens == _SIZED
    auto, _ = cli_module._settled_refusal(asking, "tool")
    assert (auto.tool, auto.max_tokens) == ("auto", 2048 - 512 + _SIZED)


@pytest.mark.parametrize("rules", [ModelRules(), _THINKS_FIRST], ids=["forced", "thinks"])
def test_target_max_tokens_wins_over_the_sized_cap(tmp_path: Path, rules: ModelRules) -> None:
    asking = _asking(tmp_path, rules=rules, max_tokens=300)
    assert asking.settings.max_tokens == 300


@pytest.mark.parametrize(
    ("label", "metric"),
    [(_toxic, "f1"), (lambda i: str(i % 7), "rmse")],
    ids=["labels", "numbers"],
)
def test_label_and_number_runs_ask_as_they_did(tmp_path: Path, label: Any, metric: str) -> None:
    asking = _asking(tmp_path, label=label, metric=metric)
    assert (asking.settings.max_tokens, asking.think_cap) == (64, 512)
    thinking = _asking(tmp_path, label=label, metric=metric, rules=_THINKS_FIRST)
    assert thinking.settings.max_tokens == 512


def test_the_cap_line_says_the_cap_in_plain_words(tmp_path: Path) -> None:
    import dataclasses

    longest = "the longest training answer (16 characters)"
    forced = _asking(tmp_path)
    assert cli_module._cap_line(forced) == (
        f"free-text answers capped at {_SIZED} tokens, sized from {longest}"
    )
    assert cli_module._cap_line(_asking(tmp_path, rules=_THINKS_FIRST)) == (
        f"free-text answers capped at 1,604 tokens: {_SIZED} sized from {longest} and 1,536 to "
        "think or write first"
    )
    raised = dataclasses.replace(
        forced, settings=dataclasses.replace(forced.settings, max_tokens=512)
    )
    assert cli_module._cap_line(raised) == (
        f"free-text answers allowed 512 tokens: the probe needed more than the {_SIZED} sized "
        f"from {longest}"
    )
    most = "the most a free-text answer gets, for the longest training answer (303 characters)"

    def long(i: int) -> str:
        return f"{'x' * 300} {i % _MANY}"

    assert cli_module._cap_line(_asking(tmp_path, label=long)) == (
        f"free-text answers capped at 512 tokens, {most}"
    )
    assert cli_module._cap_line(_asking(tmp_path, label=long, rules=_THINKS_FIRST)) == (
        f"free-text answers capped at 2,048 tokens: 512, {most} and 1,536 to think or write first"
    )
    assert cli_module._cap_line(_asking(tmp_path, max_tokens=300)) is None
    assert cli_module._cap_line(_asking(tmp_path, label=lambda i: "a" if i % 2 else "b")) is None


def test_a_probe_cut_is_asked_again_with_the_room_a_record_had_before(tmp_path: Path) -> None:
    import dataclasses

    assert cli_module._room_after_cut(_asking(tmp_path)) == 512
    assert cli_module._room_after_cut(_asking(tmp_path, rules=_THINKS_FIRST)) == 2048
    capped = dataclasses.replace(_THINKS_FIRST, max_output=1800)
    assert cli_module._room_after_cut(_asking(tmp_path, rules=capped)) == 1800
    assert cli_module._room_after_cut(_asking(tmp_path, label=_toxic)) == 512
    assert cli_module._room_after_cut(_asking(tmp_path, label=_toxic, rules=_THINKS_FIRST)) is None


def test_a_widened_probe_that_moves_to_tool_auto_gets_the_room_it_had_before(
    tmp_path: Path,
) -> None:
    """A model that refuses the forced answer tool is moved to tool auto inside the probe:
    asked again after a cut, it moves there with the room it had before the cap was sized."""
    forced = _asking(tmp_path, rules=ModelRules(thinking_off="disabled", levels_known=True))
    widened = cli_module._widened(forced, 512)
    assert (widened.settings.max_tokens, widened.think_cap) == (512, 2048)
    auto, _ = cli_module._settled_refusal(widened, "tool")
    assert (auto.tool, auto.max_tokens) == ("auto", 2048)
    labels = _asking(tmp_path, label=_toxic)
    assert cli_module._widened(labels, 512).think_cap == 512


# ─── A long correct answer ───────────────────────────────────────────────


class _Bytewise:
    """A model that answers each record with the answer it is given for it, through the
    answer tool, at one token a byte of the answer as JSON writes it with every character
    outside ASCII escaped, beside 32 tokens for the call around it. A reply the cap cuts
    comes back with no tool call, as a provider sends one."""

    model = "bytewise"

    def __init__(self, answers: dict[str, str]) -> None:
        self.answers = answers
        self.caps: list[int | None] = []

    def chat(
        self,
        messages: Any,
        *,
        tools: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.caps.append(max_tokens)
        answer = self.answers[messages[-1].content]
        needed = 32 + answer_bytes(answer)
        if max_tokens is not None and needed > max_tokens:
            return ChatResponse(
                model=self.model,
                usage=Usage(prompt_tokens=10, completion_tokens=max_tokens),
                finish_reason="length",
            )
        return ChatResponse(
            model=self.model,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": answer})],
            usage=Usage(prompt_tokens=10, completion_tokens=needed),
            finish_reason="tool_calls",
        )


def test_a_long_correct_answer_is_not_cut() -> None:
    training = [
        "balance",
        "4111222233334444",
        "清空我的购物车并且退款",
        "thanks 🙂 a lot",
        'say "hi" \\ then bye',
        "replacement_card_duration_for_a_lost_card_abroad",
    ]
    cap = cap_from_answers(training)
    # A holdout answer longer than any training answer, 2 bytes short of twice the longest.
    beyond = "y" * (2 * cap.longest_bytes - 4)
    expected = [*training, beyond]
    rows = [{"text": f"record {i}"} for i in range(len(expected))]
    client = _Bytewise({row["text"]: answer for row, answer in zip(rows, expected, strict=True)})
    prompt = Prompt(system="name the intent", user_template="{text}")
    stats = AskStats()

    answers = ask(
        prompt,
        rows,
        client_factory=lambda: client,
        columns=["text"],
        settings=CallSettings(max_tokens=cap.tokens),
        stats=stats,
    )

    assert answers == expected
    assert (stats.unparseable, stats.cut) == (0, 0)
    assert set(client.caps) == {cap.tokens}
    # The fake cuts what does not fit: a cap one token under what the longest needs.
    needed = 32 + answer_bytes(beyond)
    assert needed <= cap.tokens
    tight = _Bytewise(client.answers)
    cut = ask(
        prompt,
        rows[-1:],
        client_factory=lambda: tight,
        columns=["text"],
        settings=CallSettings(max_tokens=needed - 1),
    )
    assert cut == [UNPARSEABLE]


def test_answers_at_the_sized_cap_are_filed_apart_from_answers_at_512() -> None:
    """A cache made at the 512 free text had is read at 512 only, --target-max-tokens 512
    among them: a request at another cap is another request."""
    from iterate.targets.prompt import answer_keys

    prompt = Prompt(system="name the intent", user_template="{text}")

    def keys(settings: CallSettings | None) -> list[str]:
        return answer_keys(
            prompt,
            ["record 0"],
            backend="groq",
            model="m",
            base_url="https://api.groq.com/openai/v1",
            settings=settings,
            default_cap=512,
        )

    assert keys(CallSettings(max_tokens=_SIZED)) != keys(CallSettings(max_tokens=512))
    assert keys(CallSettings(max_tokens=512)) == keys(None)


# ─── A run ───────────────────────────────────────────────────────────────


def _free_text_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], **kwargs: Any
) -> tuple[Any, dict[str, Any]]:
    return _prompt_run(
        tmp_path,
        monkeypatch,
        [*_QWEN, *extra],
        env=_GROQ_KEY,
        task="name the intent",
        rows=300,
        label=_intent,
        **kwargs,
    )


def test_a_free_text_run_sends_says_and_records_its_sized_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _ProbeClient("intent_number_7", usage=(120, 20))
    result, built = _free_text_run(
        tmp_path, monkeypatch, ["--loop-holdout", "2"], probe_client=client
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    line = (
        f"free-text answers capped at {_SIZED} tokens, sized from the longest training answer "
        "(16 characters)"
    )
    assert said.count(line) == 1
    assert f"qwen/qwen3.8-27b: thinking left to the model, up to {_SIZED} tokens" in said
    assert [r["max_tokens"] for r in client.requests] == [_SIZED]
    assert f"probe: 1 call on a training record, 20 tokens out of {_SIZED}" in said
    assert f"one answer: about 20 tokens (the probe's reply), at most {_SIZED}" in said
    asked = CallSettings(max_tokens=_SIZED)
    assert built["settings"] == asked
    assert json.loads(built["loop"]["target"].meta_json())["target_settings"] == asked.as_dict()
    assert _prompts_yaml(tmp_path)["call"] == asked.as_dict()
    assert _row(tmp_path, built["run"])["max_tokens"] == _SIZED


def test_the_session_finds_the_probes_answer_at_the_sized_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel reads the cap from meta.json and files its answers under the key the
    probe filed its own under, so asking the probe's record there costs nothing."""
    from iterate.core import codegen
    from iterate.core.prompt_runtime import TUNING_RUN_ENV
    from iterate.schemas.experiment import Candidate
    from tests.unit.prompt_fixtures import keep_import_hooks

    client = _ProbeClient("intent_number_7")
    handed: dict[str, bytes] = {}

    def keep_inputs(target: Any) -> None:
        job = target.build_code_job(
            Candidate(description="x", changes={"code": "pass"}, rationale="r")
        )
        handed.update(job.inputs)

    result, _ = _free_text_run(
        tmp_path, monkeypatch, [], probe_client=client, on_target=keep_inputs
    )
    assert result.exit_code == 0, result.output
    assert [r["max_tokens"] for r in client.requests] == [_SIZED]

    folder = tmp_path / "kernel"
    folder.mkdir()
    for name, blob in handed.items():
        (folder / name).write_bytes(blob)
    monkeypatch.chdir(folder)
    monkeypatch.delenv(TUNING_RUN_ENV, raising=False)
    keep_import_hooks(monkeypatch)
    ns: dict[str, Any] = {}
    exec(codegen.prompt_session_preamble(), ns)
    stats = AskStats()
    first = ns["SAMPLE"].head(1).to_dict(orient="records")

    assert ns["_ask"](ns["BASE"], first, stats=stats) == ["intent_number_7"]
    assert (stats.cached, stats.calls, len(client.requests)) == (1, 0, 1)


class _Wordy(_ProbeClient):
    """A model whose reply takes ``needed`` tokens, and all of a smaller cap."""

    def __init__(self, needed: int, **kw: Any) -> None:
        super().__init__(**kw)
        self.needed = needed

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        self.usage = (120, min(self.needed, kwargs["max_tokens"]))
        return super().chat(messages, tools=tools, **kwargs)


def test_a_probe_cut_at_the_sized_cap_is_asked_again_and_the_run_goes_on_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _Wordy(100, value="intent_number_7")
    result, built = _free_text_run(tmp_path, monkeypatch, [], probe_client=client)
    assert result.exit_code == 0, result.output
    assert [r["max_tokens"] for r in client.requests] == [_SIZED, 512]
    said = _said(result)
    assert (
        f"probe: it wrote all {_SIZED} tokens a free-text answer is allowed, so it is asked "
        "again with room for 512"
    ) in said
    assert "probe: 2 calls on a training record, 100 tokens out of 512" in said
    assert built["settings"] == CallSettings(max_tokens=512)
    assert _prompts_yaml(tmp_path)["call"]["max_tokens"] == 512


def test_a_free_text_run_with_target_max_tokens_sends_it_and_no_cap_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _ProbeClient("intent_number_7")
    result, built = _free_text_run(
        tmp_path, monkeypatch, ["--target-max-tokens", "300"], probe_client=client
    )
    assert result.exit_code == 0, result.output
    assert [r["max_tokens"] for r in client.requests] == [300]
    assert built["settings"] == CallSettings(max_tokens=300)
    assert "free-text answers" not in _said(result)


def test_a_label_run_says_no_cap_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, built = _prompt_run(tmp_path, monkeypatch, _QWEN, env=_GROQ_KEY)
    assert result.exit_code == 0, result.output
    assert built["settings"] == CallSettings(max_tokens=64)
    assert "free-text answers" not in _said(result)


def test_a_screen_asks_a_probe_cut_at_the_sized_cap_again_with_512(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iterate.llm import factory
    from tests.unit import screen_fixtures as fx
    from tests.unit.test_cli_screen import _Models

    fx.serve_pages(monkeypatch)
    fx.serve_lists(monkeypatch)
    gemma = _Wordy(100, value="intent_number_7", model="gemma4:12b")
    qwen = _ProbeClient("intent_number_8", usage=(120, 20), model="qwen3:14b")
    monkeypatch.setattr(
        factory, "build_target_client", _Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen})
    )
    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama"],
        task="name the intent",
        rows=300,
        label=_intent,
    )
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert (
        f"probe of ollama gemma4:12b: it wrote all {_SIZED} tokens an answer is allowed, so it "
        "is asked again with room for 512"
    ) in said
    assert [r["max_tokens"] for r in gemma.requests[:2]] == [_SIZED, 512]
    assert f"probe of ollama qwen3:14b: 1 call on a training record, 20 tokens out of {_SIZED}" in (
        said
    )
