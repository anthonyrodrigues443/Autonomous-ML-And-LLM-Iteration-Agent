"""A free-text answer's cap, sized from the training answers: twice the longest at one
token a byte, and room for the answer tool's call, between 64 and 512. The room to think
is kept where the model thinks or calls the tool itself, --target-max-tokens wins, and
label and number runs ask as they did."""

from __future__ import annotations

import json
import re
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
    _claude_says,
    _claude_sdk,
    _forced_tool_400,
    _ProbeClient,
    _prompt_run,
    _prompts_yaml,
    _row,
    _said,
)
from tests.unit.test_cli_screen_choice import _Reader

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


def test_a_holdout_answer_longer_than_every_training_answer_leaves_the_cap_alone() -> None:
    """Sized from the holdout, the cap every call carries would hand the model the
    length of the answer key's longest answer."""
    import pandas as pd

    from iterate.adapters.data.tabular import dataset_from_frames
    from iterate.targets.prompt import free_text_cap, label_set

    answers = [f"intent_{i % _MANY}" for i in range(120)]
    train = pd.DataFrame({"text": [f"t{i}" for i in range(120)], "label": answers})
    holdout = pd.DataFrame(
        {"text": ["h0", "h1", "h2"], "label": ["intent_1", "intent_2", "z" * 300]}
    )
    dataset = dataset_from_frames(train, holdout, "label", task="classification")

    assert label_set(dataset, warn=False) is None
    cap = free_text_cap(dataset)
    assert cap == cap_from_answers(answers)
    assert (cap.tokens, cap.longest_chars, cap.longest_bytes) == (64, 9, 11)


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


@pytest.mark.parametrize("label", [_intent, _toxic], ids=["free text", "labels"])
def test_the_room_after_a_cut_is_never_past_what_the_model_writes(
    tmp_path: Path, label: Any
) -> None:
    import dataclasses

    writes_300 = _asking(tmp_path, label=label, rules=ModelRules(max_output=300))
    assert writes_300.settings.max_tokens < 300
    assert cli_module._room_after_cut(writes_300) == 300
    at_its_most = dataclasses.replace(
        writes_300, settings=dataclasses.replace(writes_300.settings, max_tokens=300)
    )
    assert cli_module._room_after_cut(at_its_most) is None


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


def _worst_tokens(answer: str) -> int:
    """The most tokens ``answer`` can take on a tokenizer whose every token holds a byte:
    its bytes as JSON writes it with every character outside ASCII escaped, the longer
    way a model may write such a character. Counted here, apart from `answer_bytes`."""
    return len(json.dumps(answer, ensure_ascii=True))


class _Bytewise:
    """A model that answers each record with the answer it is given for it, through the
    answer tool, in `_worst_tokens` of the answer beside 32 tokens for the call around
    it. A reply the cap cuts comes back with no tool call, as a provider sends one."""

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
        needed = 32 + _worst_tokens(answer)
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
    # Two holdout answers, each 2 tokens short of twice the longest training answer at its
    # worst count: one in ASCII, and one in Chinese, whose escaped characters count 6 each.
    longest = max(_worst_tokens(answer) for answer in training)
    assert longest == 68
    wide = 2 * longest - 4
    beyond = ["y" * wide, "退" * (wide // 6)]
    assert [_worst_tokens(answer) for answer in beyond] == [2 * longest - 2] * 2
    expected = [*training, *beyond]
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
    needed = 32 + _worst_tokens(beyond[-1])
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


@pytest.mark.parametrize(
    ("labels", "calls", "cut"),
    [(None, [94], 1), (["toxic", "clean"], [94, 94, 94], 0)],
    ids=["free text", "labels"],
)
def test_a_free_text_answer_cut_at_a_forced_tool_is_not_asked_again(
    labels: list[str] | None, calls: list[int], cut: int
) -> None:
    """The same cap cuts a free-text answer again, so it is billed once and named as cut,
    with its remedy; a label cut at a forced tool is asked again, as on Day 7."""
    client = _Bytewise({"record 0": "x" * 100})
    stats = AskStats()

    answers = ask(
        Prompt(system="name the intent", user_template="{text}"),
        [{"text": "record 0"}],
        client_factory=lambda: client,
        columns=["text"],
        labels=labels,
        settings=CallSettings(max_tokens=94),
        stats=stats,
    )

    assert answers == [UNPARSEABLE]
    assert (client.caps, stats.cut) == (calls, cut)
    if cut:
        assert stats.summary().endswith("1 cut at the answer cap (raise --target-max-tokens)")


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
    """A model whose reply takes ``needed`` tokens: under a smaller cap it writes all of
    the cap and is cut, with no tool call, as a provider sends a cut reply."""

    def __init__(self, needed: int, **kw: Any) -> None:
        super().__init__(**kw, usage=(120, needed))
        self.needed = needed

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        cap = kwargs["max_tokens"]
        if self.needed <= cap:
            return super().chat(messages, tools=tools, **kwargs)
        self.requests.append({**kwargs, "user": messages[-1].content})
        return ChatResponse(
            model=self.model,
            usage=Usage(prompt_tokens=120, completion_tokens=cap),
            finish_reason="length",
        )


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


class _Knows(_ProbeClient):
    """Reads the comment it is asked and answers its intent, or the next one when not
    ``right``, in ``needed`` tokens or all of a smaller cap."""

    def __init__(self, model: str, needed: int, *, right: bool) -> None:
        super().__init__(model=model)
        self.needed, self.right = needed, right

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        user = messages[-1].content
        self.requests.append({**kwargs, "user": user})
        found = re.search(r"comment (\d+)", user)
        assert found is not None
        i = int(found.group(1))
        value = _intent(i if self.right else i + 1)
        out = min(self.needed, kwargs["max_tokens"])
        return ChatResponse(
            model=self.model,
            tool_calls=[ToolCall(id="1", name="answer", arguments={"value": value})],
            usage=Usage(prompt_tokens=120, completion_tokens=out),
        )


@pytest.mark.parametrize(
    ("needed", "line"),
    [
        (
            100,
            f"free-text answers allowed 512 tokens: the probe needed more than the {_SIZED} "
            "sized from the longest training answer (16 characters)",
        ),
        (
            20,
            f"free-text answers capped at {_SIZED} tokens, sized from the longest training "
            "answer (16 characters)",
        ),
    ],
    ids=["asked again", "as sized"],
)
def test_a_screen_says_the_chosen_models_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, needed: int, line: str
) -> None:
    from tests.unit.test_cli_screen import _Models
    from tests.unit.test_cli_screen_choice import _run

    gemma = _Knows("gemma4:12b", needed, right=True)
    qwen = _Knows("qwen3:14b", 20, right=False)
    result, _, text = _run(
        tmp_path,
        monkeypatch,
        ["--providers", "ollama", "--target-model", "gemma4:12b,qwen3:14b"],
        models=_Models(**{"gemma4:12b": gemma, "qwen3:14b": qwen}),
        rows=300,
        task="name the intent",
        label=_intent,
    )
    assert result.exit_code == 0, result.output
    assert "chosen: ollama gemma4:12b" in text
    assert text.count(line) == 1


# ─── A probe the cap cut, asked again ─────────────────────────────────────


class _Cut(_Reader):
    """A model that reads each comment, as `_Reader` does, in ``needed`` tokens: under a
    smaller cap it writes all of the cap and is cut, with no tool call, as a provider
    sends a cut reply."""

    def __init__(self, model: str, needed: int) -> None:
        super().__init__(model)
        self.needed, self.usage = needed, (120, needed)

    def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
        cap = int(kwargs["max_tokens"])
        if self.needed <= cap:
            return super().chat(messages, tools=tools, **kwargs)
        with self._lock:
            self.calls += 1
            self.requests.append({**kwargs, "user": messages[-1].content})
        return ChatResponse(
            model=self.model,
            usage=Usage(prompt_tokens=120, completion_tokens=cap),
            finish_reason="max_tokens",
        )


_SONNET = ["--target-backend", "anthropic", "--target-model", "claude-sonnet-5-5"]
_ANTHROPIC_PAIR = [
    *["--providers", "anthropic"],
    *["--target-model", "claude-haiku-5-5,claude-sonnet-5-5"],
]
# What a model left to call the answer tool itself gets for free text sized at 68.
_SIZED_ROOM = 2048 - 512 + _SIZED


@pytest.mark.parametrize("path", ["pinned", "screen"])
def test_a_model_cut_at_its_sized_room_to_think_is_asked_again_with_2048(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Sonnet thinks between tool calls, so it is asked with tool_choice auto: its probe,
    cut at the room free text gets once sized, is asked again with the 2,048 it had
    before, and the run goes on."""
    from tests.unit.test_cli_settings_search import _CLAUDE, _PerSetting, _searched

    sonnet = _Cut("claude-sonnet-5-5", 1700)
    models = _PerSetting(**{"claude-sonnet-5-5/between tool calls": sonnet})
    extra = [*(_SONNET if path == "pinned" else _ANTHROPIC_PAIR), "--tuning-budget", "50"]
    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        extra,
        models,
        rows=300,
        real_probe=True,
        env=_CLAUDE,
        task="name the intent",
        label=_intent,
    )
    assert result.exit_code == 0, result.output
    assert [r["max_tokens"] for r in sonnet.requests[:2]] == [_SIZED_ROOM, 2048]
    who = "probe" if path == "pinned" else "probe of anthropic claude-sonnet-5-5"
    allowed = "a free-text answer is" if path == "pinned" else "an answer is"
    assert (
        f"{who}: it wrote all {_SIZED_ROOM:,} tokens {allowed} allowed, so it is asked again "
        "with room for 2,048"
    ) in text


def test_a_probe_cut_after_a_refused_forced_tool_is_asked_again_with_tool_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The forced tool Claude refused is not sent again: the probe is asked again at the
    tool auto room it was cut at, widened, and the line names that room."""
    from types import SimpleNamespace

    def answer(params: dict[str, Any]) -> Any:
        if params["tool_choice"]["type"] == "tool":
            raise _forced_tool_400()
        if params["max_tokens"] < 2048:
            return SimpleNamespace(
                content=[],
                stop_reason="max_tokens",
                model="claude-opus-4-8",
                usage=SimpleNamespace(input_tokens=900, output_tokens=params["max_tokens"]),
            )
        return _claude_says("intent_number_7")

    sent = _claude_sdk(monkeypatch, answer)
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "anthropic", "--target-model", "claude-opus-4-8"],
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
        task="name the intent",
        rows=300,
        label=_intent,
    )
    assert result.exit_code == 0, result.output
    shapes = [(p["tool_choice"]["type"], p["max_tokens"]) for p in sent]
    assert shapes[:3] == [("tool", _SIZED), ("auto", _SIZED_ROOM), ("auto", 2048)]
    assert ("tool", 512) not in shapes
    said = _said(result)
    assert said.count("does not take a forced answer tool") == 1
    assert (
        f"probe: it wrote all {_SIZED_ROOM:,} tokens a free-text answer is allowed, so it is "
        "asked again with room for 2,048"
    ) in said
    assert built["settings"].tool == "auto"
    assert built["settings"].max_tokens == 2048


def test_a_probe_cut_after_a_refused_temperature_is_asked_again_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that refuses a temperature of 0 with a free 400, then is cut at the sized
    cap: asked again with the room from before, at its own temperature."""
    import httpx

    openai = pytest.importorskip("openai")
    error = {
        "message": "Unsupported value: 'temperature' does not support 0 with this model. Only "
        "the default (1) value is supported.",
        "type": "invalid_request_error",
        "param": "temperature",
        "code": "unsupported_value",
    }
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    class _NoTemperature(_ProbeClient):
        def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
            if kwargs.get("temperature") is not None:
                self.requests.append({**kwargs, "user": messages[-1].content})
                raise openai.BadRequestError(
                    f"Error code: 400 - {{'error': {error}}}",
                    response=httpx.Response(400, request=request),
                    body=error,
                )
            cap = kwargs["max_tokens"]
            if cap < 100:
                self.requests.append({**kwargs, "user": messages[-1].content})
                return ChatResponse(
                    model=self.model,
                    usage=Usage(prompt_tokens=120, completion_tokens=cap),
                    finish_reason="length",
                )
            return super().chat(messages, tools=tools, **kwargs)

    client = _NoTemperature("intent_number_7", usage=(120, 100))
    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6-luna"],
        env={"OPENAI_API_KEY": "sk-test"},
        task="name the intent",
        rows=300,
        label=_intent,
        probe_client=client,
    )
    assert result.exit_code == 0, result.output
    sent = [(r.get("temperature"), r["max_tokens"]) for r in client.requests]
    assert (0.0, 512) not in sent
    said = _said(result)
    assert said.count("does not take a temperature") == 1
    assert sent == [(0.0, _SIZED), (None, _SIZED), (None, 512)]
    assert built["settings"].temperature is None
    assert built["settings"].max_tokens == 512


def test_a_screen_probe_cut_after_a_refused_forced_tool_is_asked_again_with_tool_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_cli_settings_search import _CLAUDE, _searched

    sent: list[tuple[str, int]] = []

    class _Haiku(_Reader):
        """Refuses a forced tool; with tool auto, writes all of a cap under 2,048."""

        def __init__(self, tool: str) -> None:
            super().__init__("claude-haiku-5-5")
            self.tool = tool

        def chat(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Any:
            sent.append((self.tool, kwargs["max_tokens"]))
            if self.tool == "forced":
                raise _forced_tool_400()
            if kwargs["max_tokens"] < 2048:
                return ChatResponse(
                    model=self.model,
                    usage=Usage(prompt_tokens=120, completion_tokens=kwargs["max_tokens"]),
                    finish_reason="max_tokens",
                )
            return super().chat(messages, tools=tools, **kwargs)

    sonnet = _Reader("claude-sonnet-5-5")

    def build(backend: str, *, model: str, api_key: str | None, **kw: Any) -> Any:
        settings = kw.get("settings")
        if model == "claude-haiku-5-5":
            return _Haiku(settings.tool if settings is not None else "forced")
        return sonnet

    result, _, text = _searched(
        tmp_path,
        monkeypatch,
        [*_ANTHROPIC_PAIR, "--tuning-budget", "50"],
        build,  # type: ignore[arg-type]
        rows=300,
        real_probe=True,
        env=_CLAUDE,
        task="name the intent",
        label=_intent,
    )
    assert result.exit_code == 0, result.output
    assert sent[:3] == [("forced", _SIZED), ("auto", _SIZED_ROOM), ("auto", 2048)]
    assert ("forced", 512) not in sent
    assert (
        f"probe of anthropic claude-haiku-5-5: it wrote all {_SIZED_ROOM:,} tokens an answer "
        "is allowed, so it is asked again with room for 2,048"
    ) in text


@pytest.mark.parametrize(
    ("needed", "rooms"),
    [(100, [2048, 4096, 8192]), (33, [_SIZED_ROOM, 4096 - 512 + _SIZED, 8192 - 512 + _SIZED])],
    ids=["cut", "not cut"],
)
@pytest.mark.parametrize("path", ["pinned", "screen"])
def test_the_settings_search_gives_the_same_rooms_on_both_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, needed: int, rooms: list[int]
) -> None:
    """Haiku is asked with thinking off and a forced tool: a probe cut at the sized cap
    goes on with the rooms from before the saving at every level, the one its thinking
    entrant is screened at among them; one that is not cut keeps the sized rooms."""
    from tests.unit.test_cli_settings_search import _CLAUDE, _HAIKU, _PerSetting, _searched

    haiku = _Cut("claude-haiku-5-5", needed)
    models = _PerSetting(**{"claude-haiku-5-5/thinking off": haiku})
    extra = [*(_HAIKU if path == "pinned" else _ANTHROPIC_PAIR), "--tuning-budget", "50"]
    result, _, _ = _searched(
        tmp_path,
        monkeypatch,
        extra,
        models,
        rows=300,
        real_probe=True,
        env=_CLAUDE,
        task="name the intent",
        label=_intent,
    )
    assert result.exit_code == 0, result.output
    asked = {
        level: sorted({int(r["max_tokens"]) for r in models.clients[key].requests})
        for level in ("low", "medium", "high")
        if (key := f"claude-haiku-5-5/effort {level}") in models.clients
    }
    assert asked == {"low": rooms[:1], "medium": rooms[1:2], "high": rooms[2:]}
    assert (512 in [r["max_tokens"] for r in haiku.requests]) == (needed > _SIZED)
