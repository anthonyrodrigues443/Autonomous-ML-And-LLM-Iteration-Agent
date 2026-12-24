"""CLI wiring for a prompt run: reading the user's prompt, and refusing bad metrics."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import typer

from iterate.adapters.data.tabular import load_csv
from iterate.cli import _build_prompt_target, _read_starting_prompt
from iterate.schemas.llm import ChatResponse, ToolCall

if TYPE_CHECKING:
    from pathlib import Path

    from iterate.schemas.llm import Message

pytestmark = pytest.mark.unit


@pytest.fixture
def eval_csv(tmp_path: Path) -> Path:
    lines = ["text,label"] + [
        f"comment {i},{'toxic' if i % 3 == 0 else 'clean'}" for i in range(30)
    ]
    path = tmp_path / "eval.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _target(eval_csv: Path, metric: str = "f1", **kwargs: object) -> object:
    defaults: dict[str, object] = {
        "metric": metric,
        "average": None,
        "task": "say whether the comment is toxic",
        "prompt_file": None,
        "backend": "ollama",
        "model": "gemma4:12b",
        "base_url": None,
        "cache_path": eval_csv.parent / "answers.db",
        "run": None,
    }
    return _build_prompt_target(load_csv(eval_csv, target="label"), **{**defaults, **kwargs})


def test_a_plain_text_prompt_becomes_the_system_message(tmp_path: Path) -> None:
    """What someone pasting the prompt they already run actually means."""
    path = tmp_path / "prod.txt"
    path.write_text("You are a strict content moderator.", encoding="utf-8")

    prompt = _read_starting_prompt(path)

    assert prompt.system == "You are a strict content moderator."
    assert prompt.user_template == "{input}"


def test_a_yaml_prompt_keeps_both_halves(tmp_path: Path) -> None:
    path = tmp_path / "prod.yaml"
    path.write_text(
        "system: You are a moderator.\nuser_template: 'Comment: {text}'\n", encoding="utf-8"
    )

    prompt = _read_starting_prompt(path)

    assert prompt.system == "You are a moderator."
    assert prompt.user_template == "Comment: {text}"


def test_yaml_without_a_system_key_is_read_as_text(tmp_path: Path) -> None:
    """Rather than silently producing an empty prompt that scores like a broken run."""
    path = tmp_path / "prod.yaml"
    path.write_text("just some instructions, no keys\n", encoding="utf-8")

    assert "just some instructions" in _read_starting_prompt(path).system


def test_an_empty_prompt_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "prod.txt"
    path.write_text("   \n", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="empty"):
        _read_starting_prompt(path)


def test_malformed_yaml_is_rejected_with_the_filename(tmp_path: Path) -> None:
    path = tmp_path / "prod.yaml"
    path.write_text("system: [unclosed\n", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="not valid yaml"):
        _read_starting_prompt(path)


def _prompts_yaml(folder: Path, baseline: float | None, *scores: float) -> Path:
    """What a run left behind: its baseline's prompt, then one for each score."""
    from iterate.core import codegen
    from iterate.core.prompting import Prompt
    from iterate.deliver import prompt_record
    from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics

    history = [
        Experiment(
            candidate=Candidate(description=f"try {n}", changes={"code": "..."}, rationale="r"),
            target="prompt",
            hypothesis="h",
            status="completed",
            iteration=n,
            result=ExperimentResult(
                experiment_id=str(n),
                metrics=Metrics(
                    values={"f1 of toxic": score}, primary="f1 of toxic", direction="maximize"
                ),
                artifacts={
                    codegen.PROMPT_JSON: json.dumps(
                        {"system": f"Prompt {n}.", "user_template": "Comment: {text}"}
                    )
                },
            ),
        )
        for n, score in enumerate(scores, start=1)
    ]
    return prompt_record.write(
        folder,
        task="say whether the comment is toxic",
        metric="f1 of toxic",
        direction="maximize",
        model_under_test="gemma4:12b",
        baseline_prompt=Prompt("Prompt 0.", "{input}"),
        baseline_score=baseline,
        history=history,
    )


def test_a_prompts_yaml_given_back_starts_from_its_best_version(
    eval_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Read as text, the file puts every prompt and every score of the run before in front
    of the model under test."""
    asked: list[list[tuple[str, str]]] = []

    class _UnderTest:
        model = "gemma4:12b"

        def chat(self, messages: list[Message], **_: object) -> ChatResponse:
            asked.append([(message.role, str(message.content)) for message in messages])
            answer = ToolCall(id="1", name="answer", arguments={"value": "clean"})
            return ChatResponse(model=self.model, tool_calls=[answer])

    monkeypatch.setattr("iterate.llm.factory.build_client", lambda *_, **__: _UnderTest())
    path = _prompts_yaml(tmp_path / "earlier", 0.5, 0.6, 0.9, 0.7)

    target = _target(eval_csv, prompt_file=path)
    target.baseline()

    held_out = load_csv(eval_csv, target="label").test_features["text"]
    assert len(held_out) == 6
    assert sorted(asked) == sorted(
        [("system", "Prompt 2."), ("user", f"Comment: {text}")] for text in held_out
    )
    said = " ".join(capsys.readouterr().out.split())
    assert "starting from v2, the version prompts.yaml marks best" in said


def test_a_prompts_yaml_with_no_best_version_is_refused_unless_it_holds_a_prompt(
    tmp_path: Path,
) -> None:
    path = _prompts_yaml(tmp_path, None)

    with pytest.raises(typer.BadParameter) as refused:
        _read_starting_prompt(path)
    assert str(refused.value.message) == (
        f"{path} marks no version best; write `best: true` in the one to start from, in place of "
        "any `best: false`"
    )

    path.write_text("system: You are a moderator.\n" + path.read_text(encoding="utf-8"))
    assert _read_starting_prompt(path).system == "You are a moderator."


_BEST = "version: v2\n  best: true\n  system: Judge it.\n  user_template: 'Comment: {text}'\n"


@pytest.mark.parametrize(
    ("text", "said"),
    [
        # One version left, without its dash.
        (f"best_score_on_full_holdout: 0.81\nversions:\n  {_BEST}", "v2, "),
        # Without the lines over the versions.
        (f"- {_BEST}- version: v1\n  best: false\n  system: Another.\n", "v2, "),
        (f"versions:\n- {_BEST}".replace("version: v2\n  ", ""), ""),
    ],
    ids=["no dash", "a bare list", "no name"],
)
def test_a_cut_down_prompts_yaml_starts_from_the_version_marked_best(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, said: str
) -> None:
    path = tmp_path / "kept.yaml"
    path.write_text(text, encoding="utf-8")

    prompt = _read_starting_prompt(path)

    assert (prompt.system, prompt.user_template) == ("Judge it.", "Comment: {text}")
    line = " ".join(capsys.readouterr().out.split())
    assert line == f"starting from {said}the version kept.yaml marks best"


def test_a_best_version_with_no_system_text_starts_from_its_template(tmp_path: Path) -> None:
    """A session may submit such a prompt, so the file is the run's own, unedited."""
    path = tmp_path / "prompts.yaml"
    path.write_text("versions:\n- {version: v1, best: true, system: '', user_template: 'Is {x}?'}")

    prompt = _read_starting_prompt(path)

    assert (prompt.system, prompt.user_template) == ("", "Is {x}?")


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (
            "model_under_test: m\nbest_score_on_full_holdout: 0.81\n",
            "{} marks no version best; pass one prompt instead",
        ),
        (
            "versions:\n- version: v1\n  system: Judge it.\n",
            "{} marks no version best; write `best: true` in the one to start from, in place of any `best: false`",
        ),
        (
            "- version: v1\n  score: 0.61\n  system: Judge it.\n",
            "{} marks no version best; write `best: true` in the one to start from, in place of any `best: false`",
        ),
        (
            "- score: 0.61\n  system: Judge it.\n",
            "{} marks no version best; write `best: true` in the one to start from, in place of any `best: false`",
        ),
        (
            "versions:\n- {version: v1, best: true}",
            "the version {} marks best holds no prompt; pass one prompt instead",
        ),
    ],
    ids=["no versions", "none marked", "one copied out", "one without its name", "no prompt in it"],
)
def test_a_prompts_yaml_with_nothing_to_start_from_is_never_sent_as_text(
    tmp_path: Path, text: str, why: str
) -> None:
    path = tmp_path / "prompts.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(typer.BadParameter) as refused:
        _read_starting_prompt(path)
    assert str(refused.value.message) == why.format(path)


@pytest.mark.parametrize(
    "text",
    [
        "- You are a careful labeller.\n- Answer with one word.",
        "- role: system\n  content: You are a careful labeller.",
        "versions: tweets from 2020 on\nanswer: ironic or not ironic",
        "- question: Which is a mammal?\n  options: A crow, B bat\n  best: B",
        "- system: billing\n  version: 2024.1\n  rule: a refund takes five days",
    ],
    ids=[
        *["a list of lines", "a list of messages", "a line named versions"],
        *["worked examples", "rules about a system"],
    ],
)
def test_a_prompt_that_only_looks_like_yaml_is_read_as_text(tmp_path: Path, text: str) -> None:
    path = tmp_path / "mine.yaml"
    path.write_text(text, encoding="utf-8")
    assert _read_starting_prompt(path).system == text


_COPIED = "version: v1\n  score: 0.6545\n  changed: Say it.\n  system: |-\n    Judge it.\n"


@pytest.mark.parametrize("name", ["mine.txt", "mine.md", "mine"])
@pytest.mark.parametrize(
    "text",
    [
        f"- {_COPIED}",
        # Copied from after the dash, which no longer reads as yaml.
        _COPIED,
        _COPIED.replace("\n  ", "\n"),
        f"- {_COPIED}".replace("version: v1\n  ", ""),
        f"best_score_on_full_holdout: 0.7\nversions:\n- {_COPIED}  best: true\n",
        f"Mine:\n```yaml\n- {_COPIED}```\n",
    ],
    ids=["whole", "without its dash", "moved left", "without its name", "all of it", "in a fence"],
)
def test_a_version_copied_into_a_text_file_never_shows_the_model_its_score(
    tmp_path: Path, name: str, text: str
) -> None:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")

    with pytest.raises(typer.BadParameter) as refused:
        _read_starting_prompt(path)
    assert str(refused.value.message) == (
        f"{path} holds an earlier run's scores, and the model must not read them; pass that "
        "run's prompts.yaml, or the prompt's own text without the lines around it"
    )


@pytest.mark.parametrize(
    "text",
    [
        "system: Judge it.\nanswer: yes or no",
        "Give each essay a score: 0.5 is a pass.\nsystem: the grading system",
        "version: v2\nAnswer like this:\nscore: 1 to 5",
        "Say how sure you are, like this:\nscore: 0.8",
        "Say {yes or: no",
        "Due 2024-13-45",
    ],
    ids=[
        *["a system line", "a score in a line", "a version line", "a score line"],
        *["no yaml", "no date"],
    ],
)
def test_a_prompt_in_a_text_file_is_sent_as_it_is(tmp_path: Path, text: str) -> None:
    path = tmp_path / "mine.txt"
    path.write_text(text, encoding="utf-8")
    assert _read_starting_prompt(path).system == text


def test_a_probability_metric_is_refused_before_the_run_starts(eval_csv: Path) -> None:
    """A text model returns a label, not a calibrated probability, so this run could
    never score. Same spirit as validating a metric against the target column."""
    with pytest.raises(typer.BadParameter, match="probabilities"):
        _target(eval_csv, metric="roc_auc")


def test_a_label_metric_builds_the_target(eval_csv: Path) -> None:
    target = _target(eval_csv, metric="f1")

    assert target.model_under_test == "gemma4:12b"
    assert target.labels == ["clean", "toxic"]
    assert "say whether the comment is toxic" in target.baseline_prompt.system


def test_the_users_prompt_becomes_the_baseline(eval_csv: Path, tmp_path: Path) -> None:
    path = tmp_path / "prod.txt"
    path.write_text("my production prompt", encoding="utf-8")

    target = _target(eval_csv, prompt_file=path)

    assert target.baseline_prompt.system == "my production prompt"


def test_a_free_text_answer_column_is_refused_before_the_run(tmp_path: Path) -> None:
    """Exact-string matching rates three genuinely correct summaries at 0.0000. A
    confident meaningless zero is worse than an error, because it looks like an
    answer."""
    lines = ["text,summary"] + [f"input {i},a distinct summary of item {i}" for i in range(60)]
    path = tmp_path / "summaries.csv"
    path.write_text("\n".join(lines), encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="free text"):
        _build_prompt_target(
            load_csv(path, target="summary", stratify=False),
            metric="f1",
            average=None,
            task="summarise the input",
            prompt_file=None,
            backend="ollama",
            model="gemma4:12b",
            base_url=None,
            cache_path=tmp_path / "answers.db",
            run=None,
        )


def test_free_text_can_be_forced_with_eyes_open(tmp_path: Path) -> None:
    lines = ["text,summary"] + [f"input {i},a distinct summary of item {i}" for i in range(60)]
    path = tmp_path / "summaries.csv"
    path.write_text("\n".join(lines), encoding="utf-8")

    target = _build_prompt_target(
        load_csv(path, target="summary", stratify=False),
        metric="f1",
        average=None,
        task="summarise the input",
        prompt_file=None,
        backend="ollama",
        model="gemma4:12b",
        base_url=None,
        cache_path=tmp_path / "answers.db",
        allow_free_text=True,
        run=None,
    )

    assert target.labels is None  # no enum to constrain with


def test_the_settings_the_run_resolved_reach_the_target(eval_csv: Path) -> None:
    from iterate.core.call_settings import CallSettings

    asked = CallSettings(max_tokens=128)
    target = _target(eval_csv, settings=asked)

    assert target.settings == asked
    assert _target(eval_csv).settings is None


def test_a_metric_the_researcher_has_not_picked_yet_is_checked_later(eval_csv: Path) -> None:
    """Before the Researcher runs there is no metric to refuse; the free-text check still
    runs."""
    from iterate.cli import _refuse_prompt_answers

    _refuse_prompt_answers(load_csv(eval_csv, target="label"), metric=None, allow_free_text=False)
    with pytest.raises(typer.BadParameter, match="probabilities"):
        _refuse_prompt_answers(
            load_csv(eval_csv, target="label"), metric="roc_auc", allow_free_text=False
        )


@pytest.mark.parametrize("prompt", [True, False])
def test_the_researcher_is_offered_no_probability_metric_on_a_prompt_run(
    eval_csv: Path, monkeypatch: pytest.MonkeyPatch, prompt: bool
) -> None:
    """Its pick is known only after the probe is paid for, so on a prompt run it cannot
    pick a metric the run would then refuse. A table run keeps every metric."""
    from types import SimpleNamespace

    from iterate.cli import _resolve_setup
    from iterate.core.researcher import Setup
    from iterate.core.scoring import PROBA_METRICS

    offered: list[list[str]] = []

    class _Researcher:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def research(self, *, allowed_metrics: list[str], **kwargs: object) -> object:
            offered.append(allowed_metrics)
            return SimpleNamespace(setup=Setup(metric="roc_auc"))

    monkeypatch.setattr("iterate.core.researcher.Researcher", _Researcher)

    resolved = _resolve_setup(
        dataset=load_csv(eval_csv, target="label"),
        explicit=None,
        data_summary="",
        client=None,
        enabled=True,
        prompt=prompt,
    )

    assert bool(set(offered[0]) & PROBA_METRICS) is not prompt
    assert resolved.metric == ("f1 of toxic" if prompt else "roc_auc")
