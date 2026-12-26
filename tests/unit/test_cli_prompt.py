"""CLI wiring for a prompt run: reading the user's prompt, and refusing bad metrics."""

from __future__ import annotations

import itertools
import json
import re
import textwrap
import time
from typing import TYPE_CHECKING, Any

import pytest
import typer

from iterate.adapters.data.tabular import load_csv
from iterate.cli import _build_prompt_target, _read_starting_prompt
from iterate.schemas.llm import ChatResponse, ToolCall
from tests.unit import test_leaderboard as scored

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


@pytest.mark.parametrize("text", ["system: [unclosed\n", "Reply: one word: yes or no", "due: 2024-13-45"])
def test_malformed_yaml_is_rejected_with_the_filename(tmp_path: Path, text: str) -> None:
    path = tmp_path / "prod.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(typer.BadParameter) as refused:
        _read_starting_prompt(path)
    said = str(refused.value.message)
    assert said.startswith(f"{path} is not valid yaml: ")
    assert said.endswith(f"\n{_OWN.strip()}")


def _prompts_yaml(folder: Path, baseline: float | None, *scores: float, **more: Any) -> Path:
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
        **more,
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
    assert str(refused.value.message) == _NONE_MARKED.format(path)

    path.write_text("system: You are a moderator.\n" + path.read_text(encoding="utf-8"))
    assert _read_starting_prompt(path).system == "You are a moderator."


_OWN = " If the file is a prompt of your own, put it in a .yaml file, indented under `system: |`"
_NONE_MARKED = (
    "{} marks no version best; write `best: true` in the one to start from, in place of any "
    f"`best: false`.{_OWN}"
)
_HOLDS = (
    "{} holds {}, and the model must not read that run's scores; pass the run's prompts.yaml "
    f"itself, under a name that ends in .yaml, or only the prompt's own text.{_OWN}"
)
_TOP = "the top of an earlier run's prompts.yaml"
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


def test_a_line_you_added_to_a_version_does_not_hide_it(tmp_path: Path) -> None:
    mine = "- {version: v1, best: true, system: Judge it., note: the one I like}"
    path = tmp_path / "prompts.yaml"
    path.write_text(f"model_under_test: m\nversions:\n{mine}", encoding="utf-8")
    assert _read_starting_prompt(path).system == "Judge it."

    path.write_text(mine.replace("system:", "user_template: '{input}', system:"), encoding="utf-8")
    assert _read_starting_prompt(path).system == "Judge it."


@pytest.mark.parametrize(
    ("version", "held"),
    [
        # A session may submit such a prompt, so this is the run's own, unedited.
        ("{version: v1, best: true, system: '', user_template: 'Is {x}?'}", ("", "Is {x}?")),
        ("{best: true, system: Judge it.}", ("Judge it.", "{input}")),
    ],
    ids=["no system text", "only its system text"],
)
def test_a_best_version_with_one_of_its_two_texts_starts_from_it(
    tmp_path: Path, version: str, held: tuple[str, str]
) -> None:
    path = tmp_path / "prompts.yaml"
    path.write_text(f"versions:\n- {version}", encoding="utf-8")

    prompt = _read_starting_prompt(path)

    assert (prompt.system, prompt.user_template) == held


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("model_under_test: m\nversions:\n", _NONE_MARKED),
        (
            "versions:\n- version: v1\n  system: Judge it.\n",
            _NONE_MARKED,
        ),
        (
            "- version: v1\n  score: 0.61\n  system: Judge it.\n",
            _NONE_MARKED,
        ),
        (
            "- score: 0.61\n  system: Judge it.\n",
            _NONE_MARKED,
        ),
        (
            "versions:\n- {version: v1, score: 0.61, user_template: 'Is {x}?'}",
            _NONE_MARKED,
        ),
        (
            f"versions:\n- {_BEST}- version: v1\n  best: true\n  system: Another.\n"
            "- version: v0\n  best: false\n  system: The first.\n",
            "{} marks 2 versions best; leave `best: true` only in the one to start from." + _OWN,
        ),
        (
            "model_under_test: m\nversions:\n- {version: v1, best: true}",
            "the version {} marks best holds no prompt; pass one prompt instead." + _OWN,
        ),
    ],
    ids=[
        *["no versions", "none marked", "one copied out", "one without its name"],
        *["one without its system text", "two marked", "no prompt in it"],
    ],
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
        "- system: Windows\n  version: v7\n  answer: not supported",
        "- reply: Sure, I can help.\n  best: yes\n- reply: No.\n  best: no",
        "- system: payments\n  score: 0.93\n  message: card declined\n  label: real",
        "rule: Say which release a bug is from.\nversions:\n- 1.0 is from 2020\n- 2.0 is newer",
        "rule: Say which release a bug is from.\nversions:\n- name: v1\n  year: 2020",
        "- {system: cards, best: retry}\n- {system: login, score: 5}\n"
        "- {system: billing, version: 2024.1}\n- {system: search, version: v2 beta}",
        "- {pair: a dog / a cat, score: 4.8}\n- {kind: praise, score: 0.9}\n"
        "- {version: v1, changed: the login page}\n- {version: v2, kind: praise, best: true}",
        "model_under_test: gpt-4o\nrule: Say pass or fail.",
    ],
    ids=[
        *["a list of lines", "a list of messages", "a line named versions"],
        *["worked examples", "rules about a system", "a system with a version"],
        *["examples marked best", "examples with a score", "a list of versions"],
        *["versions with a name", "a run's words with other values", "a run's words, no prompt"],
        *["a rule about a model"],
    ],
)
def test_a_prompt_that_only_looks_like_yaml_is_read_as_text(tmp_path: Path, text: str) -> None:
    path = tmp_path / "mine.yaml"
    path.write_text(text, encoding="utf-8")
    assert _read_starting_prompt(path).system == text


_COPIED = "version: v1\n  score: 0.6545\n  changed: Say it.\n  system: |-\n    Judge it.\n"
_NUMBERS = "metrics: {rmse: 9.6412, mae: 4.0678, mse: 92.9522, r2: 0.8864}"


@pytest.mark.parametrize("name", ["mine.txt", "mine.md", "mine"])
@pytest.mark.parametrize(
    ("text", "line"),
    [
        (f"- {_COPIED}", 2),
        # Copied from after the dash, which no longer reads as yaml.
        (_COPIED, 2),
        (_COPIED.replace("\n  ", "\n"), 2),
        (f"- {_COPIED}".replace("version: v1\n  ", ""), 1),
        (f"best_score_on_full_holdout: 0.7\nversions:\n- {_COPIED}  best: true\n", 1),
        (f"Mine:\n```yaml\n- {_COPIED}```\n", 4),
        (f"- {_COPIED}".replace("0.6545", "9.64117377017273"), 2),
        (f"- {_COPIED}".replace("0.6545", "12.34"), 2),
        (f"- {_COPIED}".replace("0.6545", "1.5e+16"), 2),
        (f"- {_COPIED}".replace("0.6545", "-0.25"), 2),
        (f"- {_COPIED}".replace("0.6545", "1.0e-05"), 2),
        (f"- {_COPIED}".replace("score: 0.6545", _NUMBERS), 2),
        (
            f"- {_COPIED}".replace(
                "score: 0.6545", "by_label:\n    ham: {records: 40, precision: 0.9}"
            ),
            2,
        ),
        ("Judge it.\nham: {records: 40, said: 38, found: 36, precision: 0.9474}", 2),
        ("a longer label: {records: 40, \n  said: 38, found: 36, precision: 0.9474}", 1),
        # A label of more than 128 letters is written on a line of its own.
        ("? a very long label\n: {records: 40, said: 38, found: 36, precision: 0.9474}", 2),
        ("score: 0.6545\nuser_template: |\n  Judge {input}.\n", 1),
        ('score: 0.6545\nuser_template: "Judge \\n{input}"\n', 1),
        (textwrap.indent(f"- {_COPIED}", "> "), 2),
        ("> version: v1\n> kind: classification\n> score: 0.6545\n\nJudge it.", 3),
        # How a text that ends in empty lines is written, and one that starts with a space.
        ("score: 0.6545\nsystem: |+\n  Judge it.\n\n", 1),
        ("score: 0.6545\nsystem: |2-\n   Judge it.\n", 1),
        ("\tscore: 0.6545\n\tsystem: |\n\t\tJudge it.\n", 1),
        ("score: 0.6545 \nsystem: | \n  Judge it.\n", 1),
        (f"- {_COPIED}".replace("  ", "\xa0 "), 2),
        ("version: v12 \nscore: 0.6545\nJudge it.", 2),
        ("model_under_test: m\nscore: 0.7079\n\nJudge it.", 2),
        ("best_score_on_full_holdout: 0.7079 \n\nJudge it.", 1),
        ("full_holdout:\n  metrics: {rmse: 9.64}\n\nJudge it.", 1),
        ("ranked:\n- model: m\n  score_first_chunk: 0.7629\n\nJudge it.", 3),
        ("tried:\n- score_both_chunks: 0.77\n  model: m\n\nJudge it.", 2),
        ("tried:\n- score_head_to_head: 0.77\n  model: m\n\nJudge it.", 2),
        ("tried:\n- iteration: 1\n  holdout:\n  - 0.8070175438596491\n  - 0.75\nJudge it.", 3),
        ("tried:\n- chunk: \n  - 0.75\n  - 0.7\n\nJudge it.", 2),
    ],
    ids=[
        *["whole", "without its dash", "moved left", "without its name", "all of it"],
        *["in a fence", "over one", "over ten", "huge", "under zero", "tiny"],
        *["only its metrics", "only its labels", "one label's row", "a row in two lines"],
        *["a row under its label", "only its template", "a template in quotes"],
        *["as a quote", "half as a quote"],
        *["empty lines at the end", "a space at the start", "tabs", "spaces at the ends"],
        *["out of a mail", "the twelfth", "a model and a score", "only the best score"],
        *["all the best scores", "the screen", "the settings", "two settings"],
        *["a switch", "a switch on its chunk"],
    ],
)
def test_a_version_copied_into_a_text_file_never_shows_the_model_its_score(
    tmp_path: Path, name: str, text: str, line: int
) -> None:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")

    with pytest.raises(typer.BadParameter) as refused:
        _read_starting_prompt(path)
    held = f"an earlier run's scores (line {line})"
    assert str(refused.value.message) == _HOLDS.format(path, held)


@pytest.mark.parametrize("name", ["mine.txt", "mine.yaml"])
def test_the_top_of_a_prompts_yaml_never_reaches_the_model(tmp_path: Path, name: str) -> None:
    """It holds scores of its own, and a line named in it is one somebody deletes."""
    whole = _prompts_yaml(tmp_path, 0.5, 0.6).read_text(encoding="utf-8")
    top = whole[whole.index("task:") : whole.index("versions:")]
    from_the_model = top[top.index("model_under_test:") :]
    path = tmp_path / name
    for text in (
        whole.replace("# ", ""),
        f"My notes.\n```yaml\n{whole}```\n",
        f"{top}switches:\n- why: it won\n  system: |-\n    Judge it.\n",
        f"{top}\nJudge it.".replace("maximize\n", "minimize \n"),
        f"{top}\nJudge it.".replace("\n", "\n\n").replace(": ", ":\xa0"),
        f"{from_the_model}versions: \n\nJudge it.",
        textwrap.indent(f"{top}\nJudge it.", "> "),
        # Every line with a number in it deleted.
        "Judge it.\n\n" + re.sub(r"(?m)^.*\d\.\d.*\n", "", whole),
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(typer.BadParameter) as refused:
            _read_starting_prompt(path)
        said = str(refused.value.message)
        broken = name == "mine.yaml" and "is not valid yaml" in said
        assert broken or said == _HOLDS.format(path, _TOP)


def test_the_scores_of_a_switch_never_reach_the_model(tmp_path: Path) -> None:
    """The part a run writes about its switches, pasted over a prompt without the file's top."""
    from iterate.core.switch import Pair, Row

    pairs = [Pair(name, "openai", name, name, None) for name in ("small", "large")]
    path = tmp_path / "mine.txt"
    for scores in ({"holdout": (0.8070175438596491, 0.75)}, {"chunk": (0.5, 0.25)}):
        row = Row(1, "no_gain", *pairs, prompt_from=0, **scores).as_dict()
        written = _prompts_yaml(tmp_path, 0.5, switches={"tried": [row]}).read_text("utf-8")
        part = written[written.index("switches:") : written.index("versions:")]
        path.write_text(f"{part}\nJudge it.", encoding="utf-8")
        with pytest.raises(typer.BadParameter, match="holds an earlier run's scores"):
            _read_starting_prompt(path)


def test_a_prompts_yaml_by_another_name_needs_only_its_own(tmp_path: Path) -> None:
    path = _prompts_yaml(tmp_path, 0.5, 0.6).rename(tmp_path / "prompts.txt")
    with pytest.raises(typer.BadParameter) as refused:
        _read_starting_prompt(path)
    assert str(refused.value.message) == _HOLDS.format(path, _TOP)
    assert _read_starting_prompt(path.rename(tmp_path / "mine.yaml")).system == "Prompt 1."


def test_a_best_version_whose_text_is_an_older_prompts_yaml_is_refused(tmp_path: Path) -> None:
    """v0.7.1 sent a prompts.yaml given back whole, as the text of v0."""
    older = _prompts_yaml(tmp_path, 0.5, 0.6).read_text(encoding="utf-8")
    top = older[: older.index("versions:")]
    path = tmp_path / "newer.yaml"
    for key, text in itertools.product(("system", "user_template"), (top, older)):
        version = f"- version: v0\n  best: true\n  {key}: |\n{textwrap.indent(text, '    ')}"
        path.write_text(version, encoding="utf-8")
        with pytest.raises(typer.BadParameter) as refused:
            _read_starting_prompt(path)
        assert str(refused.value.message) == (
            f"the version {path} marks best has an earlier run's record in its own text, and the "
            "model must not read its scores; pass the prompts.yaml that text came from, or move "
            "`best: true` to a version without one, in place of its `best: false`. If the text is "
            "right as it is, put it in a .yaml file of its own, indented under `system: |`"
        )

    moved = f"{version.replace('  best: true', '  best: false')}\n- {_BEST}"
    path.write_text(moved, encoding="utf-8")
    assert _read_starting_prompt(path).system == "Judge it."

    path.write_text(f"system: |\n{textwrap.indent(older, '  ')}", encoding="utf-8")
    assert _read_starting_prompt(path).system.strip() == older.strip()


@pytest.mark.parametrize("name", ["mine.txt", "mine.yaml"])
def test_a_byte_order_mark_hides_no_score_and_is_not_sent(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text("score: 0.6545\nuser_template: |\n  Judge {input}.\n", encoding="utf-8-sig")
    with pytest.raises(typer.BadParameter):
        _read_starting_prompt(path)

    path.write_text("You are a careful labeller.", encoding="utf-8-sig")
    assert _read_starting_prompt(path).system == "You are a careful labeller."


@pytest.mark.parametrize(
    ("labels", "metric"),
    [
        ([f"Clothing, Shoes & Jewelry > {who}" for who in ("Men", "Women")] * 10, "f1 of {}"),
        ([f"intent {i}" for i in range(13)], "f1_macro"),
        ([f'{size}" pipe for the {{new}} kitchen sink' for size in (5, 6)] * 10, "f1 of {}"),
        ([f"pipe\t{size} for the new kitchen sink" for size in (5, 6)] * 10, "f1 of {}"),
    ],
    ids=["long names", "too many to list", "a quote and a brace", "a tab"],
)
def test_no_line_of_a_copied_versions_scores_gets_through_alone(
    tmp_path: Path, labels: list[str], metric: str
) -> None:
    """The refusal names one line, so that line alone may be what somebody deletes."""
    truth = labels * 2
    dataset, metric = scored._dataset(truth), metric.format(truth[0])
    tries = [
        scored._scored(dataset, scored._noisy(truth, seed), metric, prompt=True)
        for seed in range(3)
    ]
    result = scored._run(*tries, best=2)
    result.history[1].candidate.changes["switch"] = {"outcome": "switched"}
    board = scored._board(result, dataset, metric, prompt=True)
    written = scored._prompts_yaml(result, board)
    copied = written[written.index("- version: v2") :].splitlines()
    scores = [i for i, line in enumerate(copied) if re.search(r"by_label:|\d\.\d", line)]
    assert len(scores) > 6
    path = tmp_path / "mine.txt"

    for kept in scores:
        for whole in (True, False):
            text = [line for i, line in enumerate(copied) if i == kept or i not in scores]
            # Without the mark its text begins with, only the name right above it is left.
            text = text if whole else [line for line in text if not re.search(r": \|", line)]
            path.write_text("\n".join(text), encoding="utf-8")
            with pytest.raises(typer.BadParameter, match="holds an earlier run's scores"):
                _read_starting_prompt(path)


@pytest.mark.parametrize(
    ("system", "template"),
    [
        ("Sort it.", "{input}"),
        # What a block cannot hold is written in quotes.
        ("Sort it. \nSay which.", "Note: \n{input}"),
        ("Sort it. ", "{input}"),
        ("Sort\tit.", "{input}"),
    ],
    ids=["blocks", "a space inside", "a space at the end", "a tab"],
)
@pytest.mark.parametrize("name", ["mine.txt", "mine.yaml"])
def test_no_cut_of_a_copied_version_shows_the_model_its_scores(
    tmp_path: Path, name: str, system: str, template: str
) -> None:
    """Any of its keys deleted by hand, its text left in."""
    from iterate.core import codegen

    truth, metric = ["ham", "spam"] * 20, "f1 of ham"
    dataset = scored._dataset(truth)
    tries = [
        scored._scored(dataset, scored._noisy(truth, seed), metric, prompt=True)
        for seed in range(2)
    ]
    prompt = {"system": system, "user_template": template}
    tries[1].artifacts[codegen.PROMPT_JSON] = json.dumps(prompt)
    result = scored._run(*tries, best=1)
    board = scored._board(result, dataset, metric, prompt=True)
    written = scored._prompts_yaml(result, board)
    copied = "  " + written[written.index("- version: v1") + 2 :]
    keys = re.findall(r"^  \w+:.*\n(?:    .*\n|\n)*", copied, re.MULTILINE)
    assert "".join(keys) == copied
    assert len(keys) == 9
    path = tmp_path / name

    refused = 0
    for some in itertools.chain(*(itertools.combinations(keys, n) for n in range(2, 10))):
        held = {key.split(":")[0].strip() for key in some}
        if "system" not in held or not held & {"score", "metrics", "by_label"}:
            continue
        path.write_text("-" + "".join(some)[1:], encoding="utf-8")
        try:
            sent = _read_starting_prompt(path, say=False)
        except typer.BadParameter:
            refused += 1
        else:
            assert name == "mine.yaml"
            assert (sent.system, sent.user_template) == (
                system,
                template if "user_template" in held else "{input}",
            )
    assert refused > 100


def test_a_prompt_refused_for_a_score_of_its_own_runs_from_a_yaml_file(tmp_path: Path) -> None:
    """The way out the refusal names."""
    text = "Alerts look like this:\nversion: v2\nscore: 0.93\nSay ham or spam."
    (tmp_path / "mine.txt").write_text(text, encoding="utf-8")
    with pytest.raises(typer.BadParameter, match=re.escape(_OWN)):
        _read_starting_prompt(tmp_path / "mine.txt")

    path = tmp_path / "mine.yaml"
    path.write_text("system: |\n" + textwrap.indent(text, "  "), encoding="utf-8")
    assert _read_starting_prompt(path).system == text


@pytest.mark.parametrize(
    "text",
    [
        "system: Judge it.\nanswer: yes or no",
        "Give each essay a score: 0.5 is a pass.\nsystem: the grading system",
        "version: v2\nAnswer like this:\nscore: 1 to 5",
        "Say how sure you are, like this:\nscore: 0.8",
        "An alert looks like this:\nsystem: payments\nscore: 0.93\n\nSay ham or spam.",
        "version: v3\nYou rate how rude a note is.\nAnswer like this:\nscore: 0.93",
        "system: You rate a note.\nuser: win a prize\nassistant:\nscore: 0.95\nuser: {input}",
        'system: "You rate a note."\nuser: "win a prize"\nassistant:\nscore: 0.95',
        "system: |\n  You judge a server.\nmetrics: uptime and errors\nann: {records: 12, wins: 4}\n"
        "score: 5\nscore: 0.5 is a pass\nSay it with a label, score: 0.93\n"
        '{label: up, score: 0.93}\n{label: out of disk, score: 0.93}\n'
        '{\n  "score": 0.93,\n  "label": "out of disk", "sure": 0.93,\n  "at": "noon"\n}',
        "version: 2024.1\nscore: 0.93\nThe rules stand under system: |\nsystem: | is a pipe\n"
        "Put its name after model_under_test: and stop.\n"
        'system: "Say "ham" or "spam"."',
        "A log looks like this:\nmodel_under_test: gpt-4o\nversions: 2\n"
        "direction: minimize or maximize\nSay pass or fail.",
        "versions:\n- 1.0 is from 2020\ndirection: maximize\nscore: 0.93\nSay which it is.",
        "Say which list is longer.\nham: {records: 12, kept: 9}\nscore: 0.93",
        "Say {yes or: no",
        "Due 2024-13-45",
    ],
    ids=[
        *["a system line", "a score in a line", "a version line", "a score line"],
        *["a record with both", "a version and a score apart"],
        *["a chat with both", "a chat in quotes", "all but a score", "all but a version"],
        *["a log of a model", "a list of releases", "a list like a label's", "no yaml", "no date"],
    ],
)
def test_a_prompt_in_a_text_file_is_sent_as_it_is(tmp_path: Path, text: str) -> None:
    path = tmp_path / "mine.txt"
    path.write_text(text, encoding="utf-8")
    assert _read_starting_prompt(path).system == text


def test_a_long_line_does_not_hold_the_start_up(tmp_path: Path) -> None:
    """Half a minute when the time grows with the square of a line's length."""
    text = "Say which of the two kinds of note this is. " * 20_000 + "\nversion: v2\n"
    text += " " * 100_000 + "x\nAnswer like this:\nscore: 0.93"
    path = tmp_path / "mine.txt"
    path.write_text(text, encoding="utf-8")
    began = time.process_time()
    assert _read_starting_prompt(path).system == text
    assert time.process_time() - began < 1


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
    lines = ["text,summary"] + [f"input {i},a summary of item {i % 45}" for i in range(60)]
    path = tmp_path / "summaries.csv"
    path.write_text("\n".join(lines), encoding="utf-8")

    dataset = load_csv(path, target="summary", stratify=False)
    different = dataset.train_target.nunique()
    assert different < 48
    why = f"has {different} different answers in 48 training rows, which reads as free text"
    with pytest.raises(typer.BadParameter, match=why):
        _build_prompt_target(
            dataset,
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
