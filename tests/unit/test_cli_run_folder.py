"""Tests for `iterate run` on a folder of images: the flags, the refusals, the folder
it writes, the Linker where the rules stop, the conversation at the pause, the plan
remembered from an earlier yes, and the run it then starts on the vision target."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd
import pytest
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate.adapters.data import linking
from iterate.cli import app
from iterate.core.linker import Proposal
from tests.unit.image_fixtures import class_tree, png, stub_image_run, watch_install_and_link

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

# Error panels wrap at the terminal width, which can split a phrase a test looks for.
runner = CliRunner(env={"COLUMNS": "1000"})


def _plain(output: str) -> str:
    stripped = "".join(ch for ch in output if ch not in "│╭╰─╮╯")
    return " ".join(stripped.split())


_png = png


def _class_tree(root: Path, *, per_class: int = 6, seed: int = 0) -> Path:
    return class_tree(root, per_class=per_class, seed=seed)


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ITERATE_RUNS_DIR", str(tmp_path / "dot" / "runs"))
    cli_module.get_settings.cache_clear()
    yield  # type: ignore[misc]
    cli_module.get_settings.cache_clear()


@pytest.fixture(autouse=True)
def loop_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every folder that links now goes on into the loop, which this stops at its door."""
    return stub_image_run(monkeypatch, tmp_path)


def _data_dir(tmp_path: Path) -> Path:
    return tmp_path / "dot" / "data"


def test_a_folder_needs_no_target_and_runs_after_linking(
    tmp_path: Path, loop_calls: list[dict[str, Any]]
) -> None:
    source = _class_tree(tmp_path / "pets")
    result = runner.invoke(app, ["run", "--data", str(source)])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "labels: the folder names (3 classes)" in text
    assert "split: none given, 18 images split here 80/20" in text
    assert "linked:" in text
    assert [type(c["target"]).__name__ for c in loop_calls] == ["DLModelTarget"]
    roots = list(_data_dir(tmp_path).iterdir())
    assert len(roots) == 1
    assert (roots[0] / "train.csv").exists()
    assert (roots[0] / "holdout" / "cat").is_dir()


def test_a_csv_still_needs_a_target_in_a_script(tmp_path: Path) -> None:
    frame = pd.DataFrame({"f1": range(20), "y": [i % 2 for i in range(20)]})
    frame.to_csv(tmp_path / "t.csv", index=False)
    result = runner.invoke(app, ["run", "--data", str(tmp_path / "t.csv")])
    assert result.exit_code == 2
    assert "No --target was given, so no run was started." in _plain(result.output)
    assert f"iterate run --data {tmp_path / 't.csv'} --target y" in _plain(result.output)


def test_folder_flags_are_refused_on_a_csv(
    tmp_path: Path, loop_calls: list[dict[str, Any]]
) -> None:
    """--yes is no folder flag: on a table it skips the question about the evals."""
    frame = pd.DataFrame({"f1": range(20), "y": [i % 2 for i in range(20)]})
    frame.to_csv(tmp_path / "t.csv", index=False)
    argv = ["run", "--data", str(tmp_path / "t.csv"), "--target", "y", "--yes"]
    for flags in (["--labels", str(tmp_path / "t.csv")], ["--key", "f1"]):
        result = runner.invoke(app, [*argv, *flags])
        assert result.exit_code != 0
        assert "--labels and --key describe a folder of images" in _plain(result.output)
    assert loop_calls == []
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert [type(c["target"]).__name__ for c in loop_calls] == ["ModelTarget"]


def test_a_folder_and_a_file_cannot_be_mixed(tmp_path: Path) -> None:
    a = _class_tree(tmp_path / "train")
    (tmp_path / "h.csv").write_text("image,label\n")
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(tmp_path / "h.csv")])
    assert result.exit_code != 0
    assert "folders for every input, or files for every input" in _plain(result.output)


def test_key_without_labels_is_refused(tmp_path: Path) -> None:
    a = _class_tree(tmp_path / "a")
    result = runner.invoke(app, ["run", "--data", str(a), "--key", "id"])
    assert result.exit_code != 0
    assert "pass --labels too" in _plain(result.output)


def test_labels_with_two_folders_is_refused(tmp_path: Path) -> None:
    a = _class_tree(tmp_path / "train")
    b = _class_tree(tmp_path / "test", seed=50)
    (tmp_path / "labels.csv").write_text("id,label\n1,a\n")
    result = runner.invoke(
        app,
        ["run", "--train", str(a), "--holdout", str(b), "--labels", str(tmp_path / "labels.csv")],
    )
    assert result.exit_code != 0
    assert "--labels goes with --data" in _plain(result.output)


def test_two_folders_are_the_users_split(tmp_path: Path) -> None:
    a = _class_tree(tmp_path / "train", per_class=5)
    b = _class_tree(tmp_path / "test", per_class=2, seed=100)
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert result.exit_code == 0, result.output
    root = next(_data_dir(tmp_path).iterdir())
    assert len(pd.read_csv(root / "train.csv")) == 15
    assert len(pd.read_csv(root / "holdout.csv")) == 6
    assert (root / "raw_files" / "train").is_dir()
    assert (root / "raw_files" / "holdout").is_dir()


def test_a_task_mismatch_between_the_two_folders_is_refused(tmp_path: Path) -> None:
    a = _class_tree(tmp_path / "train")
    b = tmp_path / "test"
    for i in range(12):
        _png(b / "img" / f"{i}.png", i)
    pd.DataFrame(
        {"id": [str(i) for i in range(12)], "score": [1.0 + i * 0.37 for i in range(12)]}
    ).to_csv(b / "scores.csv", index=False)
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert result.exit_code != 0
    assert "reads as classification and --holdout as regression" in _plain(result.output)


def test_a_folder_the_rules_cannot_read_is_refused_with_the_reason(tmp_path: Path) -> None:
    (tmp_path / "data.parquet").write_bytes(b"PAR1")
    result = runner.invoke(app, ["run", "--data", str(tmp_path)])
    assert result.exit_code != 0
    assert "unpack it to images first" in _plain(result.output)


def _partial(tmp_path: Path) -> Path:
    root = tmp_path / "ids"
    for i in range(19):
        _png(root / "images" / f"{i}.jpg", i)
    pd.DataFrame({"id": [str(i) for i in range(20)], "label": ["a", "b"] * 10}).to_csv(
        root / "labels.csv", index=False
    )
    return root


def test_a_table_that_cannot_be_read_ends_in_one_line_with_its_name(tmp_path: Path) -> None:
    root = _class_tree(tmp_path / "pets")
    (root / "notes.csv").write_text("a,b\n1,2\n1,2,3\n")
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 2
    said = "notes.csv cannot be read as a table: line 3 has 3 cells, and there are 2 columns"
    assert said in _plain(result.output)


def test_partial_coverage_needs_yes_without_a_terminal(tmp_path: Path) -> None:
    root = _partial(tmp_path)
    refused = runner.invoke(app, ["run", "--data", str(root)])
    assert refused.exit_code != 0
    assert "re-run with --yes" in _plain(refused.output)
    accepted = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert "95.0% of the table's rows found their image" in _plain(accepted.output)


def _answers(monkeypatch: pytest.MonkeyPatch, replies: list[str]) -> list[str]:
    """A terminal that answers the pause in order; returns the prompts it was asked."""
    import typer

    asked: list[str] = []
    queue = list(replies)

    def prompt(text: str, default: str = "", show_default: bool = True) -> str:
        asked.append(text)
        return queue.pop(0) if queue else "no"

    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    monkeypatch.setattr(typer, "prompt", prompt)
    return asked


def test_the_pause_asks_on_a_terminal_and_a_no_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _partial(tmp_path)
    asked = _answers(monkeypatch, ["no"])
    # Lines that were pasted behind the command are the answers.
    monkeypatch.setattr("iterate.cli._forget_typed_ahead", lambda: pytest.fail("thrown away"))
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 1
    assert asked == ["yes to continue, no to stop, or say what to change"]
    assert not _data_dir(tmp_path).exists()
    _answers(monkeypatch, ["", "y"])  # an empty line is asked again, not read as anything
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    assert "note: 95.0% of rows resolved to an image; the rest are dropped" in _plain(result.output)


# ─── the Linker ──────────────────────────────────────────────────────────────


class _NeverBuilt:
    def __init__(self, client: object) -> None:
        raise AssertionError("the Linker must not be built for this folder")


class _FakeLinker:
    """Scripted: each entry is the target column to pick, or None for no plan. Every
    plan it returns is a real measured plan, exactly as the real one's would be."""

    script: ClassVar[list[str | None]] = []
    calls: ClassVar[list[dict[str, Any]]] = []
    built: ClassVar[int] = 0

    def __init__(self, client: object) -> None:
        type(self).built += 1

    def propose(
        self,
        inv: linking.Inventory,
        *,
        refusal: str = "",
        notes: Any = (),
        previous: Any = None,
    ) -> Proposal:
        cls = type(self)
        cls.calls.append(
            {"root": inv.root, "refusal": refusal, "notes": list(notes), "previous": previous}
        )
        target = cls.script.pop(0) if cls.script else None
        if target is None:
            return Proposal(None, "the model gave no answer in the tool's shape")
        try:
            plan_ = linking.plan_from_choice(
                inv,
                table=inv.tables[0],
                key_column="file",
                key_to_file="basename",
                target_column=target,
                source="agent",
            )
        except linking.LinkError as exc:
            return Proposal(None, str(exc))
        return Proposal(plan_, f"picked {target}")


@pytest.fixture
def fake_linker(monkeypatch: pytest.MonkeyPatch) -> type[_FakeLinker]:
    _FakeLinker.script = []
    _FakeLinker.calls = []
    _FakeLinker.built = 0
    monkeypatch.setattr("iterate.core.linker.Linker", _FakeLinker)
    return _FakeLinker


def _ambiguous(root: Path, *, n: int = 24) -> Path:
    for i in range(n):
        _png(root / "img" / f"{i:03d}.jpg", i)
    pd.DataFrame(
        {
            "file": [f"{i:03d}.jpg" for i in range(n)],
            "region": ["north", "south", "east"] * (n // 3),
            "species_code": ["x", "y"] * (n // 2),
            "photographer": [f"person {i}" for i in range(n)],
        }
    ).to_csv(root / "meta.csv", index=False)
    return root


def test_a_rules_folder_never_builds_the_linker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("iterate.core.linker.Linker", _NeverBuilt)
    source = _class_tree(tmp_path / "pets")
    result = runner.invoke(app, ["run", "--data", str(source)])
    assert result.exit_code == 0, result.output


def test_a_structural_refusal_never_calls_the_linker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("iterate.core.linker.Linker", _NeverBuilt)
    (tmp_path / "data.parquet").write_bytes(b"PAR1")
    result = runner.invoke(app, ["run", "--data", str(tmp_path)])
    assert result.exit_code != 0
    assert "unpack it to images first" in _plain(result.output)
    assert "The dataset lies in" not in _plain(result.output)


def test_an_ambiguous_folder_goes_to_the_linker_and_needs_a_yes_in_a_script(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code"]
    refused = runner.invoke(app, ["run", "--data", str(root)])
    assert refused.exit_code != 0
    text = _plain(refused.output)
    assert "target 'species_code'" in text
    assert "linked by: agent" in text
    assert "the Linker: picked species_code" in text
    assert "re-run with --yes" in text
    assert fake_linker.calls[0]["refusal"].endswith("one folder per class")
    assert not _data_dir(tmp_path).exists()

    fake_linker.script = ["species_code"]
    accepted = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert "linked:" in _plain(accepted.output)
    plans = list((_data_dir(tmp_path) / "plans").iterdir())
    assert len(plans) == 1
    assert plans[0].name.startswith("birds-")


def test_a_remembered_plan_never_goes_through_the_linker_twice(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code"]
    assert runner.invoke(app, ["run", "--data", str(root), "--yes"]).exit_code == 0
    assert fake_linker.built == 1

    again = runner.invoke(app, ["run", "--data", str(root)])  # no --yes, no terminal
    assert again.exit_code == 0, again.output
    assert fake_linker.built == 1
    text = _plain(again.output)
    assert "linked by: agent" in text
    assert "remembered from an earlier yes; delete" in text


def test_an_edited_table_forgets_the_plan(tmp_path: Path, fake_linker: type[_FakeLinker]) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code", "region"]
    assert runner.invoke(app, ["run", "--data", str(root), "--yes"]).exit_code == 0
    frame = pd.read_csv(root / "meta.csv")
    frame["species_code"] = ["y", "x"] * 12
    frame.to_csv(root / "meta.csv", index=False)
    again = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert again.exit_code == 0, again.output
    assert fake_linker.built == 2
    assert "target 'region'" in _plain(again.output)


def test_a_correction_goes_back_to_the_linker_and_a_yes_ends_it(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["region", "species_code"]
    asked = _answers(monkeypatch, ["the label is species_code, not region", "yes"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    assert len(asked) == 2
    second = fake_linker.calls[1]
    assert second["notes"] == ["the label is species_code, not region"]
    assert second["previous"].target_column == "region"
    text = _plain(result.output)
    assert "target 'region'" in text
    assert "target 'species_code'" in text
    assert "the Linker: picked species_code" in text
    ws = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    assert sorted(q.name for q in (ws / "train").iterdir()) == ["x", "y"]


def test_a_correction_to_labels_the_metric_cannot_score_is_said_and_a_yes_to_it_refused(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan on offer at the pause is two classes, which brier scores; the correction
    makes it three. The refusal is said under the block that shows them, and the pause
    asks again with no yes on offer. A yes to that plan is refused and the refusal said
    again, and a no stops the run before torch or a file is touched."""
    events = watch_install_and_link(monkeypatch)
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code", "region"]
    asked = _answers(monkeypatch, ["the label is region", "yes", "no"])
    argv = ["run", "--data", str(root), "--metric", "brier", "--install"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 1, result.output
    assert asked == [
        "yes to continue, no to stop, or say what to change",
        "no to stop, or say what to change",
        "no to stop, or say what to change",
    ]
    text = _plain(result.output)
    refusal = "--metric brier cannot score a 3-class label"
    assert text.index("target 'region'") < text.index(refusal)
    assert text.count(refusal) == 2
    assert len(fake_linker.calls) == 2
    assert events == []
    assert not _data_dir(tmp_path).exists()


@pytest.mark.parametrize(
    "answers",
    [["the label is species_code", "yes"], ["yes", "the label is species_code", "yes"]],
    ids=["corrected", "a-yes-first"],
)
def test_a_linker_plan_the_metric_cannot_score_can_be_corrected_at_the_pause(
    tmp_path: Path,
    fake_linker: type[_FakeLinker],
    monkeypatch: pytest.MonkeyPatch,
    loop_calls: list[dict[str, Any]],
    answers: list[str],
) -> None:
    """The Linker's first pick is three regions, which brier cannot score. The refusal
    is said under the block, the pause offers no yes until the labels can be scored, and
    the person names the two-class column there, at once or after a yes it refused."""
    events = watch_install_and_link(monkeypatch)
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["region", "species_code"]
    asked = _answers(monkeypatch, answers)
    argv = ["run", "--data", str(root), "--metric", "brier", "--install"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert asked == ["no to stop, or say what to change"] * (len(answers) - 1) + [
        "yes to continue, no to stop, or say what to change"
    ]
    assert len(fake_linker.calls) == 2
    text = _plain(result.output)
    said = text.index("--metric brier cannot score a 3-class label")
    assert text.index("target 'region'") < said < text.index("target 'species_code'")
    assert events == ["install True", "link"]
    ws = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    assert sorted(q.name for q in (ws / "train").iterdir()) == ["x", "y"]
    assert len(loop_calls) == 1


@pytest.mark.parametrize("terminal", [True, False], ids=["yes-at-a-terminal", "no-terminal"])
def test_a_linker_plan_the_metric_cannot_score_is_refused_at_once_where_no_one_answers(
    tmp_path: Path,
    fake_linker: type[_FakeLinker],
    monkeypatch: pytest.MonkeyPatch,
    terminal: bool,
) -> None:
    """With --yes, or with no terminal to answer, nothing could correct the plan, so the
    refusal is the run's last word, not a re-run with --yes that it would refuse too."""
    events = watch_install_and_link(monkeypatch)
    asked = _answers(monkeypatch, []) if terminal else []
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["region"]
    argv = ["run", "--data", str(root), "--metric", "brier", "--install"]
    result = runner.invoke(app, [*argv, "--yes"] if terminal else argv)
    assert result.exit_code == 2, result.output
    text = _plain(result.output)
    assert "--metric brier cannot score a 3-class label" in text
    assert "re-run with --yes" not in text
    assert asked == []
    assert len(fake_linker.calls) == 1
    assert events == []
    assert not _data_dir(tmp_path).exists()


def test_a_drop_that_leaves_the_holdout_short_of_a_class_is_refused_before_the_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The holdout's two emu images are byte copies of training ones. A drop leaves it two
    of the three classes: refused at once, since a plan the rules proved takes no
    correction, before torch or a file is touched."""
    events = watch_install_and_link(monkeypatch)
    a = _class_tree(tmp_path / "train", per_class=5)
    b = _class_tree(tmp_path / "test", per_class=2, seed=100)
    for p in list((b / "emu").iterdir()):
        p.unlink()
    for i in range(2):
        (b / "emu" / f"emu_twin_{i}.png").write_bytes((a / "emu" / f"emu_{i}.png").read_bytes())
    asked = _answers(monkeypatch, ["drop", "yes"])
    argv = ["run", "--train", str(a), "--holdout", str(b), "--metric", "accuracy", "--install"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert len(asked) == 1
    assert "drop to take the twins out of your holdout" in asked[0]
    assert "the holdout holds 2 of the 3 training classes" in _plain(result.output)
    assert events == []
    assert not _data_dir(tmp_path).exists()


def test_without_torch_and_without_install_the_linker_is_never_asked(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No torch and no --install is refused before a plan is made, so a folder the rules
    cannot settle costs no Linker call for a run that cannot train."""
    from iterate.adapters.compute import deps

    asked: list[bool] = []
    monkeypatch.setattr(deps, "installed", lambda: {"numpy": "2"})
    monkeypatch.setattr(
        deps, "ensure_torch", lambda *, consent: asked.append(consent) or "no torch"
    )
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code"]
    result = runner.invoke(app, ["run", "--data", str(root), "--no-install", "--yes"])
    assert result.exit_code == 2, result.output
    assert asked == [False]
    assert "no torch" in _plain(result.output)
    assert fake_linker.built == 0
    assert fake_linker.calls == []
    assert not _data_dir(tmp_path).exists()


def test_a_no_at_the_pause_writes_nothing(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["region"]
    _answers(monkeypatch, ["no"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 1
    assert not _data_dir(tmp_path).exists()


def test_a_correction_the_linker_cannot_use_is_asked_again(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["region", None, "species_code"]
    _answers(monkeypatch, ["something unclear", "use species_code", "y"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "the Linker could not turn that into a plan: the model gave no answer" in text
    assert "target 'species_code'" in text
    assert fake_linker.calls[2]["notes"] == ["something unclear", "use species_code"]


def test_five_corrections_and_no_yes_is_a_refusal(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = [
        "region",
        "species_code",
        "region",
        "species_code",
        "region",
        "species_code",
    ]
    _answers(monkeypatch, ["again"] * 6)
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code != 0
    assert "5 corrections and no plan you accepted" in _plain(result.output)
    assert len(fake_linker.calls) == 6  # the first look and five corrections
    assert not _data_dir(tmp_path).exists()


def test_the_linker_failing_at_the_first_look_is_a_refusal_with_both_reasons(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = [None]
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code != 0
    text = _plain(result.output)
    assert "no rule links them" in text
    assert "the Linker could not settle it either: the model gave no answer" in text


def test_the_pair_form_takes_the_first_folders_choice_for_the_second(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    a = _ambiguous(tmp_path / "train")
    b = _ambiguous(tmp_path / "test", n=12)
    fake_linker.script = ["species_code"]
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b), "--yes"])
    assert result.exit_code == 0, result.output
    assert len(fake_linker.calls) == 1
    text = _plain(result.output)
    assert "note: columns taken from the other folder's meta.csv" in text
    assert "split: yours, from the folders, 24 train / 12 holdout" in text
    assert "linked by: agent" in text
    root = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    assert len(pd.read_csv(root / "holdout.csv")) == 12


def test_flags_still_beat_a_remembered_plan_and_the_linker(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code"]
    assert runner.invoke(app, ["run", "--data", str(root), "--yes"]).exit_code == 0
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(root),
            "--labels",
            str(root / "meta.csv"),
            "--key",
            "file",
            "--target",
            "region",
        ],
    )
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "target 'region'" in text
    assert "linked by: flags" in text
    assert fake_linker.built == 1


def test_a_csv_of_image_paths_reaches_the_loop(
    tmp_path: Path, loop_calls: list[dict[str, Any]]
) -> None:
    root = tmp_path / "flat"
    for i in range(12):
        _png(root / "images" / f"{i:03d}.png", i)
    pd.DataFrame(
        {"image": [f"images/{i:03d}.png" for i in range(12)], "label": ["a", "b"] * 6}
    ).to_csv(root / "data.csv", index=False)
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(root / "data.csv"),
            "--target",
            "label",
            "--memory",
            str(tmp_path / "m.db"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert [type(c["target"]).__name__ for c in loop_calls] == ["DLModelTarget"]


# ─── what the review forced ──────────────────────────────────────────────────


def _labelled(root: Path, *, n: int = 24) -> Path:
    for i in range(n):
        _png(root / "img" / f"{i:03d}.jpg", i)
    pd.DataFrame(
        {"file": [f"{i:03d}.jpg" for i in range(n)], "label": ["a", "b"] * (n // 2)}
    ).to_csv(root / "labels.csv", index=False)
    return root


def _cached_plans(tmp_path: Path) -> list[dict[str, Any]]:
    import json

    files = list((_data_dir(tmp_path) / "plans").iterdir())
    assert len(files) == 1
    return list(json.loads(files[0].read_text(encoding="utf-8"))["plans"])


def test_a_correction_the_frames_refuse_keeps_the_plan_you_saw(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan that measures fine but leaves no holdout rows is refused at the frames;
    the block and the plan on offer must stay the previous one, and a yes must write
    and remember that one, never the refused one."""
    import json

    root = tmp_path / "birds"
    n = 100
    for i in range(n):
        _png(root / "img" / f"{i:03d}.jpg", i)
    species: list[str | None] = ["x", "y"] * 50
    for i in range(95, 100):
        species[i] = None
    pd.DataFrame(
        {
            "file": [f"{i:03d}.jpg" for i in range(n)],
            "region": ["north", "south", "east", "west"] * 25,
            "species_code": species,
            "subset": ["train"] * 95 + ["test"] * 5,
        }
    ).to_csv(root / "meta.csv", index=False)
    fake_linker.script = ["region", "species_code"]
    _answers(monkeypatch, ["use species_code", "yes"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    assert "the split leaves no holdout rows" in _plain(result.output)
    ws = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    written = json.loads((ws / "link.json").read_text(encoding="utf-8"))["plan"]
    assert written["target_column"] == "region"
    assert _cached_plans(tmp_path)[0]["target_column"] == "region"
    again = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert again.exit_code == 0, again.output
    assert "remembered from an earlier yes" in _plain(again.output)
    assert fake_linker.built == 1


def test_a_plan_the_rules_proved_takes_only_yes_or_no_at_the_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("iterate.core.linker.Linker", _NeverBuilt)
    root = _partial(tmp_path)
    _answers(monkeypatch, ["hmm, are you sure", "Yes."])
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(root),
            "--labels",
            str(root / "labels.csv"),
            "--key",
            "id",
            "--target",
            "label",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "answer yes or no" in _plain(result.output)
    assert "settle it with" not in _plain(result.output)
    _answers(monkeypatch, ["hmm", "NO."])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 1
    assert "answer yes or no, or settle it with --labels, --key and" in _plain(result.output)


@pytest.mark.parametrize("gone", [0, 1])
def test_a_holdout_with_one_photo_of_each_class_needs_no_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: int
) -> None:
    """There each label is another text, as a checksum is, but the train folder says what it is.
    Where a row in twenty finds no photo it has to be looked at all the same, and can be changed."""
    monkeypatch.setattr("iterate.core.linker.Linker", _NeverBuilt)
    for side, rows in (("a", 60), ("b", 20)):
        for n in range(rows - gone * (side == "b")):
            png(tmp_path / side / f"{side}{n}.png", n + 60 * (side == "b"))
        names = [f"{side}{n}.png" for n in range(rows)]
        table = pd.DataFrame({"file": names, "plant": [f"plant {n % 20}" for n in range(rows)]})
        table.to_csv(tmp_path / side / "list.csv", index=False)
    both = ["--train", str(tmp_path / "a"), "--holdout", str(tmp_path / "b")]
    result = runner.invoke(app, ["run", *both])
    assert result.exit_code == 2 * gone, result.output
    if gone:
        asked = _answers(monkeypatch, ["no"])
        runner.invoke(app, ["run", *both])
        assert asked == ["yes to continue, no to stop, or say what to change"]


def test_a_correction_reaches_only_the_folder_the_rules_refused(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    a = _labelled(tmp_path / "train")
    b = _ambiguous(tmp_path / "test", n=12)
    fake_linker.script = ["species_code", "region"]
    _answers(monkeypatch, ["for the holdout use region", "yes"])
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    # Two label columns that name different things: the link is the thing under test.
    assert "linked:" in _plain(result.output), result.output
    assert [c["root"].name for c in fake_linker.calls] == ["test", "test"]
    assert all(c["refusal"] for c in fake_linker.calls)
    cached = _cached_plans(tmp_path)
    assert [p["source"] for p in cached] == ["rules", "agent"]
    assert cached[1]["target_column"] == "region"

    a2 = _ambiguous(tmp_path / "train2")
    b2 = _labelled(tmp_path / "test2", n=12)
    fake_linker.calls = []
    fake_linker.script = ["species_code", "region"]
    _answers(monkeypatch, ["use region", "yes"])
    result = runner.invoke(app, ["run", "--train", str(a2), "--holdout", str(b2)])
    # Three regions to train on and two labels in the holdout: refused under the block
    # that shows them, before the link.
    text = _plain(result.output)
    assert "the holdout holds 2 of the 3 training classes" in text, result.output
    assert "linked:" not in text
    assert [c["root"].name for c in fake_linker.calls] == ["train2", "train2"]


def test_a_failed_write_leaves_nothing_remembered(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    root = tmp_path / "birds"
    for i in range(24):
        _png(root / "img" / f"{i:03d}.jpg", i)
    pd.DataFrame(
        {
            "file": [f"{i:03d}.jpg" for i in range(24)],
            "region": ["north", "south", "east"] * 8,
            "species_code": ["x", "y"] * 11 + ["z", "x"],
        }
    ).to_csv(root / "meta.csv", index=False)
    fake_linker.script = ["species_code"]
    first = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert first.exit_code != 0
    assert "classes with a single image cannot be split" in _plain(first.output)
    assert not (_data_dir(tmp_path) / "plans").exists()
    fake_linker.script = ["region"]
    again = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert again.exit_code == 0, again.output
    assert fake_linker.built == 2
    assert "target 'region'" in _plain(again.output)


def test_a_transferred_plan_on_a_refused_folder_still_needs_a_yes(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    a = _labelled(tmp_path / "train")
    b = tmp_path / "test"
    for i in range(12):
        _png(b / "img" / f"{i:03d}.jpg", i)
    pd.DataFrame({"file": [f"{i:03d}.jpg" for i in range(12)], "label": ["a", "b"] * 6}).to_csv(
        b / "labels.csv", index=False
    )
    pd.DataFrame({"file": [f"{i:03d}.jpg" for i in range(12)], "label": ["a"] * 12}).to_csv(
        b / "sample_submission.csv", index=False
    )
    refused = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert refused.exit_code != 0
    assert "re-run with --yes" in _plain(refused.output)
    accepted = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b), "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert "columns taken from the other folder's labels.csv" in _plain(accepted.output)
    assert fake_linker.built == 0


def test_a_class_folder_train_and_an_agent_holdout_are_remembered_together(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    a = tmp_path / "train"
    for c in ("x", "y"):
        for i in range(6):
            _png(a / c / f"{c}_{i}.png", i)
    b = _ambiguous(tmp_path / "test", n=12)
    fake_linker.script = ["species_code", "species_code"]
    assert (
        runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b), "--yes"]).exit_code == 0
    )
    again = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b), "--yes"])
    assert again.exit_code == 0, again.output
    assert fake_linker.built == 1
    assert "remembered from an earlier yes" in _plain(again.output)


def test_a_rules_only_folder_on_a_cloud_backend_asks_for_the_key_before_it_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loop_calls: list[dict[str, Any]]
) -> None:
    """The rules alone can read this folder, but the run that follows the link cannot
    start without a key, so the key is asked for before anything is copied."""
    monkeypatch.setattr("iterate.core.linker.Linker", _NeverBuilt)
    monkeypatch.setattr(cli_module, "_resolved_api_key_from_env", lambda settings, backend: None)
    source = _class_tree(tmp_path / "pets")
    result = runner.invoke(app, ["run", "--data", str(source), "--backend", "groq"])
    assert result.exit_code == 2, result.output
    text = _plain(result.output)
    assert "requires --api-key" in text
    assert "linked:" not in text
    assert not _data_dir(tmp_path).exists()
    assert loop_calls == []


def test_the_linker_on_a_cloud_backend_needs_the_key(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_resolved_api_key_from_env", lambda settings, backend: None)
    root = _ambiguous(tmp_path / "birds")
    result = runner.invoke(app, ["run", "--data", str(root), "--backend", "groq", "--yes"])
    assert result.exit_code != 0
    assert "requires --api-key" in _plain(result.output)
    assert fake_linker.built == 0


def test_a_remembered_plan_that_no_longer_holds_is_forgotten(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    import json

    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code", "region"]
    assert runner.invoke(app, ["run", "--data", str(root), "--yes"]).exit_code == 0
    path = next((_data_dir(tmp_path) / "plans").iterdir())
    data = json.loads(path.read_text(encoding="utf-8"))
    data["plans"][0]["target_column"] = "gone"
    path.write_text(json.dumps(data), encoding="utf-8")
    again = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert again.exit_code == 0, again.output
    assert fake_linker.built == 2
    text = _plain(again.output)
    assert "remembered from an earlier yes" not in text
    assert "target 'region'" in text
    assert _cached_plans(tmp_path)[0]["target_column"] == "region"


def test_a_choice_that_does_not_hold_on_the_second_folder_gets_its_own_look(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    a = _ambiguous(tmp_path / "train")
    b = tmp_path / "test"
    for i in range(12):
        _png(b / "img" / f"{i:03d}.jpg", i)
    pd.DataFrame(
        {
            "file": [f"{i:03d}.jpg" for i in range(12)],
            "kind": ["x", "y"] * 6,
            "zone": ["n", "s", "e"] * 4,
            "who": [f"p{i}" for i in range(12)],
        }
    ).to_csv(b / "meta.csv", index=False)
    fake_linker.script = ["species_code", "kind"]
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b), "--yes"])
    assert result.exit_code == 0, result.output
    assert [c["root"].name for c in fake_linker.calls] == ["train", "test"]
    assert fake_linker.calls[1]["refusal"].endswith("one folder per class")
    assert fake_linker.calls[1]["previous"].target_column == "species_code"
    root = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    assert set(pd.read_csv(root / "holdout.csv")["label"]) == {"x", "y"}


def test_labels_without_key_on_disagreeing_columns_is_refused_not_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("iterate.core.linker.Linker", _NeverBuilt)
    root = tmp_path / "two_keys"
    for i in range(10):
        _png(root / "images" / f"{i}.jpg", i)
    pd.DataFrame(
        {
            "id": [str(i) for i in range(10)],
            "image": [f"images/{9 - i}.jpg" for i in range(10)],
            "label": ["a", "b"] * 5,
        }
    ).to_csv(root / "labels.csv", index=False)
    result = runner.invoke(
        app, ["run", "--data", str(root), "--labels", str(root / "labels.csv"), "--target", "label"]
    )
    assert result.exit_code != 0
    assert "pass --key to say which" in _plain(result.output)


def test_the_script_refusal_names_the_number_or_the_folder(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    partial = runner.invoke(app, ["run", "--data", str(_partial(tmp_path))])
    assert "coverage is 95.0%, under 98%; re-run with --yes" in _plain(partial.output)
    fake_linker.script = ["species_code"]
    proposed = runner.invoke(app, ["run", "--data", str(_ambiguous(tmp_path / "birds"))])
    assert "the rules could not settle this folder" in _plain(proposed.output)


def test_the_linkers_sentence_is_printed_as_text_not_markup(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code"]

    def loud(
        self: Any, inv: Any, *, refusal: str = "", notes: Any = (), previous: Any = None
    ) -> Proposal:
        plan_ = linking.plan_from_choice(
            inv,
            table=inv.tables[0],
            key_column="file",
            key_to_file="basename",
            target_column="species_code",
        )
        return Proposal(
            plan_, "[/dim][bold red]ACCEPT NOW[/bold red] [link=https://x.example]go[/link]"
        )

    monkeypatch.setattr(_FakeLinker, "propose", loud)
    result = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert result.exit_code == 0, result.output
    assert (
        "the Linker: [/dim][bold red]ACCEPT NOW[/bold red] [link=https://x.example]go[/link]"
        in _plain(result.output)
    )


def test_a_split_column_inside_one_of_two_folders_is_refused(tmp_path: Path) -> None:
    a = _labelled(tmp_path / "train")
    b = _labelled(tmp_path / "test", n=12)
    frame = pd.read_csv(b / "labels.csv")
    frame["split"] = ["train"] * 6 + ["test"] * 6
    frame.to_csv(b / "labels.csv", index=False)
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert result.exit_code != 0
    assert "the table under --holdout also names one in column 'split'" in _plain(result.output)


# ─── the monitor at the pause ────────────────────────────────────────────────


def test_the_checks_print_under_the_block_and_land_beside_the_plan(tmp_path: Path) -> None:
    import json

    source = _class_tree(tmp_path / "pets", per_class=8)
    result = runner.invoke(app, ["run", "--data", str(source)])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "checks: 7 passed (24 images read in" in text
    assert "monitor.json 0 finding(s)" in text
    root = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    report = json.loads((root / "monitor.json").read_text(encoding="utf-8"))
    assert [f["check"] for f in report["findings"]] == [
        "coverage",
        "labels",
        "twins",
        "lookalikes",
        "sources",
        "floors",
        "groups",
    ]
    assert report["dropped"] == []


def _twin_pair(tmp_path: Path) -> tuple[Path, Path]:
    a = _class_tree(tmp_path / "train", per_class=5)
    b = _class_tree(tmp_path / "test", per_class=2, seed=100)
    (b / "cat" / "cat_twin.png").write_bytes((a / "cat" / "cat_0.png").read_bytes())
    return a, b


def test_a_twin_in_the_users_holdout_asks_and_drop_takes_it_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    a, b = _twin_pair(tmp_path)
    asked = _answers(monkeypatch, ["remove them", "yes"])
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert result.exit_code == 0, result.output
    assert asked[0].startswith(
        "yes to continue, no to stop, drop to take the twins out of your holdout"
    )
    text = _plain(result.output)
    assert (
        "warn: 1 holdout images (14.3%) are byte-identical to a training image, 1 under the same label"
        in text
    )
    assert "dropped: 1 holdout images dropped from your holdout at your request" in text
    assert "monitor.json 0 finding(s), 1 holdout images dropped" in text
    root = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    assert len(pd.read_csv(root / "holdout.csv")) == 6
    assert json.loads((root / "monitor.json").read_text(encoding="utf-8"))["dropped"] == [
        "cat/cat_twin.png"
    ]
    assert (root / "raw_files" / "holdout" / "cat" / "cat_twin.png").exists()


def test_a_warn_makes_a_proven_plan_wait_and_yes_keeps_the_twins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = _twin_pair(tmp_path)
    refused = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert refused.exit_code != 0
    assert "the checks found something worth a look; re-run with --yes" in _plain(refused.output)
    assert not _data_dir(tmp_path).exists()
    _answers(monkeypatch, ["yes"])
    kept = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert kept.exit_code == 0, kept.output
    assert "monitor.json 1 finding(s)" in _plain(kept.output)
    root = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    assert len(pd.read_csv(root / "holdout.csv")) == 7


def test_drop_with_nothing_to_drop_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _partial(tmp_path)
    _answers(monkeypatch, ["drop", "yes"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    assert "nothing to drop: no holdout image is a byte copy" in _plain(result.output)


def test_a_first_pick_whose_split_refuses_can_be_corrected(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "birds"
    for i in range(24):
        _png(root / "img" / f"{i:03d}.jpg", i)
    pd.DataFrame(
        {
            "file": [f"{i:03d}.jpg" for i in range(24)],
            "region": ["north", "south", "east"] * 8,
            "species_code": ["x", "y"] * 11 + ["z", "x"],
            "photographer": [f"person {i}" for i in range(24)],
        }
    ).to_csv(root / "meta.csv", index=False)
    fake_linker.script = ["species_code", "region"]
    _answers(monkeypatch, ["use region", "yes"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "target 'species_code'" in text
    assert "classes with a single image cannot be split: ['z']" in text
    assert "target 'region'" in text
    assert "checks:" in text
    fake_linker.script = ["species_code"]
    for i in range(24):
        _png(tmp_path / "birds2" / "img" / f"{i:03d}.jpg", i)
    pd.read_csv(root / "meta.csv").to_csv(tmp_path / "birds2" / "meta.csv", index=False)
    scripted = runner.invoke(app, ["run", "--data", str(tmp_path / "birds2"), "--yes"])
    assert scripted.exit_code != 0
    assert "classes with a single image cannot be split" in _plain(scripted.output)
    assert not (_data_dir(tmp_path) / "plans").exists() or not any(
        "birds2" in p.name for p in (_data_dir(tmp_path) / "plans").iterdir()
    )


def test_nine_images_in_three_classes_are_refused_before_any_copy(tmp_path: Path) -> None:
    source = _class_tree(tmp_path / "pets", per_class=3)
    result = runner.invoke(app, ["run", "--data", str(source)])
    assert result.exit_code != 0
    assert "3 classes need at least 3 images on each side of the split" in _plain(result.output)
    assert not _data_dir(tmp_path).exists()


def test_a_remembered_plan_still_shows_the_checks(
    tmp_path: Path, fake_linker: type[_FakeLinker]
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code"]
    assert runner.invoke(app, ["run", "--data", str(root), "--yes"]).exit_code == 0
    again = runner.invoke(app, ["run", "--data", str(root)])
    assert again.exit_code == 0, again.output
    text = _plain(again.output)
    assert "remembered from an earlier yes" in text
    assert "checks: 7 passed" in text


def test_our_split_leaves_byte_copies_out_and_says_so(tmp_path: Path) -> None:
    import json

    source = _class_tree(tmp_path / "pets", per_class=8)
    for i in range(6):
        (source / "cat" / f"cat_copy_{i}.png").write_bytes(
            (source / "cat" / "cat_0.png").read_bytes()
        )
    result = runner.invoke(app, ["run", "--data", str(source)])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    root = next(p for p in _data_dir(tmp_path).iterdir() if p.name != "plans")
    report = json.loads((root / "monitor.json").read_text(encoding="utf-8"))
    assert report["dropped"], "the fixture put no copy across the split"
    assert f"dropped: {len(report['dropped'])} holdout images left out of the holdout" in text
    assert "no image sits on both sides of the split" in text


# ─── what the review forced, round two ───────────────────────────────────────


def test_a_punctuation_only_answer_is_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _partial(tmp_path)
    asked = _answers(monkeypatch, [".", "!!!", "yes"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    assert len(asked) == 3


def test_a_correction_that_starts_with_drop_reaches_the_linker(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ambiguous(tmp_path / "birds")
    fake_linker.script = ["species_code", "region"]
    _answers(monkeypatch, ["drop species_code, use region", "yes"])
    result = runner.invoke(app, ["run", "--data", str(root)])
    assert result.exit_code == 0, result.output
    assert fake_linker.calls[1]["notes"] == ["drop species_code, use region"]
    assert "target 'region'" in _plain(result.output)
    assert "nothing to drop" not in _plain(result.output)


def test_remove_the_copies_drops_and_a_drop_that_would_empty_the_holdout_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = _twin_pair(tmp_path)
    _answers(monkeypatch, ["remove the copies", "yes"])
    result = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert result.exit_code == 0, result.output
    assert "1 holdout images dropped" in _plain(result.output)

    c = _class_tree(tmp_path / "train2", per_class=5)
    d = tmp_path / "test2"
    for k, klass in enumerate(("cat", "dog", "emu")):
        (d / klass / f"{klass}_copy.png").parent.mkdir(parents=True)
        (d / klass / f"{klass}_copy.png").write_bytes((c / klass / f"{klass}_{k}.png").read_bytes())
    asked = _answers(monkeypatch, ["drop", "yes"])
    result = runner.invoke(app, ["run", "--train", str(c), "--holdout", str(d)])
    assert result.exit_code == 0, result.output
    text = _plain(result.output)
    assert "dropping them would leave no holdout rows" in text
    assert len(asked) == 2
    root = next(
        p for p in _data_dir(tmp_path).iterdir() if p.name != "plans" and "train2" in p.name
    )
    assert len(pd.read_csv(root / "holdout.csv")) == 3


def _twin_pair_the_linker_links(tmp_path: Path) -> tuple[Path, Path]:
    a = _ambiguous(tmp_path / "train")
    b = _ambiguous(tmp_path / "test", n=12)
    for i in range(12):
        png(b / "img" / f"{i:03d}.jpg", 100 + i, klass=1)  # colours no training image has
    (b / "img" / "000.jpg").write_bytes((a / "img" / "000.jpg").read_bytes())
    return a, b


def test_a_remembered_plan_with_a_warn_still_waits_and_a_remembered_drop_is_re_applied(
    tmp_path: Path, fake_linker: type[_FakeLinker], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = _twin_pair_the_linker_links(tmp_path)
    fake_linker.script = ["species_code"]
    first = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b), "--yes"])
    assert first.exit_code == 0, first.output
    assert "1 finding(s)" in _plain(first.output)  # the twin stayed under --yes

    refused = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert refused.exit_code != 0
    text = _plain(refused.output)
    assert "remembered from an earlier yes" in text
    assert "the checks found something worth a look; re-run with --yes" in text

    asked = _answers(monkeypatch, ["drop", "yes"])
    second = runner.invoke(app, ["run", "--train", str(a), "--holdout", str(b)])
    assert second.exit_code == 0, second.output
    assert len(asked) == 1  # after the drop nothing warns, so the plan is settled
    assert "1 holdout images dropped" in _plain(second.output)
    assert fake_linker.built == 1

    a2, b2 = _twin_pair_the_linker_links(tmp_path / "again")
    fake_linker.script = ["species_code"]
    _answers(monkeypatch, ["drop", "yes"])
    assert runner.invoke(app, ["run", "--train", str(a2), "--holdout", str(b2)]).exit_code == 0
    roots_before = {p.name for p in _data_dir(tmp_path).iterdir()}
    asked = _answers(monkeypatch, [])
    third = runner.invoke(app, ["run", "--train", str(a2), "--holdout", str(b2)])
    assert third.exit_code == 0, third.output
    assert asked == []
    assert "dropped 1 holdout images that are byte copies of a training image, as before" in _plain(
        third.output
    )
    assert {p.name for p in _data_dir(tmp_path).iterdir()} == roots_before


def test_a_proven_plan_whose_split_is_refused_stops_without_asking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _class_tree(tmp_path / "pets", per_class=3)
    asked = _answers(monkeypatch, ["yes"])
    result = runner.invoke(app, ["run", "--data", str(source)])
    assert result.exit_code != 0
    assert asked == []
    assert "3 classes need at least 3 images on each side" in _plain(result.output)


# ─── only the data given ──────────────────────────────────────────────────


def _no_client(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    built: list[str] = []

    def refuse(*args: Any, **kwargs: Any) -> None:
        built.append("client")
        raise AssertionError("a client was built")

    monkeypatch.setattr("iterate.llm.factory.build_client", refuse)
    return built


def test_a_csv_row_outside_its_folder_is_refused_before_any_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _no_client(monkeypatch)
    root = tmp_path / "flat"
    for i in range(24):
        _png(root / "images" / f"{i:03d}.png", i)
    _png(tmp_path / "elsewhere" / "secret.png", 99)
    rows = [f"images/{i:03d}.png" for i in range(24)] + [str(tmp_path / "elsewhere" / "secret.png")]
    pd.DataFrame({"image": rows, "label": ["a", "b"] * 12 + ["a"]}).to_csv(
        root / "data.csv", index=False
    )
    result = runner.invoke(app, ["run", "--data", str(root / "data.csv"), "--target", "label"])
    assert result.exit_code == 2, result.output
    assert "1 image path(s) lead outside" in _plain(result.output)
    assert built == []


def test_a_holdout_csv_is_checked_against_its_own_folder_before_any_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _no_client(monkeypatch)
    train = tmp_path / "train"
    for i in range(12):
        _png(train / "images" / f"{i:03d}.png", i)
    pd.DataFrame(
        {"image": [f"images/{i:03d}.png" for i in range(12)], "label": ["a", "b"] * 6}
    ).to_csv(train / "train.csv", index=False)
    (tmp_path / "holdout").mkdir()
    pd.DataFrame(
        {"image": ["../train/images/000.png", "../train/images/001.png"], "label": ["a", "b"]}
    ).to_csv(tmp_path / "holdout" / "h.csv", index=False)
    result = runner.invoke(
        app,
        [
            "run",
            "--train",
            str(train / "train.csv"),
            "--holdout",
            str(tmp_path / "holdout" / "h.csv"),
            "--target",
            "label",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "h.csv: 2 image path(s) lead outside" in _plain(result.output)
    assert built == []


@pytest.mark.parametrize("kind", ["link_out", "loop"])
def test_a_folder_that_leads_outside_itself_is_refused_before_any_copy(
    tmp_path: Path, kind: str
) -> None:
    source = _class_tree(tmp_path / "pets")
    if kind == "link_out":
        _png(tmp_path / "elsewhere" / "secret.png", 99)
        (source / "cat" / "late.png").symlink_to(tmp_path / "elsewhere" / "secret.png")
    else:
        (source / "cat" / "also").symlink_to("../dog")
        (source / "dog" / "also").symlink_to("../cat")
    result = runner.invoke(app, ["run", "--data", str(source), "--yes"])
    assert result.exit_code == 2, result.output
    says = "lead outside the folder you gave" if kind == "link_out" else "links go round in a loop"
    assert says in _plain(result.output)
    assert not _data_dir(tmp_path).exists()


def test_the_kaggle_layout_links_with_labels_beside_the_folder(tmp_path: Path) -> None:
    root = tmp_path / "dog-breed-identification"
    breeds = ["beagle", "pug", "whippet"]
    rows = []
    for i in range(36):
        ident = f"{i * 7919:08x}"
        _png(root / "train" / f"{ident}.jpg", i, klass=i % 3)
        rows.append({"id": ident, "breed": breeds[i % 3]})
    pd.DataFrame(rows).to_csv(root / "labels.csv", index=False)
    for i in range(12):
        _png(root / "test" / f"{i * 104729:08x}.jpg", 50 + i)
    pd.DataFrame({"id": [f"{i * 104729:08x}" for i in range(12)]}).to_csv(
        root / "sample_submission.csv", index=False
    )
    result = runner.invoke(
        app,
        [
            "run",
            "--data",
            str(root / "train"),
            "--labels",
            str(root / "labels.csv"),
            "--key",
            "id",
            "--target",
            "breed",
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "linked:" in _plain(result.output)


def test_a_copy_command_prints_on_a_line_of_its_own_that_pastes(tmp_path: Path) -> None:
    import subprocess

    outside = _class_tree(tmp_path / "elsewhere")
    root = _class_tree(tmp_path / "My Drive" / "pets")
    (root / "fox").symlink_to(outside / "dog")
    result = runner.invoke(app, ["run", "--data", str(root)], env={"COLUMNS": "60"})
    assert result.exit_code == 2, result.output
    [command] = [line for line in result.output.splitlines() if line.startswith("cp ")]
    subprocess.run(command, shell=True, check=True)
    copy = f"{root.resolve()}-copy"
    linked = runner.invoke(app, ["run", "--data", copy, "--yes"])
    # The copied 'fox' holds the dog images byte for byte, so the split leaves a holdout
    # short of a class, refused before the link copies a file; that the copy reads as a
    # folder of four classes is the point.
    text = _plain(linked.output)
    assert "labels: the folder names (4 classes)" in text, linked.output
    assert "the holdout holds 2 of the 4 training classes" in text
    assert "linked:" not in text
    assert not any(line.startswith("cp ") for line in linked.output.splitlines())


def test_a_link_that_leads_nowhere_is_a_refusal_not_a_traceback(tmp_path: Path) -> None:
    root = _class_tree(tmp_path / "pets")
    (root / "cat" / "x.png").symlink_to(root / "cat" / "x.png")
    result = runner.invoke(app, ["run", "--data", str(root), "--yes"])
    assert result.exit_code == 2, result.output
    assert "is a link that leads nowhere" in _plain(result.output)
    assert not any(line.startswith("cp ") for line in result.output.splitlines())
