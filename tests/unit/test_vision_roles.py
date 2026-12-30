"""The image family's four roles and its lever gate, on sessions shaped as the helpers print.

The cells here carry the exact lines `vision_session` writes: the runner's epoch lines,
`FIT {...}` with the recipe it started from under "from", `MODEL {...}` from an own-code
`evaluate(model=...)`, and `SUBMITTED {...}`. test_vision_contract.py holds the other end
of that contract, where a real session prints them.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import pytest

from iterate.core import coder as coder_mod
from iterate.core import critic as critic_mod
from iterate.core import researcher as researcher_mod
from iterate.core import serving
from iterate.core import supervisor as sup
from iterate.core import vision_levers as vl
from iterate.core.serving import Priced
from iterate.schemas.experiment import Candidate, Experiment, ExperimentResult, Metrics
from iterate.schemas.llm import ChatResponse, ToolCall
from iterate.schemas.serving import CpuReference, Host, Prices

RECIPE: dict[str, Any] = {
    "backbone": "resnet18",
    "image_size": 64,
    "unfreeze": "all",
    "epochs": 3,
    "batch_size": 64,
    "lr": 0.001,
    "optimizer": "adamw",
    "schedule": "onecycle",
    "augment": "flip",
    "label_smoothing": 0.0,
    "head_init": "random",
    "seed": 42,
}
BASELINE: dict[str, Any] = {
    **RECIPE,
    "backbone": "simple_cnn",
    "epochs": 20,
    "schedule": "cosine",
    "augment": "none",
}
BENCH: dict[str, Any] = {**RECIPE, "augment": "flip"}
FINDINGS = (
    "- timm_vit_base_patch16_224 <doi:10.3390/rs13030516>\n"
    "- fine-tune timm efficientnet_b0 on all layers <doi:10.3390/rs71114680>"
)
# Recorded from gemma4:12b on 2026-09-17 (roles-and-levers/live/calls): the brief it wrote
# from a facts-only ready line, and the one it wrote from "class: change (because fact)".
LIVE_BRIEF_1 = (
    "next: own-model: a literature finding names efficientnet_b0 and vit_base_patch16_224."
)
LIVE_BRIEF_2 = (
    "next: epochs: keep the recipe and train 6 epochs (because training was still rising at "
    "the last epoch (0.912 -> 0.981))."
)
LIVE_BRIEF_OWN = (
    "next: own-model: write torch code for timm efficientnet_b0 with pretrained weights, all "
    "layers, 3 epochs at 64 px, and score it with evaluate() (because a literature finding "
    "names efficientnet_b0)."
)
STACK = "conv(32) pool conv(64) pool dropout(0.3) linear(256)"
HEAD = "linear(512) dropout(0.5)"
# Tony's own words for the call this hold exists for: one backbone, one head, one depth.
HEADLINE_ASK = "use resnet50 with a head of linear(512) dropout(0.5) and train the last block"


def fit_cell(
    recipe: dict[str, Any],
    trains: list[float],
    val: float,
    *,
    secs: int = 12,
    planned: int | None = None,
    start: dict[str, Any] | None = None,
    code: str = "f = fit()",
) -> tuple[dict[str, Any], dict[str, Any]]:
    planned = planned if planned is not None else int(recipe["epochs"])
    lines = [
        f"epoch {i + 1}/{planned} loss=0.5000 train_acc={t:.4f} {secs}s"
        for i, t in enumerate(trains)
    ]
    if len(trains) < planned:
        lines.append(f"stopped in epoch {len(trains) + 1}/{planned}: the fit budget ran out")
    payload = {
        **recipe,
        "epochs_planned": planned,
        "epochs_run": len(trains),
        "seconds": secs * len(trains),
        "val": val,
        "val_accuracy": val,
        "from": dict(start if start is not None else recipe),
    }
    lines.append("FIT " + json.dumps(payload))
    return {"code": code, "stdout": "\n".join(lines), "error": None, "source": "agent"}, payload


def submit_cell(payload: dict[str, Any], code: str = "submit(f)") -> dict[str, Any]:
    return {
        "code": code,
        "stdout": "SUBMITTED " + json.dumps(payload),
        "error": None,
        "source": "agent",
    }


def model_cell(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": "evaluate(val, model='x')",
        "stdout": "MODEL " + json.dumps(payload),
        "error": None,
        "source": "agent",
    }


def experiment(
    cells: list[dict[str, Any]],
    brief: str,
    score: float | None,
    *,
    carried: dict[str, Any],
    error: str | None = None,
    metric: str = "accuracy",
    direction: str = "maximize",
) -> Experiment:
    changes: dict[str, Any] = {
        "code": "\n".join(c["code"] for c in cells),
        "cells": cells,
        "levers_moved": vl.moved_levers(cells, carried),
    }
    if (recipe := vl.submitted(cells)) is not None:
        changes["recipe"] = recipe
    result = (
        ExperimentResult(experiment_id="e", error=error)
        if error
        else ExperimentResult(
            experiment_id="e",
            metrics=Metrics(
                values={metric: score}, primary=metric, direction=direction, n_samples=100
            ),
        )
    )
    return Experiment(
        candidate=Candidate(description="try", changes=changes, rationale=brief),
        target="vision-model",
        hypothesis=brief,
        status="failed" if error else "completed",
        iteration=1,
        result=result,
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
    )


def first_try(
    *,
    secs: int = 12,
    trains: tuple[float, ...] = (0.912, 0.958, 0.981),
    val: float = 0.9771,
    score: float = 0.9785,
) -> Experiment:
    cell, payload = fit_cell(RECIPE, list(trains), val, secs=secs, start=BENCH)
    return experiment(
        [cell, submit_cell(payload)], "next: backbone: fine-tune resnet18", score, carried=BASELINE
    )


def own_try(model: str = "efficientnet_b0", score: float = 0.9830) -> Experiment:
    payload = {
        "model": model,
        "image_size": 64,
        "epochs": 3,
        "seconds": 90,
        "val": 0.983,
        "val_accuracy": 0.983,
    }
    cells = [
        model_cell(payload),
        submit_cell(payload, code=f"submit_probabilities(h, model='{model}')"),
    ]
    return experiment(
        cells, f"next: own-model: write torch code for {model}", score, carried=RECIPE
    )


def stack_try(
    stack: str = STACK, score: float = 0.90, *, guidance: str | None = None
) -> Experiment:
    """A from-zero fit: `fit(layers=...)` names no backbone, so merge starts it from the
    from-zero reference and the line carries the stack as its canonical text."""
    recipe = {**BASELINE, "backbone": "layers_net", "layers": stack}
    trains = [0.50 + 0.02 * i for i in range(int(BASELINE["epochs"]))]
    cell, payload = fit_cell(recipe, trains, score, start=BASELINE)
    exp = experiment(
        [cell, submit_cell(payload)],
        f"next: layer-stack: train a network from zero through fit(), with layers {stack}",
        score,
        carried=BASELINE,
    )
    if guidance is not None:
        exp.candidate.changes["user_guidance"] = guidance
    return exp


def head_try(head: str = HEAD, score: float = 0.99) -> Experiment:
    """The headline ask as one fit: a backbone, a head and the last block together."""
    recipe = {**RECIPE, "backbone": "resnet50", "unfreeze": "last_block", "head": head}
    cell, payload = fit_cell(recipe, [0.9, 0.95, 0.98], score, start=RECIPE)
    return experiment(
        [cell, submit_cell(payload)],
        f"next: custom-head: fine-tune resnet50 through fit(), the last stage and the head "
        f"(unfreeze last_block), 3 epochs, with head {head}",
        score,
        carried=RECIPE,
    )


def typed(
    text: str, history: list[Experiment] | None = None, carried: Experiment | None = None
) -> tuple[str, str]:
    """One note as a live image run holds it: read whole, then stored clipped, with the
    line the user was told. Every ask test goes through this, because the stored note is
    what the ladder actually reads an iteration later."""
    from iterate.core.interactive import RunController

    said: list[str] = []
    ctrl = RunController(reply=said.append)
    ctrl.note_reader = lambda t: vl.ask_note(t, history or [], vl.recipe_of(carried))
    ctrl.add_brief_note(text)
    (note,) = ctrl.take_brief_notes()
    return note, said[0] if said else ""


def ready_for(history: list[Experiment], carried: Experiment | None, **kw: Any) -> list[vl.Ready]:
    kw.setdefault("task", "classification")
    kw.setdefault("direction", "maximize")
    return vl.ready(history, carried, **kw)


# ─── reading the brief ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("brief", "expected"),
    [
        ("next: epochs: keep the backbone and train 6 epochs", ["epochs"]),
        ("next: FINE-TUNE THE BENCH: unfreeze all, 3 epochs", []),
        ("next: backbone swap: convnext_tiny", ["backbone"]),
        ("next: image size and epochs: 128 px", ["image-size", "epochs"]),
        ("Next: Learning Rate: 3e-4", ["fine-tune-depth"]),
    ],
)
def test_the_class_is_read_from_the_move_tag_only(brief: str, expected: list[str]) -> None:
    assert vl.classes_named(brief) == expected


def test_the_change_clause_drops_the_reason_so_a_quoted_value_is_not_a_proposal() -> None:
    brief = (
        "next: backbone: keep the recipe and swap the backbone to convnext_tiny (because "
        "resnet18 took 12s an epoch, so convnext_tiny fits the budget at about 126s)."
    )
    assert vl.change_clause(brief) == "keep the recipe and swap the backbone to convnext_tiny"
    assert vl.proposed_value("backbone", vl.change_clause(brief)) == "convnext_tiny"
    assert vl.missing_value(brief) is None
    # The same text read whole names two backbones and states no one value.
    assert vl.proposed_value("backbone", brief) is None


def test_the_clause_survives_the_other_shape_a_move_arrives_in() -> None:
    fallback = "next: epochs: resnet18 took 12s an epoch, so keep the recipe and train 6 epochs."
    assert vl.proposed_value("epochs", vl.change_clause(fallback)) == 6
    assert vl.proposed_value("epochs", vl.change_clause(LIVE_BRIEF_2)) == 6
    assert (
        vl.proposed_value("image-size", vl.change_clause("next: image-size: train at 128 px"))
        == 128
    )
    named = "next: epochs: retry that try as fit(backbone='resnet18', image_size=128, epochs=2)"
    assert vl.proposed_value("epochs", vl.change_clause(named)) == 2
    assert vl.proposed_value("image-size", vl.change_clause(named)) == 128


@pytest.mark.parametrize(
    ("move", "change"),
    [
        (
            "backbone: resnet18, because convnext_tiny at 160 px was over the serving budget.",
            "resnet18",
        ),
        ("backbone: use resnet50 because resnet18 did not beat the best so far.", "use resnet50"),
        (
            "image-size: 128, because the images are 256 px wide and the best trains at 64.",
            "128",
        ),
        (
            "augmentation: set augment to flip_crop, because only flip was used so far.",
            "set augment to flip_crop",
        ),
        ("epochs: 3 epochs were few because it still rose, so train 6 epochs", "train 6 epochs"),
        ("epochs: because it still rose, train 6 epochs", "train 6 epochs"),
        ("epochs: because it still rose, 6 epochs", "because it still rose, 6 epochs"),
        (
            "image-size: 224 px, because the photos are wide, and try 1 at 160 px still rose",
            "224 px",
        ),
        ("epochs: 6, because the loss still fell, and train time is short", "6"),
        ("image-size: 128, because of the size, and use of 64 px was too small", "128"),
        ("image-size: because 160 px loses the petals, try 224 px", "try 224 px"),
        ("epochs: because it still rose after 3 epochs, try 6 epochs", "try 6 epochs"),
        (
            "backbone: because resnet18 took 37s an epoch, swap the backbone to convnext_tiny",
            "swap the backbone to convnext_tiny",
        ),
    ],
    ids=[
        *("another network", "so far", "another size", "a so far alone", "so", "the reason first"),
        *("the reason first and no order", "try 1", "train time", "use of"),
        *("try a size", "try more epochs"),
        "the reason first with a network",
    ],
)
def test_the_clause_drops_a_reason_that_has_no_bracket(move: str, change: str) -> None:
    """17 of the 28 recorded briefs that gave the ladder's first reason left the bracket out."""
    assert vl.change_clause(f"next: {move}") == change
    assert vl.missing_value(f"next: {move}") is None


@pytest.mark.parametrize(
    "word",
    ["evaluate", "evaluation", "clipping", "train/val", "flip/rotation", "swing", "training"],
)
def test_an_english_word_names_no_model(word: str) -> None:
    assert vl.models_named(f"write torch code for {word} with pretrained weights") == []


@pytest.mark.parametrize(
    "name",
    [
        "maxvit_tiny_tf_224",
        "coatnet_0_rw_224",
        "convnextv2_tiny",
        "resnet34",
        "edgenext_small",
        "tf_efficientnetv2_s",
        "efficientnet_b0",
        "vit_base_patch16_224",
    ],
)
def test_every_pretrained_architecture_timm_ships_is_a_model(name: str) -> None:
    assert vl.models_named(f"fine-tune timm {name} on all layers") == [name]


def test_a_network_fit_already_trains_is_a_backbone_move_not_an_own_model_one() -> None:
    assert vl.models_named("swap the backbone to convnext_tiny") == []
    assert vl.models_named("write torch code for facebook/convnextv2-tiny-1k-224") == [
        "facebook/convnextv2-tiny-1k-224"
    ]


def test_an_own_model_move_naming_one_model_passes_and_a_doi_names_nothing() -> None:
    assert vl.missing_value(LIVE_BRIEF_OWN) is None
    assert vl.missing_value(LIVE_BRIEF_1) is not None  # two models, and no change stated
    assert vl.models_named("a finding <doi:10.3390/rs13030516> names efficientnet_b0") == [
        "efficientnet_b0"
    ]


def test_every_entry_the_ready_line_can_emit_passes_the_guard() -> None:
    """A ready entry reaches the model two ways: copied word for word, and as the
    harness's own fallback. The supervisor refusing its own line is the failure the
    skeptic measured, so every shape ready() can build is checked here."""
    best, own = first_try(), own_try()
    probe_cell, probe_payload = fit_cell(
        {**RECIPE, "unfreeze": "none", "epochs": 0}, [], 0.90, planned=0, start=BENCH
    )
    probe = experiment(
        [probe_cell, submit_cell(probe_payload)],
        "next: backbone: probe resnet18",
        0.90,
        carried=BASELINE,
    )
    overfit_cell, overfit_payload = fit_cell(RECIPE, [0.90, 0.95, 0.999], 0.955, start=BENCH)
    overfit = experiment(
        [overfit_cell, submit_cell(overfit_payload)],
        "next: backbone: fine-tune resnet18",
        0.955,
        carried=BASELINE,
    )
    cut_cell, cut_payload = fit_cell(
        {**RECIPE, "backbone": "convnext_tiny", "image_size": 128},
        [0.9, 0.95],
        0.97,
        planned=2,
        secs=150,
    )
    cut = experiment(
        [cut_cell, submit_cell(cut_payload)],
        "next: backbone: swap the backbone to convnext_tiny",
        0.975,
        carried=RECIPE,
    )
    oom = experiment(
        [
            {
                "code": "f = fit(image_size=384)",
                "stdout": "",
                "source": "agent",
                "error": "out of memory on mps at batch_size=128, image_size=384: halve one of them",
            }
        ],
        "next: image-size: keep the best and train at 384 px",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    failed_own = experiment(
        [
            {
                "code": "model = timm.create_model(NAME)",
                "stdout": "",
                "source": "agent",
                "error": "RuntimeError: shape mismatch",
            }
        ],
        "next: own-model: write torch code for efficientnet_b0",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    rising = first_try(trains=(0.80, 0.85, 0.95))
    cases: list[tuple[str, list[Experiment], Experiment | None, dict[str, Any]]] = [
        ("experiment 1", [], None, {"findings": FINDINGS}),
        ("experiment 1, no findings", [], None, {}),
        ("a fine-tune carried", [best], best, {"findings": FINDINGS, "median_width": 64}),
        ("a slow fine-tune", [first_try(secs=60)], first_try(secs=60), {"findings": FINDINGS}),
        ("a rising trail", [rising], rising, {}),
        ("an overfitting fine-tune", [overfit], overfit, {"findings": FINDINGS}),
        ("a linear probe", [probe], probe, {}),
        ("an own-code best", [own], own, {"findings": FINDINGS}),
        ("a budget cut", [best, cut], best, {"findings": FINDINGS}),
        ("out of memory", [best, oom], best, {"findings": FINDINGS}),
        ("a failed own try", [best, failed_own], best, {"findings": FINDINGS}),
        ("a number run", [best], best, {"task": "regression", "direction": "minimize"}),
    ]
    seen = 0
    for label, history, carried, kw in cases:
        items = ready_for(history, carried, **kw)
        assert items, f"{label} opens no lever"
        shapes = [f"next: {r.lever}: {r.move} (because {r.reason})." for r in items]
        fallback = vl.fallback_move(items)
        assert fallback is not None
        shapes.append(fallback[1])
        for text in shapes:
            seen += 1
            assert vl.classes_named(text)[:1] == [vl.lever_class(text)], f"{label}: {text}"
            assert vl.missing_value(text) is None, f"{label}: {text}"
    assert seen >= 30


def test_the_recorded_live_briefs_the_guard_should_pass_do() -> None:
    assert vl.missing_value(LIVE_BRIEF_2) is None
    assert vl.lever_class(LIVE_BRIEF_2) == "epochs"
    assert vl.missing_value(LIVE_BRIEF_OWN) is None
    assert vl.lever_class(LIVE_BRIEF_OWN) == "own-model"
    # The one the model wrote from a facts-only line is refused on purpose: it names two
    # models and no change at all. The nudge asks for one, and the retry passes.
    assert "exactly ONE model" in (vl.missing_value(LIVE_BRIEF_1) or "")


# ─── reading what a session printed ──────────────────────────────────────────


def test_the_first_pretrained_fit_moves_the_backbone_and_nothing_its_kind_change_implies() -> None:
    assert first_try().candidate.changes["levers_moved"] == ["backbone"]


def test_an_epochs_brief_whose_session_swapped_the_backbone_is_unmeasured() -> None:
    cells = [fit_cell({**RECIPE, "backbone": "resnet50"}, [0.9, 0.95, 0.97], 0.97, start=RECIPE)[0]]
    assert not vl.moved("epochs", cells, RECIPE)
    assert vl.moved("backbone", cells, RECIPE)


def test_a_second_fit_is_measured_against_what_it_started_from() -> None:
    first, first_payload = fit_cell(
        {**RECIPE, "epochs": 6}, [0.9, 0.92, 0.94, 0.95, 0.96, 0.97], 0.97, start=RECIPE
    )
    second, _ = fit_cell(
        {**RECIPE, "epochs": 6, "augment": "flip_crop"}, [0.9] * 6, 0.98, start=first_payload
    )
    assert vl.moved("epochs", [first, second], RECIPE)
    assert vl.moved("augmentation", [first, second], RECIPE)


def test_a_tagged_line_printed_by_a_cell_that_calls_no_helper_counts_for_nothing() -> None:
    forged, _ = fit_cell(
        {**RECIPE, "epochs": 6}, [0.9], 0.97, start=RECIPE, code="print('FIT ...')"
    )
    assert not vl.moved("epochs", [forged], RECIPE)


def test_an_errored_cell_is_not_evidence_but_its_out_of_memory_is() -> None:
    oom = {
        "code": "f = fit(image_size=384)",
        "stdout": "",
        "source": "agent",
        "error": "DeviceOutOfMemoryError: out of memory on mps at batch_size=64, image_size=384",
    }
    assert not vl.moved("image-size", [oom], RECIPE)
    assert "OUT OF MEMORY" in vl.evidence([oom], "accuracy")


def test_a_cell_that_raised_after_its_submit_keeps_the_submission_and_the_credit() -> None:
    """The host scores predictions.csv, which the helper wrote before the cell died, so
    dropping the payload would carry a recipe the run did not score."""
    won, payload = fit_cell(RECIPE, [0.9, 0.95, 0.97], 0.97, start=BASELINE)
    late = {
        "code": won["code"] + "\nsubmit(f)\nfit(image_size=224)",
        "stdout": won["stdout"] + "\nSUBMITTED " + json.dumps(payload),
        "source": "agent",
        "error": "DeviceOutOfMemoryError: out of memory on mps at batch_size=64, image_size=224",
    }
    clean = {**late, "error": None}
    assert vl.submitted([late]) == payload
    assert vl.moved_levers([late], BASELINE) == vl.moved_levers([clean], BASELINE)
    assert "backbone" in vl.moved_levers([late], BASELINE)
    # The fit that finished comes before the fit the memory refused.
    assert [t.kind for t in vl.tries([late])] == ["fit", "oom"]


def test_an_own_model_best_carries_its_code_and_a_fit_recipe_the_kernel_can_start_from() -> None:
    own = model_cell({"model": "efficientnet_b0", "image_size": 64, "epochs": 3, "val": 0.94})
    fit_line, _ = fit_cell(RECIPE, [0.9, 0.95, 0.97], 0.97, start=BASELINE)
    exp = experiment(
        [fit_line, own, submit_cell({"model": "efficientnet_b0", "image_size": 64, "epochs": 3})],
        "next: own-model: timm efficientnet_b0",
        0.978,
        carried=BASELINE,
    )
    assert vl.recipe_of(exp)["model"] == "efficientnet_b0"
    assert "model" not in vl.fit_recipe_of(exp)
    assert vl.fit_recipe_of(exp)["backbone"] == "resnet18"
    assert vl.fit_recipe_of(None) == {}


def test_own_code_measures_own_model_through_a_named_model_line() -> None:
    cells = [model_cell({"model": "timm/efficientnet_b0", "image_size": 64, "val": 0.97})]
    assert vl.moved("own-model", cells, RECIPE)
    assert not vl.moved("own-model", [model_cell({"val": 0.97})], RECIPE)


_VIT = {"model": "vit_base_patch16_224", "image_size": 224, "epochs": 2}
_SMOOTH = "next: regularisation: keep the recipe and add only label_smoothing=0.1."
_DROP = "next: regularisation: keep the recipe and change only drop_path_rate from 0 to 0.1."


def _fits(**changed: Any) -> dict[str, Any]:
    return fit_cell({**RECIPE, **changed}, [0.9], 0.97, start=RECIPE)[0]


def _owns(code: str = "evaluate(m)", **named: Any) -> dict[str, Any]:
    return {**model_cell({**_VIT, "val": 0.97, **named}), "code": code}


@pytest.mark.parametrize(
    ("brief", "cell", "carried", "ran"),
    [
        ("next: own-model: convnext_tiny.", _fits(backbone="convnext_tiny"), RECIPE, True),
        ("next: own-model: vit_small.", _fits(backbone="resnet50"), RECIPE, False),
        ("next: own-model: resnet18.", _fits(), RECIPE, False),
        (_SMOOTH, _owns(label_smoothing=0.1), _VIT, True),
        (_SMOOTH, _owns(), _VIT, False),
        (_SMOOTH, _owns(label_smoothing=0.1), {**_VIT, "label_smoothing": 0.1}, False),
        (_DROP, _owns("m = make(NAME, drop_path_rate=0.1)\nevaluate(m)"), _VIT, True),
        (_DROP, _owns(), _VIT, False),
        ("next: epochs: train 6 epochs.", _fits(augment="flip_crop"), RECIPE, False),
        ("next: look at it again.", _fits(augment="flip_crop"), RECIPE, True),
    ],
    ids=[
        *("its own model, trained by fit()", "another network than the one named", "the same one"),
        *("a setting the best does not name", "the setting never set", "the setting it has"),
        *("a setting only the code names", "nothing of it", "another lever", "a brief without one"),
    ],
)
def test_a_change_counts_as_run_however_the_session_ran_it(
    brief: str, cell: dict[str, Any], carried: dict[str, Any], ran: bool
) -> None:
    assert vl.change_ran(brief, [cell], carried) is ran


@pytest.mark.parametrize(
    ("move", "change"),
    [
        (
            "keep the recipe and change only drop_path_rate to 0.1, because its train loss fell to "
            "0.009, so the training set is nearly fit.",
            "keep the recipe and change only drop_path_rate to 0.1",
        ),
        (
            "the last fit was cut because 224 px is slow, so lower image_size to 128.",
            "lower image_size to 128.",
        ),
        ("train_acc still rose, so train 6 epochs, because it can.", "train 6 epochs"),
        (
            "resnet18 is small and train loss is high, so use convnext_tiny, because it is larger.",
            "use convnext_tiny",
        ),
    ],
)
def test_an_order_before_its_reason_is_the_change_whatever_follows(move: str, change: str) -> None:
    assert vl.change_clause(f"next: regularisation: {move}") == change


@pytest.mark.parametrize(
    ("move", "change"),
    [
        (
            "epochs: keep the recipe and, because training was still rising (0.90 -> 0.98), train "
            "6 epochs.",
            "keep the recipe and train 6 epochs.",
        ),
        (
            "backbone: the last try did well; because resnet18 took 37s an epoch, keep the recipe "
            "and swap the backbone to convnext_tiny.",
            "the last try did well, keep the recipe and swap the backbone to convnext_tiny.",
        ),
        (
            "image-size: use the best recipe and, because the images are 480 px wide, the best "
            "trains at 160 px and 224 px fits, train at 224 px.",
            "use the best recipe and train at 224 px.",
        ),
        (
            "epochs: the last fit was short because it still rose. Train 6 epochs.",
            "the last fit was short, Train 6 epochs.",
        ),
        (
            "image-size: keep the best and, because the photos are large and use 300 px, train at "
            "224 px.",
            "keep the best and train at 224 px.",
        ),
        ("image-size: 128, because the images are 256 px wide, the best trains at 64 px.", "128"),
        ("epochs: train 6 epochs, because it still rose, and keep the crop.", "train 6 epochs"),
    ],
    ids=[
        *("and, because", "a remark first", "a list of reasons", "a sentence each"),
        *("an order in the reason", "no change behind it", "a change before it"),
    ],
)
def test_a_reason_in_the_middle_goes_and_the_change_behind_it_stays(move: str, change: str) -> None:
    assert vl.change_clause(f"next: {move}") == change
    assert vl.missing_value(f"next: {move}") is None


def test_what_the_session_never_got_through_did_not_run() -> None:
    broken = {**_owns("m = make(NAME, drop_path_rate=0.1)"), "stdout": "", "error": "TypeError: no"}
    assert not vl.change_ran(_DROP, [broken, _owns()], _VIT)


def test_the_fit_line_names_the_budget_cut_the_trail_and_the_gap() -> None:
    cut = [
        fit_cell(
            {**RECIPE, "image_size": 224, "epochs": 3},
            [0.90, 0.999],
            0.955,
            planned=3,
            secs=230,
            start=RECIPE,
        )[0]
    ]
    line = vl.evidence(cut, "accuracy")
    assert "ran 2 of 3 epochs at 230s each" in line
    assert "STOPPED BY THE FIT BUDGET" in line
    assert "(still rising)" in line
    assert "train above val by 0.044" in line


def test_a_fit_that_ran_the_whole_plan_the_budget_shrank_was_not_stopped_by_it() -> None:
    """dl.plan_epochs lowers the epochs before epoch 1, so a fit that ran every epoch it
    planned can still have run fewer than the brief asked for. The Supervisor is told that a
    try the budget stopped opens its retry, and this one's is the same training again."""
    shrunk = [
        fit_cell(
            {**RECIPE, "epochs": 12}, [0.90, 0.95, 0.97], 0.97, planned=3, secs=150, start=RECIPE
        )[0]
    ]
    line = vl.evidence(shrunk, "accuracy")
    assert "ran 3 of 3 epochs at 150s each; planned 3 of the 12 asked; train_acc" in line
    assert "STOPPED" not in line


def test_a_still_rising_trail_needs_a_gain_worth_doubling_for() -> None:
    small = first_try(trains=(0.90, 0.95, 0.981))  # +0.031, EuroSAT's measured shape
    big = first_try(trains=(0.80, 0.85, 0.95))  # +0.10, Flowers102's
    assert "epochs" not in [r.lever for r in ready_for([small], small)]
    assert "epochs" in [r.lever for r in ready_for([big], big)]


# ─── what this run's numbers open ────────────────────────────────────────────


def test_a_budget_cut_opens_only_the_epochs_that_ran_on_the_recipe_that_was_cut() -> None:
    best = first_try()
    cut_cell, cut_payload = fit_cell(
        {**RECIPE, "backbone": "convnext_tiny", "image_size": 128},
        [0.9, 0.95],
        0.97,
        planned=3,
        secs=150,
    )
    cut = experiment(
        [cut_cell, submit_cell(cut_payload)],
        "next: backbone: swap the backbone to convnext_tiny",
        0.975,
        carried=RECIPE,
    )
    (repair,) = ready_for([best, cut], best)
    assert repair.lever == "epochs"
    # The coder starts from the carried best (resnet18, 3 epochs), so the repair has to
    # name the recipe that was cut or it repairs a recipe that never failed.
    assert "convnext_tiny" in repair.move
    assert "image_size=128" in repair.move
    assert vl.proposed_value("epochs", vl.change_clause(f"next: epochs: {repair.move}")) == 2


def _convnext_try(*, asked: int, planned: int, ran: int = 2) -> Experiment:
    """A fit of two epochs at 230 s each, as the budget left it."""
    recipe = {**RECIPE, "backbone": "convnext_tiny", "image_size": 128, "epochs": asked}
    cell, payload = fit_cell(recipe, [0.9, 0.95][:ran], 0.97, planned=planned, secs=230)
    return experiment(
        [cell, submit_cell(payload)],
        "next: backbone: swap the backbone to convnext_tiny",
        0.975,
        carried=RECIPE,
    )


def test_a_fit_whose_epochs_were_cut_before_it_began_is_not_ordered_again() -> None:
    """It ran all it had planned, its learning rate over those epochs too, so the epochs that
    fit are the training the run already has. A fit stopped part way is still ordered."""
    best = first_try()
    found = {"findings": FINDINGS}

    shrunk = _convnext_try(asked=6, planned=2)
    whole = _convnext_try(asked=2, planned=2)
    assert ready_for([best, shrunk], best, **found) == ready_for([best, whole], best, **found)
    assert [r.lever for r in ready_for([best, shrunk], best, **found)] == ["own-model"]

    for asked, planned in ((3, 3), (6, 3)):
        (retry,) = ready_for([best, _convnext_try(asked=asked, planned=planned)], best, **found)
        assert vl.entry_text(retry) == (
            "epochs: retry that try as fit(backbone='convnext_tiny', image_size=128, epochs=2), "
            f"the epochs that fit (because the last fit ran 2 of the {asked} epochs it asked for "
            "before the budget cut it)"
        )


@pytest.mark.parametrize(
    ("marks", "network", "why"),
    [
        ({"over_budget": 24.53}, "resnet18", "resnet18 at 64 px was over the serving budget"),
        ({}, "resnet50", "resnet18 at 64 px did not beat the best so far"),
        (
            {"critic_rejected": "leak: it reads y"},
            "resnet18",
            "no pretrained model has scored this run",
        ),
    ],
    ids=["over the budget", "it lost", "its score is no result"],
)
@pytest.mark.parametrize("from_zero", [False, True], ids=["no best", "a network from zero"])
def test_a_pretrained_network_that_scored_is_named_with_what_it_lacked(
    from_zero: bool, marks: dict[str, Any], network: str, why: str
) -> None:
    lost = first_try()
    lost.candidate.changes.update(marks)
    best = stack_try(score=0.98) if from_zero else None

    line = vl.ready_line(ready_for([lost, best] if best else [lost], best))

    assert line == (
        f"Levers ready now: backbone: fine-tune {network} through fit(), all layers, 3 epochs, at "
        f"the session image size (because {why})."
    )


_BROKE = "finds clearly fewer with label = melanoma than the base"


def _out(network: str, score: float = 0.999, **recipe: Any) -> Experiment:
    """A pretrained network that scored high and that a bar threw out."""
    cell, payload = fit_cell({**RECIPE, "backbone": network, **recipe}, [0.9, 0.95, 0.97], 0.98)
    tried = experiment(
        [cell, submit_cell(payload)], f"next: backbone: {network}", score, carried=BASELINE
    )
    tried.candidate.changes["failed_eval"] = _BROKE
    return tried


@pytest.mark.parametrize("from_zero", [False, True], ids=["no best", "a network from zero"])
def test_after_a_network_a_bar_threw_out_the_line_offers_the_next_one(from_zero: bool) -> None:
    """The same network again would be the same training, and the guard refuses it. Beside a best,
    two in a row close the class."""
    best = stack_try(score=0.98) if from_zero else None
    history = [best] if best else []

    offered = []
    for network in ("resnet18", "resnet50", "convnext_tiny"):
        history.append(_out(network))
        offered.append(vl.ready_line(ready_for(history, best)))

    why = f"at 64 px was thrown out: it {_BROKE}"
    move = "through fit(), all layers, 3 epochs, at the session image size"
    none = "Levers ready now: none; no lever's evidence fires on this run's numbers."
    last = f"Levers ready now: backbone: fine-tune convnext_tiny {move} (because resnet50 {why})."
    assert offered == [
        f"Levers ready now: backbone: fine-tune resnet50 {move} (because resnet18 {why}).",
        none if from_zero else last,
        none,
    ]


def test_a_bar_is_named_only_where_the_price_was_no_reason() -> None:
    dear = _out("resnet18")
    dear.candidate.changes["over_budget"] = 24.53
    (entry,) = ready_for([dear], None)
    assert entry.reason == "resnet18 at 64 px was over the serving budget"


@pytest.mark.parametrize("carried", [True, False], ids=["after a best", "with no best"])
def test_a_value_a_bar_threw_out_is_not_ordered_again(carried: bool) -> None:
    """It scored higher than the best, and that is no win."""
    best = _out("resnet50", image_size=160) if carried else None
    if best is not None:
        del best.candidate.changes["failed_eval"]
    history = [*([best] if best else []), _out("resnet18"), _out("resnet50", image_size=128)]
    for brief, value in (
        ("next: backbone: swap the backbone to resnet18", "backbone=resnet18"),
        ("next: image-size: keep the best and train at 128 px", "image_size=128"),
    ):
        assert vl.measured_lost(brief, history, best, "maximize") == (
            f"{value} was already submitted this run and thrown out: it {_BROKE}"
        )
    other = "next: backbone: swap the backbone to convnext_tiny"
    assert vl.measured_lost(other, history, best, "maximize") is None


def test_a_size_a_bar_threw_out_on_another_network_can_be_ordered() -> None:
    best = first_try()
    history = [best, _out("resnet50", image_size=128)]
    order = "next: image-size: keep the best and train at 128 px"
    assert vl.measured_lost(order, history, best, "maximize") is None


def test_with_no_best_a_size_is_spent_on_the_network_that_the_order_names() -> None:
    """Every try was thrown out, and only one network was trained at 128 px."""
    history = [_out("resnet18"), _out("resnet50"), _out("resnet18", image_size=128)]
    order = "next: image-size: fine-tune {} through fit(), all layers, at 128 px"
    assert vl.measured_lost(order.format("resnet50"), history, None, "maximize") is None
    assert vl.measured_lost(order.format("resnet18"), history, None, "maximize") == (
        f"image_size=128 was already submitted this run and thrown out: it {_BROKE}"
    )


def test_two_tries_a_bar_threw_out_close_their_class_whatever_they_scored() -> None:
    """Both score over the best, and a finding names a third model of the class."""
    best = first_try()
    history = [best, own_try("mobilenetv3_small_100", 0.99), own_try("resnet26", 0.995)]

    def levers() -> list[str]:
        return [r.lever for r in ready_for(history, best, findings=FINDINGS)]

    assert "own-model" in levers()
    for tried in history[1:]:
        tried.candidate.changes["failed_eval"] = _BROKE
    assert "own-model" not in levers()


def test_the_supervisor_briefs_the_next_network_after_one_a_bar_threw_out() -> None:
    """The model asks for the network that was thrown out, is told so, and asks for it again."""
    again = "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs"
    client = Scripted(again, again)

    decision = vision_supervisor(client).decide(
        data_summary="d",
        baseline=baseline_result(),
        history=[_out("resnet18")],
        carried_best=None,
        this_run=[_out("resnet18")],
    )

    told = client.seen[1][0][-1].content
    assert f"backbone=resnet18 was already submitted this run and thrown out: it {_BROKE}" in told
    assert "next: backbone: fine-tune resnet50 through fit()" in decision.brief


def test_each_pretrained_network_is_the_first_one_once_at_the_sessions_size() -> None:
    """One whose try broke has had its repair, so the ladder goes on to the next as well."""

    def lost(network: str, size: int = 64) -> Experiment:
        recipe = {**RECIPE, "backbone": network, "image_size": size}
        cell, payload = fit_cell(recipe, [0.9, 0.95, 0.97], 0.93)
        return experiment(
            [cell, submit_cell(payload)], f"next: backbone: {network}", 0.93, carried=BASELINE
        )

    def ordered(tried: list[Experiment]) -> list[str]:
        moves = [r.move for r in ready_for(tried, None, default_size=64)]
        return [str(vl.proposed_value("backbone", move)) for move in moves]

    broke = experiment([], "next: backbone: resnet18", None, carried={}, error="it broke")
    elsewhere = lost("resnet18", 128)
    assert ordered([elsewhere]) == ["resnet18"]
    assert ordered([broke, elsewhere]) == ["resnet50"]
    assert ordered([lost("resnet18")]) == ["resnet50"]
    assert ordered([lost("resnet50"), lost("resnet18")]) == ["convnext_tiny"]
    assert ordered([lost(b) for b in ("resnet18", "resnet50", "convnext_tiny")]) == []


def test_the_last_pretrained_network_is_the_one_named() -> None:
    """An own network may be handed in with no size, and a try with no score names nothing."""
    first, own = first_try(), own_try()
    del own.candidate.changes["recipe"]["image_size"]
    for dear in (first, own):
        dear.candidate.changes["over_budget"] = 24.53
    died = experiment([], "next: backbone: resnet50", None, carried={}, error="the session died")
    died.candidate.changes["recipe"] = {**RECIPE, "backbone": "resnet50"}

    reasons = [r.reason for r in ready_for([first, own, died, died], None)]

    assert reasons == ["efficientnet_b0 was over the serving budget"]


@pytest.mark.parametrize(
    "marks", [{"over_budget": 24.53}, {}], ids=["over the budget", "it did not win"]
)
@pytest.mark.parametrize("network", ["resnet18", "convnext_tiny"])
def test_the_ladders_entry_reads_the_same_without_its_bracket(
    network: str, marks: dict[str, Any]
) -> None:
    """The network and the size in the reason are not the ones the move trains."""
    recipe = {**RECIPE, "backbone": network, "image_size": 128}
    cell, payload = fit_cell(recipe, [0.9, 0.95, 0.97], 0.93)
    lost = experiment(
        [cell, submit_cell(payload)], f"next: backbone: {network}", 0.93, carried=BASELINE
    )
    lost.candidate.changes.update(marks)

    (entry,) = ready_for([lost], None)

    for brief in (
        f"next: {vl.entry_text(entry)}.",
        f"next: backbone: {entry.move}, because {entry.reason}.",
        f"next: backbone: resnet18, because {entry.reason}.",
    ):
        assert vl.missing_value(brief) is None
        assert vl.brief_recipe(brief, {}, 64) == {"backbone": "resnet18", "image_size": 64}
        assert vl.entry_recipe(entry, {}, 64) == {"backbone": "resnet18", "image_size": 64}


def test_an_out_of_memory_fit_opens_its_own_retry_with_a_smaller_batch() -> None:
    best = first_try()
    oom = experiment(
        [
            {
                "code": "f = fit(backbone='convnext_tiny')",
                "stdout": "",
                "source": "agent",
                "error": "out of memory on mps at batch_size=128, image_size=384: halve one of them",
            }
        ],
        "next: backbone: keep the recipe and swap the backbone to convnext_tiny",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    (repair,) = ready_for([best, oom], best)
    assert repair.lever == "backbone"
    assert "convnext_tiny" in repair.move
    assert "batch_size=64" in repair.move


def test_an_out_of_memory_the_session_recovered_from_opens_the_ladder_not_a_repair() -> None:
    best = first_try()
    oom_cell = {
        "code": "f = fit(image_size=384)",
        "stdout": "",
        "source": "agent",
        "error": "out of memory on mps at batch_size=64, image_size=384",
    }
    won_cell, won_payload = fit_cell(
        {**RECIPE, "image_size": 128}, [0.9, 0.95, 0.97], 0.98, start=RECIPE
    )
    recovered = experiment(
        [oom_cell, won_cell, submit_cell(won_payload)],
        "next: image-size: keep the best and train at 128 px",
        0.987,
        carried=RECIPE,
    )
    items = ready_for([best, recovered], recovered)
    assert items
    assert not any("out of memory" in r.reason for r in items)


def test_a_failed_own_code_try_is_counted_as_tried_so_it_cannot_reopen_for_ever() -> None:
    best = first_try()
    failed = experiment(
        [
            {
                "code": "model = timm.create_model(NAME)",
                "stdout": "",
                "source": "agent",
                "error": "RuntimeError: shape mismatch",
            }
        ],
        "next: own-model: write torch code for efficientnet_b0 with pretrained weights",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    (repair,) = ready_for([best, failed], best, findings=FINDINGS)
    assert repair.lever == "backbone"  # the failure's own repair, once
    # Two experiments spent on own-model without beating the best close the class.
    assert "own-model" not in [
        r.lever for r in ready_for([best, failed, failed], best, findings=FINDINGS)
    ]
    # And once the run moves on, the model that failed is not offered a third time: the
    # other name in the finding is.
    later = first_try(score=0.9790)
    own = [
        r
        for r in ready_for([failed, best, later], later, findings=FINDINGS)
        if r.lever == "own-model"
    ]
    assert own
    assert "efficientnet_b0" not in own[0].move


def test_two_experiments_spending_one_class_without_beating_the_best_close_it() -> None:
    best = first_try()
    losers = []
    for backbone in ("resnet50", "convnext_tiny"):
        cell, payload = fit_cell(
            {**RECIPE, "backbone": backbone}, [0.9, 0.95, 0.97], 0.95, secs=45, start=RECIPE
        )
        losers.append(
            experiment(
                [cell, submit_cell(payload)], f"next: backbone: {backbone}", 0.95, carried=RECIPE
            )
        )
    assert "backbone" not in [r.lever for r in ready_for([best, *losers], best)]


def test_capacity_opens_only_when_the_seconds_per_epoch_leave_room() -> None:
    fast = first_try()
    assert "backbone" in [r.lever for r in ready_for([fast], fast)]
    slow = first_try(secs=60)
    levers = [r.lever for r in ready_for([slow], slow)]
    assert "backbone" not in levers
    assert "image-size" not in levers


def test_label_smoothing_never_opens_for_a_number_and_a_citation_is_not_a_model() -> None:
    cell, payload = fit_cell(RECIPE, [0.95, 0.99, 0.999], 0.955, start=BENCH)
    best = experiment(
        [cell, submit_cell(payload)],
        "next: backbone: resnet18",
        9.1,
        carried=BASELINE,
        metric="rmse",
        direction="minimize",
    )
    items = ready_for([best], best, task="regression", direction="minimize", findings=FINDINGS)
    levers = {r.lever: r for r in items}
    assert "regularisation" not in levers
    assert "efficientnet_b0" in levers["own-model"].reason
    assert "3390" not in vl.ready_line(items)


def test_an_own_code_best_still_opens_levers_from_what_its_model_line_carried() -> None:
    own = own_try()
    levers = {r.lever for r in ready_for([own], own, findings=FINDINGS)}
    assert {"image-size", "epochs", "own-model"} <= levers


def test_measured_lost_and_banked_read_the_clause_and_the_direction() -> None:
    cell, payload = fit_cell({**RECIPE, "epochs": 3}, [0.9, 0.95, 0.97], 0.97, start=RECIPE)
    best = experiment(
        [cell, submit_cell(payload)], "b", 8.9, carried=RECIPE, metric="rmse", direction="minimize"
    )
    lost_cell, lost_payload = fit_cell({**RECIPE, "epochs": 6}, [0.9] * 6, 0.97, start=RECIPE)
    lost = experiment(
        [lost_cell, submit_cell(lost_payload)],
        "l",
        9.8,
        carried=RECIPE,
        metric="rmse",
        direction="minimize",
    )
    brief = "next: epochs: keep the recipe and train 6 epochs"
    assert vl.measured_lost(brief, [lost, best], best, "minimize")
    assert vl.measured_lost(brief, [lost, best], best, "maximize") is None
    assert vl.banked("next: epochs: keep the recipe and train 3 epochs", best)


def _session(
    lever: str, *fits: dict[str, Any], score: float = 0.9700, secs: int = 12, **marks: Any
) -> Experiment:
    """A try on RECIPE briefed for this class. Its session ran these fits, each RECIPE with one
    change, and handed the last one in; with no fit it broke. Training sits above validation
    and still rises at the last epoch, so the ladder has every class to offer."""
    cells = []
    for change in fits:
        recipe = {**RECIPE, **change}
        rise = [0.80, *[0.85] * (recipe["epochs"] - 2), 0.95]
        cell, payload = fit_cell(recipe, rise, 0.90, secs=secs, start=RECIPE)
        cells.append(cell)
    cells += [submit_cell(payload)] if fits else []
    move = {
        "epochs": "train 6 epochs",
        "augmentation": "set augment to flip_crop",
        "regularisation": "set label_smoothing to 0.1",
    }.get(lever, "")
    exp = experiment(
        cells,
        f"next: {lever}: {move}",
        score if fits else None,
        carried=RECIPE,
        error=None if fits else "the session broke",
    )
    exp.candidate.changes.update(marks)
    return exp


def _offered(history: list[Experiment], best: Experiment) -> list[str]:
    return [entry.lever for entry in ready_for(history, best)]


_VALUES = [
    ("epochs", {"epochs": 6}),
    ("augmentation", {"augment": "flip_crop"}),
    ("regularisation", {"label_smoothing": 0.1}),
]


@pytest.mark.parametrize(("lever", "change"), _VALUES)
def test_a_value_that_was_tried_and_lost_is_not_ordered_again(
    lever: str, change: dict[str, Any]
) -> None:
    """The guard refuses the first two in a model's own brief, and the harness then ordered
    them itself. A try of another class in between reopens nothing."""
    best, other = _session("backbone", {}, score=0.9785), _session("fine-tune-depth", {"lr": 1e-4})
    assert lever in _offered([best], best)

    lost, same = _session(lever, change), _session(lever, change, score=0.9785)
    thrown_out = _session(lever, change, score=0.9900, failed_eval="finds 3 of 40")
    for tried in (lost, same, thrown_out):
        assert lever not in _offered([best, tried], best)
        assert lever not in _offered([best, tried, other], best)


@pytest.mark.parametrize(("lever", "change"), _VALUES)
def test_a_value_a_session_trained_with_and_left_out_is_not_ordered(
    lever: str, change: dict[str, Any]
) -> None:
    best = _session("backbone", change, {}, score=0.9785)
    assert lever not in _offered([best], best)

    elsewhere = _session("backbone", {**change, "backbone": "resnet50"}, {}, score=0.9785)
    assert lever in _offered([elsewhere], elsewhere)


@pytest.mark.parametrize(("lever", "change"), _VALUES)
@pytest.mark.parametrize("score", [0.9400, 0.9750], ids=["it lost", "it won there"])
def test_what_a_value_did_on_another_network_is_not_held_against_the_new_best(
    lever: str, change: dict[str, Any], score: float
) -> None:
    first, best = _session("backbone", {}), _session("backbone", {"backbone": "x3d"}, score=0.98)
    tried = _session(lever, change, score=score)
    assert lever in _offered([first, tried, best], best)
    if lever != "regularisation":  # a smoothing of its own the model may order again
        again = str(tried.hypothesis)
        assert vl.measured_lost(again, [first, tried, best], best, "maximize") is None
        held = vl.measured_lost(again, [first, tried], first, "maximize")
        assert (held is not None) is (score < 0.97)


@pytest.mark.parametrize("lever", ["epochs", "augmentation", "regularisation"])
def test_a_value_whose_try_broke_is_not_ordered_again(lever: str) -> None:
    best, other = _session("backbone", {}, score=0.9785), _session("fine-tune-depth", {"lr": 1e-4})
    assert lever not in _offered([best, _session(lever), other], best)
    another = _session("image-size")
    assert lever in _offered([best, another, other], best)


@pytest.mark.parametrize(("lever", "change"), _VALUES)
def test_a_value_that_won_but_was_over_the_serving_budget_stays_on_offer(
    lever: str, change: dict[str, Any]
) -> None:
    """Recorded: six epochs beat the best at 128 px, over the budget. Ordered again they won
    the run at 64 px."""
    best = _session("backbone", {}, score=0.9785)
    dear = _session(lever, {**change, "image_size": 128}, score=0.9900, over_budget=36.79)
    assert lever in _offered([best, dear, _session("fine-tune-depth", {"lr": 1e-4})], best)


def test_on_an_error_a_value_lost_where_it_scored_higher() -> None:
    best, more = _session("backbone", {}, score=8.9), _session("epochs", {"epochs": 6}, score=9.8)
    less = _session("epochs", {"epochs": 6}, score=8.1, over_budget=36.79)
    kinds = {"task": "regression", "direction": "minimize"}
    assert "epochs" not in [r.lever for r in ready_for([best, more], best, **kinds)]
    assert "epochs" in [r.lever for r in ready_for([best, less], best, **kinds)]


def test_epochs_a_fit_never_got_to_are_still_on_offer() -> None:
    short = fit_cell({**RECIPE, "epochs": 6}, [0.8, 0.95], 0.90, planned=2, start=RECIPE)[0]
    best = _session("backbone", {}, score=0.9785)
    best.candidate.changes["cells"].insert(0, short)
    assert "epochs" in _offered([best], best)


def test_every_layer_is_ordered_once_on_the_network_and_size_the_best_trains_in_part() -> None:
    best = _session("fine-tune-depth", {"unfreeze": "head"}, score=0.9785)
    assert "fine-tune-depth" in _offered([best], best)

    larger = _session("image-size", {"image_size": 128})
    stronger = _session("backbone", {"backbone": "resnet50"})
    assert "fine-tune-depth" in _offered([best, larger, stronger], best)
    for spent in (_session("backbone", {}), _session("fine-tune-depth")):
        assert "fine-tune-depth" not in _offered([best, spent, larger], best)


# ─── the two layer classes, and the user ask that opens them ─────────────────


@pytest.mark.parametrize(
    "ask",
    [
        "never build a network from scratch",
        "don't use dropout 0.5",
        "don't use dropout(0.5) on the head",
        "don't use efficientnet_b0",
        "no custom CNN this run",
        f"stop trying {STACK}",
        f"avoid a head like {HEAD}",
    ],
)
def test_an_ask_that_says_no_opens_nothing(ask: str) -> None:
    """The blocker a skeptic measured: word matching read "never build a network from
    scratch" as a request for one, and put it first. A refusal anywhere shuts the lot."""
    best = first_try()
    assert [r.lever for r in ready_for([best], best, asks=ask)] == [
        r.lever for r in ready_for([best], best)
    ]


@pytest.mark.parametrize(
    "ask",
    [
        "try a CNN 5 layers deep",
        "a CNN (2015) is what the paper used",
        "go back to simple_cnn 64px",
        "run a linear probe first",
        "please aim for better accuracy",
        "conv is fine but watch the budget",
        # A fine-tune-depth ask in plain English: "head with" is two ordinary words.
        "train more than the head with a lower learning rate",
        "unfreeze more than the head with lr 1e-4",
    ],
)
def test_prose_is_not_a_layer_stack(ask: str) -> None:
    """Strict reading for an ask: prose that merely says the word must open nothing, or
    the run trains a one-layer width-5 network and calls the ask spent."""
    best = first_try()
    items = ready_for([best], best, asks=ask)
    assert not [r for r in items if r.lever in vl.LAYER_LEVERS]
    assert vl.ask_note(ask) == ("", "")


def test_an_ask_leads_the_line_only_when_the_user_wrote_the_stack() -> None:
    """An ask with a stack is the user's own choice, so it leads and may become the
    harness's brief. A vague ask only gets the example stack, which nobody chose: it
    steers the model from the back of the line and never becomes the fallback."""
    best = first_try()
    wrote = ready_for([best], best, asks=f"please try {STACK}")
    assert wrote[0].lever == "layer-stack"
    assert wrote[0].stack == STACK
    assert (vl.fallback_move(wrote) or ("", ""))[0] == "evidence: layer-stack"

    vague = ready_for([best], best, asks="build a network from scratch")
    assert vague[-1].lever == "layer-stack"
    assert vague[0].lever != "layer-stack"
    assert (vl.fallback_move(vague) or ("", ""))[0] != "evidence: layer-stack"


def test_an_ask_buys_one_experiment_per_class_whatever_stack_ran() -> None:
    """The ask is a fact, not a pin: once an experiment it steered has spent the class,
    the run's own closed rule decides, even when the model ran a different stack."""
    best = first_try()
    ask = f"please try {STACK}"
    other = stack_try("conv(64) pool conv(128) pool linear(256)", 0.90, guidance=ask)
    assert "layer-stack" in [r.lever for r in ready_for([best], best, asks=ask)]
    assert "layer-stack" not in [r.lever for r in ready_for([best, other], best, asks=ask)]


def test_the_headline_ask_runs_as_one_experiment_and_the_gate_credits_the_head() -> None:
    """resnet50 plus a head plus the last block is three classes, and a brief may name
    one. So it is ONE custom-head entry that carries the backbone and the depth, and the
    fit it asks for has to credit custom-head or the try lands unmeasured."""
    best = first_try()
    note, said = typed(HEADLINE_ASK)
    assert f"read head {HEAD}; it opens the next experiment" == said
    items = ready_for([best], best, asks=note)
    (entry,) = [r for r in items if r.lever in vl.LAYER_LEVERS]
    assert entry.lever == "custom-head"
    assert all(word in entry.move for word in ("resnet50", "last_block", HEAD))
    assert vl.brief_call(f"next: custom-head: {entry.move} (because {entry.reason}).") == (
        'fit(backbone=\'resnet50\', head=[("linear", 512), ("dropout", 0.5)], '
        "unfreeze='last_block')"
    )
    ran = head_try()
    assert "custom-head" in ran.candidate.changes["levers_moved"]


# ─── what the stored note carries, which is all the ladder reads ─────────────

# The two asks a skeptic typed: the refusal and the opener both sit past the clip.
_BANNED = (
    f"{STACK} is the shape the paper uses and I would like to see it tried on this dataset "
    "at some point in the future when we have more compute available on the laptop, but "
    "never build it from scratch now"
)
_VAGUE_LATE = (
    "the backbone swaps keep landing in the same place and the images here are tiny "
    "thumbnails so imagenet features are probably a poor match for them, which makes me "
    "think the right move is to just build a custom cnn from scratch and see what happens"
)


def test_a_no_word_the_clip_ate_still_shuts_every_lever() -> None:
    """The blocker: the reader saw "never", the stored note did not, and the ban opened
    the lever it bans and led the line."""
    best = first_try()
    note, said = typed(_BANNED)
    assert "never" not in note.split("]", 1)[1]
    assert "opens no lever" in said
    assert not [r for r in ready_for([best], best, asks=note) if r.lever in vl.LAYER_LEVERS]


def test_a_refused_ask_names_the_word_that_refused_it() -> None:
    """The stack is read and valid; the "do not" is about the epochs. Refusing is the
    safe direction, but the line said the user's words were a limit on the layers."""
    best = first_try()
    note, said = typed(f"use layers {STACK}, do not go above 10 epochs")
    assert "'do not'" in said
    assert "opens no lever" in said
    assert not [r for r in ready_for([best], best, asks=note) if r.lever in vl.LAYER_LEVERS]


def test_a_vague_ask_the_clip_ate_still_opens_the_example_stack() -> None:
    """The words that opened it sat past the clip, so the promise in the reply was kept
    by nothing."""
    best = first_try()
    note, said = typed(_VAGUE_LATE)
    assert "from scratch" not in note.split("]", 1)[1]
    assert "it opens the next experiment" in said
    (entry,) = [r for r in ready_for([best], best, asks=note) if r.lever in vl.LAYER_LEVERS]
    assert (entry.lever, entry.invented) == ("layer-stack", True)


@pytest.mark.parametrize(
    ("ask", "lever", "stack"),
    [
        (STACK, "layer-stack", STACK),
        ("conv(32) pool conv(64) pool conv(128) pool", "layer-stack", None),
        (f"{HEAD} on resnet50", "custom-head", HEAD),
        (f"{HEAD} head on resnet50, last block", "custom-head", HEAD),
    ],
)
def test_an_ask_that_opens_with_its_stack_opens_that_stack_once(
    ask: str, lever: str, stack: str | None
) -> None:
    """Typing the stack first is how a stack gets typed. Reading the stored mark and the
    words it stands for as one run merged the two and trained a doubled network."""
    best = first_try()
    note, said = typed(ask)
    (entry,) = [r for r in ready_for([best], best, asks=note) if r.lever in vl.LAYER_LEVERS]
    assert (entry.lever, entry.stack) == (lever, stack or ask)
    assert f"read {entry.stack}" in said.replace("layers ", "").replace("head ", "")


def test_a_no_word_in_another_note_does_not_kill_the_ask() -> None:
    """Notes are judged one at a time: the batch reaches the ladder as one joined string,
    and a "no hurry" typed after a stack used to shut the stack."""
    best = first_try()
    ask, _ = typed(f"build a cnn from scratch {STACK}")
    polite, _ = typed("no rush, take your time")
    (entry,) = [
        r for r in ready_for([best], best, asks=f"{ask}; {polite}") if r.lever in vl.LAYER_LEVERS
    ]
    assert entry.stack == STACK


def test_a_short_earlier_note_does_not_make_a_later_ask_dead() -> None:
    """The spend was a substring test, so one earlier "please" killed every later ask
    that held the word, with the reply still promising an experiment."""
    best = first_try()
    earlier = head_try("linear(256) dropout(0.2)")
    earlier.candidate.changes["user_guidance"] = "please"
    note, said = typed(f"use resnet50 with a head of {HEAD} please", [best, earlier], best)
    assert "it opens the next experiment" in said
    assert "custom-head" in [r.lever for r in ready_for([best, earlier], best, asks=note)]


def test_a_stack_the_grammar_refuses_opens_nothing_at_all() -> None:
    """The refusal reached the user and the example stack opened behind it, so the run
    proposed a network nobody had written."""
    best = first_try()
    fifteen = (
        "build from scratch conv(32) pool conv(64) pool conv(96) pool conv(128) pool "
        "conv(160) pool conv(192) pool conv(256) linear(512) linear(256)"
    )
    note, said = typed(fifteen)
    assert "refused it" in said
    assert not [r for r in ready_for([best], best, asks=note) if r.lever in vl.LAYER_LEVERS]


def test_a_head_whose_number_is_out_of_range_gets_a_line_of_its_own() -> None:
    """A concrete head that fails a bound is the case where "why nothing opened" is worth
    most, and it was the one case that printed nothing at all."""
    note, said = typed("put linear(4096) dropout(0.5) on resnet50")
    assert "refused it" in said
    assert "2048" in said
    assert note.startswith("[ask: none]")


def test_an_ask_already_tried_says_so_instead_of_promising_an_experiment() -> None:
    best = first_try()
    ran = head_try()
    note, said = typed(f"use a head of {HEAD}", [best, ran], best)
    assert "already tried" in said
    assert not [r for r in ready_for([best, ran], best, asks=note) if r.lever in vl.LAYER_LEVERS]


def test_a_bare_last_block_ask_opens_the_depth_it_names() -> None:
    """The three plain words an ask may use are "from scratch", "custom head" and "last
    block". The third opened nothing and printed nothing."""
    best = first_try()
    note, said = typed("train only the last block")
    assert "it opens the next experiment" in said
    (entry,) = [r for r in ready_for([best], best, asks=note) if r.lever == "fine-tune-depth"]
    assert "last_block" in entry.move
    brief = f"next: fine-tune-depth: {entry.move} (because {entry.reason})."
    assert vl.missing_value(brief) is None


def test_a_failed_layer_try_that_named_no_stack_is_not_a_layer_repair() -> None:
    """A layer entry with no stack is a layer class the stack guard cannot judge, and it
    would let the next brief name any network at all."""
    best = first_try()
    failed = experiment(
        [{"code": "f = fit()", "stdout": "", "source": "agent", "error": "boom"}],
        "next: layer-stack: build a deeper cnn",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    (repair,) = ready_for([best, failed], best)[:1]
    assert repair.lever not in vl.LAYER_LEVERS
    assert repair.stack == ""


def test_a_last_block_best_is_not_described_as_training_the_head_only() -> None:
    """`unfreeze` gained a third value, and the reason read two ways before it."""
    ran = head_try()
    (depth,) = [r for r in ready_for([ran], ran) if r.lever == "fine-tune-depth"]
    assert depth.reason == "the best trains the last stage and the head"


def test_a_from_zero_fit_credits_the_stack_and_leaves_the_backbone_untouched() -> None:
    assert stack_try().candidate.changes["levers_moved"] == ["layer-stack"]


def test_two_losing_stack_tries_close_the_stack_and_leave_the_backbone_open() -> None:
    best = first_try()
    two = [stack_try(STACK, 0.90), stack_try("conv(64) pool conv(128) pool linear(256)", 0.91)]
    levers = [r.lever for r in ready_for([best, *two], best)]
    assert "layer-stack" not in levers
    assert "backbone" in levers


@pytest.mark.parametrize("kind", ["out of memory", "a crash"])
def test_the_repair_for_a_failed_stack_try_keeps_the_stack_and_nothing_else(kind: str) -> None:
    """The carried best is the pretrained network, not the try that failed, so a repair
    built from it would retrain a from-zero net for three epochs at its backbone."""
    best = first_try()
    error = (
        "out of memory on mps at batch_size=64, image_size=64: halve one of them"
        if kind == "out of memory"
        else "RuntimeError: Given groups=1, expected input to have 3 channels"
    )
    failed = experiment(
        [{"code": "f = fit(layers=[...])", "stdout": "", "source": "agent", "error": error}],
        f"next: layer-stack: train a network from zero through fit(), with layers {STACK}",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    (repair,) = ready_for([best, failed], best)[:1]
    assert repair.lever == "layer-stack"
    assert "epochs=" not in repair.move
    assert "backbone=" not in repair.move
    assert repair.stack == STACK
    if kind == "out of memory":
        assert "add a pool after the first conv" in repair.move


def test_every_layer_entry_the_ready_line_can_emit_names_a_stack_the_guard_accepts() -> None:
    """A brief copied from an entry has to clear the stack guard, or the harness refuses
    its own line and the entry stays untried and reopens for ever."""
    best = first_try()
    failed = experiment(
        [{"code": "f = fit(head=[...])", "stdout": "", "source": "agent", "error": "boom"}],
        f"next: custom-head: keep the recipe and set head to {HEAD}",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    cases = [
        ("a written stack", [best], best, {"asks": f"please try {STACK}"}),
        ("a vague from-zero ask", [best], best, {"asks": "build a network from scratch"}),
        ("a written head", [best], best, {"asks": HEADLINE_ASK}),
        ("a vague head ask", [best], best, {"asks": "give it a bigger head"}),
        ("a failed head try", [best, failed], best, {}),
    ]
    seen = 0
    for label, history, carried, kw in cases:
        items = ready_for(history, carried, **kw)
        layer = [r for r in items if r.lever in vl.LAYER_LEVERS]
        assert layer, f"{label} opens no layer lever"
        for entry in layer:
            seen += 1
            brief = f"next: {entry.lever}: {entry.move} (because {entry.reason})."
            assert vl.classes_named(brief)[:1] == [entry.lever], f"{label}: {brief}"
            assert vl.missing_value(brief) is None, f"{label}: {brief}"
            opens = {r.stack for r in items if r.lever == entry.lever and r.stack}
            assert vl.proposed_value(entry.lever, vl.change_clause(brief)) in opens, label
    assert seen >= 5


# What main 621987d writes for these histories with no ask and no stack anywhere. PR D
# adds classes; it must not move a word of a run that never opens one.
_LINES_ON_MAIN: dict[str, tuple[str, str]] = {
    "experiment 1": (
        "Levers ready now: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs, at "
        "the session image size (because no pretrained model has scored this run); own-model: "
        "write torch code for efficientnet_b0 with pretrained weights, all layers, at the input "
        "size its pretrained_cfg names (because a literature finding names efficientnet_b0 and "
        "vit_base_patch16_224).",
        "Levers tried: none | Levers NOT yet tried: backbone, own-model, image-size, epochs, "
        "augmentation, regularisation, fine-tune-depth",
    ),
    "a fine-tune carried": (
        "Levers ready now: backbone: keep the recipe and swap the backbone to convnext_tiny "
        "(because resnet18 took 12s an epoch, so convnext_tiny fits the budget at about 126s); "
        "image-size: keep the best and train at 128 px (because a pretrained network sees more "
        "detail above 64 px, and 128 px fits the budget at about 144s); own-model: write torch "
        "code for efficientnet_b0 with pretrained weights, all layers, at the input size its "
        "pretrained_cfg names (because a literature finding names efficientnet_b0 and "
        "vit_base_patch16_224).",
        "Levers tried: backbone | Levers NOT yet tried: own-model, image-size, epochs, "
        "augmentation, regularisation, fine-tune-depth",
    ),
    "an own-code best": (
        "Levers ready now: image-size: keep the best and train at 128 px (because a pretrained "
        "network sees more detail above 64 px, and 128 px fits the budget at about 360s); "
        "epochs: keep that code and train 6 epochs (because your own efficientnet_b0 trained "
        "only 3 epochs in 90s); own-model: write torch code for vit_base_patch16_224 with "
        "pretrained weights, all layers, at the input size its pretrained_cfg names (because a "
        "literature finding names vit_base_patch16_224).",
        "Levers tried: own-model | Levers NOT yet tried: backbone, image-size, epochs, "
        "augmentation, regularisation, fine-tune-depth",
    ),
}


@pytest.mark.parametrize("label", sorted(_LINES_ON_MAIN))
def test_a_run_that_opens_no_layer_class_reads_exactly_as_main_read_it(label: str) -> None:
    best, own = first_try(), own_try()
    histories: dict[str, tuple[list[Experiment], Experiment | None, dict[str, Any]]] = {
        "experiment 1": ([], None, {"findings": FINDINGS}),
        "a fine-tune carried": ([best], best, {"findings": FINDINGS, "median_width": 64}),
        "an own-code best": ([own], own, {"findings": FINDINGS}),
    }
    history, carried, kw = histories[label]
    items = ready_for(history, carried, **kw)
    assert (vl.ready_line(items), vl.ledger_line(history)) == _LINES_ON_MAIN[label]


# ─── the supervisor ──────────────────────────────────────────────────────────


class Scripted:
    def __init__(self, *briefs: str) -> None:
        self.replies = [
            ChatResponse(
                model="m",
                tool_calls=[
                    ToolCall(
                        id=str(i),
                        name="plan_next",
                        arguments={"stop": False, "brief": b, "title": "t"},
                    )
                ],
            )
            for i, b in enumerate(briefs)
        ]
        self.seen: list[Any] = []

    def chat(self, messages: list[Any], **kw: Any) -> ChatResponse:
        self.seen.append((list(messages), kw["tools"]))
        return self.replies.pop(0)


def vision_supervisor(client: Scripted, **kw: Any) -> sup.Supervisor:
    return sup.Supervisor(
        client,
        metric="accuracy",
        family="vision",
        multiclass=True,  # type: ignore[arg-type]
        image_size=64,
        **kw,
    )


def baseline_result() -> ExperimentResult:
    return ExperimentResult(
        experiment_id="b",
        metrics=Metrics(
            values={"accuracy": 0.9496}, primary="accuracy", direction="maximize", n_samples=100
        ),
    )


def test_the_vision_supervisor_has_its_own_prompt_tool_and_no_inspect_field() -> None:
    client = Scripted(
        "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs (because none scored)"
    )
    vision_supervisor(client).decide(
        data_summary="Images: 10", baseline=baseline_result(), history=[]
    )
    messages, tools = client.seen[0]
    assert "IMAGE experimentation loop" in messages[0].content
    assert "Levers ready now: backbone:" in messages[1].content
    assert "want_inspect" not in tools[0].parameters["properties"]
    assert "HistGradientBoosting" not in tools[0].parameters["properties"]["brief"]["description"]


def test_a_brief_mentioning_the_baseline_is_not_replaced_by_a_tabular_lever() -> None:
    best = first_try()
    client = Scripted(
        "next: backbone: the baseline CNN scored 0.9496, so keep the recipe and swap the backbone "
        "to convnext_tiny"
    )
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
    )
    assert "categorical" not in decision.brief
    assert "convnext_tiny" in decision.brief
    assert len(client.seen) == 1


def test_a_brief_that_gives_its_reason_before_its_change_runs_as_written() -> None:
    best = first_try()
    move = (
        "next: own-model: keep the best recipe, and because a literature finding names "
        "efficientnet_b0, write torch code for efficientnet_b0 with pretrained weights"
    )
    client = Scripted(move)
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
        this_run=[best],
        known_findings=FINDINGS,
    )
    assert len(client.seen) == 1
    assert decision.brief.endswith(move)


def test_a_lever_that_lost_is_refused_and_not_ordered_in_its_place() -> None:
    """At 100 s an epoch no larger network, size or number of epochs is on the line."""
    best = _session("backbone", {}, score=0.9785, secs=100)
    lost = _session("augmentation", {"augment": "flip_crop"}, secs=100)
    again = "next: augmentation: keep the best and set augment to flip_crop"
    client = Scripted(again, again)
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best, lost],
        carried_best=best,
        this_run=[best, lost],
    )
    assert len(client.seen) == 2
    assert decision.brief.split("next: ", 1)[1].startswith("regularisation: keep the best and set")


def test_a_lever_that_is_not_ready_is_nudged_once_then_replaced_by_the_first_ready_move() -> None:
    best = first_try()
    client = Scripted(
        "next: augmentation: set augment to flip_crop", "next: augmentation: flip_crop again"
    )
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
    )
    assert "nothing in this run's numbers opens augmentation" in client.seen[1][0][-1].content
    assert decision.brief.split("next: ", 1)[1].startswith("backbone:")


def test_an_own_model_brief_naming_two_models_is_nudged_on_experiment_one_too() -> None:
    client = Scripted(
        LIVE_BRIEF_1, "next: own-model: write torch code for timm efficientnet_b0, all layers"
    )
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[],
        known_findings=FINDINGS,
    )
    assert "names exactly ONE model" in client.seen[1][0][-1].content
    assert "efficientnet_b0" in decision.brief
    assert "vit" not in decision.brief.split("next:", 1)[1]


def test_a_number_run_is_never_briefed_label_smoothing() -> None:
    cell, payload = fit_cell(RECIPE, [0.95, 0.99, 0.999], 0.955, start=BENCH)
    best = experiment(
        [cell, submit_cell(payload)],
        "next: backbone: fine-tune resnet18",
        9.1,
        carried=BASELINE,
        metric="rmse",
        direction="minimize",
    )
    client = Scripted(
        "next: regularisation: set label_smoothing to 0.1",
        "next: image-size: keep the best and train at 128 px",
    )
    supervisor = sup.Supervisor(
        client,
        metric="rmse",
        family="vision",
        task="regression",
        image_size=64,  # type: ignore[arg-type]
    )
    baseline = ExperimentResult(
        experiment_id="b",
        metrics=Metrics(
            values={"rmse": 13.12}, primary="rmse", direction="minimize", n_samples=100
        ),
    )
    decision = supervisor.decide(
        data_summary="Images: 10",
        baseline=baseline,
        history=[best],
        carried_best=best,
        this_run=[best],
    )
    assert "label smoothing spreads probability across classes" in client.seen[1][0][-1].content
    assert "128 px" in decision.brief


def test_with_nothing_ready_the_guards_stay_on_and_the_supervisor_asks_for_papers() -> None:
    """An own-code best used to switch the gate off: ready() was empty, the fallback was
    None, and every retry was accepted whatever it briefed."""
    payload = {
        "model": "efficientnet_b0",
        "image_size": 224,
        "epochs": 12,
        "seconds": 3000,
        "val": 0.983,
        "val_accuracy": 0.983,
    }
    own = experiment(
        [model_cell(payload), submit_cell(payload, code="submit_probabilities(h, model='e')")],
        "next: own-model: write torch code for efficientnet_b0",
        0.9830,
        carried=RECIPE,
    )
    assert ready_for([own], own) == []
    client = Scripted(
        "next: backbone and epochs: try something stronger",
        "next: bigger model: try something stronger",
    )
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[own],
        carried_best=own,
        this_run=[own],
    )
    assert decision.want_research
    assert len(client.seen) == 2  # nudged once, then asked for research rather than accepted


def test_after_a_fit_planned_short_the_supervisor_briefs_a_step_of_its_own() -> None:
    """The only entry used to be the same training again, and any other brief was refused."""
    best = _convnext_try(asked=10, planned=2)
    client = Scripted("next: augmentation: keep the best and set augment to flip_crop")

    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
        this_run=[best],
    )

    assert "Levers ready now: none;" in client.seen[0][0][1].content
    assert len(client.seen) == 1
    assert decision.brief.endswith(
        "next: augmentation: keep the best and set augment to flip_crop"
    )


def test_the_image_supervisor_reads_this_run_and_not_the_one_before_it() -> None:
    """Every image run is named vision-model, so memory hands decide() the earlier run's
    rows; a lever opens on numbers this run produced."""
    before = experiment(
        [
            {
                "code": "f = fit(backbone='convnext_tiny')",
                "stdout": "",
                "source": "agent",
                "error": "out of memory on mps at batch_size=64, image_size=224",
            }
        ],
        "next: image-size: keep the best and train at 224 px",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    client = Scripted(
        "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs (because none scored)"
    )
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[before],
        this_run=[],
    )
    assert "backbone" in decision.brief
    assert len(client.seen) == 1  # not rejected in favour of the other run's repair


def test_the_history_carries_the_fit_line_the_ledger_and_the_ready_line() -> None:
    best = first_try()
    client = Scripted("next: backbone: keep the recipe and swap the backbone to convnext_tiny")
    vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
        this_run=[best],
    )
    user = client.seen[0][0][1].content
    assert "    fit: resnet18 64px all layers, 3 epochs" in user
    assert "val accuracy 0.9771" in user
    assert "Levers tried: backbone" in user
    assert "Levers ready now:" in user
    assert "[used:" not in user  # AdamW and Linear name no image lever
    assert "FIT {" not in user  # the payload is the harness's, not the model's to read


@pytest.mark.parametrize(
    ("metric", "best", "baseline"),
    [
        ("accuracy", "accuracy=0.9785", "accuracy=0.9496"),
        ("f1 of river", "f1 of river = 0.9785", "f1 of river = 0.9496"),
    ],
)
def test_the_so_far_slot_states_the_carried_recipe(metric: str, best: str, baseline: str) -> None:
    def brief(carried: Any) -> str:
        return sup._grounded_brief(
            "next: epochs: keep the recipe and train 6 epochs",
            metric=metric,
            baseline_score=0.9496,
            carried=carried,
            family="vision",
        )

    assert brief(first_try()).startswith(
        f"so far: best {best} via 'try' (recipe: resnet18 64px all layers, 3 epochs"
    )
    assert brief(None).startswith(f"so far: baseline {baseline}, a small CNN")


# ─── the coder, the critic and the researcher ────────────────────────────────


def test_the_image_coder_gets_the_recipe_not_code_and_the_image_nudges() -> None:
    messages = coder_mod._build_messages(
        data_summary="Images: 10",
        metric="accuracy",
        direction="maximize",
        brief="next: epochs: train 6 epochs",
        preamble_output="loaded",
        family="vision",
        starting_code="f = fit()",
        starting_score=0.9785,
        starting_recipe=RECIPE,
    )
    system, user = messages[0].content, messages[1].content
    assert "YOUR OWN CODE" in system
    assert "model= name is REQUIRED" in system
    assert "Never wrap an import in try/except" in system
    assert "pretrained_cfg" in system  # a 224 px model refuses a 64 px image
    assert "BEST RECIPE SO FAR (holdout accuracy 0.9785): resnet18 64px all layers" in user
    assert "f = fit()" not in user
    agent = coder_mod.CodingAgent(object(), object(), metric="accuracy", family="vision")  # type: ignore[arg-type]
    assert "fit() stops" in agent._nudge("timeout_nudge")
    table = coder_mod.CodingAgent(object(), object(), metric="f1")  # type: ignore[arg-type]
    assert "a linear model instead of a boosted tree" in table._nudge("timeout_nudge")


def test_an_own_code_best_travels_as_its_code_because_no_recipe_rebuilds_it() -> None:
    recipe = {"model": "efficientnet_b0", "image_size": 64, "epochs": 3}
    messages = coder_mod._build_messages(
        data_summary="Images: 10",
        metric="accuracy",
        direction="maximize",
        brief="next: epochs: train 6 epochs",
        preamble_output="loaded",
        family="vision",
        starting_code="model = timm.create_model(NAME)",
        starting_score=0.983,
        starting_recipe=recipe,
    )
    assert "model = timm.create_model(NAME)" in messages[1].content
    assert "own code: efficientnet_b0, 64px, 3 epochs" in messages[1].content


def test_the_image_critic_keeps_an_errored_cell_and_drops_what_followed_the_submission() -> None:
    cells = [
        {
            "code": "MEAN = np.concatenate([train_px, holdout_px]).mean()",
            "source": "agent",
            "error": "NameError: build_model",
        },
        {"code": "submit_probabilities(hold, model='resnet50')", "source": "agent", "error": None},
        {"code": "print('after')", "source": "agent", "error": None},
    ]
    code = critic_mod.vision_submit_code(cells)
    # The errored cell bound MEAN before it died, and the submitting cell used it.
    assert "holdout_px" in code
    assert "after" not in code
    assert "batch-norm statistics from holdout pixels" in critic_mod._PROMPTS["vision_system"]


def test_the_image_critic_reviews_through_its_own_prompt_and_slice() -> None:
    class Capture:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        def chat(self, messages: list[Any], **kw: Any) -> ChatResponse:
            self.seen.append(messages)
            return ChatResponse(
                model="m",
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="review_experiment",
                        arguments={"leak": True, "mirage": False, "reason": "holdout stats"},
                    )
                ],
            )

    cells = [
        {
            "code": "allpx = np.concatenate([train_px, holdout_px])",
            "stdout": "",
            "source": "agent",
            "error": None,
        },
        {
            "code": "submit_probabilities(hold, model='resnet50')",
            "stdout": "",
            "source": "agent",
            "error": None,
        },
        {"code": "print('after the submission')", "stdout": "", "source": "agent", "error": None},
    ]
    exp = experiment(cells, "next: own-model: resnet50", 0.98, carried=RECIPE)
    client = Capture()
    verdict = critic_mod.Critic(
        client,
        metric="accuracy",
        family="vision",  # type: ignore[arg-type]
        direction="maximize",
    ).review(exp, previous_best=0.97)
    system, user = client.seen[0][0].content, client.seen[0][1].content
    assert "IMAGE experiment" in system
    assert "holdout_px" in user
    assert "after the submission" not in user
    assert verdict.leak


def test_the_image_researcher_uses_image_queries_and_an_image_suggest_tool() -> None:
    class Capture:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        def chat(self, messages: list[Any], **kw: Any) -> ChatResponse:
            self.seen.append((messages, kw["tools"]))
            return ChatResponse(
                model="m",
                tool_calls=[
                    ToolCall(
                        id="1",
                        name=kw["tools"][0].name,
                        arguments={"queries": [], "suggestions": []},
                    )
                ],
            )

    client = Capture()
    researcher = researcher_mod.Researcher(
        client,
        metric="accuracy",
        direction="maximize",  # type: ignore[arg-type]
        family="vision",
        sources=[],
    )
    researcher._plan_queries("Images: 10", "nothing yet")
    researcher._suggest("Images: 10", "nothing yet", [])
    assert "IMAGE problem" in client.seen[0][0][0].content
    assert "THESE images" in client.seen[1][0][0].content
    assert "target-encode" not in json.dumps(client.seen[1][1][0].parameters)


# ─── the loop ────────────────────────────────────────────────────────────────


def test_the_loop_carries_the_recipe_stamps_what_moved_and_marks_what_did_not() -> None:
    from iterate.core import codegen
    from iterate.core.agent_loop import run_supervised
    from iterate.core.coder import Cell, CodingResult
    from iterate.core.memory import InMemoryMemory
    from iterate.core.supervisor import SupervisorDecision
    from iterate.core.terminator import MaxIterations

    def scored(score: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id="x",
            metrics=Metrics(
                values={"accuracy": score}, primary="accuracy", direction="maximize", n_samples=100
            ),
        )

    class Target:
        name = "vision-model"

        def baseline(self) -> ExperimentResult:
            return scored(0.9496).model_copy(
                update={
                    "artifacts": {
                        "recipe.json": json.dumps(
                            {**BASELINE, "epochs_planned": 20, "epochs_run": 20}
                        )
                    }
                }
            )

        def meta_json(self) -> bytes:
            return json.dumps({"image_size": 64}).encode()

    class Supervisor:
        def __init__(self) -> None:
            self.briefs = [
                "next: backbone: fine-tune resnet18 through fit()",
                "next: epochs: keep the recipe and train 6 epochs",
            ]
            self.seen: list[dict[str, Any]] = []

        def decide(self, **kw: Any) -> SupervisorDecision:
            self.seen.append(kw)
            return SupervisorDecision(False, "t", self.briefs.pop(0))

    class Coder:
        def __init__(self, cells: list[dict[str, Any]], score: float) -> None:
            self.cells, self.score = cells, score
            self.kwargs: dict[str, Any] = {}
            self.gate_says: bool | None = None

        def run(self, **kw: Any) -> CodingResult:
            self.kwargs = kw
            cells = [Cell(c["code"], c["stdout"], "", None, "agent") for c in self.cells]
            gate = kw.get("lever_gate")
            self.gate_says = gate(cells) if gate else None
            return CodingResult(
                result=scored(self.score), cells=cells, predictions_sha256=str(self.score)
            )

    won_cell, won_payload = fit_cell(RECIPE, [0.912, 0.958, 0.981], 0.9771, start=BENCH)
    first = Coder([won_cell, submit_cell(won_payload)], 0.9785)
    swapped = {**RECIPE, "backbone": "resnet50"}
    swap_cell, swap_payload = fit_cell(swapped, [0.9, 0.95, 0.97], 0.97, start=RECIPE)
    second = Coder([swap_cell, submit_cell(swap_payload)], 0.97)
    coders = iter([first, second])
    supervisor = Supervisor()
    out = run_supervised(
        target=Target(),
        dataset=object(),
        supervisor=supervisor,  # type: ignore[arg-type]
        make_coder=lambda: next(coders),
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
        family="vision",
    )
    one, two = out.history
    assert one.candidate.changes["recipe"]["backbone"] == "resnet18"
    assert one.candidate.changes["levers_moved"] == ["backbone"]
    assert "lever_unmeasured" not in one.candidate.changes
    assert first.gate_says is True
    # The recipe the kernel reads out of incumbent.json is the one the gate measures against.
    assert (
        json.loads(first.kwargs["starting_files"][codegen.INCUMBENT_JSON])["backbone"]
        == "simple_cnn"
    )
    assert (
        json.loads(second.kwargs["starting_files"][codegen.INCUMBENT_JSON])["backbone"]
        == "resnet18"
    )
    assert second.kwargs["starting_recipe"]["backbone"] == "resnet18"
    assert second.kwargs["starting_code"] is None  # a fit() best is a recipe, not code to rebuild
    assert second.kwargs["brief_markers"] == ()
    assert second.kwargs["lever_name"] == "epochs"
    assert two.candidate.changes["levers_moved"] == ["backbone"]
    assert two.candidate.changes["lever_unmeasured"] is True
    assert supervisor.seen[1]["this_run"] == out.history[:1]
    # The same recipe again, kept on the experiment: the delivered notebook hands it to
    # its own Run All, and by then the kernel's copy is gone with the kernel's folder.
    assert one.candidate.changes["started_from"]["backbone"] == "simple_cnn"
    assert two.candidate.changes["started_from"]["backbone"] == "resnet18"


def test_an_own_model_win_writes_a_fit_recipe_into_the_file_the_kernel_opens() -> None:
    """The prompt and the gate keep the whole payload, because that is what won; the file
    `fit()` departs from cannot, since an own-model payload names no backbone and counts
    loops the agent wrote."""
    from iterate.core import codegen
    from iterate.core.agent_loop import run_supervised
    from iterate.core.coder import Cell, CodingResult
    from iterate.core.memory import InMemoryMemory
    from iterate.core.supervisor import SupervisorDecision
    from iterate.core.terminator import MaxIterations

    def scored(score: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id="x",
            metrics=Metrics(
                values={"accuracy": score}, primary="accuracy", direction="maximize", n_samples=100
            ),
        )

    class Target:
        name = "vision-model"

        def baseline(self) -> ExperimentResult:
            return scored(0.9496).model_copy(
                update={"artifacts": {"recipe.json": json.dumps(BASELINE)}}
            )

        def meta_json(self) -> bytes:
            return json.dumps({"image_size": 64}).encode()

    class Supervisor:
        def decide(self, **kw: Any) -> SupervisorDecision:
            return SupervisorDecision(False, "t", "next: epochs: train 6 epochs")

    class Coder:
        def __init__(self, cells: list[dict[str, Any]], score: float) -> None:
            self.cells, self.score, self.kwargs = cells, score, {}

        def run(self, **kw: Any) -> CodingResult:
            self.kwargs = kw
            cells = [Cell(c["code"], c["stdout"], "", None, "agent") for c in self.cells]
            return CodingResult(
                result=scored(self.score), cells=cells, predictions_sha256=str(self.score)
            )

    fit_line, _ = fit_cell(RECIPE, [0.912, 0.958, 0.981], 0.9771, start=BASELINE)
    own = {"model": "efficientnet_b0", "image_size": 64, "epochs": 3, "val": 0.9417}
    first = Coder(
        [fit_line, model_cell(own), submit_cell(own, "submit_probabilities(p, model='x')")], 0.9785
    )
    second = Coder([fit_line], 0.9)
    coders = iter([first, second])
    run_supervised(
        target=Target(),
        dataset=object(),
        supervisor=Supervisor(),  # type: ignore[arg-type]
        make_coder=lambda: next(coders),
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="d",
        family="vision",
    )
    carried = json.loads(second.kwargs["starting_files"][codegen.INCUMBENT_JSON])
    assert "model" not in carried
    assert carried["backbone"] == "resnet18"
    assert second.kwargs["starting_recipe"]["model"] == "efficientnet_b0"


def test_two_iterations_through_the_real_supervisor_read_each_other() -> None:
    """The seam the live run's pass criteria name: iteration 1's fit line and ready line
    reach iteration 2's prompt, and the brief it writes from them survives the guard."""
    from iterate.core.agent_loop import run_supervised
    from iterate.core.coder import Cell, CodingResult
    from iterate.core.memory import InMemoryMemory
    from iterate.core.terminator import MaxIterations

    def scored(score: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id="x",
            metrics=Metrics(
                values={"accuracy": score}, primary="accuracy", direction="maximize", n_samples=100
            ),
        )

    class Target:
        name = "vision-model"

        def baseline(self) -> ExperimentResult:
            return scored(0.9496).model_copy(
                update={"artifacts": {"recipe.json": json.dumps(BASELINE)}}
            )

        def meta_json(self) -> bytes:
            return json.dumps({"image_size": 64}).encode()

    won_cell, won_payload = fit_cell(RECIPE, [0.80, 0.85, 0.95], 0.9771, start=BENCH)
    swapped = {**RECIPE, "backbone": "convnext_tiny"}
    swap_cell, swap_payload = fit_cell(swapped, [0.9, 0.95, 0.97], 0.98, secs=40, start=RECIPE)
    sessions = iter([[won_cell, submit_cell(won_payload)], [swap_cell, submit_cell(swap_payload)]])
    scores = iter([0.9785, 0.9820])

    class Coder:
        def run(self, **kw: Any) -> CodingResult:
            cells = [Cell(c["code"], c["stdout"], "", None, "agent") for c in next(sessions)]
            score = next(scores)
            return CodingResult(result=scored(score), cells=cells, predictions_sha256=str(score))

    client = Scripted(
        "next: backbone: fine-tune resnet18 through fit(), all layers, 3 epochs",
        "next: backbone: keep the recipe and swap the backbone to convnext_tiny",
    )
    run_supervised(
        target=Target(),
        dataset=object(),  # type: ignore[arg-type]
        supervisor=vision_supervisor(client),
        make_coder=Coder,  # type: ignore[arg-type]
        terminator=MaxIterations(2),
        memory=InMemoryMemory(),
        data_summary="Images: 21600 train",
        family="vision",
    )
    second = client.seen[1][0][1].content
    assert "    fit: resnet18 64px all layers, 3 epochs, augment flip, lr 0.001; " in second
    assert "ran 3 of 3 epochs at 12s each" in second
    assert "train_acc 0.800 -> 0.950 (still rising)" in second
    assert "Levers tried: backbone" in second
    assert "convnext_tiny" in second  # the ready line read iteration 1's seconds per epoch
    assert len(client.seen) == 2  # neither brief was nudged


# ─── the ask, through the supervisor ─────────────────────────────────────────


# The sha256 of every message this image call sends. PR D added the ask, which is the only
# new thing on the wire there, so it kept main 621987d's digest; PR E reworded the image
# system prompt on purpose (two class definitions and one clause, then four words in the
# clause after a probe read "head (the same...)" as a head that may hold a conv), so the
# digest was recomputed, against a run with no guidance and no layer class on the line.
# Recomputed again when the stop rule left the image system prompt: the text main 3669ba7
# sent, digest 331072ef9abd5ec6d09780cc8a3aab7c42a9e7b526476b8ec81e9e0585fd3726, differs
# from this one only in its last paragraph, cut to "Call plan_next.".
# And once more for one clause: the try that opens only its repair is one the budget stopped
# part way, no longer any it cut.
# And again for one: the coder sees a line on each earlier try too.
_IMAGE_CALL_ON_MAIN = "966581c8a219202ceec6271b1c3900047993fff09692734703da7f4d573452b9"
_SWAP_BRIEF = (
    "next: backbone: keep the recipe and swap the backbone to convnext_tiny (because resnet18 "
    "took 12s an epoch, so convnext_tiny fits the budget at about 126s)"
)


def test_with_no_guidance_the_image_call_is_the_one_main_sent() -> None:
    best = first_try()
    client = Scripted(_SWAP_BRIEF)
    vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
    )
    sent = "\n".join(m.content for m in client.seen[0][0])
    assert hashlib.sha256(sent.encode()).hexdigest() == _IMAGE_CALL_ON_MAIN


def test_a_standing_rule_reaches_the_model_but_never_opens_a_lever() -> None:
    """A rule comes in the shape "never use lightgbm", and it holds for every remaining
    experiment. Read as a fact, a rule would open the lever it bans, for ever."""
    best = first_try()
    rule = f"always build a network from zero with {STACK}"
    client = Scripted(_SWAP_BRIEF)
    vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
        standing_rules=(rule,),
    )
    messages = client.seen[0][0]
    assert "layer-stack" not in messages[1].content
    assert rule in messages[-1].content


def test_a_typed_ask_opens_the_class_and_the_line_says_so() -> None:
    best = first_try()
    client = Scripted(f"next: layer-stack: train a network from zero through fit(), layers {STACK}")
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
        user_guidance=f"please try {STACK}",
    )
    assert "layer-stack: train a network from zero" in client.seen[0][0][1].content
    assert len(client.seen) == 1  # the brief cleared every guard first time
    assert vl.lever_class(decision.brief) == "layer-stack"


def opens_nothing() -> Experiment:
    """A best whose numbers open no lever at all: a 12-epoch fine-tune at 200s an epoch
    has no budget for a stronger backbone, a bigger image or more epochs."""
    cell, payload = fit_cell(
        {**RECIPE, "unfreeze": "all", "epochs": 12}, [0.99] * 12, 0.99, secs=200, start=BENCH
    )
    return experiment(
        [cell, submit_cell(payload)],
        "next: backbone: fine-tune resnet18",
        0.99,
        carried=BASELINE,
    )


def test_a_layer_brief_is_refused_even_when_the_ready_line_is_empty() -> None:
    """Any valid stack clears every other guard, so with nothing ready the run would
    train a network no fact opened. The empty line is exactly when that bites: the nudge
    was sent and the same brief was then accepted on the last attempt."""
    best = opens_nothing()
    assert not ready_for([best], best)
    brief = f"next: layer-stack: train a network from zero through fit(), with layers {STACK}"
    client = Scripted(brief, brief)
    with pytest.raises(sup.SupervisorError):
        vision_supervisor(client).decide(
            data_summary="Images: 10",
            baseline=baseline_result(),
            history=[best],
            carried_best=best,
        )
    assert "opens layer-stack" in client.seen[1][0][-1].content


def test_a_mis_copied_stack_is_refused_when_the_only_entry_is_a_vague_ask() -> None:
    """An entry the harness filled in is not a brief the harness writes, so there is no
    fallback to swap in: the mis-copied stack has to be refused outright."""
    best = opens_nothing()
    note, _ = typed("give it a bigger head")
    wrong = (
        "next: custom-head: fine-tune resnet18 through fit(), all layers (unfreeze all), "
        "3 epochs, with head linear(2048) dropout(0.4)"
    )
    client = Scripted(wrong, wrong)
    with pytest.raises(sup.SupervisorError):
        vision_supervisor(client).decide(
            data_summary="Images: 10",
            baseline=baseline_result(),
            history=[best],
            carried_best=best,
            user_guidance=note,
        )
    assert "copy one of them exactly" in client.seen[1][0][-1].content


def test_a_mis_copied_stack_is_refused_so_the_entry_cannot_reopen_for_ever() -> None:
    best = first_try()
    ask = f"please try {STACK}"
    wrong = "next: layer-stack: train a network from zero through fit(), layers conv(8) linear(8)"
    client = Scripted(wrong, f"next: layer-stack: train from zero with layers {STACK}")
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best],
        carried_best=best,
        user_guidance=ask,
    )
    assert "copy one of them exactly" in client.seen[1][0][-1].content
    assert vl.proposed_value("layer-stack", vl.change_clause(decision.brief)) == STACK


def test_a_table_run_and_a_prompt_run_never_ask_what_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lever ladder is the image family's. A table or prompt run calling it would
    read an image recipe out of a tabular experiment."""

    def boom(*_: Any, **__: Any) -> list[vl.Ready]:
        raise AssertionError("ready() is the image family's")

    monkeypatch.setattr(vl, "ready", boom)
    for family in ("tabular", "prompt"):
        client = Scripted("next: model-family: try a gradient boosting model")
        sup.Supervisor(client, metric="f1", family=family).decide(
            data_summary="120 rows", baseline=baseline_result(), history=[]
        )


def test_an_image_run_reads_a_typed_ask_and_a_table_run_leaves_the_note_alone() -> None:
    """The reader is the image family's: it stores a canonical stack in front of the
    note, which a tabular note has no use for and a tabular brief cannot spend."""
    from iterate.core.agent_loop import run_supervised
    from iterate.core.coder import Cell, CodingResult
    from iterate.core.interactive import RunController
    from iterate.core.memory import InMemoryMemory
    from iterate.core.supervisor import SupervisorDecision
    from iterate.core.terminator import MaxIterations

    def scored(score: float) -> ExperimentResult:
        return ExperimentResult(
            experiment_id="x",
            metrics=Metrics(
                values={"accuracy": score}, primary="accuracy", direction="maximize", n_samples=100
            ),
        )

    class Target:
        name = "vision-model"

        def baseline(self) -> ExperimentResult:
            return scored(0.9496).model_copy(
                update={"artifacts": {"recipe.json": json.dumps(BASELINE)}}
            )

        def meta_json(self) -> bytes:
            return json.dumps({"image_size": 64}).encode()

    class Supervisor:
        def decide(self, **kw: Any) -> SupervisorDecision:
            return SupervisorDecision(
                False, "t", "next: backbone: fine-tune resnet18 through fit()"
            )

    class Coder:
        def run(self, **kw: Any) -> CodingResult:
            cell, payload = fit_cell(RECIPE, [0.9, 0.95, 0.98], 0.97, start=BENCH)
            cells = [
                Cell(c["code"], c["stdout"], "", None, "agent")
                for c in [cell, submit_cell(payload)]
            ]
            return CodingResult(result=scored(0.97), cells=cells, predictions_sha256="x")

    for family, reads in (("vision", True), ("tabular", False)):
        ctrl = RunController()
        run_supervised(
            target=Target(),
            dataset=object(),  # type: ignore[arg-type]
            supervisor=Supervisor(),  # type: ignore[arg-type]
            make_coder=Coder,  # type: ignore[arg-type]
            terminator=MaxIterations(1),
            memory=InMemoryMemory(),
            data_summary="d",
            family=family,
            controller=ctrl,
        )
        if reads:
            assert ctrl.note_reader is not None
            assert ctrl.note_reader(f"try {STACK}")[0] == f"[ask: layers {STACK}]"
        else:
            assert ctrl.note_reader is None


# ─── the prompts the two classes need (PR E) ─────────────────────────────────


def _coder_pair(brief: str) -> tuple[str, str]:
    """(system, task) the image coder is sent for one brief."""
    messages = coder_mod._build_messages(
        data_summary="Images: 10",
        metric="accuracy",
        direction="maximize",
        brief=brief,
        preamble_output="loaded",
        family="vision",
        starting_code="",
        starting_score=0.9785,
        starting_recipe=RECIPE,
    )
    return messages[0].content or "", messages[1].content or ""


@pytest.mark.parametrize(
    ("brief", "call"),
    [
        (
            f"next: layer-stack: train a network from zero through fit(), with layers {STACK}",
            'fit(layers=[("conv", 32), ("pool",), ("conv", 64), ("pool",), '
            '("dropout", 0.3), ("linear", 256)], epochs=20)',
        ),
        (
            f"next: custom-head: fine-tune resnet50 through fit(), all layers, with head {HEAD}",
            'fit(backbone=\'resnet50\', head=[("linear", 512), ("dropout", 0.5)])',
        ),
    ],
)
def test_a_layer_brief_hands_the_coder_the_call_that_makes_it(brief: str, call: str) -> None:
    """A stack reaches the coder as prose. The call is the one thing it must not retype."""
    system, user = _coder_pair(brief)
    assert call in user
    assert "copied character for character" in user
    assert call not in system


def test_a_from_zero_call_carries_its_own_epochs_and_a_head_call_keeps_the_best_s() -> None:
    """The coder fills in what the call leaves out, from the pretrained best in front of
    it, and merge() reads a re-stated epochs=3 as the choice: the from-zero network then
    trains 3 epochs instead of 20 and loses on the schedule, not on its architecture.
    A head keeps the carried best's epochs on purpose, so its call must not name them."""
    layers = f"next: layer-stack: train a network from zero through fit(), with layers {STACK}"
    head = f"next: custom-head: fine-tune resnet50 through fit(), all layers, with head {HEAD}"
    assert str(vl.brief_call(layers)).endswith(f"epochs={vl.SCRATCH_EPOCHS})")
    assert "epochs" not in str(vl.brief_call(head))


def test_every_other_class_leaves_the_coder_pair_exactly_as_it_was() -> None:
    """The call line is the only thing PR E adds to a brief, and it is added for two
    classes. An epochs brief must reach the same system prompt and the same task text."""
    epochs = "next: epochs: keep the recipe and train 6 epochs"
    layers = f"next: layer-stack: train a network from zero through fit(), with layers {STACK}"
    epochs_system, epochs_user = _coder_pair(epochs)
    layer_system, layer_user = _coder_pair(layers)
    call = vl.brief_call(layers)
    assert epochs_system == layer_system
    assert "The brief's change, written as the call" not in epochs_user
    assert layer_user == epochs_user.replace(epochs, layers) + "\n\n" + (
        coder_mod._PROMPTS["vision_brief_call"].replace("{call}", str(call))
    )


def test_the_easy_path_names_the_two_settings_so_a_12b_does_not_write_its_own_net() -> None:
    system, _ = _coder_pair("next: epochs: keep the recipe and train 6 epochs")
    assert "layers=[('conv', 32), ('pool',), ('linear', 256)]" in system
    assert "head=[('linear', 512), ('dropout', 0.5)]" in system
    assert "never your own nn.Sequential" in system


def test_the_supervisor_prompt_defines_both_classes_and_the_tool_lists_them() -> None:
    system = sup._PROMPTS["vision_system"]
    assert "layer-stack: a network from zero." in system
    assert "custom-head: your layers in place of a backbone's final layer." in system
    assert "It also takes layers (conv(32) pool linear(256), trained from zero)" in system
    # Never "head (the same...)": the only stack that sentence can point back at opens
    # with a conv, and a head takes linear and dropout only.
    assert "head (linear and dropout, on a pretrained backbone)" in system
    brief_field = sup._PROMPTS["vision_tool"]["fields"]["brief"]
    assert "fine-tune-depth, layer-stack, custom-head" in brief_field


def test_the_ready_line_says_to_copy_a_stack_only_when_one_is_on_it() -> None:
    plain = ready_for([first_try()], first_try(), findings=FINDINGS, median_width=64)
    assert "Copy a layer stack" not in vl.ready_line(plain)
    asked = ready_for([first_try()], first_try(), asks=f"please try {STACK}")
    assert vl.ready_line(asked).endswith(
        "Copy a layer stack into the brief exactly as it is written here."
    )
    assert "Copy a layer stack" not in vl.ready_line([])


# ─── a finding opens a stack only when the abstract states its numbers ────────


_STACK_PAPER = (
    "We train a small network of conv(32) pool conv(64) pool dropout(0.3) linear(256) on "
    "Sentinel-2 tiles."
)


@pytest.mark.parametrize(
    ("finding", "opens"),
    [
        (f"- a network of {STACK} <doi:1>", "layer-stack"),
        (f"- a classifier head of {HEAD} <doi:1>", "custom-head"),
        ("- fine-tune a deep convolutional network end to end <doi:1>", ""),
        ("- a CNN with 20 epochs at 64 px <doi:1>", ""),
        # The researcher checks the technique against the abstract; the rationale is
        # never checked, so a stack that sits there alone carries nothing behind it.
        (
            f"- fine-tune timm resnet50 on all layers — the paper's own network is "
            f"{STACK}, which suits 64 px tiles <doi:1>",
            "",
        ),
        # A written stack reads whatever the sentence says about it, so a paper that
        # measures one and calls it the loser must not brief the loser.
        (f"- a network of {STACK} — resnet50 beats it, at 0.97 against 0.81 <doi:1>", ""),
    ],
)
def test_a_finding_that_writes_a_stack_out_opens_its_class(finding: str, opens: str) -> None:
    items = ready_for([first_try()], first_try(), findings=finding)
    layer = [r for r in items if r.lever in vl.LAYER_LEVERS]
    assert [r.lever for r in layer] == ([opens] if opens else [])
    for entry in layer:
        brief = f"next: {entry.lever}: {entry.move} (because {entry.reason})."
        assert vl.classes_named(brief)[:1] == [entry.lever]
        assert vl.missing_value(brief) is None
        assert vl.proposed_value(entry.lever, vl.change_clause(brief)) == entry.stack


def test_a_stack_the_run_already_tried_stays_shut_however_the_paper_writes_it() -> None:
    tried = stack_try()
    items = ready_for([tried], tried, findings=f"- a network of {STACK} <doi:1>")
    assert [r for r in items if r.lever in vl.LAYER_LEVERS] == []


def test_a_paper_stack_that_ends_in_the_class_count_never_reaches_a_brief() -> None:
    """fit() adds the final layer itself, so this stack earns a RecipeError and spends the
    experiment the finding opened on a repair round. It is the shape a 12B writes: it
    copies the paper's last layer, and the paper's last layer is the class count."""
    finding = "- a network of conv(32) pool conv(64) dropout(0.2) linear(10) <doi:1>"
    opened = ready_for([first_try()], first_try(), findings=finding)
    assert [r.lever for r in opened if r.lever in vl.LAYER_LEVERS] == ["layer-stack"]
    known = ready_for([first_try()], first_try(), findings=finding, outputs=10)
    assert [r for r in known if r.lever in vl.LAYER_LEVERS] == []


# ─── the wall: entries priced before the brief (Sprint 5 Day 3) ──────────────


def _entry(lever: str, move: str, stack: str = "") -> vl.Ready:
    return vl.Ready(lever, "a fact", move, stack=stack)


_SWAP = _entry("backbone", "keep the recipe and swap the backbone to convnext_tiny")
_BIGGER = _entry("image-size", "keep the best and train at 128 px")
_MORE = _entry("epochs", "keep the recipe and train 6 epochs")
_BIGGER_BRIEF = (
    "next: image-size: keep the best and train at 128 px (because a pretrained network sees "
    "more detail above 64 px, and 128 px fits the budget at about 144s)"
)


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (_SWAP, {"backbone": "convnext_tiny", "image_size": 64}),
        (_BIGGER, {"backbone": "resnet18", "image_size": 128}),
        # The levers that keep the network price as the incumbent's network.
        (_MORE, {"backbone": "resnet18", "image_size": 64}),
        (
            _entry("augmentation", "keep the best and set augment to flip_crop"),
            {"backbone": "resnet18", "image_size": 64},
        ),
        (
            _entry("regularisation", "keep the best and set label_smoothing to 0.1"),
            {"backbone": "resnet18", "image_size": 64},
        ),
        (
            _entry("fine-tune-depth", "keep the recipe and fine-tune all layers"),
            {"backbone": "resnet18", "image_size": 64},
        ),
        (
            _entry(
                "own-model",
                "write torch code for efficientnet_b0 with pretrained weights, all layers, at "
                "the input size its pretrained_cfg names",
            ),
            {"model": "efficientnet_b0", "image_size": 64},
        ),
        (
            _entry(
                "layer-stack",
                f"train a network from zero through fit(), with layers {STACK}",
                STACK,
            ),
            {"backbone": "layers_net", "layers": STACK, "image_size": 64},
        ),
        (
            _entry(
                "custom-head",
                f"fine-tune resnet50 through fit(), all layers (unfreeze all), 3 epochs, with "
                f"head {HEAD}",
                HEAD,
            ),
            {"backbone": "resnet50", "image_size": 64, "head": HEAD},
        ),
    ],
)
def test_an_entry_prices_as_the_network_it_would_train(
    entry: vl.Ready, expected: dict[str, Any] | None
) -> None:
    assert vl.entry_recipe(entry, RECIPE, 64) == expected


def test_a_swap_replaces_an_own_model_whole_and_a_head_rides_along_with_it() -> None:
    own = {"model": "efficientnet_b0", "image_size": 64, "epochs": 3}
    swap = _entry("backbone", "keep the recipe and swap the backbone to resnet50")
    assert vl.entry_recipe(swap, own, 64) == {"backbone": "resnet50", "image_size": 64}
    assert vl.entry_recipe(_BIGGER, own, 64) == {"model": "efficientnet_b0", "image_size": 128}
    first = _entry(
        "backbone",
        "fine-tune resnet18 through fit(), all layers, 3 epochs, at the session image size",
    )
    assert vl.entry_recipe(first, {}, 96) == {"backbone": "resnet18", "image_size": 96}
    headed = {**RECIPE, "head": HEAD}
    assert vl.entry_recipe(swap, headed, 64) == {
        "backbone": "resnet50",
        "image_size": 64,
        "head": HEAD,
    }
    # A head with no backbone named sits on the incumbent's, or on resnet18 over own code.
    bare_head = _entry(
        "custom-head", f"fine-tune through fit(), all layers, with head {HEAD}", HEAD
    )
    assert vl.entry_recipe(bare_head, own, 64) == {
        "backbone": "resnet18",
        "image_size": 64,
        "head": HEAD,
    }
    assert vl.entry_recipe(_MORE, {}, 64) is None  # nothing carried, nothing named


def test_a_brief_prices_as_the_guards_read_it() -> None:
    assert vl.brief_recipe(_SWAP_BRIEF, RECIPE, 64) == {
        "backbone": "convnext_tiny",
        "image_size": 64,
    }
    assert vl.brief_recipe(_BIGGER_BRIEF, RECIPE, 64) == {"backbone": "resnet18", "image_size": 128}
    # A backbone brief that states a size trains at that size, and is priced there.
    sized = "next: backbone: switch to resnet18 at 128 px (because the images carry the detail)"
    assert vl.brief_recipe(sized, {}, 64) == {"backbone": "resnet18", "image_size": 128}
    stack_brief = f"next: layer-stack: train a network from zero through fit(), with layers {STACK}"
    assert vl.brief_recipe(stack_brief, RECIPE, 64) == {
        "backbone": "layers_net",
        "layers": STACK,
        "image_size": 64,
    }
    assert vl.brief_recipe("next: epochs: keep the recipe and train 6 epochs", RECIPE, 64) == {
        "backbone": "resnet18",
        "image_size": 64,
    }
    assert vl.brief_recipe("try a better model", RECIPE, 64) is None


def test_the_split_keeps_the_lines_order_and_only_an_unpriced_own_model_leaves_it() -> None:
    unsized = _entry("own-model", "write torch code for google/vit-base-patch16-224 at 64 px")
    headless = _entry("custom-head", "fine-tune with a head nobody wrote")

    def pricer(recipe: Any) -> Priced:
        if recipe is None or recipe.get("model"):
            return Priced(None, True)
        if recipe.get("backbone") == "convnext_tiny":
            return Priced(98.0, False, host="aws t4g.small x8")
        return Priced(12.26, True, host="aws t4g.small")

    line, over = vl.split_by_budget([_SWAP, _BIGGER, _MORE, unsized, headless], RECIPE, 64, pricer)
    assert line == [_BIGGER, _MORE, headless]
    assert over == [(_SWAP, 98.0), (unsized, None)]
    assert (
        vl.ready_line([])
        == "Levers ready now: none; no lever's evidence fires on this run's numbers."
    )
    assert vl.entry_text(_SWAP) == (
        "backbone: keep the recipe and swap the backbone to convnext_tiny (because a fact)"
    )


# A price table the tests own: one 2 GB box at $0.01 an hour ($7.30 a month) and measured
# milliseconds that put convnext_tiny at 64 px on two boxes ($14.60) and resnet18 at
# 128 px on one ($7.30) at 50,000 requests an hour.
def _fake_prices() -> Prices:
    return Prices(
        snapshot_date="2026-09-25",
        hosts=[
            Host(
                cloud="gcp",
                name="small",
                kind="cpu",
                vcpu=2,
                memory_gb=2,
                usd_per_hour=0.01,
                source="s",
                read_on="2026-09-25",
            )
        ],
        api_models=[],
        cpu_reference=CpuReference(
            measured_on="a test box",
            backbone_ms={
                "resnet18": {"64": 10.0, "128": 40.0, "224": 120.0},
                "resnet50": {"64": 30.0},
                "convnext_tiny": {"64": 100.0, "128": 400.0},
            },
            tabular_ms={"boosting": 1.0},
        ),
    )


def _wall(budget: float | None, rate: int = 50_000) -> serving.Wall:
    return serving.Wall(requests_per_hour=rate, prices=_fake_prices(), budget=budget)


def _decide(client: Scripted, wall: serving.Wall, best: Experiment) -> sup.SupervisorDecision:
    return vision_supervisor(client, wall=wall).decide(
        data_summary="Images: 10", baseline=baseline_result(), history=[best], carried_best=best
    )


def test_the_wall_takes_an_over_budget_entry_off_the_line_and_prices_it_under_a_heading() -> None:
    best = first_try()
    client = Scripted(_BIGGER_BRIEF)
    wall = _wall(10.0)
    _decide(client, wall, best)
    user = client.seen[0][0][1].content
    before_heading, heading = user.split("Over the serving budget", maxsplit=1)
    assert "convnext_tiny" not in before_heading
    assert "Levers ready now: image-size: keep the best and train at 128 px" in before_heading
    assert heading.startswith(
        " ($10 a month at 50,000 requests an hour): backbone: keep the recipe and swap the "
        "backbone to convnext_tiny ($15 a month). These cost more to serve than the serving "
        "budget allows"
    )
    assert "never prefer one for being cheaper" in heading
    assert len(client.seen) == 1  # an affordable brief is not nudged
    # The split is a refusal too, remembered for the end of the run and for the Researcher.
    assert [(r.what, round(r.usd_per_month, 2), r.kind, r.network) for r in wall.refused] == [
        (
            "keep the recipe and swap the backbone to convnext_tiny",
            14.6,
            "off the line",
            "convnext_tiny",
        )
    ]
    assert wall.ruled_out() == ["convnext_tiny"]


_B0_FINDING = "- fine-tune efficientnet_b0 on all layers <doi:10.3390/rs71114680>"
_SMALL_FINDING = "- fine-tune mobilenetv3_small_100 on all layers <doi:10.1/m>"
_VIT_FINDING = "- google/vit-base-patch16-224 on remote sensing scenes <doi:10.3390/rs13030516>"
_OWN_SMALL_BRIEF = (
    "next: own-model: write torch code for mobilenetv3_small_100 with pretrained weights, "
    "all layers, at 64 px (because a literature finding names mobilenetv3_small_100)"
)
_OWN_VIT_BRIEF = (
    "next: own-model: write torch code for google/vit-base-patch16-224 with pretrained "
    "weights, all layers, at 64 px (because a literature finding names it)"
)


def _decide_found(
    client: Scripted, wall: serving.Wall, best: Experiment | None, findings: str
) -> sup.SupervisorDecision:
    return vision_supervisor(client, wall=wall).decide(
        data_summary="Images: 10",
        baseline=baseline_result(),
        history=[best] if best is not None else [],
        carried_best=best,
        known_findings=findings,
    )


def test_on_the_first_iteration_an_emptied_line_stops_before_any_model_call() -> None:
    client = Scripted()
    wall = _wall(5.0)  # $5 is under even the first pretrained try
    decision = vision_supervisor(client, wall=wall).decide(
        data_summary="Images: 10", baseline=baseline_result(), history=[]
    )
    assert client.seen == []
    assert decision == sup.SupervisorDecision(
        stop=True, title="over the serving budget", brief="", stopped_because="over_budget"
    )
    assert [(r.kind, r.network, round(r.usd_per_month, 2)) for r in wall.refused] == [
        ("off the line", "resnet18", 7.3)
    ]


def test_on_the_first_iteration_the_block_follows_the_line_under_no_experiments_yet() -> None:
    """At 400,000 requests an hour the first pretrained try costs $15 and
    mobilenetv3_small_100 at the session's 64 px $7, so the finding stays on the line and
    the try goes under it."""
    client = Scripted(_OWN_SMALL_BRIEF)
    decision = _decide_found(client, _wall(10.0, rate=400_000), None, _SMALL_FINDING)
    after = client.seen[0][0][1].content.split("No experiments yet")[1]
    line, heading = after.split("Over the serving budget", maxsplit=1)
    assert "Levers ready now: own-model: write torch code for mobilenetv3_small_100" in line
    assert heading.startswith(
        " ($10 a month at 400,000 requests an hour): backbone: fine-tune resnet18"
    )
    assert "($15 a month)" in heading
    assert "mobilenetv3_small_100" in decision.brief


def test_efficientnet_b0_at_64_px_costs_what_the_resnet18_try_does_so_neither_fits() -> None:
    """The test table's first pretrained try, resnet18 at 64 px in 10 ms, costs $15 at
    400,000 requests an hour. efficientnet_b0 at the session's 64 px was $7 while its time
    was timm's 224 px time scaled by pixel count; on the size curve of the networks
    measured here it is 10.5 ms, two boxes like the try, so the line is empty."""
    client = Scripted()
    wall = _wall(10.0, rate=400_000)
    decision = _decide_found(client, wall, None, _B0_FINDING)
    assert client.seen == []
    assert decision.stopped_because == "over_budget"
    assert [(r.network, round(r.usd_per_month, 2)) for r in wall.refused] == [
        ("resnet18", 14.6),
        ("efficientnet_b0", 14.6),
    ]


def test_a_brief_naming_an_over_budget_network_is_refused_with_the_first_affordable_entry_named() -> (
    None
):
    best = first_try()
    client = Scripted(_SWAP_BRIEF, _BIGGER_BRIEF)
    wall = _wall(10.0)
    decision = _decide(client, wall, best)
    assert len(client.seen) == 2
    nudge = client.seen[1][0][-1].content
    assert nudge.startswith(
        "Rejected: keep the recipe and swap the backbone to convnext_tiny costs about $15 a "
        "month to serve at 50,000 requests an hour, above the $10 a month serving budget. The "
        "serving budget is a wall on what is in the running, not a weight on the score: brief "
        "the first entry on Levers ready now instead, copied as it is written there: "
        "image-size: keep the best and train at 128 px (because"
    )
    assert not decision.stop
    assert "128 px" in decision.brief
    swap = "keep the recipe and swap the backbone to convnext_tiny"
    assert [(r.what, r.kind, r.network) for r in wall.refused] == [
        (swap, "off the line", "convnext_tiny"),
        (swap, "brief refused", "convnext_tiny"),
    ]


def test_a_persisted_over_budget_brief_falls_back_to_the_first_affordable_entry() -> None:
    best = first_try()
    client = Scripted(_SWAP_BRIEF, _SWAP_BRIEF)
    decision = _decide(client, _wall(10.0), best)
    assert decision.title == "evidence: image-size"
    assert "next: image-size: keep the best and train at 128 px (because" in decision.brief
    assert "convnext_tiny" not in decision.brief


def test_with_everything_over_the_budget_the_supervisor_stops_and_asks_the_model_nothing() -> None:
    """Seen live on the $20 run: with every entry off the line, the model briefed an own
    model with no loadable name twice, and the path meant for an empty line accepted it. A
    line the wall emptied never reaches the model now; the loop takes the stop from here."""
    best = first_try(trains=(0.98, 0.98, 0.98))  # not rising, so no epochs entry opens
    client = Scripted()
    wall = _wall(5.0)
    decision = _decide(client, wall, best)
    assert client.seen == []
    assert decision.stop
    assert decision.stopped_because == "over_budget"
    assert (decision.title, decision.brief) == ("over the serving budget", "")
    assert [(r.what, r.kind, r.network) for r in wall.refused] == [
        (
            "keep the recipe and swap the backbone to convnext_tiny",
            "off the line",
            "convnext_tiny",
        ),
        ("keep the best and train at 128 px", "off the line", ""),
    ]
    # resnet18 was refused only at 128 px, above the 64 px it is offered at: not ruled out.
    assert wall.ruled_out() == ["convnext_tiny"]


def test_an_own_model_with_no_price_does_not_hold_an_emptied_line_open() -> None:
    """Day 3 left an unpriced entry on the line, so a Hugging Face name outside timm's table
    kept a $5 line open, and a network nobody could price was the one left to brief."""
    best = first_try(trains=(0.98, 0.98, 0.98))
    client = Scripted()
    decision = _decide_found(client, _wall(5.0), best, _VIT_FINDING)
    assert client.seen == []
    assert decision.stopped_because == "over_budget"


def test_an_own_model_with_no_price_goes_under_the_heading_as_not_priced() -> None:
    best = first_try()
    client = Scripted(_OWN_SMALL_BRIEF)
    decision = _decide_found(
        client, _wall(10.0, rate=400_000), best, f"{_SMALL_FINDING}\n{_VIT_FINDING}"
    )
    line, heading = client.seen[0][0][1].content.split("Over the serving budget", maxsplit=1)
    assert "Levers ready now: own-model: write torch code for mobilenetv3_small_100" in line
    assert "google/vit-base-patch16-224" not in line
    assert "google/vit-base-patch16-224" in heading
    assert "at 64 px (not priced)" in heading
    assert "An own model marked not priced has no size to price it from" in heading
    assert len(client.seen) == 1
    assert "mobilenetv3_small_100" in decision.brief


def test_a_brief_naming_an_own_model_with_no_price_is_refused_only_under_a_budget() -> None:
    best = first_try()
    found = f"{_SMALL_FINDING}\n{_VIT_FINDING}"
    client = Scripted(_OWN_VIT_BRIEF, _OWN_SMALL_BRIEF)
    decision = _decide_found(client, _wall(10.0, rate=400_000), best, found)
    assert len(client.seen) == 2
    nudge = client.seen[1][0][-1].content
    assert nudge.startswith(
        "Rejected: the serving cost of google/vit-base-patch16-224 cannot be priced, and "
        "under the $10 a month serving budget an own model with no price is off the line. "
        "The serving budget is a wall on what is in the running"
    )
    assert "as it is written there: own-model: write torch code for mobilenetv3_small_100" in nudge
    assert "mobilenetv3_small_100" in decision.brief
    persisted = Scripted(_OWN_VIT_BRIEF, _OWN_VIT_BRIEF)
    decision = _decide_found(persisted, _wall(10.0, rate=400_000), best, found)
    assert decision.title == "evidence: own-model"
    assert "mobilenetv3_small_100" in decision.brief
    # With no budget the Day 3 rule holds: the wall acts on numbers it has.
    free = Scripted(_OWN_VIT_BRIEF)
    decision = _decide_found(free, _wall(None, rate=400_000), best, found)
    assert len(free.seen) == 1
    assert "google/vit-base-patch16-224" in decision.brief


def test_every_model_a_finding_names_is_its_own_entry_so_a_refused_one_hides_nothing() -> None:
    """Day 3 opened one own-model entry, the alphabetical first: with convnext_large over
    the budget, the affordable model named after it never reached the line, and the
    refused name re-opened every iteration."""
    best = first_try()
    found = "- fine-tune convnext_large on all layers <doi:10.1000/a>\n" + _SMALL_FINDING
    wall = _wall(10.0, rate=400_000)
    client = Scripted(_OWN_SMALL_BRIEF)
    _decide_found(client, wall, best, found)
    line, heading = client.seen[0][0][1].content.split("Over the serving budget", maxsplit=1)
    assert "own-model: write torch code for mobilenetv3_small_100" in line
    assert "own-model: write torch code for convnext_large" in heading
    assert "($58 a month)" in heading
    assert "convnext_large" in wall.ruled_out()
    again = Scripted(_OWN_SMALL_BRIEF)
    _decide_found(again, wall, best, found)
    assert "convnext_large" not in again.seen[0][0][1].content


def test_the_ladder_gets_the_ruled_out_names_and_one_entry_per_model_only_under_a_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    real = vl.ready

    def spy(*args: Any, **kw: Any) -> list[vl.Ready]:
        seen.append(kw)
        return real(*args, **kw)

    monkeypatch.setattr(vl, "ready", spy)
    best = first_try()
    wall = _wall(10.0)
    wall.record_refusal("convnext_large", 21.9, "off the line", network="convnext_large")
    wall.record_refusal("resnet50", 40.0, "brief refused", budget=20.0, network="resnet50")
    _decide(Scripted(_BIGGER_BRIEF), wall, best)
    _decide(Scripted(_SWAP_BRIEF), _wall(None), best)
    assert [(kw["per_model"], list(kw["ruled_out"])) for kw in seen] == [
        (True, ["convnext_large"]),
        (False, []),
    ]


def test_with_nothing_open_a_brief_over_the_budget_is_told_only_the_user_moves_it() -> None:
    payload = {
        "model": "efficientnet_b0",
        "image_size": 224,
        "epochs": 12,
        "seconds": 3000,
        "val": 0.983,
        "val_accuracy": 0.983,
    }
    own = experiment(
        [model_cell(payload), submit_cell(payload, code="submit_probabilities(h, model='e')")],
        "next: own-model: write torch code for efficientnet_b0",
        0.9830,
        carried=RECIPE,
    )
    client = Scripted(_SWAP_BRIEF, _SWAP_BRIEF)
    with pytest.raises(sup.SupervisorError, match="over-budget brief refused"):
        _decide(client, _wall(5.0), own)
    nudge = client.seen[1][0][-1].content
    assert nudge.startswith("Rejected: keep the recipe and swap the backbone to convnext_tiny")
    assert "Only the user moves the serving budget. Brief ONE change that trains" in nudge
    assert nudge.endswith(
        "Levers ready now: none; no lever's evidence fires on this run's numbers."
    )
    assert "vision_all_over_budget_nudge" not in sup._PROMPTS


def test_a_stop_the_model_sends_is_no_stop_and_carries_no_reason_of_the_harness() -> None:
    assert sup.SupervisorDecision(False, "a", "b").stopped_because == ""
    client = Scripted()
    client.replies = [
        ChatResponse(
            model="m",
            tool_calls=[
                ToolCall(
                    id="0", name="plan_next", arguments={"stop": True, "brief": "", "title": "t"}
                )
            ],
        )
    ]
    with pytest.raises(sup.SupervisorError, match="plan_next returned no brief"):
        _decide(client, _wall(1000.0), first_try())
    assert len(client.seen) == 1
    assert "stop" not in client.seen[0][1][0].parameters["properties"]


def test_a_budget_typed_under_the_best_closes_the_levers_that_keep_its_network_too() -> None:
    """Epochs keeps resnet18 at 64 px, which costs what the best costs: under a $5 budget
    it is over the wall with everything else, so the run trains nothing it cannot bank."""
    line, over = vl.split_by_budget([_SWAP, _BIGGER, _MORE], RECIPE, 64, _wall(5.0).price_recipe)
    assert line == []
    assert [(r.lever, round(usd, 2)) for r, usd in over] == [
        ("backbone", 14.6),
        ("image-size", 7.3),
        ("epochs", 7.3),
    ]


def test_a_wall_with_no_budget_sends_the_bytes_main_sends() -> None:
    best = first_try()
    client = Scripted(_SWAP_BRIEF)
    _decide(client, _wall(None), best)
    sent = "\n".join(m.content for m in client.seen[0][0])
    assert hashlib.sha256(sent.encode()).hexdigest() == _IMAGE_CALL_ON_MAIN


def test_a_wall_nothing_crosses_sends_the_bytes_main_sends_too() -> None:
    best = first_try()
    client = Scripted(_SWAP_BRIEF)
    _decide(client, _wall(1000.0), best)
    sent = "\n".join(m.content for m in client.seen[0][0])
    assert hashlib.sha256(sent.encode()).hexdigest() == _IMAGE_CALL_ON_MAIN


def test_the_history_row_says_when_a_score_was_over_the_budget() -> None:
    best = first_try()
    best.candidate.changes["over_budget"] = 36.79
    row = sup._format_history([best], "accuracy", "vision")[0]
    assert (
        "accuracy=0.9785 [over the serving budget at $37 a month: a real score, but never "
        "the winner]"
    ) in row


def test_a_flagged_score_over_the_budget_says_both() -> None:
    best = first_try()
    best.candidate.changes["critic_flagged"] = "suspicious gain: over every validation score"
    flagged = "- try -> accuracy=0.9785 [suspicious gain: over every validation score]"
    assert sup._format_history([best], "accuracy", "vision")[0] == flagged
    best.candidate.changes["over_budget"] = 24.53
    assert sup._format_history([best], "accuracy", "vision")[0] == (
        f"{flagged} [over the serving budget at $25 a month: a real score, but never the winner]"
    )


def test_a_brief_is_not_refused_for_the_size_its_reason_names() -> None:
    """At 128 px resnet18 is over this budget and at 64 px it is not. The ladder says so, and
    a model that copies it without the bracket still asks for the network that fits."""
    cell, payload = fit_cell({**RECIPE, "image_size": 128}, [0.9, 0.95, 0.97], 0.97)
    dear = experiment(
        [cell, submit_cell(payload)], "next: backbone: resnet18", 0.98, carried=BASELINE
    )
    dear.candidate.changes["over_budget"] = 14.6
    wall = _wall(10.0, rate=100_000)
    why = "because resnet18 at 128 px was over the serving budget"
    client = Scripted(f"next: backbone: resnet18, {why}.")

    decision = vision_supervisor(client, wall=wall).decide(
        data_summary="Images: 10", baseline=baseline_result(), history=[dear]
    )

    assert f"at the session image size ({why})." in client.seen[0][0][1].content
    assert len(client.seen) == 1
    assert decision.brief.endswith(f"next: backbone: resnet18, {why}.")
    assert wall.refused == []


# ─── the Researcher and the Pricer go back and forth (v0.7 Day 4) ─────────────


_TWO_MODELS = (
    "- fine-tune timm convnext_large at 224 px — a large network <doi:10.1/a>\n"
    "- efficientnet_b0 — small and quick <doi:10.1/b>"
)
_OWN_MOVE = "write torch code for {} with pretrained weights, all layers, at {} px"


def _own_entries(
    history: list[Experiment], carried: Experiment | None, **kw: Any
) -> list[vl.Ready]:
    return [r for r in ready_for(history, carried, per_model=True, **kw) if r.lever == "own-model"]


@pytest.mark.parametrize(
    "written",
    [
        "timm/efficientnet_b0",
        "timm/efficientnet_b0.ra_in1k",
        "hf_hub:timm/efficientnet_b0",
        "hf-hub:timm/efficientnet_b0.ra_in1k",
        "TIMM/EfficientNet_B0",
    ],
)
def test_a_timm_hub_id_is_the_one_architecture_it_loads(written: str) -> None:
    move = f"write torch code for {written} with pretrained weights, all layers, at 64 px"
    assert vl.models_named(move) == ["efficientnet_b0"]
    assert vl.missing_value(f"next: own-model: {move}") is None
    assert vl.model_name({"model": written}) == "efficientnet_b0"


def test_a_hub_id_for_a_network_fit_trains_or_for_a_plain_word_names_no_model() -> None:
    assert vl.models_named("use timm/convnext_tiny.fb_in1k") == []
    assert vl.models_named("hf_hub:timm/resnet50.a1_in1k") == []
    assert vl.models_named("the timm/models folder") == []
    assert vl.models_named("write torch code for facebook/convnextv2-tiny-1k-224") == [
        "facebook/convnextv2-tiny-1k-224"
    ]


def test_an_own_model_tried_under_its_hub_id_is_not_offered_again() -> None:
    own = own_try("hf_hub:timm/efficientnet_b0.ra_in1k")
    finding = "- fine-tune timm/efficientnet_b0 on all layers <doi:10.1/b>"
    assert "own-model" not in [r.lever for r in ready_for([own], own, findings=finding)]
    assert _own_entries([own], own, findings=finding) == []


# The shape Day 3's probe recorded: 18 of 20 first briefs from gemma4:12b wrote the value
# as a bare number, and the no-value guard sent each back until the fallback carried.
_BARE_224 = (
    "next: image-size: 224 (because a pretrained network sees more detail above 128 px, and "
    "224 px fits the budget at about 144s)"
)


@pytest.mark.parametrize(
    ("brief", "lever", "value"),
    [
        (_BARE_224, "image-size", 224),
        ("next: image-size: 224", "image-size", 224),
        ("next: image-size: 128.", "image-size", 128),
        (
            "next: epochs: 6 (because training was still rising at the last epoch "
            "(0.912 -> 0.981))",
            "epochs",
            6,
        ),
    ],
)
def test_a_value_written_as_a_bare_number_is_the_value(brief: str, lever: str, value: int) -> None:
    assert vl.lever_class(brief) == lever
    assert vl.proposed_value(lever, vl.change_clause(brief)) == value
    assert vl.missing_value(brief) is None


@pytest.mark.parametrize(
    "brief",
    [
        "next: image-size: keep the best (because 224 px fits the budget at about 144s)",
        "next: epochs: train longer (because 6 epochs was still rising)",
        "next: image-size: 16",
        "next: image-size: 512 (because the images are large)",
        "next: epochs: 64",
        "next: image-size: 128 or 224",
        "next: image-size: go to 224",
    ],
)
def test_a_bare_number_is_a_value_only_as_the_whole_clause_and_in_range(brief: str) -> None:
    lever = vl.lever_class(brief)
    assert vl.missing_value(brief) == f"the {lever} move states exactly ONE new value"


def test_a_bare_number_brief_is_priced_banked_and_run_as_the_model_wrote_it() -> None:
    best = first_try()
    assert vl.brief_recipe(_BARE_224, RECIPE, 64) == {"backbone": "resnet18", "image_size": 224}
    assert vl.banked("next: image-size: 64", best) == (
        "the carried best already trains with image_size=64"
    )
    brief = "next: image-size: 128 (because a pretrained network sees more detail above 64 px)"
    client = Scripted(brief)
    decision = vision_supervisor(client).decide(
        data_summary="Images: 10", baseline=baseline_result(), history=[best], carried_best=best
    )
    assert len(client.seen) == 1  # the model's own brief, not the fallback
    assert "128" in decision.brief


def test_under_a_budget_every_named_model_is_an_entry_of_its_own_in_the_findings_order() -> None:
    best = first_try()
    assert [(r.move, r.reason) for r in _own_entries([best], best, findings=_TWO_MODELS)] == [
        (_OWN_MOVE.format("convnext_large", 224), "a literature finding names convnext_large"),
        (_OWN_MOVE.format("efficientnet_b0", 64), "a literature finding names efficientnet_b0"),
    ]
    # A name the wall refused stays out, however the refusal wrote it, and a tried one too.
    left = _own_entries([best], best, findings=_TWO_MODELS, ruled_out=["timm/convnext_large"])
    assert [r.move for r in left] == [_OWN_MOVE.format("efficientnet_b0", 64)]
    own = own_try("efficientnet_b0")
    assert _own_entries([own], own, findings=_TWO_MODELS, ruled_out=["convnext_large"]) == []


def test_an_own_model_entry_trains_at_the_stated_size_else_the_incumbents_else_the_sessions() -> (
    None
):
    plain = "- efficientnet_b0 — small and quick <doi:10.1/b>"
    (first,) = _own_entries([], None, findings=plain, default_size=96)
    assert first.move == _OWN_MOVE.format("efficientnet_b0", 96)
    cell, payload = fit_cell({**RECIPE, "image_size": 128}, [0.9, 0.95, 0.97], 0.97, start=RECIPE)
    at_128 = experiment([cell, submit_cell(payload)], "next: image-size: 128", 0.97, carried=RECIPE)
    (carried,) = _own_entries([at_128], at_128, findings=plain, default_size=96)
    assert carried.move == _OWN_MOVE.format("efficientnet_b0", 128)
    stated = "- efficientnet_b0 at 160 px — small and quick <doi:10.1/b>"
    (sized,) = _own_entries([at_128], at_128, findings=stated, default_size=96)
    assert sized.move == _OWN_MOVE.format("efficientnet_b0", 160)
    # A line that states two sizes states neither.
    two = "- efficientnet_b0 at 160 px beats resnet50 at 224 px <doi:10.1/b>"
    (unsure,) = _own_entries([at_128], at_128, findings=two, default_size=96)
    assert unsure.move == _OWN_MOVE.format("efficientnet_b0", 128)


def test_a_model_the_catalog_pass_named_says_where_it_came_from() -> None:
    best = first_try()
    finding = "- mobilenetv3_small_100 — a small ImageNet network <catalog:timm_models.txt>"
    (entry,) = _own_entries([best], best, findings=finding)
    assert entry.reason == "the Researcher picked mobilenetv3_small_100 from the timm catalog"
    assert entry.move == _OWN_MOVE.format("mobilenetv3_small_100", 64)


def test_every_per_model_entry_passes_the_guard_and_is_priced_where_it_trains() -> None:
    best = first_try()
    findings = (
        f"{_TWO_MODELS}\n"
        "- mobilenetv3_small_100 — tiny <catalog:timm_models.txt>\n"
        "- facebook/convnextv2-tiny-1k-224 — a hub model <doi:10.1/c>"
    )
    own = _own_entries([best], best, findings=findings)
    assert [vl.entry_recipe(r, RECIPE, 64) for r in own] == [
        {"model": "convnext_large", "image_size": 224},
        {"model": "efficientnet_b0", "image_size": 64},
        {"model": "mobilenetv3_small_100", "image_size": 64},
        {"model": "facebook/convnextv2-tiny-1k-224", "image_size": 64},
    ]
    for entry in own:
        brief = f"next: own-model: {entry.move} (because {entry.reason})."
        assert vl.missing_value(brief) is None, brief
        assert vl.brief_recipe(brief, RECIPE, 64) == vl.entry_recipe(entry, RECIPE, 64)


def test_an_own_model_brief_is_priced_at_the_size_it_states_else_the_sessions() -> None:
    assert vl.brief_recipe(LIVE_BRIEF_OWN, RECIPE, 128) == {
        "model": "efficientnet_b0",
        "image_size": 64,
    }
    unsized = "next: own-model: write torch code for efficientnet_b0 with pretrained weights"
    assert vl.brief_recipe(unsized, RECIPE, 64) == {"model": "efficientnet_b0", "image_size": 64}
    assert vl.brief_recipe(unsized, {}, 96) == {"model": "efficientnet_b0", "image_size": 96}


def test_without_a_budget_the_own_model_entry_reads_exactly_as_main_read_it() -> None:
    best = first_try()
    assert vl.ready_line(ready_for([best], best, findings=FINDINGS)).endswith(
        "own-model: write torch code for efficientnet_b0 with pretrained weights, all layers, "
        "at the input size its pretrained_cfg names (because a literature finding names "
        "efficientnet_b0 and vit_base_patch16_224)."
    )
    # With no findings there is no own-model entry to split, so per_model changes nothing.
    assert ready_for([best], best, per_model=True) == ready_for([best], best)


def test_the_network_an_entry_would_train_is_what_the_wall_rules_out() -> None:
    stack = _entry(
        "layer-stack", f"train a network from zero through fit(), with layers {STACK}", STACK
    )
    hub = _entry("own-model", "write torch code for hf_hub:timm/convnext_large.fb_in22k at 64 px")
    assert [vl.entry_network(e, RECIPE, 64) for e in (_SWAP, _BIGGER, _MORE, hub, stack)] == [
        "convnext_tiny",
        "resnet18",
        "resnet18",
        "convnext_large",
        "",
    ]
    own = {"model": "efficientnet_b0", "image_size": 64}
    assert vl.entry_network(_BIGGER, own, 64) == "efficientnet_b0"
    assert vl.entry_network(_MORE, {}, 64) == ""  # nothing carried, nothing named


def test_under_a_budget_an_own_model_the_pricer_cannot_size_goes_under_the_heading() -> None:
    sized = _entry("own-model", _OWN_MOVE.format("efficientnet_b0", 64))
    unsized = _entry("own-model", _OWN_MOVE.format("facebook/convnextv2-tiny-1k-224", 64))
    headless = _entry("custom-head", "fine-tune resnet18 with a head nobody wrote")

    def pricer(recipe: Any) -> Priced:
        if recipe is None or "/" in str(recipe.get("model", "")):
            return Priced(None, True, unpriced_because="not in timm's table")
        return Priced(12.26, True, host="aws t4g.small")

    line, over = vl.split_by_budget([unsized, sized, headless], RECIPE, 64, pricer)
    assert line == [sized, headless]  # any other unpriced entry stays on the line
    assert over == [(unsized, None)]
    real = vl.split_by_budget([unsized], RECIPE, 64, _wall(20.0).price_recipe)
    assert real == ([], [(unsized, None)])


def test_new_models_are_the_named_ones_the_wall_has_not_ruled_out() -> None:
    findings = (
        f"{_TWO_MODELS}\n"
        "- hf_hub:timm/mobilenetv3_small_100.lamb_in1k — tiny <catalog:timm_models.txt>"
    )
    assert vl.new_models(findings, []) == [
        "convnext_large",
        "efficientnet_b0",
        "mobilenetv3_small_100",
    ]
    assert vl.new_models(findings, ["convnext_large", "timm/efficientnet_b0"]) == [
        "mobilenetv3_small_100"
    ]
    assert vl.new_models("- fine-tune resnet18, then convnext_tiny <doi:10.1/a>", []) == []


# ─── what the integration check added (v0.7 Day 4) ───────────────────────────


def test_a_line_emptied_only_by_models_ruled_out_earlier_stops_with_no_model_call() -> None:
    """Nothing this run's numbers open, and the one model the findings name was refused
    under this budget before: the ladder leaves it off, so the line is empty with nothing
    over it, and asking the model would only re-brief the refused network."""
    best = first_try(secs=200, trains=(0.98, 0.98, 0.98))
    wall = _wall(1000.0)
    wall.record_refusal(
        "write torch code for convnext_large", 90.0, "off the line", network="convnext_large"
    )
    client = Scripted()
    decision = _decide_found(
        client, wall, best, "- fine-tune convnext_large on all layers <doi:10.1/a>"
    )
    assert client.seen == []
    assert decision.stopped_because == "over_budget"


def test_an_unpriced_model_is_ruled_out_so_the_researcher_is_never_handed_it_back() -> None:
    best = first_try(trains=(0.98, 0.98, 0.98))
    wall = _wall(5.0)
    _decide_found(Scripted(), wall, best, _VIT_FINDING)
    assert "google/vit-base-patch16-224" in wall.ruled_out()
    assert vl.new_models(_VIT_FINDING, wall.ruled_out()) == []
    (refused,) = [r for r in wall.refused if r.network == "google/vit-base-patch16-224"]
    assert refused.usd_per_month is None


def test_under_a_budget_a_vague_own_model_brief_is_refused_not_trained() -> None:
    """With nothing open, the older path accepted a persisted brief and asked for papers,
    which would train a network no one could price. Under a budget it runs out instead."""
    payload = {
        "model": "efficientnet_b0",
        "image_size": 224,
        "epochs": 12,
        "seconds": 3000,
        "val": 0.983,
        "val_accuracy": 0.983,
    }
    own = experiment(
        [model_cell(payload), submit_cell(payload, code="submit_probabilities(h, model='e')")],
        "next: own-model: write torch code for efficientnet_b0",
        0.9830,
        carried=RECIPE,
    )
    vague = "next: own-model: write torch code for a mystery network (because a paper says so)"
    with pytest.raises(sup.SupervisorError, match="own-model brief with no price refused"):
        _decide(Scripted(vague, vague), _wall(1000.0), own)
    decision = _decide(Scripted(vague, vague), _wall(None), own)
    assert decision.want_research  # without a budget the old research path stands


def test_a_refused_brief_names_its_network_the_way_the_ladder_does() -> None:
    best = first_try()
    wall = _wall(10.0)
    _decide(Scripted(_SWAP_BRIEF, _BIGGER_BRIEF), wall, best)
    kinds = {r.kind: r.network for r in wall.refused}
    assert kinds == {"off the line": "convnext_tiny", "brief refused": "convnext_tiny"}
    assert vl.recipe_network({"backbone": "layers_net", "layers": STACK}) == ""
    assert vl.recipe_network({"model": "hf_hub:timm/efficientnet_b0.ra_in1k"}) == (
        "efficientnet_b0"
    )


def test_a_hugging_face_id_keeps_its_spelling_and_a_timm_name_loses_its_tag() -> None:
    assert vl.model_name({"model": "google/vit-base-patch16-224"}) == (
        "google/vit-base-patch16-224"
    )
    assert vl.model_name({"model": "timm/efficientnet_b0.ra_in1k"}) == "efficientnet_b0"
    assert vl.model_name({"model": "EfficientNet-B0"}) == "efficientnet_b0"


def test_new_models_skip_what_this_run_already_tried() -> None:
    tried = own_try("efficientnet_b0")
    assert vl.tried_models([tried]) >= {"efficientnet_b0"}
    findings = "- fine-tune efficientnet_b0 on all layers <doi:10.1/a>"
    assert vl.new_models(findings, []) == ["efficientnet_b0"]
    assert vl.new_models(findings, [], vl.tried_models([tried])) == []


def test_the_round_trip_through_the_real_supervisor_finds_a_model_that_fits() -> None:
    """The seams between the pieces in one run: the real Supervisor on a scripted client,
    a Researcher whose second pass names a model, and the loop's round trip. The first
    decide stops over the budget with no model call; the Researcher is told what was ruled
    out and nothing about money; the second decide briefs the model it named."""
    from iterate.core.agent_loop import _decide_within_the_wall
    from iterate.core.researcher import Findings, Suggestion

    class _Researcher:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def research(self, **kw: Any) -> Findings:
            self.calls.append(kw)
            return Findings(
                suggestions=[
                    Suggestion(
                        "fine-tune mobilenetv3_small_100 on all layers at 64 px",
                        "small and quick on 64 px tiles",
                        "doi:10.1/m",
                    )
                ],
                papers_seen=8,
            )

    # Nothing this run's numbers open (200 s epochs leave no room), the one model the
    # papers named costs $87.60 at 224 px and 400,000 requests an hour on the test table,
    # and the second pass names one that serves at 64 px on one $7.30 box.
    best = first_try(secs=200, trains=(0.98, 0.98, 0.98))
    wall = _wall(10.0, rate=400_000)
    brief = (
        "next: own-model: write torch code for mobilenetv3_small_100 with pretrained weights, "
        "all layers, at 64 px (because a literature finding names mobilenetv3_small_100)"
    )
    client = Scripted(brief)
    supervisor = vision_supervisor(client, wall=wall)
    researcher = _Researcher()
    extra: dict[str, Any] = {
        "this_run": [best],
        "known_findings": "- fine-tune vit_base_patch16_224 at 224 px <doi:10.1/v>",
    }

    def decide(**kw: Any) -> sup.SupervisorDecision:
        return supervisor.decide(
            data_summary="Images: 10",
            baseline=baseline_result(),
            history=[best],
            carried_best=best,
            **kw,
        )

    decision, rounds, findings = _decide_within_the_wall(
        decide,
        extra,
        [],
        wall=wall,
        researcher=researcher,  # type: ignore[arg-type]
        controller=None,
        profile="Images: 10",
        this_run=[best],
        findings=None,
        max_rounds=2,
        iteration=2,
    )
    assert rounds == 1
    assert researcher.calls[0]["ruled_out"] == ["vit_base_patch16_224"]
    assert "$" not in repr(researcher.calls)
    assert len(client.seen) == 1  # the first decide asked the model nothing
    assert not decision.stop
    assert "mobilenetv3_small_100" in decision.brief
    assert findings is not None
    assert "mobilenetv3_small_100" in extra["known_findings"]


def test_a_phrase_with_a_slash_is_not_a_hugging_face_model() -> None:
    for phrase in [
        "k-fold/out-of-fold target encoding",
        "compare one-hot/target-encoding",
        "RandAugment/TrivialAugment-Wide policies at 64 px",
        "a train/val-split of the tiles",
    ]:
        assert vl.models_named(phrase) == []
    for model_id in ["google/vit-base-patch16-224", "microsoft/resnet-50", "facebook/dinov2-small"]:
        assert vl.models_named(model_id) == [model_id]


def test_under_a_budget_the_models_a_round_found_stay_on_the_line_behind_a_repair() -> None:
    """A failure opens only its repair, and the wall may refuse the repair: the models the
    Researcher just named must still be on the line, or the round was spent for nothing."""
    best = first_try()
    oom = experiment(
        [
            {
                "code": "f = fit(backbone='convnext_tiny')",
                "stdout": "",
                "source": "agent",
                "error": "out of memory on mps at batch_size=128, image_size=384: halve one of them",
            }
        ],
        "next: backbone: keep the recipe and swap the backbone to convnext_tiny",
        None,
        carried=RECIPE,
        error="no predictions were written",
    )
    findings = "- fine-tune efficientnet_b0 on all layers <doi:10.1/a>"
    (repair,) = ready_for([best, oom], best, findings=findings)
    line = ready_for([best, oom], best, findings=findings, per_model=True)
    assert [r.lever for r in line] == ["backbone", "own-model"]
    assert line[0] == repair
    assert "efficientnet_b0" in line[1].move


def test_a_timm_id_the_catalog_does_not_list_keeps_its_prefix_so_it_reads_back() -> None:
    findings = "- fine-tune timm/vit_base_patch16_224_in21k on all layers <doi:10.1/a>"
    (entry,) = [
        r
        for r in ready_for([first_try()], first_try(), findings=findings, per_model=True)
        if r.lever == "own-model"
    ]
    assert "timm/vit_base_patch16_224_in21k" in entry.move
    assert vl.entry_network(entry, RECIPE, 64) == "vit_base_patch16_224_in21k"


def test_a_network_fixed_to_its_input_size_is_priced_and_trained_there() -> None:
    """The coder trains a ViT at its pretrained size whatever the brief says, so pricing it
    at the session's 64 px would pass it about twelve times too cheap."""
    findings = "- fine-tune vit_base_patch16_224 on all layers <doi:10.1/a>"
    (entry,) = [
        r
        for r in ready_for([first_try()], first_try(), findings=findings, per_model=True)
        if r.lever == "own-model"
    ]
    assert entry.move.endswith("at 224 px")
    assert vl.entry_recipe(entry, RECIPE, 64) == {
        "model": "vit_base_patch16_224",
        "image_size": 224,
    }
    assert vl.native_size("mobilenetv3_small_100") is None  # a width, not a size


def test_a_size_stated_for_another_model_on_the_line_is_not_read_as_this_ones() -> None:
    findings = "- efficientnet_b0 beats vit_small_patch16_384 when both train at 384 px <doi:1>"
    entries = {
        vl.models_named(r.move)[0]: r.move
        for r in ready_for([first_try()], first_try(), findings=findings, per_model=True)
        if r.lever == "own-model"
    }
    assert entries["efficientnet_b0"].endswith("at 64 px")
    assert entries["vit_small_patch16_384"].endswith("at 384 px")


def test_a_network_refused_above_the_size_the_ladder_offers_is_not_ruled_out() -> None:
    assert vl.at_its_floor({"model": "efficientnet_b0", "image_size": 384}, 64) is False
    assert vl.at_its_floor({"model": "efficientnet_b0", "image_size": 64}, 64) is True
    assert vl.at_its_floor({"model": "vit_base_patch16_224", "image_size": 224}, 64) is True
    best = first_try(trains=(0.98, 0.98, 0.98))
    big = (
        "next: own-model: write torch code for mobilenetv3_small_100 with pretrained weights, "
        "all layers, at 384 px (because a literature finding names mobilenetv3_small_100)"
    )
    wall = _wall(10.0, rate=400_000)
    _decide_found(Scripted(big, _OWN_SMALL_BRIEF), wall, best, _SMALL_FINDING)
    (brief,) = [r for r in wall.refused if r.kind == "brief refused"]
    assert brief.network == ""
    assert "mobilenetv3_small_100" not in wall.ruled_out()
