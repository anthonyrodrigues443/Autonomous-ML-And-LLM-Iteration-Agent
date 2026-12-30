"""The image family's lever classes, read from what a session's helpers printed.

A tabular lever is a class name in the code. An image fit is one call that names every
lever it sets, so the code cannot say which lever moved. The helpers print what ran:
the runner's epoch lines and ``FIT {json}`` from ``fit()``, ``MODEL {json}`` from
``evaluate(..., model=...)`` on the agent's own model, and ``SUBMITTED {json}`` from the
submit helpers. Everything here reads those lines against the recipe each try started
from, which ``fit()`` prints under "from".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources
from typing import TYPE_CHECKING, Any, NamedTuple

from iterate.core.scoring import equals
from iterate.targets import layers as arch

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from iterate.core.serving import Priced
    from iterate.schemas.experiment import Experiment

LEVERS: tuple[str, ...] = (
    "backbone",
    "own-model",
    "image-size",
    "epochs",
    "augmentation",
    "regularisation",
    "fine-tune-depth",
    "layer-stack",
    "custom-head",
)
FIT_FIELDS: dict[str, tuple[str, ...]] = {
    "backbone": ("backbone",),
    "image-size": ("image_size",),
    "epochs": ("epochs",),
    "augmentation": ("augment",),
    "regularisation": ("label_smoothing",),
    "fine-tune-depth": ("unfreeze", "lr", "head_init", "optimizer", "schedule"),
    "layer-stack": ("layers",),
    "custom-head": ("head", "drop_stages"),
}
LAYER_LEVERS = frozenset({"layer-stack", "custom-head"})
MODEL_FIELDS: dict[str, tuple[str, ...]] = {
    "image-size": ("image_size",),
    "epochs": ("epochs",),
    "augmentation": ("augment",),
    "regularisation": (
        "label_smoothing",
        "dropout",
        "weight_decay",
        "mixup",
        "cutmix",
        "drop_path",
    ),
    "fine-tune-depth": ("trainable", "unfreeze", "lr", "optimizer", "schedule"),
}
# The networks fit() itself trains: naming one of these is a backbone move, never an
# own-model one, however the brief words it.
FIT_BACKBONES = frozenset({"simple_cnn", "resnet18", "resnet50", "convnext_tiny"})
# The kinds fit() trains from zero. Mirrors targets.net.SCRATCH, which cannot be imported
# here because it pulls in torch. A layers net stays out of STRENGTH and COST: it has no
# pretrained rank and no measured seconds, so ready() branches on it by name.
FROM_ZERO = frozenset({"simple_cnn", "layers_net"})
# ImageNet-1k top-1 of the pinned weights, the order a stronger backbone is read in.
STRENGTH: dict[str, int] = {"simple_cnn": 0, "resnet18": 1, "resnet50": 2, "convnext_tiny": 3}
# Seconds per epoch against resnet18 at one size, from the Day 4 sweep's rows.
COST: dict[str, float] = {"simple_cnn": 0.5, "resnet18": 1.0, "resnet50": 3.5, "convnext_tiny": 3.5}
BENCH_EPOCHS = 3
# Mirrors dl.BASELINE.epochs, which cannot be imported here because it pulls in torch:
# the schedule merge() gives a from-zero network when nothing else is passed.
SCRATCH_EPOCHS = 20
MAX_EPOCHS = 12
BUDGET = 540.0
# Below this the last epoch's gain does not pay for doubling: measured on EuroSAT
# (+0.0405 then +0.0007 for five epochs) and Flowers102 (+0.0921 then +0.0130).
RISING = 0.05
GAP = {"train_acc": 0.03, "train_r2": 0.05}

_ALIASES: dict[str, str] = {
    "backbone-swap": "backbone",
    "pretrained-model": "backbone",
    "pretrained-backbone": "backbone",
    "model-swap": "backbone",
    "own-code": "own-model",
    "own-code-model": "own-model",
    "custom-model": "own-model",
    "resolution": "image-size",
    "input-size": "image-size",
    "image-resolution": "image-size",
    "epoch": "epochs",
    "augment": "augmentation",
    "data-augmentation": "augmentation",
    "regularization": "regularisation",
    "label-smoothing": "regularisation",
    "fine-tuning-depth": "fine-tune-depth",
    "finetune-depth": "fine-tune-depth",
    "unfreeze": "fine-tune-depth",
    "learning-rate": "fine-tune-depth",
    # Multi-word only: bare "head", "layers" and "architecture" are words the 12B
    # already writes into fine-tune and backbone tags.
    "from-scratch": "layer-stack",
    "new-head": "custom-head",
}
# Longest first so an alias wins over the class word inside it; the name breaks the tie,
# because set order is hash-randomised and the first two names are printed to the model.
_NAMES = sorted({*LEVERS, *_ALIASES}, key=lambda name: (-len(name), name))
_NEXT = re.compile(r"\bnext\s*:", re.IGNORECASE)
_TAG_CHARS = 40
_BECAUSE = re.compile(r"\(\s*because\b", re.IGNORECASE)
# The same reason without its bracket, behind a change or in front of it.
_BARE_BECAUSE = re.compile(r"(?:(?<=[\w)])[\s,;.]*\s|^\s*)because\b", re.IGNORECASE)
_SO = re.compile(r",?\s+so\s+(?!far\b)", re.IGNORECASE)
# A change that is ordered, where an order can stand: "the last try", "try 1", "the training
# set" and "train time" order nothing, and "keep" says what stays.
_ORDER = re.compile(
    r"(?:^|[,;.]|\b(?:and|then|now|only|just))\s*\b(?:add|change|drop|fine-tune|increase|lower"
    r"|raise|reduce|replace|retry|set|swap|switch|train(?!\s+(?:time|loss|acc\w*)\b)"
    r"|try(?!\s+\d+\b(?!\s*(?:px|pixels?|epochs?)\b))"
    r"|unfreeze|use(?!\s+of\b)|write)\b",
    re.IGNORECASE,
)
_GOES_ON = re.compile(r"\b(?:and|but|then)$", re.IGNORECASE)
_NEXT_PART = re.compile(r"(?<=[,;.])\s+")
_CALLS = {
    "FIT": re.compile(r"\bfit\s*\("),
    "MODEL": re.compile(r"\bevaluate\s*\("),
    "SUBMITTED": re.compile(r"\bsubmit(?:_probabilities|_numbers)?\s*\("),
}
_EPOCH = re.compile(r"^epoch (\d+)/(\d+) loss=\S+ (train_acc|train_r2)=(-?[\d.]+|nan) (\d+)s$")
_CUT = re.compile(r"^stopped in epoch (\d+)/(\d+): the fit budget ran out")
_OOM = re.compile(r"out of memory|allocate memory|invalid buffer size", re.IGNORECASE)
# An org/name id, kept apart from a DOI or a path by the lookbehind, and required to
# carry a digit or a hyphen somewhere so "training/validation" is not a model.
# The name part of a Hugging Face id carries a digit ("facebook/dinov2-small",
# "microsoft/resnet-50"); "one-hot/target-encoding" is a phrase, not a model.
_HF_ID = re.compile(r"(?<![\w/.:])[a-z][\w-]*/(?=[\w.-]*\d)[a-z][\w.-]*[a-z0-9]", re.IGNORECASE)
_TOKEN = re.compile(r"(?<![\w/.:])(?:timm[_/])?([a-z][a-z0-9_]*[a-z0-9])", re.IGNORECASE)
# A timm hub id is the one architecture it loads, whatever prefix and pretrained tag it
# carries: "hf_hub:timm/efficientnet_b0.ra_in1k" is efficientnet_b0, not an org/name id.
_TIMM_HUB = re.compile(
    r"(?<![\w/.:])(?:hf[_-]hub:)?timm/([a-z][a-z0-9_]*[a-z0-9])(?:\.[\w-]+)?", re.IGNORECASE
)
# The recipe keys whose value is a layer spec: a list cannot go in the set of tried
# values, so everything that compares one compares its canonical text instead.
_SPEC_KEYS = frozenset({"layers", "head"})
# A word of refusal anywhere in an ask shuts every lever the ask could open:
# "never build a network from scratch" is a ban, not a request.
_NO = re.compile(r"\b(?:never|no|not|don'?t|do not|stop|skip|avoid|without)\b", re.IGNORECASE)
_ASK_ZERO = re.compile(
    r"from[\s-]+(?:scratch|zero)|layer[\s-]+stack|(?:custom|own)[\s-]+(?:cnn|network|architecture)",
    re.IGNORECASE,
)
# Multi-word only, like the aliases: a bare "head with" is how a fine-tune-depth ask
# ("train more than the head with a lower lr") is written.
_ASK_HEAD = re.compile(
    r"(?:own|custom|new|bigger|deeper)[\s-]+(?:classifier[\s-]+)?head", re.IGNORECASE
)
_ASK_BLOCK = re.compile(r"last[\s_-]+(?:block|stage)", re.IGNORECASE)
# What the reader writes in front of a typed note, and the ONLY thing the ladder reads
# back: the note is clipped after the reader saw it, so a "no" word can fall off the end
# and a clipped stack still parses as a smaller network.
_MARK = re.compile(r"\[ask: ([^\]\n]*)\]")
# A stack written the way `fit_call` prints one, inside a sentence: a repair line hands
# the model a whole call, and what it copies back has to read as the value it names.
_IN_CALL = {
    key: re.compile(rf"\b{key}\s*=\s*(\[[^][]*\])", re.IGNORECASE) for key in ("layers", "head")
}


def _timm_names() -> frozenset[str]:
    text = resources.files("iterate.core").joinpath("timm_models.txt").read_text(encoding="utf-8")
    return frozenset(text.split())


_TIMM = _timm_names()
# What the catalog pass may name: every timm architecture shipped, and fit()'s pretrained ones.
CATALOG = _TIMM | (FIT_BACKBONES - FROM_ZERO)


def classes_named(brief: str) -> list[str]:
    """The lever classes in the move's tag, the text between "next:" and the colon after
    it, so a class word in the reason ("keep 3 epochs") names nothing."""
    match = _NEXT.search(brief)
    if match is None:
        return []
    rest = brief[match.end() :]
    colon = rest.find(":")
    if colon < 0 or colon > _TAG_CHARS:
        return []
    head = re.sub(r"[\s_]+", "-", rest[:colon].strip().lower())
    found: list[str] = []
    for name in _NAMES:
        pattern = rf"(?<![a-z]){re.escape(name)}(?![a-z])"
        if re.search(pattern, head):
            canonical = _ALIASES.get(name, name)
            if canonical not in found:
                found.append(canonical)
            head = re.sub(pattern, " ", head)
    return found


def lever_class(brief: str) -> str | None:
    named = classes_named(brief)
    return named[0] if len(named) == 1 else None


def change_clause(brief: str) -> str:
    """The change a move proposes, with its reason cut away: after the class tag, before
    "(because" or ", because", after the last "so" where no order stands before the reason. A
    value quoted as the reason ("resnet18 took 12s an epoch, so swap to convnext_tiny") is not
    a value the brief proposes. Of "keep the recipe and, because it still rose, train 6 epochs"
    only the reason goes."""
    match = _NEXT.search(brief)
    rest = brief[match.end() :] if match else brief
    tag, colon, after = rest.partition(":")
    rest = after if colon and len(tag) <= _TAG_CHARS else rest
    rest = _BECAUSE.split(rest, maxsplit=1)[0]
    first, *reason = _BARE_BECAUSE.split(rest, maxsplit=1)
    whole = _ORDER.search(first.strip()) and not _GOES_ON.search(first)
    if reason and whole and not _SO.search(first):
        return first.strip()
    rest = _SO.split(rest)[-1]
    first, *reason = _BARE_BECAUSE.split(rest, maxsplit=1)
    parts = _NEXT_PART.split(reason[0]) if reason else []
    behind = next((n for n, part in enumerate(parts) if n and _ORDER.search(part)), None)
    if behind is None:
        return first.strip() or rest.strip()
    joined = " " if _GOES_ON.search(first) else ", "
    return (first + joined + " ".join(parts[behind:])).strip(" ,")


def models_named(text: str) -> list[str]:
    """Names a library loads: a timm pretrained architecture or a Hugging Face id, never
    a plain English word and never a network fit() already trains."""
    return sorted(_named_in_order(text))


def _named_in_order(text: str) -> list[str]:
    """The names `models_named` reads, in the order the text first names them."""
    hits: list[tuple[int, str]] = []
    for m in _TIMM_HUB.finditer(text):
        name = m.group(1).lower()
        # The digit test is the one _HF_ID holds an id to, so "timm/models" names nothing.
        if name in _TIMM or any(c.isdigit() for c in name):
            hits.append((m.start(), name))
    rest = _TIMM_HUB.sub(lambda m: " " * len(m.group(0)), text)
    hits += [
        (m.start(), m.group(1).lower())
        for m in _TOKEN.finditer(rest)
        if m.group(1).lower() in _TIMM
    ]
    hits += [(m.start(), m.group(0)) for m in _HF_ID.finditer(rest)]
    found: dict[str, None] = {}
    for _, name in sorted(hits):
        if name not in FIT_BACKBONES:
            found.setdefault(name, None)
    return list(found)


def new_models(
    findings: str, ruled_out: Collection[str], tried: Collection[str] = ()
) -> list[str]:
    """The models the findings name that the wall has not ruled out and this run has not
    tried: what makes one more pass through the Supervisor worth it once the wall has
    emptied the line, since the ladder opens only untried models."""
    shut = {model_name({"model": n}) for n in [*ruled_out, *tried]}
    return [n for n in models_named(findings) if model_name({"model": n}) not in shut]


def tried_models(history: Sequence[Experiment]) -> set[str]:
    """The own models this run has spent an experiment on, by the names the ladder uses."""
    return {str(name) for name in _tried_values(history, "name")}


def _parts(cell: Any) -> tuple[str, str, str]:
    if isinstance(cell, dict):
        return (
            str(cell.get("code") or ""),
            str(cell.get("stdout") or ""),
            str(cell.get("error") or ""),
        )
    return (
        str(getattr(cell, "code", "") or ""),
        str(getattr(cell, "stdout", "") or ""),
        str(getattr(cell, "error", "") or ""),
    )


def _agent(cell: Any) -> bool:
    source = cell.get("source") if isinstance(cell, dict) else getattr(cell, "source", "agent")
    return source in ("agent", None)


def _payload(line: str, tag: str) -> dict[str, Any] | None:
    try:
        value = json.loads(line[len(tag) + 1 :])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


@dataclass
class Try:
    """One fit or one scored own-code model, with the evidence its cell printed."""

    kind: str
    recipe: dict[str, Any]
    start: dict[str, Any] = field(default_factory=dict)
    train_key: str = ""
    train: list[float] = field(default_factory=list)
    planned: int | None = None
    ran: int | None = None
    epoch_seconds: float | None = None
    stopped: bool = False

    @property
    def name(self) -> str:
        return model_name(self.recipe)

    @property
    def val(self) -> float | None:
        v = self.recipe.get("val")
        return float(v) if isinstance(v, int | float) else None

    @property
    def val_like_train(self) -> float | None:
        key = {"train_acc": "val_accuracy", "train_r2": "val_r2"}.get(self.train_key)
        v = self.recipe.get(key) if key else None
        return float(v) if isinstance(v, int | float) else None

    @property
    def asked(self) -> int | None:
        v = self.recipe.get("epochs")
        return int(v) if isinstance(v, int) else None

    @property
    def cut(self) -> bool:
        """The fit trained fewer epochs than the recipe asked for, whether the budget
        shrank the plan before the first epoch or stopped it part way through."""
        if self.kind != "fit":
            return False
        if self.stopped_part_way:
            return True
        return self.asked is not None and self.planned is not None and self.planned < self.asked

    @property
    def stopped_part_way(self) -> bool:
        """The budget ended the fit before the epochs it had planned. A fit whose plan was
        shrunk first ran its whole learning rate schedule, so the epochs that fit are the
        same training again."""
        return self.stopped or (self.planned is not None and (self.ran or 0) < self.planned)

    @property
    def rising(self) -> bool:
        return len(self.train) >= 2 and self.train[-1] - self.train[-2] > RISING

    @property
    def gap(self) -> float | None:
        like = self.val_like_train
        if like is None or not self.train:
            return None
        return self.train[-1] - like

    @property
    def seconds_per_epoch(self) -> float | None:
        """From the epoch lines for a fit; for own code, from the seconds and the epochs
        the cell reported, the only timing a MODEL line carries."""
        if self.epoch_seconds is not None:
            return self.epoch_seconds
        seconds, epochs = self.recipe.get("seconds"), self.asked
        if isinstance(seconds, int | float) and epochs:
            return float(seconds) / epochs
        return None


def model_name(recipe: Mapping[str, Any] | None) -> str:
    if not recipe:
        return ""
    raw = str(recipe.get("model") or recipe.get("backbone") or "").strip().lower()
    # The hub prefix first: "hf_hub:timm/x" has to lose both parts.
    for prefix in ("hf-hub:", "hf_hub:", "timm/", "timm_", "torchvision.models."):
        raw = raw.removeprefix(prefix)
    # A pretrained tag (`efficientnet_b0.ra_in1k`) names weights, not another network. A
    # Hugging Face id keeps its spelling: "google/vit-base-patch16-224" is what loads.
    if "/" in raw:
        return raw
    return raw.split(".")[0].replace("-", "_")


def tries(cells: Iterable[Any]) -> list[Try]:
    """Every fit and own-code model the session ran, from cells that call the helper, so
    a cell printing a tagged line of its own counts for nothing.

    A cell that raised keeps the lines it printed first: the helpers print FIT, MODEL and
    SUBMITTED only after their work is done and their files are written, so a fit that
    finished before a later statement failed really did run."""
    out: list[Try] = []
    for cell in cells:
        if not _agent(cell):
            continue
        code, stdout, error = _parts(cell)
        calls_fit = bool(_CALLS["FIT"].search(code))
        pending: list[tuple[str, float, int, int, float]] = []
        stopped = False
        for raw in stdout.splitlines():
            line = raw.strip()
            if calls_fit and (m := _EPOCH.match(line)):
                value = float(m.group(4)) if m.group(4) != "nan" else float("nan")
                pending.append(
                    (m.group(3), value, int(m.group(1)), int(m.group(2)), float(m.group(5)))
                )
            elif calls_fit and _CUT.match(line):
                stopped = True
            elif calls_fit and line.startswith("FIT ") and (p := _payload(line, "FIT")):
                start = p.get("from")
                t = Try(
                    kind="fit",
                    recipe=p,
                    start=dict(start) if isinstance(start, dict) else {},
                    stopped=stopped,
                )
                if pending:
                    t.train_key = pending[0][0]
                    t.train = [v for _, v, _, _, _ in pending]
                    t.epoch_seconds = sum(s for *_, s in pending) / len(pending)
                planned, ran = p.get("epochs_planned"), p.get("epochs_run")
                t.planned = (
                    int(planned)
                    if isinstance(planned, int)
                    else (pending[-1][3] if pending else None)
                )
                t.ran = int(ran) if isinstance(ran, int) else len(pending)
                if t.planned is None:
                    t.planned = t.ran
                out.append(t)
                pending, stopped = [], False
            elif (
                _CALLS["MODEL"].search(code)
                and line.startswith("MODEL ")
                and (p := _payload(line, "MODEL"))
            ):
                t = Try(kind="model", recipe=p)
                if "val_accuracy" in p:
                    t.train_key = "train_acc"
                elif "val_r2" in p:
                    t.train_key = "train_r2"
                out.append(t)
        # Last, so the ledger stays in the order the cell ran: whatever finished comes
        # before the fit the memory refused.
        if error and calls_fit and _OOM.search(error):
            out.append(Try(kind="oom", recipe={}))
    return out


def submitted(cells: Iterable[Any]) -> dict[str, Any] | None:
    """The payload of the last submission the session wrote.

    A cell that raised after its submit still counts: the helper prints SUBMITTED only
    once predictions.csv, probabilities.csv and recipe.json are on disk, and the host
    scores that file whatever the cell did afterwards, so dropping the payload would
    carry a recipe the run did not score."""
    found: dict[str, Any] | None = None
    for cell in cells:
        if not _agent(cell):
            continue
        code, stdout, _ = _parts(cell)
        if not _CALLS["SUBMITTED"].search(code):
            continue
        for raw in stdout.splitlines():
            line = raw.strip()
            if line.startswith("SUBMITTED ") and (p := _payload(line, "SUBMITTED")):
                found = p
    return found


def submitted_try(cells: Sequence[Any]) -> Try | None:
    """The try whose numbers the submitted payload carries: a submit helper writes the
    fit's or the model's own line, so the payload IS one of them."""
    sub = submitted(cells)
    if sub is None:
        return None
    ran = [t for t in tries(cells) if t.kind != "oom"]
    for t in reversed(ran):
        if t.recipe == sub:
            return t
    for t in reversed(ran):
        if t.name and t.name == model_name(sub) and t.recipe.get("val") == sub.get("val"):
            return t
    return None


def _differs(value: Any, reference: Any) -> bool:
    return bool(value != reference)


def _value_of(recipe: dict[str, Any], key: str) -> Any:
    """One key's value as something a set can hold and two runs can compare: a layer spec
    as its canonical text, everything else untouched. A spec that does not read is no
    value, which leaves it untried rather than crashing the run that holds it."""
    value = recipe.get(key)
    if key not in _SPEC_KEYS or value is None:
        return value
    try:
        return arch.text(value, key) or None
    except arch.RecipeError:
        return None


def moved(lever: str, cells: Sequence[Any], carried: dict[str, Any]) -> bool:
    """Whether a helper line the session printed changed ``lever``.

    The backbone is read against the recipe the RUN carried in, and every other setting
    against the recipe the fit says it started from. Leaving the plain CNN starts a fit
    from the fine-tune reference, whose epochs and depth are not the agent's doing; the
    network it named is.

    A stack names no network, so a from-zero fit is a layer-stack move and nothing else:
    crediting the backbone too would let two losing stacks close the backbone as well."""
    current = model_name(carried)
    for t in tries(cells):
        if t.kind == "oom":
            continue
        if t.kind == "fit":
            if lever == "backbone" and t.name != current and not t.recipe.get("layers"):
                return True
            if lever in LAYER_LEVERS:
                # A line leaves a layer setting out when it is off, so an absent key is
                # the value None and not "nothing to compare": the first head on a
                # pretrained best has no key to match and would never be credited.
                if any(
                    _differs(_value_of(t.recipe, k), _value_of(t.start, k))
                    for k in FIT_FIELDS[lever]
                ):
                    return True
            elif (
                lever in FIT_FIELDS
                and lever != "backbone"
                and any(
                    k in t.recipe and k in t.start and _differs(t.recipe[k], t.start[k])
                    for k in FIT_FIELDS[lever]
                )
            ):
                return True
        else:
            if not t.name:
                continue
            if lever == "own-model" and t.name != current:
                return True
            if lever in MODEL_FIELDS and any(
                k in t.recipe and k in carried and _differs(t.recipe[k], carried[k])
                for k in MODEL_FIELDS[lever]
            ):
                return True
    return False


def moved_levers(cells: Sequence[Any], carried: dict[str, Any]) -> list[str]:
    return [lever for lever in LEVERS if moved(lever, cells, carried)]


def change_ran(brief: str, cells: Sequence[Any], carried: dict[str, Any]) -> bool:
    """Whether the change a brief asks for ran, so that no session is told that it is missing
    and no try is marked as one that never ran its change. Wider than ``moved``, which decides
    what a lost try closes: the own model a brief names can be a network fit() trains, and in
    the agent's own code a setting is new where the best names none, or where the code sets it
    and the printed line leaves it out."""
    lever = lever_class(brief) or ""
    if not lever:
        return bool(moved_levers(cells, carried))
    if moved(lever, cells, carried):
        return True
    clause, ran = change_clause(brief).lower(), tries(cells)
    if lever == "own-model":
        others = {t.name for t in ran if t.kind == "fit" and t.name != model_name(carried)}
        return any(name and name in clause for name in others)
    own = [t.recipe for t in ran if t.kind == "model"]
    if not own:
        return False
    code = "\n".join(text for text, _, error in map(_parts, cells) if not error)
    return any(
        (k not in carried and any(k in recipe for recipe in own)) or (k in clause and k in code)
        for k in MODEL_FIELDS.get(lever, ())
    )


def describe(recipe: dict[str, Any] | None) -> str:
    if not recipe:
        return ""
    if recipe.get("model"):
        bits = [f"own code: {model_name(recipe)}"]
        bits += [f"{recipe[k]}px" for k in ("image_size",) if recipe.get(k)]
        bits += [f"{recipe[k]} epochs" for k in ("epochs",) if recipe.get(k)]
        bits += [
            f"{k} {recipe[k]}"
            for k in ("trainable", "augment", "lr", "dropout", "weight_decay")
            if k in recipe
        ]
        return ", ".join(bits)
    depth = {
        "none": "linear probe",
        "head": "head only",
        "last_block": "last stage and head",
        "all": "all layers",
    }.get(str(recipe.get("unfreeze")), "")
    bits = [f"{recipe.get('backbone')} {recipe.get('image_size')}px {depth}".strip()]
    if recipe.get("layers"):
        bits.append(f"layers {arch.text(recipe['layers'])}")
    if recipe.get("drop_stages"):
        bits.append(f"{recipe['drop_stages']} stages dropped")
    if recipe.get("head"):
        bits.append(f"head {arch.text(recipe['head'])}")
    if recipe.get("unfreeze") != "none":
        bits.append(f"{recipe.get('epochs')} epochs")
    bits.append(f"augment {recipe.get('augment')}")
    bits.append(f"lr {recipe.get('lr')}")
    if recipe.get("label_smoothing"):
        bits.append(f"label_smoothing {recipe['label_smoothing']}")
    if recipe.get("head_init") == "probe":
        bits.append("head from the probe")
    return ", ".join(bits)


def fit_call(recipe: dict[str, Any], **changes: Any) -> str:
    """A repair names the recipe it repairs, not "the recipe": the coder starts from the
    carried best, which is not the try that failed."""
    if recipe.get("model"):
        base: dict[str, Any] = {"model": model_name(recipe)}
    elif recipe.get("layers"):
        # A from-zero net names no backbone, and merge() gives it the from-zero
        # reference's epochs; naming the pretrained best's would retrain it for three.
        base = {k: recipe[k] for k in ("layers", "image_size") if recipe.get(k)}
    else:
        base = {
            k: recipe[k]
            for k in ("backbone", "image_size", "epochs", "head", "drop_stages")
            if recipe.get(k)
        }
    merged = {**base, **changes}
    inside = ", ".join(
        f"{k}={arch.code(v, k)}"
        if k in _SPEC_KEYS
        else f"{k}={v!r}"
        if isinstance(v, str)
        else f"{k}={v}"
        for k, v in merged.items()
        if v is not None
    )
    if merged.get("model"):
        return f"your own code for {merged['model']}, " + ", ".join(
            f"{k} {v}" for k, v in merged.items() if k != "model" and v is not None
        )
    return f"fit({inside})"


def evidence(cells: Sequence[Any], metric: str) -> str:
    """The submitted try's numbers as one line, the words the ladder's triggers name."""
    all_tries = tries(cells)
    ran = [t for t in all_tries if t.kind != "oom"]
    chosen = submitted_try(cells) or (ran[-1] if ran else None)
    parts: list[str] = []
    if chosen is not None:
        parts.append(describe(chosen.recipe))
        if chosen.kind == "fit" and chosen.planned:
            at = f" at {chosen.epoch_seconds:.0f}s each" if chosen.epoch_seconds else ""
            parts.append(f"ran {chosen.ran} of {chosen.planned} epochs{at}")
            if chosen.asked and chosen.planned < chosen.asked:
                parts.append(f"planned {chosen.planned} of the {chosen.asked} asked")
            if chosen.stopped_part_way:
                parts.append("STOPPED BY THE FIT BUDGET")
        if chosen.train:
            trend = " (still rising)" if chosen.rising else ""
            parts.append(
                f"{chosen.train_key} {chosen.train[0]:.3f} -> {chosen.train[-1]:.3f}{trend}"
            )
        if chosen.val is not None:
            parts.append(f"val {equals(metric, chosen.val, ' ')}")
        gap = chosen.gap
        if gap is not None and gap > GAP.get(chosen.train_key, 0.03):
            parts.append(f"train above val by {gap:.3f}")
    if any(t.kind == "oom" for t in all_tries):
        parts.append("a fit ran OUT OF MEMORY")
    if len(ran) > 1:
        parts.append(f"{len(ran)} tries this session")
    return "; ".join(p for p in parts if p)


def recipe_of(exp: Experiment | None) -> dict[str, Any]:
    if exp is None:
        return {}
    value = exp.candidate.changes.get("recipe")
    return dict(value) if isinstance(value, dict) else {}


def fit_recipe_of(exp: Experiment | None) -> dict[str, Any]:
    """The recipe the next session's `fit()` may start from.

    A submission from the agent's own code is not one: its `epochs` counts loops the
    agent wrote and it names no backbone, so `fit()` would depart from a recipe nothing
    ran. That best travels forward as code instead, and the last fit of its session, or
    nothing, is what a fit can start from."""
    recipe = recipe_of(exp)
    if not recipe.get("model"):
        return recipe
    for attempt in reversed(tries(_cells(exp)) if exp is not None else []):
        if attempt.kind == "fit":
            return dict(attempt.recipe)
    return {}


def _cells(exp: Experiment) -> list[Any]:
    cells = exp.candidate.changes.get("cells")
    return cells if isinstance(cells, list) else []


def best_try(exp: Experiment | None) -> Try | None:
    return submitted_try(_cells(exp)) if exp is not None else None


def attempted(exp: Experiment) -> tuple[str, Any] | None:
    """What a brief set out to change, and to what. An experiment that failed printed no
    helper line, so without this a value that keeps failing is never counted as tried."""
    lever = lever_class(exp.hypothesis or "")
    if lever is None:
        return None
    clause = change_clause(exp.hypothesis or "")
    value = (
        next(iter(models_named(clause)), None)
        if lever == "own-model"
        else proposed_value(lever, clause)
    )
    return lever, value


def tried(history: Sequence[Experiment]) -> set[str]:
    out: set[str] = set()
    for exp in history:
        levers = exp.candidate.changes.get("levers_moved")
        if isinstance(levers, list):
            out.update(str(lv) for lv in levers)
    return out


_LEVER_KEY = {
    "backbone": "backbone",
    "own-model": "name",
    "image-size": "image_size",
    "epochs": "epochs",
    "augmentation": "augment",
    "layer-stack": "layers",
    "custom-head": "head",
}


def _tried_values(history: Sequence[Experiment], key: str) -> set[Any]:
    """Values this run has spent an experiment on, whether its session printed a helper
    line or died first: a failed try is still a value that did not pay."""
    values: set[Any] = set()
    for exp in history:
        for t in tries(_cells(exp)):
            if key == "name" and t.name:
                values.add(t.name)
            elif key in t.recipe:
                value = _value_of(t.recipe, key)
                if key not in _SPEC_KEYS or value is not None:
                    values.add(value)
        pair = attempted(exp)
        if pair is not None and pair[1] is not None and _LEVER_KEY.get(pair[0]) == key:
            values.add(model_name({"model": pair[1]}) if key == "name" else pair[1])
    return values


def _score(exp: Experiment) -> float | None:
    r = exp.result
    return (
        r.metrics.primary_value if r is not None and r.succeeded and r.metrics is not None else None
    )


def _thrown_out(exp: Experiment) -> str:
    """What the bar says that a try broke, "" where it broke none. Such a try won nothing,
    whatever it scored."""
    return str(exp.candidate.changes.get("failed_eval") or "")


def _lost(
    key: str, value: Any, history: Sequence[Experiment], carried: Experiment | None, direction: str
) -> bool:
    """Whether this run tried a value the best does not have, and it did not pay: a try handed
    in with it did not beat the best or broke a bar, a session trained its network with it and
    handed it in without, or its try failed. Only on the best's own network: one value can win on
    one and lose on another. A try that beat the best and was over the serving budget did not
    lose, and a fit the budget shortened tried nothing."""
    best = _score(carried) if carried is not None else None
    for exp in history:
        handed_in, score = recipe_of(exp), _score(exp)
        if score is None:
            lever, attempt = attempted(exp) or ("", None)
            if attempt == value and key in FIT_FIELDS.get(lever, ()):
                return True
        elif model_name(handed_in) != model_name(recipe_of(carried)):
            continue
        elif handed_in.get(key) != value:
            fits = [t for t in tries(_cells(exp)) if t.name == model_name(handed_in) and not t.cut]
            if any(t.recipe.get(key) == value for t in fits):
                return True
        elif best is not None:
            beat = score < best if direction == "minimize" else score > best
            if not beat or exp.candidate.changes.get("failed_eval"):
                return True
    return False


def _every_layer_tried(history: Sequence[Experiment], name: str, size: int) -> bool:
    """Whether a try of this run trained all layers of this network at this size, or broke on
    the order to."""
    whole = {"backbone": name, "image_size": size, "unfreeze": "all"}
    return any(
        (_score(exp) is None and lever_class(exp.hypothesis or "") == "fine-tune-depth")
        or any(whole.items() <= t.recipe.items() for t in tries(_cells(exp)))
        for exp in history
    )


def _classes_spent(exp: Experiment) -> set[str]:
    spent = {str(lv) for lv in (exp.candidate.changes.get("levers_moved") or [])}
    pair = attempted(exp)
    if pair is not None:
        spent.add(pair[0])
    return spent


def _pivot_closed(
    history: Sequence[Experiment], best_score: float | None, direction: str
) -> set[str]:
    """Classes the last two experiments both spent an experiment on without either
    beating the best. A failed try and one a bar threw out count: they spent the
    experiment either way."""
    if len(history) < 2 or best_score is None:
        return set()
    last_two = history[-2:]
    shared = _classes_spent(last_two[0]) & _classes_spent(last_two[1])

    def beat(e: Experiment) -> bool:
        s = None if _thrown_out(e) else _score(e)
        return s is not None and (s < best_score if direction == "minimize" else s > best_score)

    return set() if any(beat(e) for e in last_two) else shared


@dataclass(frozen=True)
class Ready:
    lever: str
    reason: str
    move: str
    # The canonical layer stack this move names, for the guard that refuses a brief whose
    # stack is not an entry's. Empty on every class that holds no stack.
    stack: str = ""
    # True when the harness chose the value because the ask named none. Such an entry may
    # steer the model, but it never becomes the harness's own brief.
    invented: bool = False


def ready(
    history: Sequence[Experiment],
    carried: Experiment | None,
    *,
    task: str,
    direction: str,
    findings: str = "",
    asks: str = "",
    median_width: int | None = None,
    default_size: int | None = None,
    outputs: int | None = None,
    ruled_out: Collection[str] = (),
    per_model: bool = False,
) -> list[Ready]:
    """The lever classes this run's evidence opens, each with the fact that opened it.
    A failure closes everything but its repair and whatever the human asked for on this
    turn, which is a recorded fact of its own. A value that was tried and lost opens nothing.

    ``asks`` is what the human typed into THIS iteration, a recorded fact like any other:
    it adds an entry, and every guard the supervisor runs still runs on the brief.

    ``outputs`` is the class count, so a stack a paper ends in a final layer as wide as
    the class count is refused here rather than at the fit, which fit() would add a
    second final layer after.

    ``ruled_out`` is the networks the serving budget refused this run, never offered
    again as an own model. ``per_model`` gives every untried model the findings name an
    entry of its own, stating the size it trains at, so the wall can price each one; the
    Supervisor asks for it only under a budget."""
    last = history[-1] if history else None
    best = best_try(carried)
    recipe = recipe_of(carried)
    size = int(recipe.get("image_size") or default_size or 64)
    asked = _asked(asks, history, recipe)
    # An ask that wrote its own stack leads; one the harness filled in follows the ladder,
    # so a vague ask can never become the fallback brief.
    led = [r for r in asked if not r.invented]
    trailing = [r for r in asked if r.invented]
    # Under a budget the models the findings name stay on the line behind a repair: the
    # wall may refuse the repair, and the line must still hold what the round found.
    named = _per_model_entries(history, findings, ruled_out, size) if per_model else []
    if last is not None and (repair := _repair(history, recipe)) is not None:
        return [repair, *led, *trailing, *named]
    if last is not None:
        cut = submitted_try(_cells(last))
        if cut is not None and cut.kind == "fit" and cut.stopped_part_way:
            ran = max(1, cut.ran or 1)
            return [
                Ready(
                    "epochs",
                    f"the last fit ran {cut.ran} of the {cut.asked or cut.planned} epochs it "
                    "asked for before the budget cut it",
                    f"retry that try as {fit_call(cut.recipe, epochs=ran)}, the epochs that fit",
                ),
                *led,
                *trailing,
                *named,
            ]
    best_score = _score(carried) if carried is not None else None
    closed = _pivot_closed(history, best_score, direction)
    out: list[Ready] = []
    spe = best.seconds_per_epoch if best is not None else None
    epochs = int(recipe.get("epochs") or BENCH_EPOCHS)
    name = model_name(recipe)
    own_code = bool(recipe.get("model"))
    if not recipe or name in FROM_ZERO:
        # A network that lost at this size, or that a bar threw out, would come out the same again.
        spent = _spent_at(history, default_size or 64)
        spent |= {model_name(recipe_of(exp)) for exp in history if _thrown_out(exp)}
        if left := [b for b in STRENGTH if b not in FROM_ZERO | spent]:
            out.append(
                Ready(
                    "backbone",
                    _why_no_pretrained_best(history),
                    f"fine-tune {left[0]} through fit(), all layers, 3 epochs, at the session "
                    "image size",
                )
            )
    else:
        if not own_code:
            stronger = [
                b
                for b, rank in STRENGTH.items()
                if rank > STRENGTH.get(name, len(STRENGTH))
                and b not in _tried_values(history, "backbone")
            ]
            affordable = [
                b
                for b in stronger
                if spe is not None and spe * epochs * COST[b] / COST.get(name, 1.0) <= BUDGET * 0.9
            ]
            if affordable and spe is not None:
                pick = affordable[-1]
                cost = spe * epochs * COST[pick] / COST.get(name, 1.0)
                out.append(
                    Ready(
                        "backbone",
                        f"{name} took {spe:.0f}s an epoch, so {pick} fits the budget at about "
                        f"{cost:.0f}s",
                        f"keep the recipe and swap the backbone to {pick}",
                    )
                )
        bigger = min(224, size * 2)
        if spe is not None and size < 224 and bigger not in _tried_values(history, "image_size"):
            cost = spe * epochs * (bigger / size) ** 2
            if cost <= BUDGET * 0.9:
                why = (
                    f"the images are {median_width} px wide and the best trains at {size}"
                    if median_width and median_width >= 2 * size
                    else f"a pretrained network sees more detail above {size} px"
                )
                out.append(
                    Ready(
                        "image-size",
                        f"{why}, and {bigger} px fits the budget at about {cost:.0f}s",
                        f"keep the best and train at {bigger} px",
                    )
                )
        more = min(MAX_EPOCHS, epochs * 2)
        room = (
            spe is not None
            and spe * more <= BUDGET * 0.9
            and epochs < MAX_EPOCHS
            and not _lost("epochs", more, history, carried, direction)
        )
        if best is not None and room and not own_code and best.rising and not best.cut:
            out.append(
                Ready(
                    "epochs",
                    f"training was still rising at the last epoch ({best.train[-2]:.3f} -> "
                    f"{best.train[-1]:.3f})",
                    f"keep the recipe and train {more} epochs",
                )
            )
        elif best is not None and room and own_code:
            # Own code prints no epoch trail, so "still rising" cannot be read; what the
            # MODEL line does carry is how few epochs the model actually trained.
            out.append(
                Ready(
                    "epochs",
                    f"your own {name} trained only {epochs} epochs in {best.recipe.get('seconds')}s",
                    f"keep that code and train {more} epochs",
                )
            )
        gap = best.gap if best is not None else None
        if gap is not None and best is not None and gap > GAP.get(best.train_key, 0.03):
            if recipe.get("augment") != "flip_crop" and not _lost(
                "augment", "flip_crop", history, carried, direction
            ):
                out.append(
                    Ready(
                        "augmentation",
                        f"training sits {gap:.3f} above validation",
                        "keep the best and set augment to flip_crop",
                    )
                )
            if (
                task == "classification"
                and not recipe.get("label_smoothing")
                and not _lost("label_smoothing", 0.1, history, carried, direction)
            ):
                out.append(
                    Ready(
                        "regularisation",
                        f"training sits {gap:.3f} above validation",
                        "keep the best and set label_smoothing to 0.1",
                    )
                )
        depth = {
            "none": "no layers",
            "head": "the head only",
            "last_block": "the last stage and the head",
        }.get(str(recipe.get("unfreeze")))
        if not own_code and depth is not None and not _every_layer_tried(history, name, size):
            out.append(
                Ready(
                    "fine-tune-depth",
                    f"the best trains {depth}",
                    "keep the recipe and fine-tune all layers",
                )
            )
    shut = _tried_values(history, "name") | {model_name({"model": n}) for n in ruled_out}
    if per_model:
        out.extend(named)
    elif untried := [n for n in models_named(findings) if model_name({"model": n}) not in shut]:
        out.append(
            Ready(
                "own-model",
                f"a literature finding names {' and '.join(untried[:2])}",
                f"write torch code for {untried[0]} with pretrained weights, all layers, at the "
                "input size its pretrained_cfg names",
            )
        )
    for key, stack in _found_in(findings, outputs):
        if stack in _tried_values(history, key):
            continue
        what = "network" if key == "layers" else "head"
        out.append(
            Ready(
                _ASK_LEVER[key],
                f"a literature finding writes this {what} out, and every number in it "
                "appears in the abstract",
                _stack_move(stack) if key == "layers" else _head_move(stack, recipe, "", False),
                stack=stack,
            )
        )
    opened = {r.lever for r in asked}
    return [*led, *(r for r in out if r.lever not in closed and r.lever not in opened), *trailing]


def _spent_at(history: Sequence[Experiment], size: int) -> set[str]:
    """The networks a run with no pretrained best has handed in at this image size, or whose
    try broke. One over the serving budget or rejected by the Critic did not lose on its
    score, so it is none of them."""
    out: set[str] = set()
    for exp in history:
        recipe, marks = recipe_of(exp), exp.candidate.changes.keys()
        if _score(exp) is None:
            lever, network = attempted(exp) or ("", None)
            if lever == "backbone":
                out.add(str(network))
        elif recipe.get("image_size") == size and not marks & {"over_budget", "critic_rejected"}:
            out.add(model_name(recipe))
    return out


def _why_no_pretrained_best(history: Sequence[Experiment]) -> str:
    """What the last pretrained network of the run lacked to be its best, or that none has
    scored. A score the Critic rejected is no result, so it counts as none."""
    for exp in reversed(history):
        recipe, changes = recipe_of(exp), exp.candidate.changes
        name = model_name(recipe)
        if not name or name in FROM_ZERO or _score(exp) is None or changes.get("critic_rejected"):
            continue
        at = f" at {recipe['image_size']} px" if recipe.get("image_size") else ""
        if changes.get("over_budget"):
            return f"{name}{at} was over the serving budget"
        if broke := _thrown_out(exp):
            return f"{name}{at} was thrown out: it {broke}"
        return f"{name}{at} did not beat the best so far"
    return "no pretrained model has scored this run"


# How a catalog pass cites what it names (researcher.CATALOG_CITATION, rendered in <>).
_CATALOG_MARK = "<catalog:"


def native_size(name: str) -> int | None:
    """The input size a network is fixed to, read off its name (vit_base_patch16_224,
    swin_tiny_patch4_window7_224): the coder trains such a network at its pretrained
    size whatever the brief says, so that is the size to price it at."""
    plain = model_name({"model": name})
    found = _NATIVE.search(plain)
    if found is None or not any(mark in plain for mark in _FIXED_MARKS):
        return None
    size = int(found.group(1))
    return size if size in _INPUT_SIZES else None


def at_its_floor(recipe: Mapping[str, Any] | None, floor: int | None) -> bool:
    """Whether a refusal at this recipe's size rules the network out: true at a fixed
    input size or at no more than the size the ladder itself offers it at. Refused only at
    a bigger size, the network may still fit where the ladder puts it."""
    if not recipe:
        return True
    name = str(recipe.get("model") or recipe.get("backbone") or "")
    at = recipe.get("image_size")
    return bool(native_size(name)) or at is None or floor is None or int(at) <= floor


def _own_part(line: str, name: str) -> str:
    """The stretch of a finding line about one model: from its name to the next model
    named, so a size stated for another network on the same line is not read as its own."""
    low = line.lower()
    start = low.find(name.lower())
    if start < 0:
        return low
    after = [low.find(other.lower(), start + len(name)) for other in _named_in_order(line)]
    ends = [i for i in after if i > start]
    return low[start : min(ends)] if ends else low[start:]


def _per_model_entries(
    history: Sequence[Experiment], findings: str, ruled_out: Collection[str], size: int
) -> list[Ready]:
    shut = _tried_values(history, "name") | {model_name({"model": n}) for n in ruled_out}
    return [
        _own_model_entry(n, findings, size)
        for n in _named_in_order(findings)
        if model_name({"model": n}) not in shut
    ]


def _own_model_entry(name: str, findings: str, size: int) -> Ready:
    """One named model as an entry of its own, at its fixed input size if it has one, else
    the size the first finding line states for it, else ``size``: the size the wall prices
    it at is the size it trains at."""
    line = next((ln for ln in findings.splitlines() if name in _named_in_order(ln)), "")
    stated = _ints_for(_own_part(line, name), _VALUE_WORDS["image-size"], 32, 384)
    at = native_size(name) or (stated.pop() if len(stated) == 1 else size)
    why = (
        f"the Researcher picked {name} from the timm catalog"
        if _CATALOG_MARK in line
        else f"a literature finding names {name}"
    )
    # A timm id the catalog does not list reads back only with its "timm/" prefix.
    spelled = name if name in _TIMM or "/" in name else f"timm/{name}"
    return Ready(
        "own-model",
        why,
        f"write torch code for {spelled} with pretrained weights, all layers, at {at} px",
    )


def _stack_kind(spec: arch.Spec, outputs: int | None = None) -> tuple[str | None, str]:
    """Which recipe key a written stack belongs to, or why it is neither. A stack that
    opens with a conv is a whole network; anything else can only be a head."""
    looks = "layers" if spec and spec[0][0] == "conv" else "head"
    try:
        arch.check(spec, looks, outputs=outputs)
    except arch.RecipeError as exc:
        return None, str(exc)
    return looks, ""


# A finding renders as "- <technique> — <rationale> <citation>", and the researcher's
# abstract check reads the technique alone, so only the technique may be parsed here:
# a stack in the rationale carries the paper's authority with nothing behind it.
_TECHNIQUE_ENDS = " — "
# found_strict reads the loser of a comparison as readily as the winner and returns no
# span to tell them apart, so a line that compares two networks opens nothing at all.
_LOSER = re.compile(
    r"\b(?:beats|beat|outperform\w*|worse|only reach\w*|compared to|versus|vs|baseline)\b",
    re.IGNORECASE,
)


def _found_in(findings: str, outputs: int | None = None) -> list[tuple[str, str]]:
    """The stacks the research findings write out, as (recipe key, canonical text).

    Strict form only, the technique segment of one line at a time, so a sentence about a
    network opens nothing and two lines cannot be read as one stack. What reaches here as
    a technique has passed the researcher's check that the cited abstract states every
    number in it."""
    out: list[tuple[str, str]] = []
    for line in findings.splitlines():
        if _LOSER.search(line):
            continue
        spec = arch.found_strict(line.split(_TECHNIQUE_ENDS, 1)[0])
        key = _stack_kind(spec, outputs)[0] if spec is not None else None
        if key is None:
            continue
        pair = (key, arch.text(spec, key))
        if pair not in out:
            out.append(pair)
    return out


def _backbone_named(text: str) -> str:
    """The one pretrained network the words name, for the head entry that has to carry
    it: a brief names one class, so the backbone the user asked for travels in the move."""
    named = {b for b in STRENGTH if b not in FROM_ZERO and b in text.lower().replace("-", "_")}
    return named.pop() if len(named) == 1 else ""


def _stack_move(stack: str) -> str:
    return f"train a network from zero through fit(), with layers {stack}"


def _head_move(stack: str, recipe: dict[str, Any], backbone: str, last_block: bool) -> str:
    """The whole ask as ONE move. A brief may name one class, so the backbone the user
    named and the depth they asked for ride along inside the head entry."""
    name = backbone or model_name(recipe)
    if not name or name in FROM_ZERO or recipe.get("model"):
        name = "resnet18"
    depth = (
        "the last stage and the head (unfreeze last_block)"
        if last_block
        else "all layers (unfreeze all)"
    )
    return f"fine-tune {name} through fit(), {depth}, {BENCH_EPOCHS} epochs, with head {stack}"


def _depth_move() -> str:
    return "keep the recipe and fine-tune the last stage and the head (unfreeze last_block)"


def _spent_asks(history: Sequence[Experiment], ask: str) -> set[str]:
    """The classes an experiment these same words already steered spent. One ask buys one
    experiment per class; after that the run's own closed rule decides, so a steer cannot
    pin the rest of the run on a stack the model keeps mis-copying. The whole ask, or the
    mark one of its notes carries, has to match: a note as short as "please" is a
    substring of half the asks there are, and it would make every one of them dead."""
    marks = set(_MARK.findall(ask))
    out: set[str] = set()
    for exp in history:
        stamped = exp.candidate.changes.get("user_guidance")
        if not isinstance(stamped, str) or not stamped.strip():
            continue
        if stamped.strip() == ask.strip() or marks & set(_MARK.findall(stamped)):
            out |= _classes_spent(exp)
    return out


class _Ask(NamedTuple):
    """One thing the reader understood in one typed note, canonical enough to store and
    read back without the note's own words."""

    key: str  # "layers", "head" or "unfreeze"
    stack: str  # empty on the depth ask, which names no stack
    invented: bool
    backbone: str
    last_block: bool


_ASK_LEVER = {"layers": "layer-stack", "head": "custom-head", "unfreeze": "fine-tune-depth"}


def _read_ask(text: str) -> tuple[str, str]:
    """What one typed note asks for: the canonical verdict to store in the mark, and what
    to tell the user it was read as. Two empty strings mean the note named no layer lever
    and no depth, and the run says nothing about it."""
    spec = arch.found_strict(text)
    key, why = _stack_kind(spec) if spec is not None else (None, arch.found_reason(text))
    zero, head, block = (r.search(text) for r in (_ASK_ZERO, _ASK_HEAD, _ASK_BLOCK))
    if key is None and not (zero or head or why or block):
        return "", ""
    if no := _NO.search(text):
        return "none", (
            f"the ask holds the word {no.group(0).lower()!r}, so it opens no lever; "
            "type what you want on its own line to open one"
        )
    if key is None and why:
        return "none", f"read a layer stack and refused it: {why}"
    extras = ""
    if key == "head" or (key is None and head):
        # A brief names ONE class, so a head ask carries the backbone and the depth the
        # same words named: the whole ask has to run as one experiment.
        named = _backbone_named(text)
        extras = f"; on {named}" if named else ""
        extras += "; last_block" if block else ""
    if key is None and zero:
        return "zero", "read as a network from zero with no layers named, so it names the example"
    if key is None and head:
        return f"head-example{extras}", (
            "read as your own head with no layers named, so it names the example"
        )
    if key is None:
        return "last_block", "read as the last stage and the head"
    stack = arch.text(spec, key)
    return f"{key} {stack}{extras}", f"read {key} {stack}"


def _parse_verdict(verdict: str) -> _Ask | None:
    """A mark's verdict back as what it meant. Only the canonical text the reader writes
    is read, so a stack the grammar refused can never come back through the mark."""
    parts = [p.strip() for p in verdict.split(";")]
    backbone = next((p[3:] for p in parts[1:] if p.startswith("on ")), "")
    block = "last_block" in parts[1:]
    kind, _, written = parts[0].partition(" ")
    if kind == "last_block":
        return _Ask("unfreeze", "", False, "", True)
    if kind in ("zero", "head-example"):
        key = "layers" if kind == "zero" else "head"
        example = arch.EXAMPLE if key == "layers" else arch.HEAD_EXAMPLE
        return _Ask(key, arch.text(example, key), True, backbone, block)
    if kind not in ("layers", "head") or not written:
        return None
    spec = arch.found_strict(written, kind)
    if spec is None or _stack_kind(spec)[0] != kind:
        return None
    return _Ask(kind, arch.text(spec, kind), False, backbone, block)


def _ask_entry(
    read: _Ask, history: Sequence[Experiment], recipe: dict[str, Any], spent: set[str]
) -> Ready | None:
    lever = _ASK_LEVER[read.key]
    if lever in spent:
        return None
    if read.key == "unfreeze":
        if (
            "last_block" in {str(v) for v in _tried_values(history, "unfreeze")}
            or str(recipe.get("unfreeze")) == "last_block"
        ):
            return None
        return Ready(lever, "the user asked for the last block", _depth_move())
    if read.stack in _tried_values(history, read.key):
        return None
    what = "a network from zero" if read.key == "layers" else "its own head"
    reason = (
        f"the user asked for {what} and named no layers, so this is the example stack"
        if read.invented
        else f"the user asked for {'this layer stack' if read.key == 'layers' else 'this head'}"
    )
    move = (
        _stack_move(read.stack)
        if read.key == "layers"
        else _head_move(read.stack, recipe, read.backbone, read.last_block)
    )
    return Ready(lever, reason, move, stack=read.stack, invented=read.invented)


def _asked(ask: str, history: Sequence[Experiment], recipe: dict[str, Any]) -> list[Ready]:
    """What one-shot user asks open, with the ask itself as the recorded fact. Only the
    marks the reader wrote are read, one per typed note, so a "no" word in one note cannot
    kill another note's ask and the stored words are never re-read. An ask that carries no
    mark never met the reader (no image controller), so it is read here, once, whole.

    A value already tried stays shut, a spent ask stays spent, and every brief guard still
    runs on whatever the model writes from it."""
    marks = _MARK.findall(ask)
    if not marks:
        verdict, _ = _read_ask(ask) if ask.strip() else ("", "")
        marks = [verdict] if verdict else []
    spent = _spent_asks(history, ask)
    out: list[Ready] = []
    for verdict in marks:
        read = _parse_verdict(verdict)
        if read is None:
            continue
        entry = _ask_entry(read, history, recipe, spent)
        if entry is not None and entry.lever not in {r.lever for r in out}:
            out.append(entry)
    return out


def ask_note(
    text: str, history: Sequence[Experiment] = (), recipe: dict[str, Any] | None = None
) -> tuple[str, str]:
    """What the harness reads in a typed ask, BEFORE the note is clipped: the mark to
    store in front of it, and one line telling the user what was read and whether it opens
    anything. Two empty strings mean the ask named no layer lever, and the run says
    nothing about it."""
    verdict, said = _read_ask(text)
    if not verdict:
        return "", ""
    mark = f"[ask: {verdict}]"
    if verdict == "none":
        return mark, said
    if _asked(mark, history, recipe or {}):
        return mark, f"{said}; it opens the next experiment"
    return mark, f"{said}, but {_shut(mark, history)}"


def as_typed(note: str) -> str:
    """A stored note without the mark in front of it."""
    return _MARK.sub("", note).strip()


def _shut(mark: str, history: Sequence[Experiment]) -> str:
    """Why an ask the harness understood opens nothing, for the line the user reads."""
    read = _parse_verdict(_MARK.findall(mark)[0])
    if read is None:  # pragma: no cover - the reader only writes verdicts it can read back
        return "it opens no lever"
    if _ASK_LEVER[read.key] in _spent_asks(history, mark):
        return "an experiment already ran on this ask, so it opens nothing again"
    return "the run has already tried that, so it opens nothing"


_WHERE = re.compile(r"batch_size=(\d+), image_size=(\d+)")


def _repair(history: Sequence[Experiment], carried: dict[str, Any]) -> Ready | None:
    """The one move a failure opens, once: a second failure of the same class is left to
    the ladder, which by then counts that value as tried."""
    last = history[-1]
    lever = lever_class(last.hypothesis or "") or ""
    if len(history) >= 2:
        before = history[-2]
        if (
            before.result is not None
            and not before.result.succeeded
            and lever_class(before.hypothesis or "") == lever
        ):
            return None
    cells = _cells(last)
    errors = " ".join(_parts(c)[2] for c in cells if _agent(c))
    failed = _failed_recipe(last, carried)
    if lever in LAYER_LEVERS and not _repair_stack(lever, failed):
        # A try whose own brief named no stack leaves nothing for the next brief to copy,
        # and a layer entry with no stack is a layer class the stack guard cannot judge.
        lever = ""
    if any(t.kind == "oom" for t in tries(cells)) and _score(last) is None:
        # An out-of-memory fit the session recovered from and submitted is not a
        # failure to repair: the run has its number, and the ladder has its evidence.
        where = _WHERE.search(errors)
        batch, size = (int(where.group(1)), int(where.group(2))) if where else (64, None)
        change = (
            {"batch_size": batch // 2}
            if batch > 16 or size is None
            else {"image_size": max(32, size // 2)}
        )
        if size is not None:
            failed = {**failed, "image_size": size}
        at = f" at batch_size {batch}, image_size {size}" if where else ""
        # A from-zero net holds every activation of a map nothing has shrunk yet, so the
        # pool is the fix that costs nothing; a smaller batch is the fallback.
        pool = ", or add a pool after the first conv" if failed.get("layers") else ""
        return Ready(
            lever or "image-size",
            f"a fit in the last experiment ran out of memory{at}",
            f"retry that try as {fit_call(failed, **change)}{pool}",
            stack=_repair_stack(lever, failed),
        )
    if last.result is not None and not last.result.succeeded:
        if any(t.kind == "model" for t in tries(cells)) or lever == "own-model":
            return Ready(
                "backbone",
                "the last experiment's own-code model failed",
                "return to fit() with the best recipe and swap only the backbone to resnet50",
            )
        first = (last.result.error or "").strip().splitlines()[:1]
        why = (
            f"the last experiment failed ({first[0][:80]})"
            if first
            else "the last experiment failed"
        )
        return Ready(
            lever or "backbone",
            why,
            f"repair that try, {fit_call(failed)}: fix the error it names and run it again",
            stack=_repair_stack(lever, failed),
        )
    return None


def _repair_stack(lever: str, failed: dict[str, Any]) -> str:
    """The stack a repair of a layer try names, so the guard that compares the brief's
    stack to the line's has something to compare against."""
    key = _LEVER_KEY.get(lever, "")
    return _value_of(failed, key) or "" if lever in LAYER_LEVERS else ""


def _failed_recipe(exp: Experiment, carried: dict[str, Any]) -> dict[str, Any]:
    """What the failed experiment was training: the carried best with the brief's own
    change laid over it, since no helper line survived to say."""
    recipe = {k: carried[k] for k in ("backbone", "image_size", "epochs") if carried.get(k)}
    if carried.get("model"):
        recipe = {"model": model_name(carried)}
    pair = attempted(exp)
    if pair is None or pair[1] is None:
        return recipe
    lever, value = pair
    if lever == "own-model":
        return {"model": str(value)}
    key = _LEVER_KEY.get(lever)
    if key == "layers":
        # Only the stack: merge() starts a from-zero fit from the from-zero reference, so
        # carrying the pretrained best's three epochs would retrain the network at three.
        return {"layers": value}
    return {**recipe, key: value} if key else recipe


# Recorded briefs show the model copies the ready line almost word for word, and a width
# it retypes is a different value the gate then refuses. Added only when a stack is on the
# line, so a run that opens no layer class sends the bytes it sent before the classes.
_COPY_THE_STACK = " Copy a layer stack into the brief exactly as it is written here."


def entry_text(entry: Ready) -> str:
    """One entry as the line prints it, and as a nudge asks for it to be copied."""
    return f"{entry.lever}: {entry.move} (because {entry.reason})"


def ready_line(items: Sequence[Ready]) -> str:
    if not items:
        return "Levers ready now: none; no lever's evidence fires on this run's numbers."
    line = "Levers ready now: " + "; ".join(entry_text(r) for r in items) + "."
    return line + _COPY_THE_STACK if any(r.lever in LAYER_LEVERS for r in items) else line


_NATIVE = re.compile(r"_(\d{3,4})$")
# The transformer-style families whose trailing number is the input size they are
# fixed to; elsewhere a trailing number is a width or a variant (mobilenetv3_small_100).
_FIXED_MARKS = ("patch", "window", "vit", "cait", "xcit", "beit", "eva", "coatnet", "mixer")
_INPUT_SIZES = frozenset({224, 256, 288, 320, 336, 384, 448, 512, 518, 560})
# The recipe keys that change what a served network costs. The rest (epochs, the
# schedule, augmentation, the depth that trains) change the training, not the network.
_PRICED_KEYS = ("backbone", "image_size", "layers", "head", "drop_stages", "model")


def entry_recipe(
    entry: Ready, incumbent: Mapping[str, Any], default_size: int | None
) -> dict[str, Any] | None:
    """The network this entry would train, as a recipe the Pricer can size. An entry that
    keeps the incumbent's network (epochs, augmentation, regularisation, the fine-tune
    depth) prices as that network, so a budget typed under the best closes the whole
    line; None only when nothing is carried and nothing is named."""
    return _recipe_for(entry.lever, entry.move, entry.stack, incumbent, default_size)


def entry_network(entry: Ready, incumbent: Mapping[str, Any], default_size: int | None) -> str:
    """The network an entry would train, by the bare name a library loads, for the wall
    to rule out and the Researcher to be told; "" when it names none."""
    return recipe_network(entry_recipe(entry, incumbent, default_size))


def recipe_network(recipe: Mapping[str, Any] | None) -> str:
    """A stack trained from zero is "": it is not a network anyone can be told to avoid."""
    name = model_name(recipe)
    return "" if name in FROM_ZERO else name


def brief_recipe(
    brief: str, incumbent: Mapping[str, Any], default_size: int | None
) -> dict[str, Any] | None:
    """The network a brief would train, read the way the guards read the brief: its
    class from the tag and its one value from the change clause."""
    lever = lever_class(brief)
    if lever is None:
        return None
    clause = change_clause(brief)
    stack = proposed_value(lever, clause) if lever in LAYER_LEVERS else None
    return _recipe_for(lever, clause, str(stack or ""), incumbent, default_size)


def _recipe_for(
    lever: str, move: str, stack: str, incumbent: Mapping[str, Any], default_size: int | None
) -> dict[str, Any] | None:
    base = {k: v for k, v in incumbent.items() if k in _PRICED_KEYS and v}
    size = int(base.get("image_size") or default_size or 64)
    if lever == "backbone":
        # A swap replaces the network whole: an own model or a from-zero stack does not
        # travel with it, and a head sits on whichever backbone the recipe names. A size
        # the move states ("resnet18 at 128 px") is the size it would train at.
        kept: dict[str, Any] = {k: base[k] for k in ("head", "drop_stages") if k in base}
        stated = proposed_value("image-size", move)
        return {
            "backbone": proposed_value(lever, move) or "resnet18",
            "image_size": int(stated) if stated is not None else size,
            **kept,
        }
    if lever == "image-size":
        value = proposed_value(lever, move)
        return None if value is None else {**base, "image_size": int(value)}
    if lever == "own-model":
        # Priced where the post-run stamp prices it: a network with a fixed input at that
        # size, else the size the move states, else the session's, which is what the
        # coder trains at when the brief names none.
        named = models_named(move)
        if not named:
            return None
        stated = proposed_value("image-size", move)
        at = native_size(named[0]) or (int(stated) if stated is not None else size)
        return {"model": named[0], "image_size": at}
    if lever == "layer-stack":
        return {"backbone": "layers_net", "layers": stack, "image_size": size} if stack else None
    if lever == "custom-head":
        if not stack:
            return None
        backbone = _backbone_named(move) or str(base.get("backbone") or "")
        if not backbone or backbone in FROM_ZERO or base.get("model"):
            backbone = "resnet18"
        return {"backbone": backbone, "image_size": size, "head": stack}
    return {**base, "image_size": size} if base else None


def split_by_budget(
    entries: Sequence[Ready],
    incumbent: Mapping[str, Any],
    default_size: int | None,
    pricer: Callable[[Mapping[str, Any] | None], Priced],
) -> tuple[list[Ready], list[tuple[Ready, float | None]]]:
    """The line with the entries the budget allows, in their own order, and the entries
    it does not, each with its monthly price. Called under a budget only. An entry the
    table cannot price stays on the line, the wall acting on numbers it has, except an
    own model: the agent's code can load any network at all, so one the Pricer cannot
    size goes under the heading with None for its price."""
    line: list[Ready] = []
    over: list[tuple[Ready, float | None]] = []
    for entry in entries:
        priced = pricer(entry_recipe(entry, incumbent, default_size))
        if priced.usd_per_month is None and entry.lever == "own-model":
            over.append((entry, None))
        elif priced.fits or priced.usd_per_month is None:
            line.append(entry)
        else:
            over.append((entry, priced.usd_per_month))
    return line, over


def ledger_line(history: Sequence[Experiment]) -> str:
    """A layer class is listed only once a try has spent an experiment on it, so a run
    that never opens one sends the bytes it sent before the classes existed."""
    done = tried(history)
    shown = [lv for lv in LEVERS if lv not in LAYER_LEVERS or lv in done]
    yes = ", ".join(lv for lv in shown if lv in done) or "none"
    no = ", ".join(lv for lv in shown if lv not in done) or "none"
    return f"Levers tried: {yes} | Levers NOT yet tried: {no}"


def fallback_move(items: Sequence[Ready]) -> tuple[str, str] | None:
    """The harness's own brief when the model will not write one. An entry whose value the
    harness filled in for a vague ask is not one: the run would then be briefing itself on
    a network nobody chose."""
    first = next((r for r in items if not r.invented), None)
    if first is None:
        return None
    return (
        f"evidence: {first.lever}",
        f"next: {first.lever}: {first.move} (because {first.reason}).",
    )


def tried_components(history: Sequence[Experiment]) -> list[str]:
    seen: dict[str, None] = {}
    for exp in history:
        text = describe(recipe_of(exp))
        if text:
            seen.setdefault(text, None)
    return list(seen)


_VALUE_WORDS = {
    "image-size": ("px", "pixels?", "image_size"),
    "epochs": ("epochs?",),
}
# A 12B writes the value alone ("next: image-size: 224 (because ...)"). Only a clause that
# is the number and nothing else reads as one, so a number in prose names no value.
_BARE = re.compile(r"(\d{1,3})\s*[.,;]?")


def _ints_for(text: str, words: Sequence[str], low: int, high: int) -> set[int]:
    """Integers this text offers FOR one lever: the word sits against the number, either
    just before it ("image_size=128", "epochs 6") or just after it ("128 px")."""
    found: set[int] = set()
    for m in re.finditer(r"(?<![\d.])(\d{1,3})(?![\d.])", text):
        value = int(m.group(1))
        if not low <= value <= high:
            continue
        before = text[max(0, m.start() - 20) : m.start()].lower()
        after = text[m.end() : m.end() + 12].lower()
        if any(
            re.search(rf"\b(?:{word})[\s=:]*$", before) or re.match(rf"\s*(?:{word})\b", after)
            for word in words
        ):
            found.add(value)
    return found


def _spec_text(clause: str, key: str) -> str | None:
    """The one stack a change clause states, in the canonical text. Loose here on purpose:
    a brief is a model's own words, and the ask and the findings are the strict readers."""
    written = _IN_CALL[key].search(clause) if key in _IN_CALL else None
    try:
        spec = arch.parse(written.group(1) if written else clause, key)
        if spec is None:
            return None
        arch.check(spec, key)
    except arch.RecipeError:
        return None
    return arch.text(spec, key)


def proposed_value(lever: str, clause: str) -> Any:
    """The one value the change clause proposes for its lever, or None unless it names
    exactly one."""
    move = clause.lower()
    if lever in LAYER_LEVERS:
        return _spec_text(clause, _LEVER_KEY[lever])
    if lever == "backbone":
        named = {b for b in STRENGTH if b in move.replace("-", "_")}
        return named.pop() if len(named) == 1 else None
    if lever in _VALUE_WORDS:
        low, high = (32, 384) if lever == "image-size" else (1, 30)
        values = _ints_for(move, _VALUE_WORDS[lever], low, high)
        bare = _BARE.fullmatch(move.strip())
        if not values and bare is not None and low <= int(bare.group(1)) <= high:
            values = {int(bare.group(1))}
        return values.pop() if len(values) == 1 else None
    if lever == "augmentation":
        return "flip_crop" if ("flip_crop" in move or "crop" in move) else None
    if lever == "regularisation":
        smoothing = re.search(r"label[_ ]smoothing\D{1,6}(0?\.\d+)", move)
        return float(smoothing.group(1)) if smoothing else None
    return None


def banked(brief: str, carried: Experiment | None) -> str | None:
    lever = lever_class(brief)
    if carried is None or lever not in _LEVER_KEY or lever == "own-model":
        return None
    value = proposed_value(lever, change_clause(brief))
    key = _LEVER_KEY[lever]
    if value is not None and _value_of(recipe_of(carried), key) == value:
        return f"the carried best already trains with {key}={value}"
    return None


def measured_lost(
    brief: str, history: Sequence[Experiment], carried: Experiment | None, direction: str
) -> str | None:
    """Why a brief orders a value that this run has submitted and that did not win, or None.
    One that a bar threw out did not win whatever it scored, also while nothing has beaten
    the baseline."""
    lever = lever_class(brief)
    best = _score(carried) if carried is not None else None
    if lever not in _LEVER_KEY or lever == "own-model":
        return None
    value = proposed_value(lever, change_clause(brief))
    if value is None:
        return None
    key = _LEVER_KEY[lever]
    # With no best yet only the order itself says on which network.
    network = model_name(recipe_of(carried)) or _backbone_named(change_clause(brief))
    for exp in reversed(history):
        score = _score(exp)
        if exp is carried or score is None or _value_of(recipe_of(exp), key) != value:
            continue
        # What a value did on another network says nothing of this one.
        if key != "backbone" and network and model_name(recipe_of(exp)) != network:
            continue
        if broke := _thrown_out(exp):
            return f"{key}={value} was already submitted this run and thrown out: it {broke}"
        if best is None:
            continue
        if (score > best) if direction == "minimize" else (score < best):
            return f"{key}={value} was already submitted this run (holdout {score:.4f}, did not beat {best:.4f})"
    return None


def missing_value(brief: str) -> str | None:
    """Why a move names its class but not the one value it changes, or None."""
    lever = lever_class(brief)
    clause = change_clause(brief)
    if lever == "own-model":
        if len(models_named(clause)) != 1:
            return "an own-model move names exactly ONE model by the name its library loads"
        return None
    if lever in LAYER_LEVERS:
        if proposed_value(lever, clause) is None:
            shape = arch.HEAD_EXAMPLE if _LEVER_KEY[lever] == "head" else arch.EXAMPLE
            return f"a {lever} move gives ONE layer stack, written like {shape}"
        return None
    if lever in _LEVER_KEY and lever != "augmentation" and proposed_value(lever, clause) is None:
        return f"the {lever} move states exactly ONE new value"
    return None


def brief_call(brief: str) -> str | None:
    """The brief's layer change as the `fit()` call that makes it, or None for any other
    class. The head call carries the backbone and the depth the move named, so the whole
    ask runs as one experiment.

    A layers call also carries the from-zero schedule. The coder copies this call
    character for character but fills the rest in from the recipe it was handed, and
    re-stating the pretrained best's 3 epochs is what merge() reads as the choice: it
    takes the 20 a from-zero network would otherwise get, and the stack then loses on an
    epoch count instead of on its architecture. Measured 17 of 18 first cells."""
    lever = lever_class(brief)
    if lever not in LAYER_LEVERS:
        return None
    clause = change_clause(brief)
    value = proposed_value(lever, clause)
    if value is None:
        return None
    key = _LEVER_KEY[lever]
    call: dict[str, Any] = {}
    if key == "head" and (name := _backbone_named(clause)):
        call["backbone"] = name
    call[key] = value
    if key == "layers":
        call["epochs"] = SCRATCH_EPOCHS
    if key == "head" and _ASK_BLOCK.search(clause):
        call["unfreeze"] = "last_block"
    inside = ", ".join(
        f"{k}={arch.code(v, k)}" if k in _SPEC_KEYS else f"{k}={v!r}" for k, v in call.items()
    )
    return f"fit({inside})"
