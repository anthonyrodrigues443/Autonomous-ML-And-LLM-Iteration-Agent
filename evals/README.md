# evals — internal measurement, not a product feature

Answers one question: **is `iterate` getting better from one version to the next?**

Same datasets, same floor model, same budget, one version changed. The output is a
table where every cell is the fraction of *available* gain the agent captured.

## Why this is not shipped

Only the person developing `iterate` asks this question. A user has one version
installed, does not have these datasets, and does not care how v0.2 did. Shipping it
would mean bundling data, documenting it, supporting it on other people's machines,
and growing the package for something zero users need.

So: no `iterate eval` command, nothing under `src/iterate`, nothing in the wheel.
It lives in the repo because a committed results table is evidence, and evidence is
worth being public even when the tool that produced it is not.

The one piece that may graduate into the product later is headroom reporting at the
end of a run, so a user can tell "the agent failed" from "there was nothing to get".
That needs its own design, because measuring a ceiling costs compute the user did
not ask for.

## Commands

```
make eval                                  fill whatever the store is missing
make eval ARGS="--versions dev"            just the new version
make eval ARGS="--datasets churn,diamonds" just those datasets
make eval ARGS="--dry-run"                 print the commands, run nothing
make eval ARGS="--force"                   re-run cells already recorded
make eval-ceilings                         measure the brute-force ceilings (no LLM)
make eval-report                           rebuild RESULTS.md from the store
make eval-list                             what is in the corpus and the store
make eval-shapes                           the fast CI shape checks
```

`sweep` resumes by default. Released versions are frozen, so their numbers never
change and a new version costs one row, not the whole grid.

## Config versus flags

`config.toml` holds everything that changes what a number MEANS: the model, the
iteration budget, patience, repeats. It is tracked, and it is hashed into a
fingerprint stamped on every cell.

Flags only choose which rows to fill. If the budget were a flag, one sweep would run
v0.4 at ten iterations and the next v0.5 at fifteen, the table would show v0.5 ahead,
and the table would be fiction.

Change a condition and the old cells do not vanish or get averaged in. They keep
their old fingerprint and the report says two sets of conditions are present.

## Adding a dataset

```
evals/datasets/<name>/
    dataset.toml     tracked: target, metric, source, notes
    data.csv         gitignored
```

Or point `data` at a path relative to the repo root, which is how the datasets in
`examples/` join the corpus without being copied.

A dataset whose split is made in advance names its holdout beside it with
`holdout = "<path>"`, and every sweep loads the pair as the user's own split, sealed as
given; a version whose CLI predates `--train` and `--holdout` skips it. The storm
example needs this: its frames are split by storm, and a split by frame would put
the same storm on both sides.

The toml is tracked and the csv is not, so the repo records what the corpus IS
without carrying megabytes of it. Every result stores the content hash of the file
it was measured on: swap the bytes behind a name and the old numbers are correctly
treated as results for something else.

## Ceilings

A ceiling is the best score a brute-force sweep of ordinary models reaches, measured
with no LLM, through the product's own loader and `ModelTarget` on the same
sealed split the agent gets. Without one, "no candidate beat the baseline" cannot be
read: it means the agent failed, or it means there was nothing to find.

A ceiling is a **lower bound**, not a maximum. It is the best of a fixed list, so the
agent going past it is a real result and nothing here clamps to 100%.

Because it is a lower bound, a stored ceiling never goes DOWN. `put_ceiling` keeps
the better of the old and new value, so re-measuring can only raise the bar. The
first run proved why: the automated sweep found a far better ceiling than the hand
sweep on laptop price, and a slightly worse one on churn. Overwriting would have
thrown away real knowledge in the second case.

**Closed 2026-08-10: `feature_treatment_sweep_v2`.** v1 varies the MODEL with the
preprocessing fixed, so it returned a ceiling exactly equal to the baseline on churn,
heart and mobile — zero headroom on three of five tabular datasets, which is not a
readable result. The margin on those datasets lives in how the columns are ENCODED,
and no number of estimators can see it.

```
python -m evals.run ceilings --datasets churn --treatments --force
```

v2 sweeps eight feature treatments through the agent's own CODE path (`build_code_job`
→ the same runner → `score_code_job`), so a treatment that wins here is a thing the
agent could actually have written:

```
ordinal-encoding · native-categorical · target-encoding · frequency-encoding
numeric-interactions · seed-ensemble · balanced-classes | log-target
```

Target encoding is out-of-fold. The in-fold version is the classic leak, and it would
raise the ceiling with a score no honest agent could reach.

Measured 2026-08-10 — every dataset that read as zero headroom has some:

| dataset | baseline | v1 (models) | v2 (treatments) | headroom | best treatment |
|---|---|---|---|---|---|
| churn | 0.6449 | 0.6449 | **0.6467** | +0.28% | frequency-encoding |
| heart_risk | 0.8967 | 0.8967 | **0.9000** | +0.37% | calibrated |
| mobile_price | 0.9450 | 0.9450 | **0.9550** | +1.06% | numeric-interactions |

The corpus now has no unreadable dataset. `put_ceiling` keeps the better of the two
sweeps, so a dataset's stored ceiling is the max over both axes and the `method`
column says which one produced it.

**Neither sweep dominates, which is the argument for running both.** Across the six
tabular datasets, v2 raised four ceilings (churn, heart_risk, mobile_price, and
diamonds from 537.14 to 527.48) and v1 still holds two — adult_income (0.7259 vs
v2's 0.7218) and laptop_price (248.85 vs v2's 323.73, on a metric where lower wins).
A dataset's headroom lives on one axis or the other, and there is no way to know
which without looking at both.

**And both together are still a lower bound, measurably.** A live v0.5 run on churn
reached 0.6651 against this table's 0.6467 — eleven times the headroom the sweep
found — with a `BaggingClassifier` over tuned `HistGradientBoosting`. Neither sweep
does hyperparameter search or ensembling-over-boosting, so neither can see that
margin. That is `v3`, and until it exists a churn capture fraction should be read as
"of what a fixed sweep could find", not "of what is there".

## Three kinds of ceiling

A `task` line in a dataset's `dataset.toml` marks it as a PROMPT dataset, and
`family = "vision"` marks a CSV of image paths; each selects its own sweep. All three
answer the same question, what is achievable here with no LLM deciding, and all three
are lower bounds.

**Tabular: model families, then feature treatments.** Nine estimators through the
real `ModelTarget` (v1), and eight feature treatments through the code path (v2,
`--treatments`). Two axes, because a margin lives on one or the other and v1 alone
could not tell "nothing to find" from "not looking there".

**Prompt: techniques.** Six standard prompt moves, built mechanically from the task
line, the label set and rows sampled from TRAINING data:

```
minimal · define-the-labels · few-shot · reasoning · expert-role · define-plus-few-shot
```

A rating task gets its own six, because the moves that shift a number are not the
moves that shift a label — a scale has no answers to sit between:

```
minimal · describe-the-scale · anchored-examples · use-the-whole-range
        · reasoning · scale-plus-examples
```

Nothing here is hand-written for a particular dataset, which is what keeps it a fair
floor rather than a target someone tuned. Model families transfer between datasets;
prompt wording does not, so only the FORM is fixed.

Few-shot examples come from training rows only. Taken from the holdout they would
raise the bar using answers the agent is never allowed to see, and every capture
fraction measured against that ceiling would be wrong.

**It cost about 80 minutes for two datasets** (6 techniques x 200 records x 2, at
~3.2s a call on a local 12B). The answer cache makes a re-measure free.

Measured 2026-08-09, and the rating task 2026-08-11:

| dataset | baseline | ceiling | best technique | headroom |
|---|---|---|---|---|
| toxicity_jigsaw | 0.8398 | 0.8681 | define-plus-few-shot | 0.028 |
| hate_speech_davidson | 0.5862 | 0.6822 | few-shot | 0.096 |
| sts_benchmark | 0.8917 | 0.9510 | scale-plus-examples | 0.059 |

**Describing the boundary, alone, is harmful — three datasets out of three.**
`define-the-labels` scored below minimal on both classification sets, and
`describe-the-scale` scored 0.8467 against minimal's 0.8917 here. Telling a small
model to be precise about a boundary without showing it one makes it overthink, and
that now holds for a rating scale and not only for a label set.

**Paired with examples, the same description is the winner or near it.** Toxicity
wants define-plus-few-shot; STS-B wants scale-plus-examples, narrowly over anchored
examples alone (0.9510 vs 0.9478). Davidson is the counter-case where adding the
definition to few-shot costs 0.09. So the best technique still differs by dataset,
which is the argument for an agent iterating per dataset rather than a prompt shape
someone hardcodes.

**Vision: recipes.** The baseline first, then twelve typed recipes, all through the
real `DLModelTarget`, after the same `prepare_images` step a run takes:

```
the plain CNN from zero (the baseline) · probe resnet18 · probe convnext_tiny
  · fine-tune 3 epochs · 5 epochs · head only · probe head with SGD · label smoothing
  · flip and crop · resnet50 · convnext_tiny · probe at the larger size
  · fine-tune at the larger size
```

The baseline row goes through `baseline()`, the call a run makes: a plain CNN of three
convolution blocks trained from zero at 64 px for 20 epochs with cosine decay, a fixed
job with no time cap. Every other row goes through `run()`, the call an agent candidate
takes. The larger size is twice the base, up to 224. Each of those evaluations has 540
seconds counted from the top of the call; the runner plans the whole epochs that fit
and builds its schedule over them, and every row records its epochs planned and run, so
a trimmed recipe shows. For a number label the label-smoothing row drops out and every
row also records Pearson and Spearman.

Runs on MPS are not guaranteed bitwise repeatable and each recipe runs once, so for
accuracy the stored detail carries the holdout's standard error: rows within it are a
tie. A number label gets none, because its holdout rows can come in groups the sweep
cannot see: frames of one storm move together, and a per-row formula came out two to
five times smaller than an error bar that resamples whole storms, depending on the row
and the formula. The storm example's README carries that one.

A sweep version is in the method, and an image sweep of a newer version replaces the
stored record of an older one, keeping the older ceiling's number when it was better and
saying so in the method; the table sweeps keep the better of their two methods as
before. Each vision sweep runs in a child process of its own, because torch and
lightgbm cannot share a process on macOS and a ceilings run over the whole corpus fits
lightgbm for its tabular rows. It runs on one machine, one dataset after the other:

```bash
nohup uv run python -m evals.run ceilings --force --datasets cyclone_wind,flowers102,eurosat > sweep.log 2>&1 &
```

Measured 2026-09-16 on an Apple M5 with MPS, 71 minutes for all three:

| dataset | baseline, plain CNN | ceiling | best recipe | headroom | one standard error |
|---|---|---|---|---|---|
| cyclone_wind (rmse) | 13.12 | 8.87 | resnet18 fine-tune, 3 epochs, 224 px | 4.25 knots | none stored; about 0.4 by storm |
| flowers102 | 0.5544 | 0.9743 | convnext_tiny fine-tune, 3 epochs, 160 px | 0.420 | 0.004 |
| eurosat | 0.9496 | 0.9857 | convnext_tiny fine-tune, 3 epochs, 64 px | 0.036 | 0.002 |

All three ceilings are ties: convnext_tiny at 160 px reached 8.87 on the storms,
resnet18 at 224 px 0.9719 on Flowers102, and resnet50 and resnet18 at 128 px both
0.9850 on EuroSAT. The frozen backbones split the datasets: the resnet18 probe carries
Flowers102 from 0.554 to 0.892 on its own, while on EuroSAT it does no better than the
plain CNN, and only fine-tuning passes it. On the storm frames the resnet18 probe ties
the plain CNN, 13.17 against 13.12, convnext_tiny's frozen features reach 11.62, and
fine-tuning reaches 8.87. Every pretrained
row on Flowers102 and EuroSAT matched the first version of the sweep, measured the
day before, to the fourth decimal.

## Two corpora, one word

- **the benchmark corpus** (`datasets/`) — real data, ceilings, LLM runs, hours
- **the shape corpus** (`shapes.py`) — tiny synthetic files with nasty shapes, no
  LLM, seconds, runs in CI

The second exists because the v0.4 certification found three crash-class bugs
(non-UTF-8 files, boolean columns, integer regression targets) that 583 unit tests
missed. Not because the tests were thin, but because every fixture in the suite was
built the same way. When a real file breaks the loader, its shape becomes a
generator here.

## Layout

```
config.py           conditions + version list, read from config.toml
corpus.py           dataset discovery and content hashing
store.py            the accumulating sqlite ledger: sweeps, cells, ceilings
ceilings.py         the no-LLM brute-force sweep
treatments.py       the second tabular sweep: feature treatments through the code path
prompt_ceilings.py  the prompt ceiling: standard prompt techniques on the same records
vision_ceilings.py  the vision ceiling: a fixed ladder of recipes, no LLM
runner.py           runs one isolated cell and reads it back
readout.py          parses a memory db with raw SQL so ANY version's db is readable
score.py            headroom-normalised capture
report.py           RESULTS.md, built only from the store
shapes.py           the adversarial shape corpus
run.py              the entrypoint behind the make targets
replay_slices.py    the rules for ranking prompts on a sample, replayed on recorded sessions
replay_screen.py    the model screen's choice, replayed on recorded runs
replay_settings.py  how far one setting moves from itself, replayed on recorded runs
replay_switch.py    how often a switch between two tied (model, setting) pairs wins
replay_evals.py     whether the groups and bars code writes for a table hold on its holdout
builder.py          how well a model does the Eval Builder's jobs, on cases of builder_cases.json
replay_infer.py     how often a run names the right column to predict, by code and by a model
```

`.work/` (per-cell memory dbs and logs) and `results.db` are gitignored. `RESULTS.md`
is committed. `CLAIMS.md`, README's claims beside their proof, is written by hand and
committed; `make eval-report` rebuilds only `RESULTS.md`.

The `replay_*.py` scripts are run by hand, for example
`python -m evals.replay_screen RUN_DIR [RUN_DIR ...]`; no make target calls them. All but
`replay_infer.py` call no model. Four open the recorded answer caches and memory dbs read-only. Those
recorded runs are not in the repo, so such a replay runs again only where they are kept.
`replay_slices.py` finds its sessions through `--evidence` and `--demo`, whose defaults
are folders on the machine that recorded them, and the other three take the run folders
as arguments. `replay_evals.py` needs no recorded run, only tables: `python -m
evals.replay_evals` takes about two minutes for the six it knows, names those that are not
on this machine (churn is in the repo), and exits with 1 when one of its four floors is not
kept. Run it after any change to how groups are found or bars are held. Each one's numbers
are in the BUILD_LOG.md entry that built it, with the runs or tables it read.

`replay_infer.py` asks a real model which column to predict: `python -m evals.replay_infer
MODEL`, by the names and kinds of the columns alone, as a run does. It takes gemma4:12b about
four minutes on the 24 made-up tables, each in two orders. `--table FILE TARGET LINE` adds one
of yours. Run it after any change to that question.

`builder.py` asks a real model: `python -m evals.builder MODEL [--backend NAME]`, a Claude
model with `--backend openai-compatible --base-url https://api.anthropic.com/v1/`. Its cases
are 24 made-up tables whose owner fears a miss, a false alarm or neither, 48 lines on what an
answer is used for, and 84 sentences people could type at the pause or while a run goes, each
with the lines it may come to. At the pause only churn's 24 of the 84 are read from a clone:
the other four tables are not in the repo, and the check names them. The cases were written
after the first prompts. How typed words are sorted and read was rebuilt after a first round on
them: gpt-6-luna then read 7 of the 18 on a mistake or a label. When a prompt is changed
because of them, write new ones. gpt-6-luna needs some minutes and about 13 cents, a local
model an hour or two. Run it before another model becomes the default, and after a change to
what the agent is told.
