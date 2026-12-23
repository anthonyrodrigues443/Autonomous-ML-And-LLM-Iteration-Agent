# Examples

Public-dataset demos. They are in this repo, not in the package `pip` installs, so clone it to run one.

| Example | Target family | Dataset | Status |
|---|---|---|---|
| `churn_tabular/` | `ModelTarget` | Public Kaggle churn dataset (Telco) | **working, the headline demo** |
| `toxicity_jigsaw/` | `PromptTarget` | Jigsaw Toxic Comment Classification (public) | **working**, binary |
| `intent_clinc150/` | `PromptTarget` | CLINC150 intent classification (public) | **working** — but measured at f1_macro 0.989 for a minimal prompt, so it has almost no headroom |
| `hate_speech_davidson/` | `PromptTarget` | Davidson hate / offensive / neither (public) | **working, the prompt example worth running** |
| `sts_benchmark/` | `PromptTarget` | STS-B sentence similarity, scored 0-5 (public) | **working** — the REGRESSION example |
| `tweet_irony/` | `PromptTarget` | SemEval-2018 irony tweets via `cardiffnlp/tweet_eval` (public, license unknown, so the repo holds none: `prepare.py` fetches them) | **working**, binary: the v0.5 certification dataset and the data of v0.7's live prompt checks |
| `flowers102/` | `DLModelTarget` | Oxford Flowers102, 102 species (public) | **working, the image example worth running**: the plain CNN baseline scores 0.554 against a measured ceiling of 0.974 |
| `eurosat/` | `DLModelTarget` | EuroSAT satellite land use, 10 classes (public, MIT) | **working**, the image certification dataset: no ImageNet overlap, 0.950 against a 0.986 ceiling |
| `cyclone_wind/` | `DLModelTarget` | NASA storm wind speed from satellite frames (public, CC-BY-4.0) | **working**, the NUMBER-label image example, split by storm: 13.12 knots against an 8.87 ceiling |

Four of these have run to see what a serving budget does: the two image runs with a
budget on 2026-12-23, on v0.7.1's price code, and the rest on 2026-12-21 and 22, on
v0.7.0's. Each is one run a side on one dataset, so not a benchmark. The image runs'
request rates and $40, and the prompt pair's $100, were picked so the budget has
something to act on. Prices are a month to serve, v0.7.1's estimates:

- `tweet_irony/`, no model named, at 1,000 requests an hour: with no budget, openai
  gpt-6-sol, f1 0.8116, about $476.68; with `--serving-budget 100`, openai gpt-5.6-luna,
  0.7866 on its starting prompt, about $77.86. The budget run read its twin's answers.
  That f1 is about the label `not ironic`; on `ironic` the two scored 0.7451 and 0.7884.
- `eurosat/`, one run at 600,000 requests an hour with `--serving-budget 40`: ten
  networks were over the budget or had no price, resnet18 at about $61 among them; the
  winner is efficientnet_lite0 at 64 px, 0.9656, about $36.11.
- `flowers102/`, at 100,000 requests an hour: resnet18 at 224 px both times, about
  $36.11, accuracy 0.9743 with no budget and 0.9768 with `--serving-budget 40`. The
  budget turned nothing away.
- `churn_tabular/`, at 1,000 requests an hour: a boosting pipeline both times, about
  $6.13, f1 0.6169 with no budget and 0.6140 with `--serving-budget 20`. The budget
  turned nothing away.

### Which prompt example to run

**`hate_speech_davidson`.** Measured headroom of 0.096 against a 0.586 baseline: the
model genuinely cannot separate hate speech from merely offensive without being told
where the line falls, and 29.5% of the raw rows had the three annotators disagree.
That contested boundary is where prompt wording earns its keep.

`intent_clinc150` is kept because multiclass is worth exercising, but a minimal
prompt already scores 0.989 on it — about one error in a hundred. There is nothing
for prompt iteration to find, so a run there demonstrates the plumbing and not the
capability. Ceilings for all of these but `intent_clinc150` and `tweet_irony` live in
[evals/RESULTS.md](../evals/RESULTS.md).

## These datasets are also the eval corpus

The tabular CSVs here double as the corpus the internal eval harness measures
versions against, registered in `evals/datasets/*/dataset.toml` by path rather than
copied. Each one has a brute-force ceiling measured against the same sealed split
the agent gets, which is what separates "the agent found nothing" from "there was
nothing to find". See [evals/README.md](../evals/README.md). That harness is
internal tooling, never part of the installed package.

## Running the working example

```bash
cd examples/churn_tabular
# one-time: cleans the raw Kaggle CSV
python prepare.py
iterate run --data data.clean.csv --target Churn --metric f1
```

See `churn_tabular/README.md` for what the run produces and what to expect.

## Running an image example

Since v0.6 an image run works end to end: a plain CNN baseline, briefed experiments
that fine-tune a pretrained backbone through `fit()` or write their own torch code, a
sealed holdout, and `best.ipynb`.

```bash
cd examples/flowers102
# one-time: downloads, verifies, writes images/ and data.csv
python prepare.py
iterate run --data data.csv --target label --metric accuracy

cd ../eurosat
# one-time: a 95 MB zip, the same shape
python prepare.py
iterate run --data data.csv --target label --metric accuracy \
  --requests-per-hour 600000 --serving-budget 40

cd ../cyclone_wind
# about 250 MB: writes train.csv and holdout.csv, split by storm
python prepare.py
iterate run --train train.csv --holdout holdout.csv --target label --metric rmse
```

The EuroSAT line adds a serving budget, as its run of 2026-12-23 did: the winner must
cost $40 a month or less to serve at 600,000 requests an hour.

`--target label` is required on the CSV form. Name the metric: left to pick for
itself the agent usually chooses `f1_macro` on the two class datasets, and the number
then does not line up with the accuracy these READMEs and the stored ceilings quote.
An image run needs torch: the harness installs it at the start of the run with your
consent, or install it yourself with `pip install 'iterate-ai[vision]'`. It trains on
your machine, and `--compute e2b` is refused. Expect tens of minutes: four live runs
of 2026-09-18 to 20 took 29 to 49 minutes for 2 or 3 iterations, and the four on the
final v0.7 code took 36 to 48 for 3, on an Apple M5 with a local gemma4:12b.
GPU compatible: Apple (MPS) and NVIDIA (CUDA).

## Bringing your own tabular problem

No code needed: any prepared CSV works directly.

```bash
iterate run --data your_data.clean.csv --target your_label_column --metric f1
```

Requirements: one row per sample, the target as a column, categoricals as strings,
and the usual cleaning done (the agent iterates models, it does not clean data for
you). Classification metrics: `f1`, `accuracy`, `precision`, `recall`. Regression:
`rmse`, `mae`, `mse`, `r2`.

## Bringing your own images

```bash
# the labels are found by rules and shown to you before anything trains
iterate run --data path/to/image_folder
# or a CSV of image paths and the column with the label
iterate run --data your_images.csv --target your_label_column --metric accuracy
```

A folder can be laid out however it came: class folders, a label table beside the
images, a train and test pair. A CSV needs one column of image paths, relative to the
CSV's own folder, and one label column holding a class or a number.

Custom `BenchmarkTarget` implementations in your own package (for problems that are
not a CSV or a folder of images) are supported at the protocol level
(`iterate.targets.base`), but the CLI forms above are the supported public interface.
