# Flowers102: the vision example

Oxford Flowers102 (Nilsback and Zisserman, 2008): 8,189 photographs of 102 flower
species, 40 to 258 per class. One 329 MiB archive and a 502-byte label file from
Oxford's Visual Geometry Group, no account needed.

```bash
python prepare.py            # downloads, verifies both checksums, writes images/ and data.csv
python prepare.py --per-class 40
```

`data.csv` has two columns: `image`, a path relative to this folder, and `label`,
`class_001` to `class_102`. Oxford ships numbers, not names, and every name map in
circulation is community work, so the number is what the CSV carries.

**Why this dataset.** It is the classic transfer-learning benchmark that an
ImageNet-pretrained backbone has not already trained on: one of its 8,189 images
appears in the ImageNet-1k training set and none of its test images is a
near-duplicate of one (Kornblith et al. 2019, Table H.1; Kolesnikov et al. 2020,
Table 7). Imagenette and Imagewoof were rejected for this example because every one
of their images is an ILSVRC-2012 image.

**Measured on an Apple M5 with MPS, resnet18, batch 64, 3 epochs, sealed 80/20
split of all 8,189 images:**

| px | linear probe on frozen features | fine-tune, 3 epochs | seconds per epoch |
|---|---|---|---|
| 160 | 0.892 | 0.958 | 21 |
| 224 | 0.932 | 0.972 | 39 |

The layout is flat on purpose: every image is `images/NNNNN.jpg` in shuffled order
and the label lives only in the CSV, so a holdout path can never tell a model its
class. The script asserts that before writing anything.

**Ceiling, measured by the eval sweep on 2026-09-16:** the baseline, a plain CNN
trained from zero at 64 px for 20 epochs, scores 0.554, and the best of thirteen
recipes 0.974, convnext_tiny fine-tuned for 3 epochs at 160 px: 42 points of
headroom. One standard error on this holdout is 0.4 points, so resnet18 fine-tuned at
224 px, 0.972, ties it. The resnet18 probe on frozen features scores 0.892, so most of
the headroom is pretrained features, and the rest is fine-tuning them.

**Status:** working. Since v0.6 an image run goes end to end on this dataset: the plain
CNN baseline, briefed experiments that fine-tune through `fit()` or the agent's own
torch code, a sealed holdout, and `best.ipynb`.

```bash
iterate run --data data.csv --target label --metric accuracy
```

`--target label` is required on the CSV form. Pass `--metric accuracy` so the run's
numbers line up with the stored baseline and ceiling: left to pick for itself, the
metric step chose `f1_macro` here 3 times of 3. The run needs torch, which the harness
installs at the start with your consent, or `pip install 'iterate-ai[vision]'`.

Live on gemma4:12b, Apple M5 with MPS, 2026-09-20, on the keep-best code: the baseline
scored 0.5544, as stored. Iteration 1, resnet18 fine-tuned at 160 px, 0.9523.
Iteration 2, convnext_tiny fine-tuned at 224 px, 0.9811, the best: at about 150 s an
epoch the time budget gave it 2 epochs. Iteration 3 asked for 2, 4 and 3 epochs, got the
same 2 each time, and tied it. 3 iterations, 39 min, no traceback. 0.9811 is past the sweep's
0.974 by 0.7 points, under two standard errors: convnext_tiny at 224 px is a pairing the
sweep never ran, so the stored ceiling is the best of thirteen recipes and not a true
upper bound. An earlier run on main 6485be3 reached 0.9670 in 29 min.

GPU compatible: it trains on an Apple GPU (MPS) or an NVIDIA GPU (CUDA), and falls back
to CPU.

The ceiling sweep still runs on its own:
`python -m evals.run ceilings --datasets flowers102`.

**License:** Oxford states no license for the images. The script downloads them for
local use and this repo redistributes nothing. Cite: Nilsback, M-E. and Zisserman,
A. "Automated flower classification over a large number of classes." ICVGIP 2008.

## With a serving budget

On 2026-12-20 this data ran twice at 100,000 requests an hour, once with a $20
serving budget and once with none. gemma4:12b on Ollama ran the loop, on an Apple M5,
on commit fe44953 (the same code as main ceeafaa). The rate was picked so the budget
has something to act on.

```bash
iterate run --data data.csv --target label --metric accuracy \
  --requests-per-hour 100000 --serving-budget 20 --max-iterations 3
iterate run --data data.csv --target label --metric accuracy \
  --requests-per-hour 100000 --max-iterations 3
```

Both also passed `--backend ollama --model gemma4:12b`, `--plain`, a memory file of
their own and `--until 75m`, which ends a run at the next experiment boundary after
75 minutes. Neither reached it: start to end, the budget run took 21 minutes and the
other 38.

The budget run's last lines, trimmed:

```
best: Increase image resolution (accuracy=0.9731, +0.4205 vs baseline)
serving: about $12.26 a month at 100,000 requests an hour on gcp e2-small, within the $20 serving budget, prices: aws shipped 2026-09-25 (us-east-1), gcp shipped 2026-09-25 (us-central1)
  basis: resnet18 at 224 px
  basis: 11.2M weights (43 MB), 1.81 billion multiply-adds an image
  basis: one request takes about 26.3 ms, measured on an Apple M5 with two threads and taken as a 2-vCPU box
  also: aws t3.small $15.18
  cloud: none saved, so AWS and GCP were compared; save yours with `iterate setup` to price only there
over the serving budget this run, taken off the line before a brief: keep the recipe and swap the backbone to convnext_tiny ($123 against $20)
```

The run with no budget:

```
best: ConvNext Tiny Backbone (accuracy=0.9762, +0.4236 vs baseline)
serving: about $122.64 a month at 100,000 requests an hour on gcp e2-small x10, prices: aws shipped 2026-09-25 (us-east-1), gcp shipped 2026-09-25 (us-central1)
  basis: convnext_tiny at 160 px
  basis: 27.8M weights (106 MB), 2.27 billion multiply-adds an image
  basis: one request takes about 336.4 ms, interpolated between sizes measured on an Apple M5 with two threads and taken as a 2-vCPU box
  also: aws t3.small $151.84
  cloud: none saved, so AWS and GCP were compared; save yours with `iterate setup` to price only there
```

| | `--serving-budget 20` | no budget |
|---|---|---|
| baseline, the plain CNN | 0.5526 | 0.5526 |
| each experiment's accuracy | 0.9523, 0.9731 | 0.9627, 0.9737, 0.9762 |
| best | resnet18 at 224 px, 0.9731 | convnext_tiny at 160 px, 0.9762 |
| serves for, a month at 100,000 requests an hour | $12.26 on one gcp e2-small | $122.64 on ten gcp e2-small |
| taken off the line by the budget | the swap to convnext_tiny, $123 against $20 | nothing: no budget |
| minutes, start to end | 21 | 38 |

**What the pair shows.** The budget took the swap to convnext_tiny off the line
before a brief, and the run ended on resnet18 at 224 px for $12.26 a month. That is a
tenth of the $122.64 the run with no budget ended on, with convnext_tiny at 160 px in
its third experiment. The budget run scored 0.31 points of accuracy lower, 0.9731
against 0.9762, under the standard error of 0.4 points on this holdout. Both winners
left a saved model (`best_model.pt`). Both baselines scored 0.5526, not the stored
0.5544, and why is not known. They were scored on 1,636 holdout images, since each
run left out 2 that were byte copies of training images.

**What it does not show.** It is one run a side, on one dataset, on one Mac, so it
is not a benchmark, and it cannot say how much of the 0.31 points the budget caused.
The two sides did not get the same number of tries: the budget run made 2 experiments
and the other 3. And the critic marked the no-budget winner a "suspicious gain": its
holdout score, 0.9762, beat its validation score, 0.9733.

**Why the budget run made 2 experiments, not 3.** In iteration 3 its Supervisor twice
wrote a brief for the agent's own torch code that named no model. Under a budget such
a brief has no price, so it is refused, and after two tries the iteration ended with
no plan: `no plan after 2 attempt(s): own-model brief with no price refused`. The run
then stopped at its 3 iterations with the best of the first two.

Every price here is the Pricer's estimate, not a bill: the machine prices shipped with
the package on 2026-09-25, with no cloud saved, so AWS and GCP were compared.
