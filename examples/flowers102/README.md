# Flowers102: the vision example

Oxford Flowers102 (Nilsback and Zisserman, 2008): 8,189 photographs of 102 flower
species, 40 to 258 per class. One 329 MiB archive and a 502-byte label file from
Oxford's Visual Geometry Group, no account needed.

```bash
# downloads, verifies both checksums, writes images/ and data.csv
python prepare.py
# or at most 40 images a class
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

It first shows how every try will be judged and waits for your yes (`--yes` skips that).
`--target label` is required on the CSV form. Pass `--metric accuracy` so the run's
numbers line up with the stored baseline and ceiling: with none it is scored by
`f1_macro`, which the metric step of earlier versions chose here 3 times of 3. The run needs
torch, which the harness installs at the start with your consent, or
`pip install 'iterate-ai[vision]'`.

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

The ceiling sweep still runs on its own, from the repo root:
`python -m evals.run ceilings --datasets flowers102`.

**License:** Oxford states no license for the images. The script downloads them for
local use and this repo redistributes nothing. Cite: Nilsback, M-E. and Zisserman,
A. "Automated flower classification over a large number of classes." ICVGIP 2008.

## With a serving budget

Two runs of this data at 100,000 requests an hour are side by side here: on 2026-12-22 with
no serving budget, on v0.7.0's code, and on 2026-12-23 with a $40 one, on v0.7.1's price code. gemma4:12b on
Ollama ran the loop, on an Apple M5. Both runs are priced here by v0.7.1: v0.7.0 put the
first one's winner at $12.26 a month, about three times too low.

```bash
iterate run --data data.csv --target label --metric accuracy \
  --requests-per-hour 100000 --max-iterations 3
iterate run --data data.csv --target label --metric accuracy \
  --requests-per-hour 100000 --serving-budget 40 --max-iterations 3
```

Both also passed `--backend ollama --model gemma4:12b`, `--plain`, a memory file of
their own and `--until 75m`, which ends a run at the next experiment boundary after
75 minutes. Neither reached it: start to end, the run with no budget took 36 minutes
and the budget run 64, on a Mac that was busy with other work.

The budget run's last lines, trimmed:

```
best: Increase epochs for rising training accuracy (trained: resnet18 at 224 px) (accuracy=0.9768, +0.4242 vs baseline)
serving: about $36.11 a month at 100,000 requests an hour on gcp e2-highcpu-2, within the $40 serving budget, prices: aws refreshed 2026-12-23 (us-east-1), gcp shipped 2026-12-22 (us-central1)
  basis: resnet18 at 224 px
  basis: 11.2M weights (43 MB), 1.81 billion multiply-adds an image
  basis: one request takes about 26.3 ms, measured on an Apple M5 with two threads and taken as a 2-vCPU box
  also: aws t4g.small $43.17
  cloud: none saved, so AWS and GCP were compared; save yours with `iterate setup` to price only there
int8 copy: accuracy 0.9768 on the CPU, the same as fp32's 0.9768 (recorded 0.9768; one image of 1,636 is 0.0006); 11.0 MB against 42.9 MB; runs on the CPU only; priced as fp32
```

| | no budget | `--serving-budget 40` |
|---|---|---|
| baseline, the plain CNN | 0.5526 | 0.5526 |
| each experiment's accuracy | 0.9627, 0.9743, 0.9273 | 0.9627, 0.9768, 0.0336 |
| best | resnet18 at 224 px, 0.9743 | resnet18 at 224 px, 0.9768 |
| serves for, a month at 100,000 requests an hour | $36.11 on one gcp e2-highcpu-2 | $36.11 on one gcp e2-highcpu-2 |
| turned away by the budget | nothing: no budget | nothing |
| the int8 copy | 11.0 MB against 42.9 MB, 0.9743 on the CPU, the same | 11.0 MB against 42.9 MB, 0.9768 on the CPU, the same |
| minutes, start to end | 36 | 64 |

**What the pair shows.** The budget changed nothing here. Both runs made the same
three tries in the same order, resnet18 at 224 px twice and then the agent's own
efficientnet_b0 at 160 px, and both ended on resnet18 at 224 px, which one box serves for
$36.11 a month at this rate. The 0.25 points between the two scores is one run against
another, under the standard error of 0.4 points on this holdout. Both winners left a saved
model (`best_model.pt`) and an int8 copy of it (`best_model.int8.pt`). For a run where the
budget does turn models away, see the [EuroSAT page](../eurosat/README.md).

The budget run's third try scored 0.0336 because the agent's own code trained on scrambled
labels: it gave a session helper the labels where the helper takes row numbers, and nothing
said so. LIMITATIONS.md has a row on it.

A first budget run, on v0.7.0 on 2026-12-22 with `--serving-budget 20`, ended on the same
network at the same 0.9768. v0.7.0 put it at about $12.26 a month. At v0.7.1's $36.11 it is
over its $20.

Both baselines scored 0.5526, not the stored 0.5544, and why is not known. They were
scored on 1,636 holdout images, since each run left out 2 that were byte copies of
training images.

It is one run a side, on one dataset, on one Mac, so it is not a benchmark. Every
price here is the Pricer's estimate, not a bill: AWS's own list, refreshed on
2026-12-23, and GCP's rows shipped with the package on 2026-12-22, compared because no
cloud was saved.
