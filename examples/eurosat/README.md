# EuroSAT: the vision certification dataset

EuroSAT (Helber et al., 2019): 27,000 Sentinel-2 satellite patches at 64 x 64 px,
labelled with ten land-use classes: annual crop, forest, herbaceous vegetation,
highway, industrial, pasture, permanent crop, residential, river, sea or lake. One
95 MB zip from Zenodo, no account needed, MIT licensed per the Zenodo record.

```bash
# downloads, verifies the checksum, writes images/ and data.csv
python prepare.py
# or at most 500 images a class
python prepare.py --per-class 500
```

**Why this is the certification dataset.** Satellite patches are as far from
ImageNet photographs as image classification gets while still being a task people
ship, and the overlap with ImageNet is zero by construction: Sentinel-2A launched in
2015, three years after ILSVRC-2012 was fixed. A pretrained backbone has never seen
this domain, so the gap between a frozen-feature probe and a fine-tune is real
headroom, and a gain here cannot be the backbone remembering the picture.

**Measured on an Apple M5 with MPS, resnet18, batch 64, 3 epochs, sealed 80/20
split of all 27,000 tiles:**

| px | linear probe on frozen features | fine-tune, 3 epochs | seconds per epoch |
|---|---|---|---|
| 64 (native) | 0.897 | 0.974 | 14 |
| 128 (upsampled) | 0.919 | 0.981 | 53 |

Two levers show in that table before an agent touches it: fine-tuning, and input
resolution. Published ImageNet ResNet-50 numbers on this dataset reach 0.986 when
fine-tuned at 224 px (Helber et al.).

The layout is flat on purpose: every image is `images/NNNNN.jpg` in shuffled order
and the label lives only in the CSV, so a holdout path can never tell a model its
class. The archive's own filenames repeat the class name, which is exactly why.

**Ceiling, measured by the eval sweep on 2026-09-16:** the baseline, a plain CNN
trained from zero at 64 px for 20 epochs, scores 0.950, and the best of thirteen
recipes 0.986, convnext_tiny fine-tuned for 3 epochs at 64 px: 3.6 points of
headroom, about 22 standard errors, since one is 0.16 points on this holdout. resnet50
and resnet18 at 128 px, both 0.985, tie the ceiling. The plain CNN beats every frozen
backbone here, 0.899 for the resnet18 probe and 0.944 for convnext_tiny's: on tiles
no ImageNet photograph resembles, features learned from the tiles themselves carry
most of the way, and a pretrained model has to be fine-tuned to pass them.

**Status:** working, and the dataset the v0.6 certification run uses. Since v0.6 an
image run goes end to end here: the plain CNN baseline, briefed experiments that
fine-tune through `fit()` or the agent's own torch code, a sealed holdout, and
`best.ipynb`.

```bash
iterate run --data data.csv --target label --metric accuracy
```

`--target label` is required on the CSV form. Pass `--metric accuracy` so the run's
numbers line up with the stored baseline and ceiling: left to pick for itself, the
metric step chose `f1_macro` here 2 times of 3. The run needs torch, which the harness
installs at the start with your consent, or `pip install 'iterate-ai[vision]'`.

First live run, 2026-09-18, gemma4:12b on an Apple M5 with MPS, 3 iterations, 43 min,
no `--metric`, so the metric step picked `f1_macro`: the baseline reproduced the stored
accuracy exactly, 0.9496, and `f1_macro` went from 0.9477 to 0.9848 (accuracy 0.9854)
on the first iteration, a convnext_tiny fine-tune at 128 px. The third iteration wrote
its own torch code, a timm efficientnet_b0, and scored 0.9478.

Certification run, 2026-09-21, on the released code (gemma4:12b, Apple M5 with MPS,
10 iterations allowed, stopped on patience after 4): the baseline reproduced the stored
0.9496 exactly, and iteration 1 reached 0.9876 with resnet18 fine-tuned at 128 px for 10
epochs. Iterations 2 to 4 tried convnext_tiny 0.9604, resnet50 0.9756 and a timm resnet50
0.9461, none of which beat it. No traceback. `iterate.vision.load(best_model.pt).predict()`
re-scored the winner at 0.9876 over all 5,400 sealed holdout images.

On the final v0.7 code, 2026-12-22 (gemma4:12b, Apple M5 with MPS, 3 iterations, 44 min):
the baseline scored 0.9498, not the stored 0.9496, and iteration 1 reached 0.9861 with
convnext_tiny fine-tuned at 128 px, which ties the ceiling. Iteration 2 trained the same
network again and tied it, and iteration 3, the agent's own efficientnet_b0 at 64 px,
scored 0.9470. At the default 1,000 requests an hour the winner serves for about $12.26 a
month on one aws t4g.small.

GPU compatible: it trains on an Apple GPU (MPS) or an NVIDIA GPU (CUDA), and falls back
to CPU.

The ceiling sweep still runs on its own:
`python -m evals.run ceilings --datasets eurosat`.

## With a serving budget

On 2026-12-21 this data ran once with a $20 serving budget, at 600,000 requests an
hour, on the final v0.7 code: 3 iterations, 42 minutes, gemma4:12b on Ollama, an Apple
M5. The rate was picked so the budget has something to act on.

```bash
iterate run --data data.csv --target label --metric accuracy \
  --requests-per-hour 600000 --serving-budget 20 --max-iterations 3
```

It also passed `--backend ollama --model gemma4:12b`, `--plain` and a memory file of its
own.

At that rate the Pricer puts even resnet18 through `fit()` at $25 a month, so the budget
emptied the supervisor's line before the first brief. The run went back to the
Researcher, whose next model did not fit either, and then once more:

```
supervisor: the serving budget left nothing on the line (1 over it, 0 ruled out earlier)
agent loop: iteration 1: the serving budget emptied the line; asking the Researcher for models not among resnet18
agent loop: researched 10 papers -> 3 suggestions, new models: efficientnet_b0
supervisor: the serving budget left nothing on the line (2 over it, 1 ruled out earlier)
agent loop: iteration 1: the serving budget emptied the line; asking the Researcher for models not among efficientnet_b0, resnet18
researcher: no paper named a network a library loads; from the catalog: fine-tune convnext_atto, pretrained, all layers; fine-tune efficientnet_lite0, pretrained, all layers; fine-tune mobilenetv3_small_075, pretrained, all layers
```

| try | network | accuracy | what it costs to serve |
|---|---|---|---|
| baseline | the plain CNN at 64 px | 0.9498 | within the budget |
| 1 | efficientnet_lite0 at 64 px | 0.9574 | within the budget |
| 2 | efficientnet_b0 at 128 px | 0.9743 | about $37 a month, so it cannot win |
| 3 | efficientnet_lite0 at 64 px, the winner | 0.9639 | about $12.26 a month |

The second try is the run's best score, and the budget turned it away as soon as it had
trained:

```
agent loop: iteration 2 costs about $37 a month to serve on aws t4g.small, over the $20 a month serving budget; it cannot be the winner
```

The run's last lines, trimmed:

```
best: Increase Epochs for EfficientNet Lite0 (trained: efficientnet_lite0 at 64 px) (accuracy=0.9639, +0.0141 vs baseline)
serving: about $12.26 a month at 600,000 requests an hour on aws t4g.small, within the $20 serving budget, prices: aws refreshed 2026-12-21 (us-east-1), gcp shipped 2026-09-25 (us-central1)
  basis: the agent's own network: efficientnet_lite0 at 64 px, sized from timm's published table (shipped 2026-09-26) at 224 px, its time scaled to 64 px by the size curve of the networks measured here
  basis: 4.7M weights (18 MB), 0.03 billion multiply-adds an image
  basis: one request takes about 5.8 ms, scaled from timm's compiled CPU table relative to resnet50 measured on an Apple M5 with two threads and taken as a 2-vCPU box; a plain deployment can be slower
  also: gcp e2-small $12.26
over the serving budget this run, taken off the line before a brief: fine-tune resnet18 through fit(), all layers, 3 epochs, at the session image size ($25 against $20), write torch code for efficientnet_b0 with pretrained weights, all layers, at 64 px ($25 against $20), write torch code for convnext_atto with pretrained weights, all layers, at 64 px ($25 against $20), keep the best and train at 128 px ($25 against $20)
over the serving budget this run, trained, over the budget, never the winner: Increase Epochs for EfficientNet Lite0 ($37 against $20)
```

All three tries were the agent's own torch code, so no network was saved; `best.ipynb`
holds the code that built the winner. Try 2 kept its brief's name, `Increase Epochs for
EfficientNet Lite0`, and trained efficientnet_b0: the `trained:` note says what ran.

**What it does not show.** It is one run with no twin at this rate, so it is not a
benchmark and cannot say what the budget cost in score. What it does say is that the run
passed over its own best score, 1.04 points of accuracy above the winner, because of the
price. The 0.9861 above ran at 1,000 requests an hour, so the two are not a pair. Every
price here is the Pricer's estimate, not a bill.

**The times behind these prices are rough.** At this rate one box has 6.0 ms for a request.
The Pricer takes 6.87 ms for resnet18 at 64 px, so it asks for two boxes: a box 15% faster
than the one it stands for would have kept resnet18. The winner's 5.8 ms above is what the
run printed on 2026-12-21. The next day convnext_tiny's time was corrected, and that lowered
the Pricer's time for the agent's own networks at small sizes, so v0.7.0 reads the winner at
5.3 ms. The winner's own time, measured that day against resnet50, comes to 5.7. Every price
on this page stays the same. convnext_atto was turned away at $25 and would fit by its own
time. But the one cloud box checked was timed at 224 px, not at 64. Set against resnet50's
224 px time, the winner comes to 7 to 8 ms: two boxes, about $25, over the $20 budget.
LIMITATIONS.md has the numbers.

**License:** MIT, per the Zenodo record. Cite: Helber, Bischke, Dengel, Borth. "EuroSAT: A Novel Dataset and
Deep Learning Benchmark for Land Use and Land Cover Classification." IEEE JSTARS
2019. https://doi.org/10.1109/JSTARS.2019.2918242
