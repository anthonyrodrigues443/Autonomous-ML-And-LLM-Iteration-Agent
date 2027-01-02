# Iterate AI

**AI agents that improve your ML models, image models and LLM prompts.**

[![PyPI](https://img.shields.io/pypi/v/iterate-ai)](https://pypi.org/project/iterate-ai/)
[![CI](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/iterate-ai)](https://pypi.org/project/iterate-ai/)
[![License](https://img.shields.io/github/license/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent)](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/LICENSE)

Small AI teams ship a model or a prompt, and then nobody has time to improve it. I built Iterate AI to run the experiments for you, on tables, images and LLM prompts. It recommends the best model you can afford to serve.

A Supervisor briefs each experiment, a Researcher looks for ideas in papers, a Coder writes and runs the code, a Critic checks it for leaks, and a Summarizer writes down the lessons. From v0.8 on an Eval Builder goes first: it decides how every try will be judged. Scoring stays outside the agents: plain code scores every try on a sealed holdout, and the agents get that holdout without its answers.

| Real run | From | To |
|---|---|---|
| **Plant Seedlings**, photos of 12 species | accuracy 0.8221, a small CNN trained from zero | accuracy **0.9611** on iterate's own sealed holdout and **0.969** on Kaggle's hidden test (late submission), for **$1.11** of Claude calls |
| **Plant Seedlings again**, no help from me and no serving budget | accuracy 0.8221, the same small CNN | accuracy **0.9747** on the same holdout with a bigger network, ViT-B/16, for **$1.47** of Claude calls. Not sent to Kaggle |
| [**Tweet irony**](#what-v07-adds-what-it-costs-to-serve), a prompt run that picks the model, at 1,000 requests an hour | **$477 a month** to serve with no budget, f1 0.812 on the label "not ironic" (the tuned prompt) | **$78 a month** to serve under a $100 budget, f1 0.787 (the starting prompt) |
| [**EuroSAT**](#what-v07-adds-what-it-costs-to-serve), satellite photos, at 600,000 requests an hour | accuracy 0.9498, the same small CNN | accuracy **0.9656** on the sealed holdout, about **$36 a month** to serve under a $40 budget |

I helped the first plant run while it ran: I named the network to try, and I raised its serving budget from $20 to $50 a month. v0.7.0 priced that network too low: at 200,000 requests an hour it costs about $108 a month, over the $50, so read that row for its score only. These are single runs, not a benchmark, and every serving price is an estimate.

<details>
<summary>The two plant runs, step by step</summary>

**The run I helped.** I ran it on 2026-12-22 with v0.7.0 from PyPI, on an Apple M5. It took 1 hour 19 minutes. The model behind the agents was Claude Opus 5.6, set in iterate's config file. The `train` folder of [Kaggle's Plant Seedlings data](https://www.kaggle.com/competitions/plant-seedlings-classification) has 4,750 labelled photos: 3,800 to train on and 950 sealed.

```bash
iterate run --data plant-seedlings --metric accuracy \
            --requests-per-hour 200000 --serving-budget 20 --max-iterations 4
```

What `iterate cost` printed for it, shortened:

```
operating: $1.11, 35 calls, 197k tokens in and 16k out, 3 min in calls

by role        calls     in    out      cost    time
  coder           19   142k    11k    $0.784   2 min
  supervisor       8    27k   2.3k    $0.154    24 s
  summarizer       3    12k   2.2k   $0.0935    20 s
  critic           3   8.5k    282   $0.0396   3.9 s
  researcher       2   6.7k    530   $0.0375   6.1 s

by experiment, accuracy (baseline 0.8221)   calls      cost    time
  1  0.9642                                    11    $0.247    37 s
  2  0.9611                                     9    $0.219    34 s
  3  0.9347                                    12    $0.561   1 min
  4  no experiment                              3   $0.0818    11 s   the coder failed (...)
```

1. While try 1 ran I told it `try convnext_tiny at 224 px`. The agents tried it, did a little better at 176 px, and kept that. It scored 0.9642 but cost more to serve than my $20 a month, so it could not win.
2. Then I told it `budget $50` and `now try convnext_tiny again`. Try 2 trained the same network again, scored 0.9611 and won. Try 3, a network from a paper, did worse, and try 4 ended when its Python kernel died.
3. The saved network labelled Kaggle's 794 test photos. I uploaded the file as a late submission, and Kaggle scored it 0.96851 (micro F1, the same as accuracy when every photo has one label): 769 photos right.

v0.7.0 said that network costs about $37 a month, three times too low. At v0.7.1's prices it costs about $108 a month at 200,000 requests an hour, so it would not have fit the $50 either.

**The run with no help and no budget.** The same photos, split the same way, on 2026-12-23, with v0.7.0 and Claude Sonnet 5.6. It took 1 hour 58 minutes.

```bash
iterate run --data plant-seedlings --metric accuracy --max-iterations 8 --patience 8
```

The agents picked the same network by themselves in try 1, at accuracy 0.9579. On try 5 they moved to a bigger one, ViT-B/16, which the Researcher had found in [a paper on telling weeds from crops](https://doi.org/10.3390/rs14030592). It reached 0.9747 on try 6 of 8: 926 of 950 photos right. It looks at every photo three times, so at the same traffic it would cost about $650 a month to serve. I have not sent it to Kaggle.

The record behind these numbers is in [evals/CLAIMS.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/main/evals/CLAIMS.md).

</details>

```bash
# in a virtual environment, Python 3.11 or newer: Quick start below
pip install iterate-ai

# the examples below are in the repo, not in the package: clone it and cd into it first
git clone https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent
cd Autonomous-ML-And-LLM-Iteration-Agent

# your CSV and your target column. LLM runs on local Ollama ($0)
# or any OpenAI-compatible endpoint. Full setup: Quick start below.
iterate run --data examples/churn_tabular/data.clean.csv --target Churn
# (from v0.8 on it first shows how every try will be judged, and waits for your yes)
# from v0.8 on you can also say it in your own words: the run works out the column to predict and the
# columns to leave out, such as an id, shows both and waits for your yes
iterate run "which customers are about to leave us" examples/churn_tabular/data.csv
# or give it the address of a public Kaggle dataset in the place of a file, no account needed
iterate run "which customers will leave" https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# the same loop on an LLM prompt: a labelled eval set plus one line saying what the job is
# (python examples/toxicity_jigsaw/prepare.py builds that eval set first, no account needed)
iterate run --data examples/toxicity_jigsaw/data.csv --target label \
            --task "decide whether this Wikipedia comment is toxic"

# the same loop on images: a CSV of image paths and labels, or a folder laid out however it came
# (python examples/flowers102/prepare.py builds that CSV first, no account needed)
iterate run --data examples/flowers102/data.csv --target label --metric accuracy
# a folder needs no --target: the labels are found for you
iterate run --data path/to/your_image_folder
```

What happens in a run:

- **The Coder writes its own training code** and runs it cell by cell, in a live Jupyter kernel. When a cell fails, it reads the traceback and tries again.
- **You can talk to it while it runs.** What you type in plain English becomes a question answered from the run's notebooks, a steer for the current experiment, a standing rule every later experiment respects or, since v0.8, a change of how every try is judged.
- **Every finished try is kept** with its code, its score and its lessons, so the next one knows what worked and what did not.
- **A model priced over your serving budget can't win**, whatever it scored.
- **You get the winner as a notebook that runs again**, or as `prompts.yaml` on a prompt run.
- **The agents run on a free local model or a paid API.** The tweet and EuroSAT runs above used gemma4:12b on my Mac, and the plant runs used Claude.

15,382 unit tests across 186 files; 66 of them need torch, a few need a Mac, and CI runs the rest on every pull request and every push to main.

| v0.7 today | On the roadmap |
|---|---|
| **It prices what the winner costs to serve.** Pass `--serving-budget` and the run recommends the best-scoring model you can afford to serve: a hard wall in dollars a month, never a weight on the score. A model you host is priced on your cloud's machines, an API model per token. `iterate cost` says what the run itself cost to run | Inferred inputs, and an Eval Builder agent that writes the evals from your data (v0.8) |
| **A prompt run can pick the model too.** Name the providers you allow and it tries your starting prompt on their models, searches the settings of the best two, and tunes the prompt on the model and setting it picked, all under `--tuning-budget` | Your data and past experiments found over MCP (v0.9) |
| **It trains image models, on the same loop.** Point `--data` at a folder of images laid out however it came, or at a CSV of image paths, and the run starts from a plain CNN trained from zero; the agent then fine-tunes pretrained backbones or writes its own torch code. Classes and numbers, scored on the same sealed holdout a table gets, delivered as a runnable notebook | One-sentence input (v1.0) |
| **It iterates LLM prompts, not only models.** Pass `--task` with a labelled eval set and the agent writes a prompt, measures it on training rows, reads the misses, and rewrites it. Classification and regression, scored on the same sealed holdout a model gets, delivered as `prompts.yaml` | |
| **You no longer pick the metric.** Omit `--metric` and the run picks one from your data, then tells you why. Your own choice always wins over that one. Since v0.8 a run has an agent for it, the Eval Builder: it studies the training rows of a table, or the task and the labels of a prompt or a photo run, says which mistake it thinks costs you more and, on a table, which groups of rows to watch, and you can answer in your own words before the first try | |
| **A Critic reviews every experiment for leakage**, so a pipeline that fits on the holdout does not get to bank its score; **a Researcher grounds proposals in real papers** (OpenAlex + arXiv, no API key), citing work it actually retrieved. Since v0.8 the run says when one of the two refuses a search or does not answer, and a free OpenAlex key of your own is used when `OPENALEX_API_KEY` holds one. The searches are written from the names of your columns and labels (on photos, of your classes) and the words of `--task`, and on a table from the groups of rows a first model gets wrong, so a value that many of your rows share, such as `DSL`, or the edge of such a group, such as `salary over 86,221`, can be in one; `--no-research` sends none | |
| A stack of fixed checks catches a weak model's wasted tries (work already done, a change that never reached the code, a session that ends without submitting) and outranks everything else: a user steer can shape a brief but never bypass a gate, and no agent can overturn a guard; talk to the run while it runs; winner ships as a runnable notebook | |

## Why I built this

I kept seeing the same failure mode on small AI teams. A model or a prompt ships, and under delivery pressure nobody iterates on it again, so it sits in production for months while baselines move on. Experiments get re-run because nobody wrote down why they failed the first time. Teams pay frontier-model prices because nobody checked whether a cheaper model with a better prompt would do the job. `iterate` is the institutional memory, research desk, and experiment runner those teams don't have time to build.

> **How this gets built:** [WORKFLOW.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/WORKFLOW.md) (the method) · [DECISIONS.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/DECISIONS.md) (every call I made against the AI's default) · [BUILD_LOG.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/BUILD_LOG.md) (the daily trail)

---

## The full pitch

> Small AI teams ship under constant pressure, and two things break: nobody re-iterates models against new baselines, and LLM prompts sit in production for months untouched. Engineers re-run failed experiments because nobody logged why. Teams pay frontier-model prices because nobody tested whether a smaller model with a better prompt would do the job for a fraction of the cost.
>
> AutoML tools search for a model, experiment trackers record what you ran, prompt eval tools score prompts, and coding agents such as AIDE write ML code. `iterate` is being built as one system that runs an autonomous, literature-aware, memory-persistent improvement loop on **ML models, DL/vision models, AND LLM prompts** in production, optimizing for the best model you can actually **afford to serve**. That is the v1.0 vision; the releases below get there one dial at a time.

---

## Status

**v0.7 released: the run now knows what the winner costs to serve.** v0.1 proved the autonomous loop, v0.2 made the agent write and run its own code, v0.3 put you in the loop without stopping it, v0.4 made `--metric` optional and added a Researcher and a Critic, v0.5 added LLM prompts as the second problem type, v0.6 added images as the third, and v0.7 adds the price. Give a serving budget and the run recommends the best-scoring model you can afford to serve; on a prompt run it can pick the model and its settings among the providers you allow, then tune the prompt on that pair. Every price is an estimate, and nothing is deployed to check it. On a table one small machine serves every model family at ordinary rates, so a budget seldom changes the pick. In the two paid prompt runs on the final code, on tweets marked ironic or not, tuning the prompt gained 0.0132 f1 on `not ironic` in one, where f1 on `ironic` fell by 0.0394, and nothing in the other. On an image run with gemma4:12b, the local model Quick start sets up, the agent mostly sets the options of `fit()`, iterate's own image trainer (backbone, image size, learning rate, epochs, augmentation); it wrote a network of its own in 8 of the 16 image sessions of v0.7's and v0.7.1's release runs, and two of those won their run. An image run takes from about 20 minutes to 2 hours on a laptop GPU. An eval suite holds a measured ceiling for 12 datasets, so on those a flat result reads as a miss or as an exhausted problem instead of a guess. tweet_irony, the prompt example below, is not one of them.

**Agent-first:** the autonomous loop landed at v0.1, not as a late-stage add-on. Two dials turn release to release: the inputs you must give *shrink* (toward one-sentence input) and the problem types *grow* (tabular, then prompts, then DL/vision).

| Release | Phase | Status |
|---|---|---|
| v0.1 | **The agentic loop**: Proposer + Orchestrator + Terminator + Memory + CLI, first autonomous tabular run | shipped |
| v0.2 | **Sandboxed code-gen + the multi-agent cell-by-cell system** (Supervisor, coding agent, Summarizer) + notebook deliverable + the deterministic guard stack | shipped |
| v0.3 | **Interactive runs**: terminal UI (live transcript + input box), plain-English chat with queued delivery, pause / resume / stop, notebook Q&A, standing rules | shipped |
| v0.4 | **Researcher + Critic specialists**: literature-grounded proposals with real citations, leak review before a score banks; agent picks the metric + starting model; probability metrics | shipped |
| v0.5 | **`PromptTarget`: agentic prompt iteration.** You give a labelled eval set and a one-line task, the agent writes a prompt, reads what it got wrong, and rewrites it. Classification **and** regression, scored on a sealed holdout | shipped |
| v0.6 | **`DLModelTarget`: an image folder or a CSV of image paths runs the same loop a table does.** A plain CNN baseline, then briefed experiments that fine-tune pretrained backbones or write their own torch code, for classes and numbers, scored on a sealed holdout. **A `fit()` winner is saved: `best_model.pt` plus a three-line loader**, and `best.ipynb` really runs again. **You can say what the network should be**: `layers=`, `head=` and `drop_stages=` on `fit()`, from a research finding or typed into a running run. GPU compatible: Apple (MPS) and NVIDIA (CUDA), with CPU as the fallback. Run live with a local 12B. | shipped |
| v0.7 | **Cost-constrained recommendation.** Give a serving budget and the run recommends the best-scoring model you can afford to run: the budget is a hard wall on what it costs to serve the winner, never a weight on the score, and every winner leaves with its price or the reason it has no price. A model you host is priced on your cloud's machines, and an API model per token. On a prompt run the budget picks the model and its call settings too, among the providers you allow and under `--tuning-budget`, and on any run `iterate cost` says what the harness's own calls cost. An image run whose winner is a `fit()` resnet18 or resnet50 on classes also leaves an int8 copy of it when the copy's score holds. More under What v0.7 adds. | shipped 2026-12-22 |
| v0.8 | Infer features/target from the data + a description, the metric too, each proposed with its reason and confirmed at a pause; **an evaluation plan read from your data**: a main metric, guard metrics and the slices to watch, each scored, and the leaderboard built on the whole plan; `--data` takes a Kaggle dataset or competition link | in progress: what this page marks "since v0.8" is on `main`, not on PyPI yet |
| v0.9 | **MCP discovery** of the data/code itself | planned |
| v1.0 | One-sentence input + multi-backend benchmark + read-only dashboard + a written report + Claude running the loop through Anthropic's own library (`--backend anthropic`) + docs + launch (absorbs the v0.10 milestone) | planned |

After v1.0 no new agent features are planned. The work turns to the product: a real app with a UI, a polished CLI, agent quality improved through the evals, and scale, planned in detail once v1.0 ships.

---

## What it does

You give it a prepared CSV and the target column; a metric is optional (leave it out and the run picks one from your data and says why: [how every try is judged](#how-every-try-is-judged)). `--data` takes a CSV or a folder on this machine or, since v0.8, [the address of a dataset or a competition on Kaggle](#a-kaggle-link-in-the-place-of-a-file). Any other link is refused, so download that data first and pass the file. The agent does the rest: builds its own baseline, then runs one briefed experiment per iteration, cell by cell, against a sealed holdout it gets without the answers. The split is yours if you want it to be: pass `--train` and `--holdout` instead of `--data` and the holdout is sealed exactly as you gave it, its rows shuffled once so their order cannot carry a label. Since v0.6 the data can be images too: a folder laid out however it came, a CSV of image paths, or your own `--train` and `--holdout` pair goes through the same loop, from a plain CNN baseline to fine-tuned pretrained backbones and the agent's own torch code ([What v0.6 adds](#what-v06-adds-images-same-loop)).

What a live run looks like, in a few of the lines a run on the churn example printed on 2026-12-27, on the v0.8 code (three iterations, 36 minutes, a local gemma4:12b on an Apple M5). The tries' roc_auc, average_precision, log_loss and brier were added a day later, by playing the same cells again. The screen it starts with, before that yes, is under [How every try is judged](#how-every-try-is-judged).

```
yes to start, no to stop, or type a change (--yes skips this): yes
...
[10:17:02] INFO     coder[iter-01]: cell 12 ok (0.4s, 3/300s budget)
[10:17:30] INFO     coder[iter-01]: cell 13 error: NameError: name 'Xh_raw' is not defined (1.1s, 4/300s budget)
...
[10:18:15] INFO     coder[iter-01]: cell 15 ok (0.1s, 5/300s budget)
[10:18:56] INFO     agent loop: iteration 1 'Baseline Model' -> f1 of 1 = 0.5651
...
[10:23:10] INFO     agent loop: iteration 2 'Balanced Class Weights' -> f1 of 1 = 0.5965
           INFO     evals: Better than the base: 47 more of the 374 with Churn = 1.
           INFO     evals: Worse than the base: 78 fewer of the 1,035 with Churn = 0. 70 of them are in group 4 (customers with Month-to-month contracts).
[10:23:11] INFO     evals: Not fine with you? Type: group 4 must not get worse
...
[10:46:29] INFO     agent loop: iteration 3 submission duplicates an earlier experiment
...
[10:47:21] INFO     agent loop: iteration 3 'Feature Selection - High Signal' -> f1 of 1 = 0.5965
...
Run summary, 1,409 holdout rows. main: f1 of 1 (Churn = 1), higher is better

                                         main           important  measured
                                           f1              recall        f1  precision
iter  what was tried                     of 1  vs base       of 1      of 0       of 1  accuracy  roc_auc
─────────────────────────────────────────────────────────────────────────────────────────────────────────
base  baseline                         0.5676              0.5107    0.8643     0.6388    0.7935   0.8346
   1  Baseline Model                   0.5651  -0.0025     0.5107    0.8627     0.6325    0.7913   0.8303
   2  Balanced Class Weights  ← best   0.5965  +0.0289     0.6364    0.8406     0.5613    0.7715   0.8266
   3  Feature Selection - High Signal  0.5965  +0.0289     0.6364    0.8406     0.5613    0.7715   0.8266

        average
      precision                    precision  recall
iter       of 1  log_loss   brier       of 0    of 0
────────────────────────────────────────────────────
base     0.6449    0.4352  0.1408     0.8351  0.8957
   1     0.6348    0.4441  0.1426     0.8347  0.8928
   2     0.6332    0.4906  0.1621     0.8619  0.8203
   3     0.6332    0.4906  0.1621     0.8619  0.8203

rows each try got right                          rows   base   try 1   try 2, best   try 3   vs base
────────────────────────────────────────────────────────────────────────────────────────────────────
Churn = 1  (bar)                                  374    191     191           238     238       +47
  1  customers with tenure over 10                171     52      50            78      78       +26
  2  OnlineSecurity is No internet service or      86     17      14            20      20        +3
     Yes
  3  customers with DSL internet service           97     33      35            45      45       +12
     (InternetService is DSL)
Churn = 0                                       1,035    927     924           849     849       -78
  4  customers with Month-to-month contracts      444    338     335           268     268       -70
     (Contract is Month-to-month)

Better: 47 more of the 374 with Churn = 1.
Worse: 78 fewer of the 1,035 with Churn = 0. 70 of them are in group 4.
Not fine with you? At your next run, type: Churn = 0 where Contract is Month-to-month must not get worse
...
operating: no API fees on ollama gemma4:12b, 85 harness calls, 625k tokens in and 11k out, 35 min in calls; by role and experiment: iterate cost a41547aa
best: Balanced Class Weights (f1 of 1 = 0.5965, +0.0289 vs baseline)
serving: about $6.13 a month at 1,000 requests an hour on aws t4g.micro, prices: aws refreshed 2026-12-27 (us-east-1), gcp shipped 2026-12-22 (us-central1)
  basis: boosting pipeline (HistGradientBoostingClassifier) on 19 features
```

The two tables are the whole run: the winner finds 47 more of the 374 customers who leave and gets 78 more of the loyal ones wrong, 70 of them on a monthly contract, which the f1 alone would not say. The agent took a missed leaver for the worse mistake and said so before the start, so this try wins. The last line under the tables says what to type if it should not.

### A Kaggle link in the place of a file

Since v0.8 the address of a dataset or a competition on Kaggle can stand where your file does. A public dataset needs no account and no key:

```bash
iterate run "which customers will leave" https://www.kaggle.com/datasets/blastchar/telco-customer-churn
iterate run --data https://www.kaggle.com/datasets/blastchar/telco-customer-churn --target Churn
```

```
telco-customer-churn, version 1: 0.2 MB to download, 1.0 MB on disk, kept in ~/.cache/iterate/kaggle
using WA_Fn-UseC_-Telco-Customer-Churn.csv, the only CSV in it: 7,043 rows, 21 columns
```

From there the run goes on as with a file of your own. It asks Kaggle for the names of the files first, so a wrong name, a full disk or a dataset without a table or photos stops it before the download. What a .zip in it holds is seen after the download. Of a dataset with more than 2,000 files the run sees the first 2,000 names. If they are no table and too few photos, it says so, downloads everything and looks again. The line that begins with `using` says which table it took, what it left out and why:

| what is in the dataset | what the run takes |
|---|---|
| one table | that one |
| a train and a test file with the same columns | both: it learns from the first and scores on the second. A test file that repeats rows of the train file (more than 1 in 10 of its first 1,000) is left out, for a score on them says nothing |
| a train file, and a test file that lacks a column | the train file, split here as usual. The column that the test file lacks is the one it proposes to predict |
| several tables | the only one that has your `--target` column, else the one you pick from a list with their rows and columns. A script stops and prints the command for each |
| photos | the photos and their labels, [see below](#photos-behind-a-link). To run on a table beside them instead, name it in the address |

It joins no tables yet, and asks where the answers seem to lie in a file of their own. To name the table yourself, open it on Kaggle and copy the address: it then ends in `?select=` and the name of the file. The whole dataset is downloaded all the same. Put such an address in quotes, because zsh, the shell of a Mac, reads a `?` in its own way. A `.txt` file is taken only where the address names it.

The data stays in `~/.cache/iterate/kaggle` until you delete it. A stopped download goes on where it stopped. The next run downloads nothing and keeps the version it had, so its scores can be compared, and a line says when Kaggle has a newer one. The agents are not told where the data came from. `best.ipynb`, the notebooks of the tries and the run's memory in `.iterate/memory.db` name the link with its version.

**A competition** needs two things from you: that you join it on Kaggle and accept its rules, once for each competition, and a key, once for all of them. The run says where, and asks for the key:

```bash
iterate run "who survived" https://www.kaggle.com/competitions/titanic
```

```
titanic is a competition. Kaggle gives its files only to people who joined it, with a key.
  1. Join it and accept its rules: https://www.kaggle.com/competitions/titanic/rules
  2. Make a key, "Generate New Token": https://www.kaggle.com/settings/api
Paste the key (it stays hidden, and is saved once Kaggle takes it), or Enter to stop:
Kaggle took the key. It is saved in ~/.config/iterate/config.toml
titanic: 35 KB to download, 94 KB on disk, kept in ~/.cache/iterate/kaggle
using train.csv: 891 rows, 12 columns. test.csv has no column Survived and gender_submission.csv has no true answers, so they are left out
```

The file with the key can be read by you alone. A key that you have already is found: `KAGGLE_API_TOKEN` in the environment or the project's `.env`, an older `KAGGLE_USERNAME` with `KAGGLE_KEY`, and `access_token` or `kaggle.json` in `~/.kaggle`, where Kaggle's own tools keep one. If the run finds several, it uses the first one that Kaggle accepts. A script cannot be asked: without a key it stops and says how to get one. The same key opens a private dataset of yours. For that one the run does not ask: set the key as `KAGGLE_API_TOKEN`.

The key goes to www.kaggle.com and nowhere else, and no agent is given it. On Linux and WSL2 the code that an agent writes could still read the file it is saved in, as with every saved key.

The screen before the first try also says how Kaggle judges the competition:

```
kaggle      Kaggle's score for this competition is called Categorization Accuracy. To judge the tries by it, type: main is accuracy.
            A score here is on rows that this run holds back, not your score on Kaggle.
```

A run makes no submission file. It says where the files lie, `test.csv` among them. Kaggle does not number the versions of a competition's data, so the run cannot tell you when it has changed. To download it again, delete its folder in `~/.cache/iterate/kaggle/competitions`.

#### Photos behind a link

```bash
iterate run https://www.kaggle.com/datasets/muratkokludataset/pistachio-image-dataset
```

```
pistachio-image-dataset, version 1: 27.9 MB to download, 35.9 MB on disk, kept in ~/.cache/iterate/kaggle
left out of pistachio-image-dataset: 2 .arff, 2 .xls, 2 .xlsx. iterate reads .csv, .tsv and photos
2,148 photos
```

and a few lines further down, above the question:

```
labels: the folder names (2 classes)
classes: Kirmizi_Pistachio (1,232), Siirt_Pistachio (916)
```

The run finds the labels itself, in the names of the folders or in a table beside the photos, so a photo run needs no sentence. What it does not use is named with the reason: test photos without labels, a second copy of the photos, a form for answers, and masks that lie beside their photos, as `1_mask.png` beside `1.png`. A long list ends with how many more there are.

If there is a train folder and a test folder, and the names of their folders or one table label both, the run learns from the first and scores on the second. Of several test folders it uses one. If each side has a table of its own, it takes the one of the train photos and holds back a part of them.

Look at the classes before you say yes. Folders with parts of a dataset, or with the photos of one patient each, look like classes too, so the run asks each time, and a script needs `--yes`. If the labels are wrong, tell the run where the right ones are: `--labels` takes the path of a table, `--key` its column with the names of the photos, and `--target` the column to learn. With these three it asks only if a check finds something worth a look. A label that stands only in the name of the photo is not read.

A refusal says where the dataset lies on your disk. Make a folder for each class there, or add a CSV with the name and the label of each photo, and type the same command again. If the refusal names a table that has nothing to do with the labels, delete that table there.

The first run needs free room for about four times the photos and 1 GB: for the download, the photos in the cache and two copies of its own. To free the room in the cache, delete the two folders of the dataset, for example `~/.cache/iterate/kaggle/datasets/muratkokludataset/v1/pistachio-image-dataset` and the one of the same name in `v1/photos.1`. What a run trained on stays in `~/.cache/iterate/images`. To run on a table that lies beside photos, put `?select=` and its name behind the address.

Not yet: Excel and JSON. Such a link stops with a line that says what to do instead.

### What it predicts and what it leaves out

Since v0.8 `--target` is optional. Say what you want to know, or nothing at all, and name your file:

```bash
iterate run "which customers are about to leave us" --data churn.csv
iterate run "which customers are about to leave us" churn.csv
iterate run churn.csv
```

The run picks the column to predict. It is sure of one that your line asks for by its whole name (`predict churn`), of one with the name of an answer (`target`, `label`, `class`, `y`, `outcome`) where your line names no other, and of the only one that could be it. Where the test file of a Kaggle dataset lacks a column, it proposes that one. Anywhere else the Eval Builder picks, from your line and from the names and the kinds of the columns, never a value in them. It can be wrong, so you are asked at once, before anything slow:

```
I would predict Churn: it directly identifies which customers are planning to leave.
Enter for yes, no to stop, or type another column:
```

A line about the other columns, such as `leave out gender`, is no yes to that: the run takes it over and asks again. Your first line only helps to pick the column to predict. It leaves no column out and splits by none, for `predict churn for customers without a partner` is about people and no wish about the column `Partner`. A column it says to keep is not proposed to be left out. Where it says to leave one out, as `predict churn, ignore gender` does, the question before the first try says that nothing was done with that, and what to type: `leave out gender`.

The question before the first try then has both on top, on tables, prompt runs and lists of photos. A folder of photos has no columns, so it has neither.

```
predicts    Churn (No or Yes), because it directly identifies which customers are planning to leave.
            Another one? Type: predict MonthlyCharges
columns     19 of the other 20 are used. Left out: customerID, because every row has its own.
            Wrong? Type: keep customerID
```

It proposes to leave out ids, columns with one value on every row, empty ones and names of files, on a Kaggle dataset what its test file does not have, and in a list of photos what stands beside the photos: keep one of those, and the run learns from the table and looks at no photo. A column that is left out reaches nobody: not the baseline, any agent, a paper search, the notebook or a paid model.

**Columns that give the answer away** are looked for once the rows are split, on the training rows alone and before any eval is written: the answer in other words or on another scale, a column with a few values that each go with one label, one that is filled nearly only for one label, and columns that together leave the first model right about everything. On such a column a run scores high and is worth nothing. The raw hate speech file in `examples/` holds the votes that its label was made from. With them the first model scores 1.0000, without them 0.29:

```
columns     2 of the other 6 are used. Left out: Unnamed: 0, because it only numbers the rows;
            neither, hate_speech and offensive_language, because together they give class away.
            Wrong? Type: keep neither
```

It can miss one, and it can name an honest column that decides nearly everything, so read what it names. A column that is only strong by itself gets a line and no proposal. A photo run learns from the photos alone, so nothing is looked for there.

The same place tells what else code noticed, in one line each. None of it changes anything:

- **Numbers stored as text**, such as `8GB`, or `TotalCharges` with blank cells. The file stays as it is, and the agents are told which columns, in which unit, how they are written, and how many cells are blank or no number. A small model can still trip over such a column: clean it first where you can.
- **Rows that share a patient or a customer**, by a column such as `patient_id` whose values repeat. On a table you see what that does to a score: "The first model gets f1_macro 0.66 on one it has seen other rows of, and 0.53 on a new one." If you will ask about new ones, the second is the one to go by, and one typed line [holds whole patients back](#whole-patients-held-back). With fewer than 10 of them the line comes without the scores. On a split of your own it counts the holdout rows that share theirs with a training row.
- **Rows in the order of time.** A holdout drawn from all of them makes a score too good for what comes next.

| you type | what it does |
|---|---|
| `predict tenure` | another column to predict |
| `leave out gender`, `do not use gender` | one column less |
| `keep customerID` | that column stays in |
| `as numbers`, `as labels` | how to read a column of whole numbers, such as a rating from 1 to 6 |
| `split by patient_id`, `split by patient` | whole patients are held back |
| `split by rows` | single rows again |
| `undo` | the question before |

The run then starts over as if you had typed `--target`, `--drop`, `--labels-as` or `--split-by`. What cannot be, such as a column with empty cells to predict, is said right there and nothing is lost. Where only columns change, the evals stay with all you typed, unless a group or a bar stands on a column that goes. What the Eval Builder saw of such a column is forgotten. For another column to predict, or another split, the evals are made anew, without what you typed about them.

**Nothing about your columns changes without a yes or a flag.** With `--target` the question still shows what the run would leave out, and your yes takes that along. `--drop customerID` leaves out that column and proposes no other, and `--drop none` keeps them all. With `--yes`, or no terminal to ask at, no column is left out by itself, and a line names the flag that does it, such as `--drop customerID`. A column that gives the answer away stays in there too: one line names it, with the reason and the flag, and the run goes on. With `--drop` typed at a terminal you get that line as well, and after `--drop none` nothing is looked for. One more line names a column that your own line says to leave out or to split by. Such a run starts only where `--target` or your line names the column in full. Otherwise it stops in seconds with exit code 2, asks no model, and prints the commands to copy:

```
No --target was given, so no run was started. Type the one you mean:
  iterate run --data churn.csv --target Churn
  iterate run --data churn.csv --target MonthlyCharges
```

It prints up to four, each for a column that can be predicted.

The next run on the same file, with the same columns, starts from the column, the left-out ones and the split you said yes to, and does not bring up again what you kept. A script without `--drop` changes nothing of that, and after one with `--drop` your next question starts from the columns that it left out. A column that gives the answer away and that no question has shown you yet is proposed all the same, for each run looks again. With a new line it asks, and offers the last column as another one. A split of your own needs the same columns in both files, and `--drop` leaves one out of either. Leaving out a column makes the evals and, on a prompt run, the answers kept from earlier runs with it start anew. A file split by semicolons or tabs opens too. An Excel file has to be saved as CSV first.

### Whole patients held back

Ten visits of one patient land on both sides of a split by single rows, so a score says how well the model knows the patients it has seen. Whether it will be asked about the same ones again is not in the file. Only you know, so the run tells you both scores and asks. On made-up visits, five for each of 120 patients:

```
columns     All 3 others are used.
            patient_id repeats: 600 rows are about 120 of them. The first model gets f1_macro 0.79 on one it
            has seen other rows of, and 0.58 on a new one.
            Will you ask about new ones? Type: split by patient_id
```

Type it, and the run starts over with whole patients held back: about a fifth of the rows, and no patient on both sides.

```
columns     2 of the other 3 are used. Left out: patient_id, because the rows are split by it.
            The rows are split by patient_id: 24 of its 120 are held back whole, and no training row is about
            them. The first model gets f1_macro 0.52 on a new one, and 0.70 on one it has seen other rows of.
            Will you ask about the same ones again? Type: split by rows
```

These go by patients then: the holdout, the rows the Coder compares its models on, the first model's look at the training rows, the weak groups, and the bars, where ten lost visits of one patient are one loss and not ten. The column itself tells nothing about a new patient, so from there on no model sees it, and no value of it reaches an agent, the notebook or the screen. The notebook and `best.json` say how the rows were split.

**It makes the score honest, not the model better.** On 24 made-up tables of 300 patients the holdout gave a roc_auc of 0.76 by single rows, and the same model got 0.60 on 4,000 new patients. By whole patients the two were 0.59 and 0.60. The model itself was as good either way (f1_macro 0.56 on the new patients). If the same patients come back, as customers do every month, stay with single rows. With few patients one score still moves a lot with who is held back. A row without a patient_id stands alone, and nobody can say whose it is: the screen counts such rows.

The first time, nothing is held back whole without that line or the flag, `--split-by patient_id`. The next run at a terminal starts from the split you last typed or gave with the flag, says so above the question and waits for your yes. With `--yes` or in a script only the flag does it: such a run splits by single rows as before, and its line names the flag, also where your last run was split by whole ones. `--split-by rows` goes back to single rows. The run offers the line for a column whose name says whose a row is, and you can type any other column whose values repeat, such as `split by ward`. The owner can also stand inside an id: `hig_168` is a picture of the storm `hig`, and the line is then `split by the start of Image ID`.

The rows are split by one column at a time. Where one lies inside the other, as persons in households, take the bigger one: whole households hold whole persons. Where patients see several doctors, take the one that will be new to the model; `split by patient_id and doctor_id` says so and offers each. Type it before the yes: a line such as `split by patient_id` while a run goes is answered and changes nothing, for the tries so far were scored on other rows.

Refused right there, with nothing lost: a column that is not in the file, one with fewer than 10 values that repeat, and a split that would leave one side without a label. It works on a table in one CSV, with `--spec` too. A prompt run, a photo run and a split of your own (`--train` and `--holdout`) refuse it and say why.

### How every try is judged

One score can hide a loss. On churn a model can raise its f1 and find fewer of the customers who leave, or find more of them by calling loyal customers leavers. Which of the two costs you more is not in the file. So since v0.8 a run starts with an agent for this one question, the **Eval Builder**, on the model you chose for the run. On a table code reads the training rows first and asks its own base model about each of them. The agent then works out what your labels stand for, opens columns, tests ideas of its own, in Python too, and decides how every try will be judged: which mistake is worse for you, and which kinds of rows to watch. It writes this once, says why, and waits for you. On churn, with nothing typed but the column:

```
asking the Eval Builder (gemma4:12b) how every try should be judged. This can take 3 minutes.
  read what Churn = 1 and 0 may stand for
  ran Python
  ran Python
  ran Python
  weighed the two mistakes
  picked 4 groups
  named 3 of 4

How every try will be judged      by the Eval Builder (gemma4:12b) in 80 s, 10 calls, no API fees

your data   27 of 100 rows have Churn = 1. Contract, tenure and OnlineSecurity tell the most about
            it.
            8 cells of TotalCharges are empty, and 15 rows repeat an earlier one.
            I read Churn = 1 as: customers who left the service; 0 as: customers who stayed with the
            service.
            Wrong? Type: 1 means ...
main        f1 of Churn = 1
            I assume you use this to identify unhappy customers to offer them special deals or
            discounts to stay.
            The worse mistake is then to say 0 where Churn = 1: losing a paying customer is more
            expensive than sending an unnecessary coupon.
            Something else? Type: the other mistake is worse   or: I use it to ...
important   Code put a bar on Churn = 1, because a better f1 can hide a loss there. A try that finds
            clearly fewer than the base is thrown out.
measured    accuracy, and f1, precision and recall of every label. They decide nothing.
            roc_auc, average_precision, log_loss and brier too, where a try's model gives them.
groups      The base gets these wrong more often than the rest. They decide nothing until you give
            one a bar.
            of 100 with Churn = 1 it gets wrong
              1  customers with tenure over 10                                     66 (elsewhere 30)
              2  OnlineSecurity is No internet service or Yes                      82 (elsewhere 38)
              3  customers with DSL internet service (InternetService is DSL)      70 (elsewhere 40)
            of 100 with Churn = 0 it gets wrong
              4  customers with Month-to-month contracts (Contract is              24 (elsewhere 1)
                 Month-to-month)

yes to start, no to stop, or type a change (--yes skips this): yes
```

`your data` counts only the rows that train, not your whole file.

- **main** picks the winner. The agent says what you probably use the answer for and which mistake is then worse, and code makes the score from it: the f1 of the rarer label where a miss is worse, its precision where a false alarm is, and `f1_macro` where neither is, or where a try could win that score too easily: one answer for every row does about as well as the base, or the base says the label too seldom. That needs a column with exactly two labels, each on 30 holdout rows or more. On other columns code picks: `f1_macro`, or the f1 of a rare label where only two of the labels have 30 holdout rows, and `mae` on a number. With `--metric` it is the one you named.
- **important** can throw a try out. Code puts a bar on the rare label and on one whose precision is the main score. Where it puts none, as on a number, the screen says why. Any other bar is a line you type. A try is held against the base on the same holdout rows, and it is out when it finds fewer by more than twice what luck usually gives, however good its main score is. One exception: where a false alarm is the worse mistake, and the precision of a label is the main score, a try that finds fewer of it stays in if it saves at least as many false alarms. The same holds where that precision would be won too easily and `f1_macro` decides in its place. A bar you type there, `Churn = 1 must not get worse`, has no exception. If no try is left, the base stays the best. If one that beat it was thrown out, the last lines name the highest of them, its saved notebook, and what to type to let one like it win.
- **groups** are the kinds of rows the base gets wrong much more often than the rest. Code finds them one column at a time for each label. The agent picks up to four, its own ideas among them, which code measures first, and names them. Where its picks leave out too many of the mistakes, code puts its own back. The rule stands beside a name that does not say all of it. They keep their numbers to the end, where a table shows how many rows of each group every try got right.

The agent can't know your business, so it says what it assumes and you put it right. Type a change in your own words, or one of these lines:

| you type | what it does |
|---|---|
| `I use it to visit everyone it marks, and a visit costs us a day` | with two labels: the agent weighs the two mistakes again, by what you said |
| `the other mistake is worse`, `both are as bad` | with two labels: the main score that goes with it |
| `1 means they cancelled` | what a label stands for; with two labels the agent then weighs the mistakes again, unless you named the main score. With more labels on a prompt or a photo run it says again which one must not be missed |
| `group 4 must not get worse`, `Churn = 0 must not get worse` | a bar there too |
| `find at least 70% of Churn = 1`, `find at least 1 in 10 of group 1` | a bar with your own number, in place of the one that is there. If the base misses it, a try that reaches it wins, even with a lower main score; if the base finds more than that, a try may find fewer than the base |
| `watch tenure < 12 and Contract == "One year"`, `only watch ...` | one more group for each label with 30 such holdout rows, or only these; with more than four such labels, name the one you mean |
| `main is f1_macro`, `main is f1 of 1` | another main score |
| `drop group 3`, `drop the bar on Churn = 1`, `drop all bars` | takes it off |
| `undo`, `start over` | the screen before, also over a [change of the columns](#what-it-predicts-and-what-it-leaves-out), or the agent's first one of this run; where it wrote none, it is asked |
| `help`, `no` | the lines code reads, no run |

Code reads these lines itself. With two labels the agent then weighs the mistakes again after `I use it to ...`, after words of your own such as `a needless visit hurts us more`, and after `1 means ...` unless you named the main score. Any other words the model turns into such lines, in one call, or in two where it is not plain what they are about. The screen then says how it read you, `I read that as: group 4 must not get worse.   (undo takes it back)`, and then comes again whole. Only `yes`, `y` or `start` starts the run.

**On prompts and photos.** There no model has answered a row yet when the run asks you, so the Eval Builder goes by names: on a prompt run by the words of `--task` and the labels, on a photo run by the name of the folder and its classes. No group is named yet; a prompt run looks for its own before its first try (below).

- With two labels it weighs the two mistakes as on a table. The f1 or the precision of one label is the main score only where under a third of the rows have that label, else `f1_macro` is. The label that the worse mistake loses gets a bar.
- With three to 40 labels it says which one must not be missed, because a person could be hurt, and that one gets the bar. Where it names none, a rare label gets it, unless that is one for the rest, such as `other`. The main score is then `f1_macro`.
- On a prompt run the label your task names has a bar, rare or not, where 30 holdout rows or more have it: `decide whether this tweet is ironic` names `ironic`, and so does `answer ironic or not ironic`, for of a label and its own "not" the plain one counts. `detect irony` names none. A label that is an everyday word can stand in a task by chance, as `support` does in `which team handles this support request`. The screen says that the bar is there because your task names it, and `drop the bar on label = support` takes it off.
- Where a false alarm of a label is the worse mistake, a try that finds clearly fewer of it stays in if it saves at least as many false alarms.
- On photos a bar is a safety net, for it is held against the small network the run starts with, which nearly every try beats. A number asks for more, such as `find at least 9 in 10 of label = melanoma`.
- On photos nobody knows yet which classes are hard when the run asks you. After the first try it says what that try's network gets wrong, counted on the training photos held back from it: up to three classes clearly under the others and up to three pairs it mixes up, such as `label = Black-grass, 7 of 42 called Loose Silky-bent`, or that no class stands out. The table at the end counts them on the holdout for every try. The agents are not told.

**What the starting prompt gets wrong.** A prompt run looks at that between its baseline and its first try, and asks you nothing. The starting prompt answers the training records that every try ranks and checks its prompts on, 200 of them on most training sets of up to 1,000 rows. The screen then shows how many of each label it gets right, the two labels it mixes up most, and up to three kinds of text it gets wrong more often than other records with the same label, such as `short texts, under 52 characters: 16 of 27 wrong, the others 20 of 74`. Code finds them, with no model, by how long a text is and by what stands in any other column. They are groups like a table's from there on: numbered, counted for every try in the table at the end, and `group 1 must not get worse`, typed while the run goes, puts a bar on one. Each run looks for its own again. A rating (mae, rmse) gets one line on how far off the prompt is, and no groups.

The tries use these answers again, so little is paid for on top: of 34 recorded runs on tweet_irony 26 had asked for all 200 anyway and 8 for the first 100. A line with the calls and the price stands before them, and they count under `--tuning-budget`. Where that cannot carry them all beside the first try, the first half is asked alone, or none, and a line says so. If the provider fails, the run goes on without this screen.

**While the run goes** (not with `--spec`) you can still change the bars and add groups to watch, by the same lines or in your own words. A change that a model read waits for your yes. Then every finished try is judged again from its kept answers, with no new training, so the best can change. The main score stays until the next run.

**What it keeps.** After a yes the evals stay with the run, with the agent's notes: what your labels mean, what the answer is for, which groups it tested, and why it chose. The next run on the same training rows, with the same `--task`, `--metric` and `--average` or none again, starts from them and from your changes, free and with any model. Where code's own evals stood, it asks the agent again. `start over` or `--fresh` asks it anew. What it ran in its own Python, if anything, is `eval_builder.ipynb` in the run's folder (not with `--notebooks none`).

**When it can't.** If the agent fails, takes over three minutes, or there is no model to ask, code's own evals stand and a line says so: it can cost a run nothing but that time and the calls it made. With `--yes`, or no terminal to ask at, the screen is shown and the run starts on the agent's guess with nobody asked, so a script that needs one fixed score names it with `--metric`. Only what you typed before the yes of an earlier run of the same command goes over it, such as `main is ...` or `I use it to ...`, and `--fresh` leaves that out.

**What it sees and costs.** Where it has to pick the column to predict, it reads your line and the names and the kinds of the columns first. Before your yes the model you chose reads the names of your columns, rounded ranges of the numbers, and the texts and labels that at least 10 training rows and 1 in 100 of them share. With them go counts and shares of your training rows, such as `27 of 100 rows have Churn = 1` and how often the base is wrong on month-to-month customers. A rarer label is named only where it has the 30 holdout rows to be judged, as `fraud` would. It also reads the edges of the weak groups as they are, so `salary over 86,221` can be one person's salary, and what you typed about your data, in an earlier run on the same rows too. If its Python prints rows, it reads those. On a prompt run it reads the words of `--task` as well. On a photo run it reads the name of the folder, how many photos train, the names of the classes and their shares, never a photo or a path. No word and no count of the holdout goes out, only whether a label or a group has enough rows there to be judged, which scores can be worked out on them, and whether a label the model names itself is there. These calls are made before your yes, so a `no` costs them too: nothing on a model on your own machine, under half a cent on gpt-6-luna or claude-haiku-5-5, a few cents on claude-sonnet-5-6. A line after the `no` says how many calls there were and what they cost. After a yes `iterate cost` has a row for them.

**What the others get of it.** On every run the Supervisor and the coder are told what throws a try out. The coder also reads one line on each earlier try, ten at most: its scores, how it ended and what it measured, on a prompt run what its prompt added, on a photo run what it trained. What the papers brought stays in front of the Supervisor of a table run and of a prompt run. On a table each idea says whether a try used it, and the list goes once all are used. On a prompt run the Supervisor has to see that from the tries: a session often adds a definition or an example that nobody ordered, and code can't tell from the words which idea that was. On a prompt and a photo run the Supervisor also reads what you said a label means and what you use the answers for, and on a prompt run such a line, typed while it goes, goes on to both. The rest is for tables alone, since elsewhere no model has answered your rows when the run begins. There the Supervisor also reads how a try is judged, the worse mistake and the groups the base fails on, by their rules and with the numbers of the training rows. Before a search it writes the Researcher one question from that, which you see: `the Supervisor asks the Researcher: ...`. What you typed in your own words is left out there, for a search can go by it. Of all this the coder hears only what a brief says. The Supervisor, the Researcher and the coder all read which columns tell the most about the answer, columns of words too. After two tries in a row that brought nothing, or when the Supervisor asks, the Eval Builder looks at the training rows again: twice a run at most, up to 3 minutes and 12 calls each.

**How often it is right.** On 24 made-up tables, its guess made twice on each, and on 132 typed sentences, written after the first prompts (`python -m evals.builder MODEL`, 2026-12-27). How typed words are sorted and read was rebuilt after a first round on these very sentences: gpt-6-luna then read 7 of the 18 in the last row but one. So yours may come out a little worse:

| how often it is right | qwen3:14b, free, the default | gemma4:12b, free | gpt-6-luna, paid | claude-haiku-5-5, paid |
|---|---|---|---|---|
| its guess, where a miss costs more | 14 of 18 | 17 of 18 | 17 of 18 | 18 of 18 |
| its guess, where a false alarm costs more | 12 of 18 | 11 of 18 | 18 of 18 | 17 of 18 |
| its guess, where neither costs more | 2 of 12 | 1 of 12 | 2 of 12 | 1 of 12 |
| after your `I use it to ...`, where a miss costs more | 15 of 24 | 17 of 24 | 24 of 24 | 21 of 24 |
| after your `I use it to ...`, where a false alarm costs more | 16 of 24 | 15 of 24 | 22 of 24 | 21 of 24 |
| what the two labels stand for, both right | 9 of 18 | 16 of 18 | 18 of 18 | 18 of 18 |
| a change you type in your own words, read right | 27 of 48 | 33 of 48 | 45 of 48 | 43 of 48 |
| of those, misread (the rest changed nothing) | 8 | 14 | 3 | 3 |
| a remark, a question or a wish that can't be met, nothing changed | 18 of 18 | 17 of 18 | 18 of 18 | 18 of 18 |
| your own words on the worse mistake or on a label, read right | 13 of 18 | 16 of 18 | 18 of 18 | 18 of 18 |
| seconds for a first screen, the free ones on an Apple M5 | 52 to 106 | 72 to 132 | 14 to 33 | 16 to 28 |

On 78 newer sentences, by writers who had seen none of this and read after the last change, claude-haiku-5-5 got 77 right, gpt-6-luna 73, gemma4:12b 65 and qwen3:14b 57.

So on a free model read the lines under `main` before you say yes. If they name the wrong mistake, `the other mistake is worse` turns it round with no model. If the agent took no side, they give you the two lines to type.

Each iteration is a real R&D session, not a script dump:

1. The **Supervisor** compresses everything tried so far into a two-line brief: the banked best (exact config, threshold, components), and exactly ONE new move to try. The coding agent also gets a line on each earlier try.
2. The **coding agent** rebuilds the carried best, applies the brief's one change, measures it like-for-like on a validation split, and submits only what it can defend. On a table it is handed the best's code without the models that lost on the way to it, and what the cell with the best's validation score printed. Errors are debugged from real tracebacks, cell by cell.
3. The **Summarizer** digests the session (what helped, what hurt, the takeaway), so iteration 7 knows what iteration 3 learned.
4. The harness scores the submission on the sealed holdout, holds it to the bars of the run (since v0.8), and saves the notebook immediately. Ctrl-C keeps everything already earned.

**What the guards do.** Every fact in a brief is machine-derived from the actual banked code, never LLM recall. A stack of deterministic guards catches the failure modes weak models actually produce: briefs that re-commission already-banked work, submissions byte-identical to earlier ones, briefed changes that never reached a line of code, sessions that die without submitting (a floor submission banks automatically). Each guard exists because a live forensic run demonstrated the failure it prevents; the stack was checked across 21 instrumented runs on a local 12B model, up to 2026-07-07; the 20th, on churn, reached f1 0.6333 with no failed experiment.

**Deliverables.** The winner is exported as `best.ipynb`: a runnable, annotated notebook of the actual winning session (hypothesis, staged cells with their real outputs, dead ends labeled, findings). Open it from the run folder and Run All really runs: the three files the session read are written beside it, and a cell that errored in the session is tagged so Jupyter carries on past it. `--notebooks all` keeps one notebook per iteration: the full research journey, kept for reading rather than for running. An image run whose winner is a `fit()` network also saves it as `best_model.pt`, the one that was scored, and three lines load it in your app (see "Use the model" below). Every experiment also persists in `.iterate/memory.db`, so a later run can learn from what this one tried, never weighing its scores against its own.

---

## What v0.3 adds: you, in the loop

On a terminal, `iterate run` opens an interactive session view: the run streams as a live transcript (each executed cell as a syntax-highlighted block with its status, seconds, and budget; briefs and scores as styled rows) above an input box that is always yours. Type anything, anytime, in plain English:

- **Questions** ("did we complete an iteration?", "why did iteration 3 fail?") get answered by the Supervisor from the run's actual recorded notebooks, not from model recall.
- **Instructions** ("try a smaller learning rate") reach the RUNNING session at its next cell, and the next brief sees them too. "next run, try catboost" waits for the next experiment.
- **Standing rules** ("from now on, never use lightgbm") are carried into every later brief and coding session, capped and lean.
- **A change of how tries are judged** ("month to month customers must not get worse"), since v0.8, has every finished try judged again. One that a model had to read waits for your yes first: [how every try is judged](#how-every-try-is-judged).
- **`pause` / `resume`** park and continue the run at the next cell boundary, kernel kept alive (e2b leases included) and every clock suspended. **`/stop`** (or a double Ctrl-C) quits immediately and still prints the run summary of everything finished so far; a single Ctrl-C winds down gracefully first (the in-flight attempt banks its floor). Type **`/`** for the command palette: arrow keys move, Enter completes into the input box, a second Enter sends.

Messages queue while a cell or an LLM call is in flight; you get an instant ack saying when they will land. The message routing is decided by the Supervisor but EXECUTED by the harness, and the guard stack outranks chat: a steer can shape a brief, it can never re-commission banked work, unseal the holdout, or bypass a gate. `--plain` keeps the classic scrolling output (chat still works, line by line); piped, scripted, CI, and backgrounded runs get no interactive view.

---

## What v0.5 adds: prompts, same loop

New in v0.7: the balanced sample, the whole holdout as the judge, and every paragraph from "The settings of the call, and the probe" to "The tuning spend is counted".

A prompt eval set is a CSV like any other: input columns plus one column holding the right answer. Pass `--task` and the run switches to prompt iteration. Nothing about the loop changes. The Supervisor still briefs one change per experiment, the coding agent still measures like for like, the Critic still reviews, the Summarizer still hands on what was learned. What changes is what a cell does: one model call per record instead of one fit.

- **The harness owns the model call.** Inside a session the agent writes the prompt and calls `ask(prompt, rows)`; it cannot change the model, the temperature or the endpoint, so two prompts in one session differ by the prompt and nothing else. Only the harness can move a run to another model or setting, by a switch, and a switch is an experiment of its own. The allowed answers are a tool schema built from the label set, up to 50 labels, and a reply that names none of them is scored as wrong; past 50 labels the starting prompt lists none of them and replies are matched by text. `evaluate(answers, truth)` scores with the run's metric, and `submit(prompt)` runs it over the holdout and writes the predictions and the prompt together.
- **The holdout is sealed the same way.** Training rows are written with answers and holdout rows without, so a session can ask a prompt on the holdout but is never given an answer there. Few-shot examples come from `EXAMPLES`, the training rows no prompt is ranked on; a prompt that quotes a ranked row word for word gets a warning in the session and is still scored.
- **Every prompt is ranked on the same balanced sample.** `rank(prompt)` scores it on `SAMPLE`: 100 training records or 10% of them, whichever is more, drawn in a seeded order that keeps every label's share and grown until it holds 5 of every label, checked against the whole training set before any call. Each prompt is asked on the sample only, and the line it prints gives its score and its place so far. `best()` takes the top 2 by that score, asks both on the next rows of the same order, as many again, and returns the one that scores better on all of them (lower on a metric such as rmse or mae, higher on the rest); a tie keeps BASE, or the prompt ranked earlier. `submit(best())` sends it to the holdout; `submit` handed any other ranked prompt runs the same check first and sends its winner, saying so. 960 training rows rank on 100 and check on 200; 10,000 rank on 1,000 and check on 2,000. On a slow model `rank` and `best` stop before the cell's time limit and go on from the cached answers when the cell is sent again, a kernel restart included; near the session's end they decide on the rows they have.
- **Classification and regression.** A closed set of labels is scored with f1, accuracy and the rest; a numeric answer (a rating, a score on a scale) with rmse, pearson, spearman or kendall. Free text is refused rather than scored, unless you pass `--allow-free-text` and accept exact-string matching.
- **Every candidate is judged on the whole holdout.** The baseline and every experiment's submit are scored on all of it, so the winner's score in `prompts.yaml` is the number to quote, and no re-score runs at the end. `--loop-holdout N` scores each candidate on only N holdout records, the same every time, and re-scores the winner on the whole holdout; then `best_score_on_full_holdout` is the number to quote.
- **`prompts.yaml` is the deliverable.** Every version, what changed, its score, and `best: true` on the one to put in production. Written by the harness, never by the agent.

```bash
iterate run --data eval.csv --target label --task "decide whether this ticket is urgent"
# start from the prompt you ship today
iterate run --data eval.csv --target label --task "..." --prompt-file current_prompt.txt
# a number as the answer
iterate run --data pairs.csv --target score --task "rate how similar the two sentences are, 0 to 5" --metric pearson
# one model answers with the prompt, another runs the loop
iterate run --data eval.csv --target label --task "..." --target-model gemma4:12b --target-backend ollama --model openai/gpt-oss-120b --backend groq
```

The last form tunes a prompt for one model while a stronger model drives the run. A pass is one model call per record, so 100 records on a local 12B takes minutes. Ollama answers a local 12B about one call every 3.2 s whatever the workers, so on tweet_irony (960 training and 240 holdout records) a rank takes about 5 minutes, the first check about 11 and a submit over the whole holdout about 13, more than one 10-minute cell. A cell starts while the session's 30 minutes of kernel time last and runs to its own limit, so the session keeps only the submit's cells before its last one: about three ranks fit, the check decides on the rows it reached, and the submit is cut at the cell's limit and goes on from the cache in the next cell. At that rate, past about 335 holdout records a variant is ranked on part of the sample, and past about 505 none is and the session submits BASE from the cache; pass `--loop-holdout 100` well before that. Every answer is cached under the provider, the host, the model that gave it and any setting that differs from the plain request, so re-measuring a prompt the run has already tried is free; an answer the model gave that was unusable after its retries is cached too, so it is not paid for twice. On a paid API (a provider that takes a key, whose own price page lists the model) the run prints what it is likely to spend on the model under test before it starts: one answer's size, the baseline pass, one experiment and the first one (both of its top 2 checked fresh), the winner's re-score with `--loop-holdout`, and a low to high range for the whole run. An experiment is sized as paid sessions ran live, 8 to 14 prompts ranked and 1 to 2 submits, and the estimate says so. The range is not a bound; `--tuning-budget` is.

**The settings of the call, and the probe.** Every call to the model under test is sent with one set of settings, shown on a line of their own at the start (`gemma4:12b: thinking off, up to 64 tokens, temperature 0; rules from Ollama's /api/show` on Ollama) and kept in `prompts.yaml` as a `call` block.

`--target-max-tokens N` sets how much the model may write for one record, its thinking included: 64 by default for a label or a number where the answer tool is forced, or 512 where the model is left to call the answer tool itself, as a model that thinks first is, since it may think or write before it calls it. Free text gets a cap sized from the training answers, never the holdout: twice the longest, counted as a JSON string at a token a byte (its quotes, and every character outside ASCII as an escape), plus 32 for the answer tool's call, between 64 and 512; where the model calls the tool itself, 2,048 less what that saves under 512, so its room to think stays. On the full CLINC150, 150 intents and so too many to list as labels, the longest is `replacement_card_duration` (25 characters, 27 bytes), so every call gets 86 tokens where it had 512, or 1,622 where it had 2,048, and a line at the start says so: `free-text answers capped at 86 tokens, sized from the longest training answer (25 characters)`.

`--target-effort none|low|medium|high|xhigh|max` sets how hard it thinks. `none` turns thinking off and forces the answer tool where the model allows it, in each provider's own words (Ollama's `think`, OpenAI's effort `none`, Groq's `reasoning_effort`, DeepSeek's and Together's switches, Claude's `disabled`); a model that does not think, such as gpt-4.x, gets no thinking field, and the line says `thinking left to the model`. Any other level lets the model think first, at that effort, and each model takes the levels its provider's own record lists, read free before any call: Claude's Models API, OpenAI's model page, Groq's and Together's reasoning pages, DeepSeek's model list, Ollama's `/api/show`. With no flag, a model that can turn thinking off starts with it off, and one that cannot starts at the lowest level it takes, with room for 512 tokens.

OpenAI's models that think are called through its Responses API, the only one that takes the answer tool at every effort; gpt-4.x stays on Chat Completions. Every OpenAI call asks for the standard price tier and asks OpenAI not to store it (the harness's own calls too, since v0.7.1), and on gpt-5.6 and every gpt-6.x model under test turns off the prompt cache, whose writes bill 1.25x. An effort the model cannot take is refused before anything is written, naming the levels it does take, and so is a cap under 16 on an OpenAI model that thinks, since its Responses API takes 16 or more; a cap the provider will not take stops the run at the probe. As the model under test, Claude is never sent a temperature, nor is an OpenAI model while it thinks, nor DeepSeek while it thinks; every other request is sent 0.

Before the baseline, every prompt run makes one call, the probe: the first record of the sample, with the starting prompt, at the run's settings, on every provider, free ones included, counted in the tuning spend and cached for the first rank. It prints a line like `probe: 1 call on a training record, 33 tokens out of 64, $0.0001`, and the estimate is sized from it: its reply is the typical answer, and its billed input scales every call's input, which covers the tokenizer and any tool prompt the provider adds. A probe whose answer is unusable, or takes the whole cap, refuses the run before the memory is archived or a run folder is made, says what it cost, and names `--target-max-tokens` when the cap cut it (and `--target-effort` when the model thinks at a level it can lower); a free-text answer cut where the sizing saved room is first asked once more with the room it had before, 512 or 2,048, and the run goes on with that room. A reply the cap cut while the model thought is never asked again, on any provider. A free 400 for a temperature, an effort iterate chose or a forced answer tool is settled with one more call and a line, such as `probe: gpt-5.5 does not take a temperature at effort none (a 400, not billed); asked at its own`, and the run keeps what it learned; a 400 for any other setting refuses the run with the provider's own words. On Groq the probe reads the requests the key has left today, and a line says so before anything is written when the run's estimated calls pass them. With a `--serving-budget`, the starting prompt is priced after the probe, from the tokens it measured.

**Two sets of model settings.** The harness is the model that runs the loop: `--backend`, `--model`, `--base-url`, `--api-key`. A harness model that refuses a temperature, as Claude Opus 5.6 and Sonnet 5.6 do, is sent none after its first refusal, and one line says so. Every backend but Ollama needs its harness model named. On Ollama with none named it is qwen3:14b, or gemma4:12b where Ollama has that one and not qwen3:14b, and a line says so. Before the run asks for an install or writes anything, Ollama is asked, free, whether it has the harness's model and whether that model can call tools; on a company's backend the key and the model are checked with one free call to the company's own model list (Claude's address is not asked). `OLLAMA_HOST` is read as Ollama reads it, so `0.0.0.0:11434` will do. The model under test is the one your prompt is tuned for: `--target-backend`, `--target-model`, `--target-base-url`. Named apart with `--target-backend`, it takes nothing from the harness, not its address and not its key. Its address is the flag, else the one you saved for that provider, else the provider's public address. Its key is looked up by the provider's name: `ITERATE_TARGET_API_KEY` if you exported one for this run, else the key you saved for that provider, else the provider's own variable (`GROQ_API_KEY` for groq, `OPENAI_API_KEY` for openai). It never takes the harness's `ITERATE_BACKEND_API_KEY`, and a server you run (`openai-compatible`, `vllm`) never takes OpenAI's key; aimed at a company's address it is that company, with that company's key. With no `--target-backend` and no list of allowed providers in force, the model under test runs on Ollama, whatever runs the loop: on an Ollama harness it is called at the harness's address, and it is the harness's own model unless `--target-model` names another; with the harness anywhere else `--target-model` names the Ollama model. Before anything is written, Ollama is asked for that model too, so a server that is not running or a model it does not have stops the run up front. A cloud model of Ollama's needs no pull. A cloud model is only ever the model under test when `--target-backend` names its provider, and it never takes the harness's key. A line at the start of the run says which model is under test, where it is called and where its key came from.

`iterate setup` saves both sets, and the list of providers a prompt run may call. A provider outside the list is refused before its key is looked up, even when the key sits in the same file; `--providers openai,groq` replaces the list for one run. Before the memory is archived or the run folder is made, a run that pins its model needs every allowed provider's key (a run that picks leaves out a provider with no key, with a line), and the key of the model under test is checked with one free call to the provider; a plain no to the key stops the run, and so does a company that does not serve the model named. `iterate config` shows what is saved and where each key would come from, every key masked. The file is `~/.config/iterate/config.toml`, readable by you only.

**A run that picks its model.** A prompt is tuned for one model at one setting, and its score belongs to that pair. Ask the same prompt of another model and the score can move either way, and so can the price, because the model sets the price. So under a budget iterate does not tune your prompt first and look for a cheaper model after. It picks the model first, among the providers you allow, leaves out the ones your budget cannot serve, and tunes the prompt on the one it picked. Later in the run it may ask the best prompt, unchanged, of another model it screened, and it moves there when the prompt scores higher there (the switch, below). You get the three back together: the model, its settings and the prompt.

Name the providers you allow with `--providers` (or save the list once with `iterate setup`), give the data, the task and a tuning budget, and iterate picks the model. This command ran on 2026-12-21 (UTC), on the tweet_irony example (`python examples/tweet_irony/prepare.py` builds its CSV):

```bash
iterate run --data examples/tweet_irony/data.csv --target verdict --metric f1 \
  --task "decide whether this tweet is ironic" --providers anthropic,openai \
  --tuning-budget 3 --max-iterations 1 --model gemma4:12b
```

It also passed `--backend ollama`, `--plain` and a memory file of its own. A few of the lines it printed, in order:

```
left out before any probe: openai gpt-4.1-mini, gpt-4o-mini, gpt-4.1, gpt-4o: shuts down 2027-01-14, within 30 days; name it in --target-model to try it
...
chosen: openai gpt-6-sol, 0.8367 on the first 100 records and 0.8247 over both chunks; runner-up openai gpt-5.1, 0.8367 on the first 100 records and 0.8020 over both chunks
...
no --serving-budget: --serving-budget 400 would hold every tuned prompt to about what this one costs to serve
...
best: Baseline Evaluation (f1=0.8116, +0.0132 vs baseline)
serving: about $476.68 a month at 1,000 requests an hour on openai gpt-6-sol, prices: openai read live 2026-12-21
  basis: 236 tokens in and 18 out per record, measured on 240 holdout records
```

"Baseline Evaluation" is the name the harness gave its one experiment, which beat the starting prompt's 0.7984 on the holdout. That f1 is about the label `not ironic`: with two labels v0.7 scored the one that sorts last, and did not say which. On `ironic`, the label the TweetEval benchmark scores, the tuned prompt did worse than the starting one: f1 0.7451 against 0.7845, with 76 of the 121 ironic tweets found against 91. Since v0.8 the score says whose it is, and on a prompt run a plain `f1` is about the label the task names, so this command now scores `f1 of ironic`. `--metric "f1 of not ironic"` scores the other label, and the table at the end of a run shows both. The run took 19 minutes and spent $2.21 of the $3, $0.474 of it to probe 12 other models and screen 10 of them before gpt-6-sol was chosen; the settings search made no call, since the $3 could not carry another setting. The same command with `--serving-budget 100` added, run next from a copy of this run's answers, left seven OpenAI models out at the screen, gpt-6-sol among them, and went on with gpt-5.6-luna at effort medium. There the starting prompt scored f1 0.7866 and serves for about $77.86 a month, and the one tuned prompt scored 0.7740, so the starting prompt stayed (the pair is under What v0.7 adds).

With a list in force (saved by `iterate setup`, or `--providers`) and no `--target-model`, `--target-backend` or `--target-base-url`, a prompt run picks its model among the providers on the list, as the run above did. `--target-backend groq` with no `--target-model` picks among that one provider's models, with a list or without one, and only that provider gets records; a list that does not allow it refuses the run, as it refuses a pinned model there. Add `--target-base-url` to pick among the models served at that address, such as an Ollama box or an OpenAI-compatible server on your network: `--target-backend ollama --target-base-url http://gpu-box:11434`. `--target-base-url` alone pins the model under test there.

First, for free, it reads each provider's list of the models your key is served, prices each one live from the provider's own page, and leaves out, each with its reason, what cannot work: embedding, audio and moderation models, models that shut down within 30 days, OpenAI's Pro models unless you name one (a request may take minutes), and an older Claude model when a newer one of the same line costs the same or less a record on your data, or up to 3% more, counted free by Anthropic (a run that names its models keeps every one).

Then it leaves out what your budgets cannot carry: a model over `--serving-budget` even at its fewest tokens, and the dearest models until every probe and screen and the dearest one's baseline and first experiment fit `--tuning-budget`. A screen with any paid model needs `--tuning-budget`, and is refused up front with its estimate without one.

A line names every provider that will get records, and how many each gets, before any probe; Anthropic's free token count, which prices a record on each Claude model, gets the one record the probes send, and a line says so before the count. The holdout goes to the model chosen, and to another model the screen kept only when the loop tries the best prompt there (a switch, below); no provider outside the screen gets records, and each switch sends the other model the holdout and one more base-sized chunk of training rows the screen did not send it (the rows the session ranked and checked when no fresh chunk is left), and the model the run is at that chunk too.

Each model left is probed once at its own price, a probe cut at 64 tokens is asked again with room for 512, and the tuning budget is held again at what the probes measured; the serving budget is held at each model's first screen pass, at the tokens it averaged a record. One model left goes on as if you had pinned it. With more than one, the screen asks each the starting prompt on the same balanced training records every prompt is later ranked on (100, or 10% of the training rows when that is more, or all of them on a small set, grown until it holds 5 of every label), compared on the records every model answered, and asks the top 2 again on as many more; the higher score over both chunks wins. A model that starts with thinking off and can think is probed and screened once more at the lowest level it thinks at, an entrant of its own under the same money and time rules, left out for money before any model is and back in where leaving out a model that could not fit makes room, and the top 2 are the top 2 models, each by its best entrant. A free model is asked first, so a tuning budget that runs out never leaves one out. A model that leaves more than 1 record in 5 unanswered is left out.

Cost never weighs on the score: an equal score goes to the cheaper to serve, then to the one ranked first. A line names the winner and the runner-up, their scores and what each costs to serve a month, and with no `--serving-budget` it suggests one. When what is left of `--tuning-budget` cannot carry the winner through its baseline and first experiment, the next best that fits is chosen and the better one named with the budget it needs; when the budget runs out during the screen a run on a terminal asks for "tuning $N", and one with no one to ask chooses among the models screened so far. The chosen model's first rank of the starting prompt then comes from the cache, free. The end lines carry the leaderboard (each model's score, what the screen spent on it and its serving cost a month), and `prompts.yaml` a `screen:` block with the models left out and why.

`--target-model a,b,c` narrows the screen to those names on every allowed provider that serves each, and one name pins it. A provider with no key is left out with a line; a key the provider refuses stops the run. `ITERATE_TARGET_API_KEY` is not read in a screen across the allowed providers. In a screen `--target-backend` narrows to one provider it is that provider's key, as on a pinned run, and no other provider is called, so it reaches no other; that one provider with no key refuses the run, as a pinned one does.

Every prompt run keeps its history under `prompt <provider>/<model>`, each experiment under the model it ran at; a later run, of any model, weighs none of it, and sees each earlier prompt run as one line its Supervisor may pick to read as learnings.

During the loop the run may switch: after each new best prompt it asks that prompt, unchanged, at the next (model, setting) the screen and the settings search kept (the runner-up, or the pair it came from), and after 2 experiments in a row with no gain at the next pair down. A switch counts as an experiment, runs no session, and wins only with a higher score on the holdout and then, alone, on a fresh chunk of training rows neither pair was picked on (with too few training rows, the rows the session ranked and checked), served under `--serving-budget`; an equal score goes to the cheaper to serve. Before any call a pair must fit the money left, one session's time, the serving budget and the requests its key has left today for the switch and one experiment after it. The run then goes on at that pair: its sessions get that pair's settings and only its provider's key, each pair keeps its own price average, and a tuned prompt the serving budget stamped that beat the best is tried once at a pair estimated to serve it under the budget. The end lines list every switch with both scores and how often one pair switched against itself in a free replay of recorded runs (4 of 26), `prompts.yaml` names each version's pair and keeps a `switches:` block, and a switch that wins leaves a `best.ipynb` that asks its prompt at its pair from the cache. A run that pins the model and its effort has one pair and never switches.

**The settings search.** A model that can think takes more than one setting, and a prompt's score belongs to the setting too. So a run that pins its model with the target flags, and not `--target-effort`, searches that model's settings after the probe and before the baseline: the starting prompt at each setting the model takes (thinking off where it can be, each effort up to high, then xhigh and max one at a time while the level below leads), all on the same base sample, the top 2 checked on the next chunk, and the higher score over both chunks chosen, an equal score going to the cheaper to serve. A run that picks its model searches the settings of the screen's top 2 the same way. The search always runs on a free model, and on a paid one only under `--tuning-budget`; the Ollama model a run takes from the harness, when no target flag names one, is asked with no setting changed and is not searched. A model with one setting has nothing to search, `--target-effort` pins the setting so no search runs, and `--target-max-tokens` pins the room every setting is sent with. A setting the tuning budget cannot carry, that the model refuses, whose probe the cap cuts twice, that serves above `--serving-budget`, that leaves more than 1 record in 5 unanswered or that is too slow for a session is left out with its reason; the setting the model starts at is never left out by the serving budget, and ranks behind every setting under it instead. The setting chosen is the `call` block of `prompts.yaml`, and its `settings:` block keeps every setting tried, with its scores, spend and serving price, and every one left out and why.

**Claude as the model under test.** `pip install 'iterate-ai[anthropic]'` (or pass `--install`, and iterate installs it before the run), set `ANTHROPIC_API_KEY` (or save it with `iterate setup`), and pass `--target-backend anthropic --target-model claude-haiku-5-5`. Claude is called through Anthropic's own library. How each model is asked (whether it can turn thinking off and how, the effort levels it takes, and the most it writes) is read from Anthropic's Models API, the free call the key check already makes, and not from a list shipped with iterate. So a new Claude model needs no new version of iterate. Under a budget it also needs its price on Anthropic's page. On Anthropic's records of 2026-12-09, Haiku 4.5 needs nothing turned off; Haiku 5.5, Sonnet 5, Opus 5, Opus 4.8 and Sonnet 4.6 have thinking turned off and the answer tool forced; Sonnet 5.5 thinks only between tool calls and calls the answer tool itself, with 512 tokens of room (for free text, 2,048 less what its sized cap saves); Opus 5.5 and Fable 5.1 and 5.2 cannot stop thinking, so they think first at effort low with the same room unless you say otherwise. A model that thinks first is offered the answer tool as a strict tool it calls itself, and a model that answers a forced tool with Anthropic's free 400 is moved to that at the probe, once, for the whole run. The start line says what was settled, e.g. `claude-opus-5-5: tool auto (strict), thinks first at effort low, up to 512 tokens; rules from the Models API`. A reply the cap cuts where the model thought, or was left to call the tool itself, is not asked again, since the same cap cuts it again: it is scored as a wrong answer, and the pass line says to raise `--target-max-tokens`. When the Models API cannot be read, or a gateway in front of Claude does not pass it through, the run is refused before anything is written, with the reason; a model Anthropic has retired is refused, and one it retires within 30 days is named. A record Claude refuses for safety is not asked again: it is scored as a wrong answer, its category is named in the pass line (`2 refused by Claude (2 cyber)`), and a `reasoning_extraction` refusal tells the session its prompt asks the model to write out its reasoning; the same refusal of the starting prompt at the probe refuses the run, and any other is reported and the run goes on. Claude can run the loop too, through Anthropic's OpenAI-compatible address (`--backend openai-compatible --base-url https://api.anthropic.com/v1/ --model claude-sonnet-5-6`, with `ANTHROPIC_API_KEY` set). `--backend anthropic`, through Anthropic's own library, comes in v1.0 and is refused until then. The key check also asks whether your key is served the model you named, so a typo stops the run before anything is written.

**A record the provider never answered is not a wrong answer.** A reply that cannot be used is scored as wrong (on a numeric target, as the training median): that is the prompt's fault. A record where every try failed at the provider (an outage, a rate limit that outlasts the retries, a key or a model it refuses) is asked once more 30 seconds after the pass. Still unanswered, it is left out of the score, and when the loop weighs this prompt against the best so far it scores both on the records both got an answer for, so neither side is judged on records the other skipped. A request the provider refuses as sent (a prompt too long for the context), or a tool call of the model's own that the provider said it could not read (Ollama answers HTTP 500 for one), is the prompt's answer, scored as wrong, not left out. More than one record in five unanswered, and the pass is not scored at all: `not scored: the provider did not answer 30 of 100 records, each asked twice (...); more than one in five is too many to score`; in the baseline that ends the run. Usable answers are cached, so running again asks only the rest.

**The tuning spend is counted, and `--tuning-budget` caps it.** A prompt run has three costs, never mixed. The serving cost is what the winner costs a month to serve (`--serving-budget`, the wall). The tuning spend is what this run pays the model under test: the probe, the baseline, the look at what the starting prompt gets wrong, every rank, check and submit a session makes, inspect sessions, and with `--loop-holdout` the winner's re-score. The harness's own calls (the Eval Builder, the Supervisor, the coder, the Summarizer, the Critic, the Researcher, the setup Researcher, the Linker, the Reconstructor and the Proposer) are the third, and are never counted here; `iterate cost` reports them after the run.

Every billed reply is counted as it lands, retries included and cached answers free, at the rate the provider says it billed (1.1x where Anthropic says a reply was served in the US only; where OpenAI says it served a reply at its Fast tier, the model's own Fast row on the price page, which on 2026-12-10 read 2.5x on gpt-5.5, 2x on the other gpt-5.x and gpt-6.x rows and 1.8x on gpt-5-mini, else 2.5x). With `--loop-holdout`, the re-score's share is held back from the start; by default there is no re-score to hold.

A pass starts only when what is left pays for it at the run's average call, and a call goes out only when it fits beside room kept for the calls already in flight, each as dear as the dearest reply so far or the pass's own dearest call, so the budget does not cut a pass half way. A rank too big for what is left is refused before its first call, and the session is told about how many calls it needed, so it can still submit what it has; a rank the cell's time splits is admitted a part at a time; a top-2 check the budget cannot finish decides on the rows both prompts have.

When what is left cannot pay for another experiment (a session's ranks, its top-2 check and its submit, at the run's average call), weighed first as soon as the baseline has scored at the first experiment's size, both of its top 2 checked fresh, and after each experiment at the largest of a typical one's, what this run's experiments really averaged and what the last one made, a run on a terminal waits, clocks suspended, for you to type `tuning $N`, a budget that pays for another experiment, and goes on from where it is, or `stop` to end it with its best so far; when patience, `--max-iterations` or `--until` ends the run on the same check, it stops without asking. A run with no one to ask stops with its best so far: `stopped: tuning_budget`, then a line like this one from a run of 2026-12-09: `the tuning budget of $6 cannot pay for another experiment of about 1,484 calls at about $0.00204 each: $3.23 spent so far; the run kept its best so far. A new run with a higher --tuning-budget starts again from your starting prompt; answers already cached cost it nothing.`

`tuning $N` typed at any point raises the budget the same way, from the session's next cell on, and keeps the re-score's share held; `budget $N` is always the serving budget. Every message about the budget names the one you typed, and a refusal during the loop says what of it is held for the re-score. Before the re-score its cost is worked out again from the tokens the winner used per record, with what its retries cost beside them; when what is left cannot cover it, the re-score is skipped with a note and the loop score stands.

A budget that cannot pay for the baseline pass and the first experiment after it, with room for the calls in flight and any re-score's share, is refused once the probe has measured a call and before the memory is archived or a run folder is made, by the test pass admission applies, on what the probe spent and the dearer of its call and the estimate's, so a run does not pay for a baseline it cannot try to beat unless the baseline's calls cost more than that; the refusal says what the probe cost, and, under `--loop-holdout`, offers the whole holdout only where that run would start.

A stop typed by hand stops the calls to the model under test first, and runs no re-score. A reply saying the account's own spend limit is reached (any 402, and the codes and words Anthropic, OpenAI and Groq use for it) stops every call at once: no record is asked again or scored as the model's answer, and the run ends with its best so far, `stopped: provider_spend_limit`.

The end of the run prints a line like this one, from that same run of 2026-12-09: `tuning spend: $3.23 of $6 on anthropic claude-sonnet-5-5, 1,582 calls, 793k tokens in and 164k out, calls to the model under test only`, and `prompts.yaml` keeps the same numbers in a `tuning` block.

Ollama, and a server you run (`openai-compatible`, `vllm`) at an address on this machine or a private network (localhost, a loopback, private or link-local IP), key or no key, have no API fees: calls and tokens are still counted, `--tuning-budget` says there is nothing to count, and the run goes on. A server you run at any other address may be a gateway that bills, so it counts as a model with no price row. The model's price is read live when the run starts, from the provider's own page (Anthropic's page for the model, and the pricing pages of OpenAI, Groq, Together and DeepSeek), and printed with the page it came from; no model price ships with iterate. A model that takes a key and has no live price (the page could not be read, or does not list it), and such a server, are refused under `--tuning-budget`, and the refusal says why. `--task` with `--spec` is refused too, since the spec lane would spend paid passes on an empty prompt.

---

## What v0.6 adds: images, same loop

An image dataset is a table like any other: one column of image paths, one column holding the label. Nothing about the loop changes. The Supervisor still briefs one change per experiment, the coding agent still measures like for like, the Critic still reviews, the Summarizer still hands on what was learned, and the winner still ships as a runnable `best.ipynb`. What changes is what a cell does: it trains a network on your GPU instead of fitting a table model.

- **Three ways in.** A CSV of image paths with `--target`, your own split with `--train` and `--holdout`, or a folder laid out however it came with `--data <folder>` and no `--target`. For a folder, the run works out how the images link to their labels by rules (class folders, a table joined to the images on an exact key, one-hot columns, a split column, wrapper folders), shows what it found, and refuses what it cannot prove with the reason and the flags that would settle it. Where the rules can only say "one of these", the Linker, the sixth specialist, reads a listing of the folder and proposes which table, key and label column; the proposal is rebuilt and measured before you see it, and the pause takes yes, no, or a correction in plain English. A plan you accepted is remembered, so the same folder never goes through the model twice.
- **Seven checks before you say yes.** On a folder run, seven deterministic checks run on the rows it will write: coverage both ways, duplicate and conflicting labels, byte copies across the split, lookalikes, a second label source, class balance, and id-like columns that span the split. The report prints under the link block and lands as `monitor.json`. It reports and never relabels: a copy of a training image never stays in a holdout the run makes, and you can answer `drop` to take one out of a holdout you gave. The linked data lands in `.iterate/data/<name>/` with `raw_files/`, `train/`, `holdout/` and their CSVs.
- **The baseline is a plain CNN trained from zero**, the image twin of a table run's baseline: three conv blocks at 64 px, 20 epochs, no augmentation, the same model on every machine. Every pretrained model is a try the agent makes, so the gain over the baseline is the agent's.
- **`fit()` is the easy path, the agent's own torch code is the open one.** `fit()` trains one of three pinned pretrained backbones (resnet18, resnet50, convnext_tiny) or the plain CNN, plans its epochs against the cell's time budget, prints a line per epoch, and reports an out-of-memory error as a result instead of a crash. The agent moves the levers: backbone, image size, how much to unfreeze, learning rate and schedule, augmentation, epochs, label smoothing. When the research names a model `fit()` does not have, the agent writes its own torch code and the harness scores and submits it under that model's name. Either way the harness keeps the images, the holdout, the time limit and the submission.
- **Classes and numbers.** A label can be a class (a flower species, a land-use type) or a number (a storm's wind speed in knots). The run prints how it read the labels, and `--labels-as classes` or `--labels-as numbers` settles it when whole-number labels could be either, leaving the metric to the run.
- **torch is installed for you, or up front.** An image run needs torch and torchvision. With install consent the harness installs them at the start of the run, before anything else trains; or install them yourself with `pip install 'iterate-ai[vision]'`. They never change mid-run.
- **It trains on this machine.** `--compute e2b` is refused for an image run: the sandbox has no GPU and none of your images. On a Mac every cell still runs inside the macOS sandbox.

```bash
# a CSV of image paths, classes
iterate run --data examples/flowers102/data.csv --target label --metric accuracy
# your own split, a number label
iterate run --train examples/cyclone_wind/train.csv --holdout examples/cyclone_wind/holdout.csv \
            --target label --metric rmse
# a folder: the labels are found for you
iterate run --data path/to/image_folder
# or name the label table yourself
iterate run --data path/to/image_folder --labels labels.csv --key image_id --target breed
```

An image run takes from about 20 minutes to 2 hours. Four live runs on a local gemma4:12b and an Apple M5 took 29 to 49 minutes for 2 or 3 iterations. EuroSAT, 27,000 satellite tiles, went from `f1_macro` 0.948 to 0.985 in a 3-iteration run of 43 minutes. Storm wind speed went from rmse 13.12 knots to 9.16 against a measured ceiling of 8.87, in 2 iterations and 48.5 minutes (on a build from before v0.6's release, with the machine short of memory). Flowers102, 102 flower species, went from accuracy 0.554 to 0.981 in 3 iterations and 39 minutes. That is past the 0.974 our own ceiling sweep had found, by 0.7 points where one standard error is 0.4: the agent fine-tuned convnext_tiny at 224 px, a pairing the sweep never ran. It is GPU compatible: Apple GPUs (MPS) and NVIDIA GPUs (CUDA), and it falls back to CPU. On a 12B the agent mostly steers `fit()`. Of the live image sessions on gemma4:12b that the record counts one by one, 1 of the 11 of 2026-09-18 to 20 wrote torch of its own, 5 of the 13 in the runs with a serving budget of 2026-09-26 to 28 did (2 of them won their run), 6 of the 12 in the four image runs on the final v0.7 code of 2026-12-21 and 22 did, and 2 of the 4 in the two runs at v0.7.1's prices of 2026-12-23 did (1 of the 6 and 1 of the 2 won their run, both on EuroSAT, where the serving budget had taken `fit()`'s resnet18 off the line). The first that did scored below the `fit()` best of its run, 0.9478 against 0.9848. Most of the gain is pretrained features, which is what transfer learning is. Labels are classes or numbers only: no detection, no segmentation.

---

## What v0.7 adds: what it costs to serve

A serving budget is one more number for the run: the dollars a month you can spend serving the winner at the rate it will serve. Nothing about the loop's aim changes. The score still picks the winner; the budget only decides which models are in the running, and a model that costs more to serve is never banked or recommended, whatever it scored. On a prompt run that picks its model, v0.7 also changes what the run gives back: the model, its settings and the prompt together, since a tuned prompt's score and price belong to the model and setting it was tuned on. More under What v0.5 adds, "A run that picks its model".

- **The budget is a wall, on every family.** `--serving-budget 50` means the winner must cost $50 a month or less to serve at your `--requests-per-hour` (1,000 by default). A budget under even the baseline's price is refused before a run folder is made. An image run is priced before every brief, and when nothing on its line fits, it goes back to the Researcher for other models, up to two rounds an iteration, and two more each time you move the budget. A prompt run that picks its model leaves out, at its screen, a model the budget cannot serve. And on every family each finished experiment the Pricer can size is priced from what it did, so one over the budget is stamped and can never win; one it cannot size is let through, and if it wins, its serving line says why it has no price. Type `budget $80` or `no budget` to move it mid-run. More under Quick start: "The serving budget is a wall".
- **Priced where you serve it.** A model you host (a table model, an image model, an Ollama LLM) is priced on the cheapest machine that holds it on the cloud `iterate setup` saved; with none saved, AWS and GCP are compared, and `--cloud all` compares every cloud. Machine prices come from the clouds' own lists, fetched by `iterate prices refresh` (GCP's with a free Google key) and also in the background at the start of a run that may serve a model on a machine, when its copy is missing or a day old; with neither, from the rows shipped with the package, dated 2026-12-22 and 23. The price of the cheapest boxes covers only a share of their CPU, so a busy one is priced by that share, and a line under the price says so. An API model is priced per token from its provider's page, read live when the run starts. Every winner leaves with a serving line and a `serving` block, or the reason it has no price. More under Quick start: "Where things land".
- **A prompt run picks its model, and its setting.** Save the providers you allow with `iterate setup` (or pass `--providers`) and name no model: the run reads each provider's list of models for free, prices each one live, leaves out what your budgets cannot carry, asks the rest the starting prompt on the same balanced training records, searches the settings of the best two (each thinking level a model takes) the same way, and tunes the prompt on the winning pair. A run that pins its model with the target flags searches that model's settings too (a paid one under `--tuning-budget`), unless `--target-effort` pins the setting. During the loop the run can switch to another pair the screen kept, when the best prompt scores higher there on the holdout and then on fresh training rows. More under What v0.5 adds: "A run that picks its model" and "The settings search".
- **Claude, and OpenAI's models that think.** Claude can be the model under test, called through Anthropic's own library (`pip install 'iterate-ai[anthropic]'`), with each model's rules read from Anthropic's Models API, so a new Claude model needs no new version of iterate, though under a budget it needs its price on Anthropic's page. It can also run the loop, through Anthropic's OpenAI-compatible address only (`--backend anthropic` is refused). OpenAI's models that think are called through its Responses API, as the model under test and, since v0.7.1, as the harness; gpt-4.x stays on Chat Completions. More under What v0.5 adds: "Claude as the model under test".
- **One balanced sample, and the whole holdout as judge.** Every prompt is ranked on the same balanced sample (100 training records or 10%, whichever is more), only the top 2 are checked on as many rows again, and every candidate's submit is scored on the whole holdout, so the score in `prompts.yaml` is the one to quote. Replayed on 26 recorded sessions, the sample picks within 0.002 of the rule it replaced, at 1.20x that rule's calls an experiment (1.11x with the starting prompt's answers bought once a run): the roughly fourfold cut in calls planned after v0.5 did not ship. More under What v0.5 adds.
- **Three costs, never added.** The serving cost is the wall above. The tuning spend is what a prompt run pays the model under test, counted per billed reply and capped by `--tuning-budget`. The operating cost is what the harness's own calls cost: the run's last lines name it, and `iterate cost` shows it by role and by experiment, reported and never a limit. More under What v0.5 adds: "The tuning spend is counted", and under Quick start: "What a run costs to run".
- **A smaller copy of the network.** An image run whose winner is a `fit()` resnet18 or resnet50 on classes also makes an int8 copy of it, and keeps it when its score holds. On Flowers102 below the copy is 11.0 MB against 42.9 MB and scores the same as the full network in both runs. It runs on the CPU only and is priced as the full network. More under Quick start: "The int8 copy".

```bash
# the best table model you can serve for $20 a month at the default 1,000 requests an hour, and the best
# image model for $40 at 600,000
# (python examples/eurosat/prepare.py builds the image CSV first, no account needed)
iterate run --data examples/churn_tabular/data.clean.csv --target Churn --metric f1 --serving-budget 20
iterate run --data examples/eurosat/data.csv --target label --metric accuracy \
            --requests-per-hour 600000 --serving-budget 40

# a prompt run that picks its model among the providers you allow, under both budgets
# (python examples/tweet_irony/prepare.py builds its CSV first, no account needed, and the run itself calls
#  paid models: set ANTHROPIC_API_KEY and OPENAI_API_KEY, and pip install 'iterate-ai[anthropic]' for Claude)
iterate run --data examples/tweet_irony/data.csv --target verdict \
            --task "decide whether this tweet is ironic" --providers anthropic,openai \
            --tuning-budget 3 --serving-budget 100 --max-iterations 1

# what the calls of the harness cost the latest run, by role and by experiment
iterate cost
```

Every serving price here is the Pricer's estimate, not a bill. A machine price is a price list times what one box can serve, from a time per request measured on an Apple M5 with two threads or scaled from a published rate, and nothing is deployed to check it. The price of the cheapest boxes (aws t4g, gcp e2-small) covers only a share of their CPU. v0.7.0 counted them as able to run flat out all month, so its prices at high traffic came out about three times too low. Since v0.7.1 the Pricer slows such a box to its share, or adds what AWS bills past it, and a line under the price says so. An API price is the provider's page times the tokens the run measured a record. On a table a budget seldom changes the pick. With no cloud saved the cheapest box is gcp e2-small at $12.23 a month on the shipped rows, and one serves a tree ensemble up to about 36,900 requests an hour and a boosting pipeline up to 100,000. Once the run has AWS's own list it is aws t4g.micro at $6.13, as in the churn runs below, up to about 14,800 and 40,000. Up to the tree ensemble's rate, the lower of the two, every model family costs the same one box. A budget at or over that box changes nothing, and a budget under it is refused before the run starts. So up to that rate a table run gives one recommendation, budget or not, and the budget shows only as `within the $20 serving budget` on its serving line. The refusal comes before a run fetches any list, so with none cached it reads the shipped rows; run `iterate prices refresh` first when your budget is that tight. A network `fit()` trains is priced from times measured here, whoever writes it; any other network the agent names is sized from timm's published table, with its time moved to your image size, so read an own network's price with its `basis:` lines. These times are rough: only resnet50's was checked against a cloud box (about 44 ms at 224 px on an AWS c7i.xlarge, 49.8 here), and on five networks the agent can name, timed against resnet50 on 2026-12-22, the Pricer was from 14% too low to 86% too high, taking resnet50's own times here as right (see [LIMITATIONS.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/LIMITATIONS.md)). The prompt pair below took 19 minutes without the budget and 13 with it, and spent $2.21 and $0.308 of a $3 tuning budget each, the second on a copy of the first's answers. The EuroSAT run stopped after one experiment and took 17 minutes, the Flowers102 pair took 36 and 64 (the 17 and the 64 on a Mac busy with other work), and the churn pair 16 and 15, all at no API fees: the harness was a local gemma4:12b, and a table or image run calls no model under test.

| family | the runs | without a budget | with a budget | what the budget did |
|---|---|---|---|---|
| prompt, no model named | tweet_irony, f1, 1 iteration, 1,000 requests an hour, `--providers anthropic,openai --tuning-budget 3`; the budget run adds `--serving-budget 100` and read a copy of its twin's answers | gpt-6-sol, thinking off, picked from the 11 models the $3 tuning budget could screen; it left out dearer ones, Sonnet 5.5 and 5.6 and Opus 5.6 among them, and every other setting of the two finalists: f1 0.7984 to 0.8116 on the label `not ironic` (on `ironic` it fell, 0.7845 to 0.7451), about $476.68 a month | gpt-5.6-luna (effort medium): f1 0.7866 on the starting prompt (0.7884 on `ironic`), which serves for about $77.86 a month; its one tuned prompt scored 0.7740, so the starting prompt stayed | changed the pick. Left out by the screen: seven OpenAI models, from gpt-5.4-mini at about $158.16 a month to gpt-5.4 at about $527.21, gpt-6-sol among them at about $395.48 with the starting prompt (the longer prompt tuned on it serves for the $476.68 on the left). Before any probe: the models whose fewest tokens already serve for over $100, from claude-opus-5 at about $114.37 to gpt-6-astra at about $228.73. By the settings search: gpt-5.4-nano at effort high ($101.12) and gpt-5.6-luna at effort xhigh ($101.88) |
| image | EuroSAT, accuracy, 3 iterations allowed, 600,000 requests an hour; one run, with `--serving-budget 40` | not run at this rate | efficientnet_lite0 at 64 px, a network the agent wrote: accuracy 0.9498 to 0.9656, about $36.11 a month on gcp e2-highcpu-2, within the $40 serving budget; no network file was saved, since the winner is the agent's own code, which `best.ipynb` holds | decided what was trained. It took ten networks off the line, so none of the ten trained: resnet18 at about $61 a month, two vision transformers at about $144 and one with no price are among them. The Researcher came back with one that fits, and after it with none. On a busy Mac a longer training of the one that fits no longer fitted the nine minutes one training may take, so the run stopped two iterations early |
| image | Flowers102, accuracy, 3 iterations, 100,000 requests an hour; the budget run adds `--serving-budget 40` | resnet18 at 224 px: accuracy 0.5526 to 0.9743, about $36.11 a month on gcp e2-highcpu-2 | resnet18 at 224 px: accuracy 0.5526 to 0.9768, about $36.11 a month on gcp e2-highcpu-2, within the $40 serving budget | nothing: both runs ended on the same network, which fits, and nothing was turned away |
| table | churn, f1, 2 iterations, 1,000 requests an hour; the budget run adds `--serving-budget 20` | a boosting pipeline: f1 0.5676 to 0.6169, about $6.13 a month on aws t4g.micro | a boosting pipeline: f1 0.5676 to 0.6140, about $6.13 a month on aws t4g.micro, within the $20 serving budget | nothing at $20. At `--serving-budget 5` the run was refused before it started, exit 2: the message prices the baseline alone at about $12.23 a month on gcp e2-small, says no request rate fits, and ends `Raise the budget` |

Each pair is one run a side on one dataset, so it is not a benchmark: two runs of one churn command on 2026-12-12, one after the other with no budget in either, scored f1 0.6251 and 0.5793. The image runs' request rates and $40, and the prompt pair's $100, were picked so the wall has something to act on; the prompt and churn pairs run at the default 1,000 requests an hour. In the prompt pair the budget run started from a copy of its twin's answers, with the twin's spend records deleted and a memory of its own, so the probes and first screen passes the two share were read from that copy at no cost (`0 calls, $0.00`) and still priced and held to the budget; the two commands differ by `--serving-budget 100` alone. A fresh budget run would also pay for those passes; the logs put the whole screen at about $0.483 to $0.847.

What the runs show: under the budget the prompt run ended on a model and a prompt that serve for about $399 less a month ($77.86 against $476.68): about $318 of that is the cheaper model, and about $81 is the longer prompt the run with no budget tuned. On EuroSAT the budget decided which network was trained at all. On Flowers102 and churn the budget changed nothing. What they do not show is what a budget costs in score: the prompt run with the budget scored 0.0250 below its twin on `not ironic` and 0.0433 above it on `ironic`, and one run a side cannot split that gap between the budget and chance. EuroSAT with no budget, at 1,000 requests an hour, reached 0.9861 with convnext_tiny at 128 px on 2026-12-22, but at another rate, so the two are not a pair. The EuroSAT price sits close to the edge of one box, which at that rate has 6.0 ms a request. The Pricer takes 5.3 ms for the winner, and the network timed on 2026-12-22 against resnet50 comes to 5.7, so one $36.11 box serves it by both. But both rest on times taken at 64 px on this Mac, and the one cloud box checked was timed at 224 px. Set against resnet50's 224 px time, the same timing puts the winner at 7 to 8 ms, which costs $61 to $72 a month, over the $40, so it could not have won. A box 15% faster would have kept resnet18, which the budget turned away at 6.9 ms. The two image runs with a budget ran on 2026-12-23 on v0.7.1's price code, and the churn run refused at $5 is from that day and that code too. Every other run in the table, and that EuroSAT run with no budget, ran between 2026-12-21 and 2026-12-22 on v0.7.0's, and the Flowers102 one is priced again here. All of them ran on one Mac, an Apple M5, with a local gemma4:12b as the harness. v0.7.0's own EuroSAT and Flowers102 runs, with a $20 budget, are on their example pages with both prices: what v0.7.0 called about $12.26 a month is $36.11, and what it called $37 is $108.34.

---

## Quick start

**Local-first. $0. No API keys required.**

```bash
# 1. Install the Ollama app from https://ollama.com/download and open it, once:
#    the app runs the local model server at localhost:11434. Then pull the local model
#    every release since v0.2 is validated on:
ollama pull gemma4:12b

# 2. In a virtual environment, install iterate: Python 3.11 or newer, tested on 3.12 and 3.15
#    (pulls scikit-learn / XGBoost / LightGBM), then save your defaults once.
#    The python3 that comes with a Mac is 3.9, too old, and XGBoost and LightGBM also need OpenMP there.
#    Homebrew (https://brew.sh) has both: brew install python@3.12 libomp
#    Your own python3 will do in place of python3.12 if it is 3.11 or newer.
python3.12 -m venv .venv
# again in each new terminal:
source .venv/bin/activate
# "iterate" was taken on PyPI, so the package is iterate-ai and the command is iterate
pip install iterate-ai
# asks for the harness, compute, prompt providers, keys and your cloud. At "Model name"
# type gemma4:12b (blank there means qwen3:14b, or gemma4:12b if you do not have that one),
# blank keeps the rest
iterate setup

# 3. Prepare a tabular CSV on this machine (your standard ML data cleaning) and run
iterate run --data train.clean.csv --target churn --metric f1 --model gemma4:12b
# from v0.8 on --target can be left out: the run asks you whether it picked the right column
iterate run "which customers will leave" train.clean.csv --model gemma4:12b
# and the address of a public Kaggle dataset can stand where the file does
iterate run "which customers will leave" https://www.kaggle.com/datasets/blastchar/telco-customer-churn --model gemma4:12b
# what the calls of the harness cost that run, by role and by experiment
iterate cost

# 3b. Or iterate a prompt: a labelled eval set + one line saying what the job is
#     (the example scripts are in the repo, not in the package: clone it first, for 3c too)
git clone https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent
cd Autonomous-ML-And-LLM-Iteration-Agent
# builds examples/toxicity_jigsaw/data.csv, no account needed
python examples/toxicity_jigsaw/prepare.py
iterate run --data examples/toxicity_jigsaw/data.csv --target label --model gemma4:12b \
            --task "decide whether this Wikipedia comment is toxic"

# 3c. Or train an image model: a CSV of image paths (or a folder of images, no --target)
# downloads Oxford Flowers102 (329 MiB), no account needed
python examples/flowers102/prepare.py
iterate run --data examples/flowers102/data.csv --target label --metric accuracy --model gemma4:12b
#     needs torch: pass --install (a blank at setup said no), or pip install 'iterate-ai[vision]'
```

`iterate setup` asks for the harness backend and model, compute, install consent, the providers a prompt run may call with their keys, a free Google API key for live GCP machine prices, checked with one free call to Google's catalog, and last the cloud you serve models on (aws, gcp or azure; blank compares AWS and GCP, or keeps the saved one; `none` clears a saved one) and its region (blank takes the cloud's default, us-east-1, us-central1 or eastus, or keeps the region saved for that cloud). Any key may be left blank. It ends with your cloud (`cloud: aws us-east-1, so a self-hosted model is priced only there`, and the `iterate prices refresh` command for it when no price list is cached for that region) and one line per key: saved, kept, or skipped and what that leaves off (`gcp: skipped, so GCP machine prices are the shipped rows of 2026-12-22`). Answers piped in that end at the prompt providers, the GCP key or the cloud keep what was saved for those, so a script written before a question was added still runs. A first `iterate run` or `iterate prices refresh` on a terminal, with nothing saved yet, asks the same questions once; one in the background, in CI or with its output going to a file or a pipe asks nothing and prints what it always printed. After that, flags override saved defaults per run. What is saved for the harness belongs to the backend it was saved for: `--backend groq` on a file saved for openai reads groq's own key, never the saved one.

```bash
# Run the generated code in an isolated cloud sandbox instead of locally:
iterate run --data train.clean.csv --target churn --metric f1 --compute e2b

# Use a cloud LLM backend (aliases: groq, together, openai), and name its model:
iterate run --data train.clean.csv --target churn --metric f1 \
            --backend groq --model openai/gpt-oss-120b --api-key "$GROQ_API_KEY"

# Or OpenAI (reads OPENAI_API_KEY; its gpt-4.1 and gpt-4o models shut down on 2027-01-14):
iterate run --data train.clean.csv --target churn --metric f1 \
            --backend openai --model gpt-6-luna

# Or Claude, through the OpenAI-compatible address of Anthropic (reads ANTHROPIC_API_KEY):
iterate run --data train.clean.csv --target churn --metric f1 \
            --backend openai-compatible --base-url https://api.anthropic.com/v1/ \
            --model claude-sonnet-5-6

# Bound the whole run, and keep the notebook of every iteration:
iterate run --data train.clean.csv --target churn --metric f1 \
            --until 30m --notebooks all
```

Useful flags: `--target` (the column to predict; since v0.8 [the run works it out](#what-it-predicts-and-what-it-leaves-out) where you leave it out), `--drop` (since v0.8: a column to leave out, once for each; `--drop none` keeps them all), `--split-by` (since v0.8: the column that says whose a row is, such as `patient_id`: [whole patients are held back](#whole-patients-held-back), and `--split-by rows` goes back to single rows), `--train` + `--holdout` instead of `--data` (bring your own split: the holdout is sealed exactly as given; code path only, the `--spec` lane keeps `--data`), `--metric "f1 of ironic"` (since v0.8: f1, precision, recall, jaccard and average_precision can name the label they score; with two labels a bare `f1` scores the one your `--task` names, else the one that sorts last, `1` over `0`, and the run says at its start which label that is; a label the data does not have is refused with the ones it has. Name it on f1, not on recall: a model that says the label every time has a recall of 1.0), `--labels-as classes|numbers` (how to read whole-number labels: without it up to 20 distinct values read as classes and more as numbers, and a folder of images keeps what its link read; it sets the task only, so the metric is still picked for you unless `--metric` names one; a reading the labels cannot take, text or true/false as numbers or fractions as classes, is refused with the reason, and so is a `--metric` of the other task), `--max-iterations`, `--patience`, `--until` (how long the run may go on, counted from the first try), `--notebooks best|all|none`, `--compute local|e2b` (a prompt run and an image run are local only), `--install/--no-install` (package-install consent), `--think` (reasoning mode for the coder, Ollama only), `--fresh` (archive memory, start a new chapter), `--plain` (classic output instead of the interactive UI), `--requests-per-hour` (how many predictions an hour the winner will serve, default 1,000; the end of the run prices the winner at that rate), `--cloud aws|gcp|azure|all` (the cloud a self-hosted winner, a table, an image or an Ollama model, is priced on; omitted, the cloud `iterate setup` saved; with none saved, the run compares AWS and GCP, shows the cheapest first and adds one line naming `iterate setup`; `all` compares every cloud for this run; an API model is priced per token, on no cloud), `--region` (the cloud region the prices are for, on `--cloud` or the cloud setup saved; omitted, the region saved with that cloud, else the cloud's default), `--serving-budget` (dollars a month you can spend serving the winner at that rate; a hard wall, not a weight on the score: a model that costs more to serve is never banked or recommended, and on an image run never briefed either; among the models that fit, the best score wins; a budget under even the baseline's price is refused before the run starts; type `budget $80` or `no budget` mid-run to move it, since a typed `budget` is always the serving one; when nothing fits, a run on a terminal waits for you to type one), `--spec` (the v0.1 allow-list path, kept as the fast lane). Prompt runs: `--task` (switches to prompt iteration), `--prompt-file` (your current prompt as the baseline; since v0.8 an earlier run's `prompts.yaml` starts from the version it marks best), `--target-model` / `--target-backend` / `--target-base-url` (the model whose prompt is tuned, separate from the one driving the run, with its own address and its own key), `--providers` (the providers this run may call as the model under test, in place of the saved list; with no `--target-model`, `--target-backend` or `--target-base-url` the run picks its model among theirs), `--loop-holdout` (opt-in: score each candidate on only this many holdout records during the search and re-score the winner on all of them; by default every candidate is judged on the whole holdout), `--target-max-tokens` (the most the model under test may write for one record; 64 for a label or a number, and for free text a cap sized from the training answers, 64 to 512), `--target-effort` (how hard the model under test thinks, `none` to `max`, checked against the levels the model's own record lists, on every provider), `--tuning-budget` (dollars this run may spend calling the model under test: the probe, the baseline, the look at what the starting prompt gets wrong, every rank, check and submit, and the winner's re-score with `--loop-holdout`, never the harness; when what is left cannot pay for another experiment, a run on a terminal waits for you to type `tuning $N` and one with no one to ask stops with its best so far; a paid API whose price page lists the model only). Image folders: `--labels` (the table that holds the labels, when the rules should not pick one), `--key` (the column in `--labels` that names each image), `--yes` (accept a link the rules could not fully prove, or one the Linker proposed, without the pause; since v0.8 it also starts a run without asking about [how every try is judged](#how-every-try-is-judged), and leaves no column out by itself). Full reference: `iterate run --help`

**Where things land:** `.iterate/runs/<run_id>/best.ipynb` (the runnable winner), `meta.json` + `train.csv` + `holdout.csv` beside it (the bytes the session read; the holdout has no labels in it), `notebooks/` (with `--notebooks all`), `leaderboard.csv` (every score of every try, the baseline first; with `--loop-holdout` the winner on the whole holdout is its last row, `final`; `mark` says which try is the best and why another could not be: the bar it broke and by how much, a leak, or what it costs to serve), `leaderboard_by_label.csv` when the target has labels (for each try and each label: the holdout rows that have it, how often it was said, how many of those were right, precision, recall and f1; past 12 labels `best.json` and `prompts.yaml` hold the ten weakest, and this file has them all), `evals.json` (how every try was judged: the main score, the bars, the groups and their rules, and what the Eval Builder went by), `eval_builder.ipynb` on a table (what the Eval Builder ran in its own Python, to read and not to run again), `leaderboard_by_group.csv` (for each try, each label and each group: the holdout rows in it and how many of them the try got right, or how far off it was on a number), on a photo run with a mark, `weak_in_try`, at the classes the first network got wrong most, and a row for each pair it mixed up, whose `mixed_up` says how many photos of the two a try took for the other one, `thrown-out.ipynb` when a bar kept a try from winning, in a folder `thrown-out/` where that try asked another model than the best (all from `leaderboard.csv` to here since v0.8), `best.json` when a table or an image run has a winner (config + score sidecar, since v0.8 every score of the winner and of the baseline, each label's among them, and since v0.7 a `serving` block: what the winner costs a month to serve at your request rate, on the cheapest machine of your cloud that can, or per token on its API, with where each number came from; the same line prints after `best:` at the end of the run, says which price list it used, and with `--serving-budget` says whether the winner is within it), `prompts.yaml` on a prompt run (every version with its scores, since v0.8 the starting one and the best with each label's too, the best marked, a version over `--serving-budget` marked with its price and never the best, the same `serving` block, and a `tuning` block: the calls, tokens and dollars the run spent on the model under test, beside the budget), `best_model.pt` on an image run (the winning network when `fit()` trained it, read-only), and `best_model.int8.pt` beside it when the run keeps an int8 copy (see "Use the model"). Every run's history is in `.iterate/memory.db`, since v0.8 with each try's answers on the holdout rows, never the true ones, with its paper searches and the ideas they brought, and with the evals of the run for the next one. Since v0.7 it also keeps the harness's own calls in two tables: `operating_runs` (one row a run: when it began, the harness, the price read then, and a prompt run's tuning run and answer cache) and `operating_usage` (calls, tokens, seconds and dollars for each experiment, role and model). On a prompt run it also keeps the `board.jsonl` of each scored session with its experiment (one line for each prompt ranked, with its sample score, and one for each top-2 check). A model you host (a table model, an image model, an Ollama LLM) is priced on your cloud's machines only, the cloud `iterate setup` saved or `--cloud` names, since a company serves a model on the cloud it already runs on; an API model is priced per token from its provider's page, on no cloud. With no cloud saved or named, a run compares AWS and GCP, and a machine price ends with one line: ``cloud: none saved, so AWS and GCP were compared; save yours with `iterate setup` to price only there``. `--cloud all` compares every cloud for one run. Prices come from the clouds' own lists: `iterate prices refresh` fetches them into `~/.cache/iterate/prices/`, with a cloud saved only that cloud at its saved region and with `--cloud all` or none saved every cloud (AWS's list is about 300 MB and is streamed and reduced once; Azure's open API is walked page by page; GCP's catalog, about 45 MB in 7 pages, is walked with a free Google API key, `GCP_PRICING_API_KEY` or the one `iterate setup` saves, made in a Google Cloud project with the Cloud Billing API enabled and restricted to it, and with no key its shipped rows stand; a run that may serve a model on a machine also fetches each of its clouds' lists whose copy is missing or a day old while it works, Azure's in a thread, and GCP's and AWS's in a child process at the lowest priority, one line each, that a Ctrl-C of the run leaves to finish; a list that lands mid-run is read from the next price on, and the winner's serving line is priced on the list the wall held it against) along with timm's published table of network sizes, `iterate prices show` says what the Pricer would read right now and which cloud is yours, and offline with no cache the snapshot shipped in the package stands in, dated. API model prices are never stored: a prompt run reads its model's price from the provider's own page when it starts. `.iterate/` is git-ignored by a `.gitignore` written when the folder is first made, since a run folder holds a copy of your training rows. Code-path winners ship as notebooks by design; `--spec` winners also save `best_model.joblib`. `--output` moves the model file, and `best.json` goes beside it.

**What a run costs to run.** The harness is the model that runs the loop, chosen with `--backend` and `--model` (or saved by `iterate setup`). Each of its calls is counted as it lands, under the role whose object made it: the Eval Builder (the evals, your own words about them, and its looks at a table's data while the run goes), the Supervisor (its briefs, its questions to the Researcher on a table, and its answers to what you type), the coder (its sessions, and on a prompt run its looks at the data), the Summarizer, the Critic, the Researcher, the setup Researcher (the starting model of a `--spec` run, or the metric of a prompt or a photo run whose evals cannot be worked out), the Linker, the Reconstructor and the Proposer. A call is booked to the experiment of the pass the loop is in, and the calls made before the loop to a bucket of their own; each keeps its calls, failed calls, tokens in and out, cache hits, thinking tokens, the seconds the calls took, and dollars. A paid harness has its model's price read live from its provider's own page once, when the run starts, and one dim line says so: `harness price: gpt-4.1-mini on openai, $0.4 in and $1.6 out per million tokens, read live from https://developers.openai.com/api/docs/pricing.md`. Ollama, and a server you run at an address on this machine or a private network, have no API fees and read nothing. A regional or custom address, or a page that cannot be read or does not list the model, leaves the calls and tokens counted with no dollars, and the line says why. In the run's summary, after the stop reason and any `tuning spend:` lines, one line says what the harness cost, with the run's id, as in this run of one iteration on churn on 2026-12-20: `operating: $0.0321 on openai gpt-4.1-mini, 18 harness calls, 73k tokens in and 1.7k out; by role and experiment: iterate cost d2608b37`. On a free harness it says `no API fees` and the time the calls took. The line ends with `--memory` and the db's path unless the run wrote the built-in `.iterate/memory.db` and no `ITERATE_MEMORY_DB` names another, so the command it names opens that run from the folder it ran in. `iterate cost` reads the latest run in `.iterate/memory.db` (or `ITERATE_MEMORY_DB`); `iterate cost d260` reads the run whose id starts with that, and `--memory PATH` another db, an archived `memory.<stamp>.bak.db` too. An id that a later `--fresh` or `--source` run moved into an archive beside the db is pointed to: the message gives the command with `--memory` and that archive. The screen shows when the run began and ended (the whole run, its setup calls and baseline included), the harness and the price its run read, the total, a table by role and one by experiment with each pass's score and the roles that called, the run's tuning spend on its own line, read from its answer cache and never added in, and the db's other runs, newest first, the first five with their ids. The command only reads: no key, no network, no file made or changed, so in a second terminal it shows what a run has spent so far (the calls before the loop appear once the run has started). The rows are the `operating_runs` and `operating_usage` tables of the run's memory db. Each experiment's `cost_usd` holds its harness dollars: 0 on a free harness, empty with no price. It is reported, never a limit: nothing stops, slows, ranks or picks on it, and no figure of it goes into a prompt.

**The serving budget is a wall.** With `--serving-budget 50`, the run never banks or recommends a model that would cost more than $50 a month to serve at your `--requests-per-hour`, and on an image run never briefs one. Before the loop the baseline itself is priced (the plain CNN at its size, the default boosting pipeline on your feature count, the starting prompt on the model under test), and a budget under even that is refused before a run folder is made, with the price, the budget and, when the baseline runs on a machine rather than an API, the cheapest machine that could hold it. On an image run every entry on the supervisor's ready line is priced before the brief: the entries over the budget move under their own heading with their monthly price, and a brief naming one anyway is rejected with the first affordable entry named, top down, never the cheapest. Each model a finding names is its own entry, priced at the size the finding states, else at the size the run trains at; one the Pricer cannot size goes under the heading as not priced and cannot be briefed, rather than passing as affordable. When the wall takes every entry off the line, no model is asked for a brief: the run goes back to the Researcher for the next best models (unless `--no-research` is set), with the refused ones ruled out, nothing about money in the question, and a longer paper search so it reads past the papers it already had. When the papers name no model iterate can load, it asks for pretrained networks from the catalog iterate ships (`timm_models.txt`), keeps only names the catalog has, and cites the catalog, not a paper. What comes back is priced like any other entry, and when something fits, the supervisor briefs from the line in the same iteration. These rounds, up to two an iteration and two more each time you move the budget, spend none of the run's research passes and none of its patience. When they come back with nothing that fits, a run on a terminal prints what was refused with prices and waits, its clocks suspended, for you to type `budget $N`, `no budget` or `stop`; a scripted run stops with `stopped: over_budget` and says how to open the wall: raise `--serving-budget`, lower `--requests-per-hour`, or run it on a terminal and type a budget. That stop is the harness's, not the Supervisor's: its model only briefs and has no stop of its own, so a run ends on misses only through `--patience` (3 iterations in a row with no new best, by default), and otherwise at `--max-iterations`, at `--until`, when the tuning budget or the provider's spend limit stops a prompt run, when the model that runs the loop has answered none of its calls (`stopped: no_answer`, exit code 1), when you stop it, or on this stop, when nothing on the line fits. The end of the run lists what the wall turned away. Each family meets the wall at its own points. An image run is priced before every brief, as above. A prompt run prices its starting prompt from the probe's tokens, and one that picks its model leaves out, at its screen, a model the budget cannot serve. A table run's briefs are never priced: it meets the wall at its baseline, before the loop, and after each experiment. On every family each finished experiment is priced from what it actually did (the recipe an image session submitted, the estimator classes a table session used, the tokens a prompt spent per record), and one over the budget is stamped with its price on the run's history and can never become the best, whatever it scored. The objective stays the score: the budget decides what is in the running, never the ranking, and nothing is rewarded for being cheaper. Type `budget $80` mid-run to move the wall from the next brief on, or `no budget` to take it down; only you can move it. A typed `budget $N` is always the serving budget; the tuning budget moves only when you type `tuning $N`. Prices are the Pricer's estimates from the same table the serving line uses. Once a network has trained, one the table cannot size is not walled, and the serving line says so.

**Use the model.** An image run's `best_model.pt` holds the weights, the recipe, the class names, the image size and the label scale. Loading it downloads nothing, and it resizes your images the way training did.

```python
from iterate.vision import load

model = load(".iterate/runs/<run_id>/best_model.pt")
model.predict(["a.jpg", "b.jpg"])        # class names, or numbers in the label's own units
model.predict_proba(["a.jpg", "b.jpg"])  # one row per image, one column per entry of model.classes
```

Run All on an image `best.ipynb` trains the recipe again and writes its own network file. It never touches `best_model.pt`, which is read-only and is the network that was scored. `predict` takes a list of paths, PIL images or arrays. Your app needs `iterate-ai[vision]` installed, which brings iterate, torch and torchvision; `load` itself imports only numpy, PIL, torch and torchvision, and it refuses a torch older than 2.6. The file is opened as plain weights (`weights_only=True`), so opening it runs no code, and a file that is not an iterate network is refused. If no try beat the baseline, or the winner is the agent's own torch code, no network is saved as of v0.7.0, and the run says so at the end; `best.ipynb` holds the code that built it.

**The int8 copy.** Once `best_model.pt` is saved, an image run whose winner is a `fit()` resnet18 or resnet50 on classes makes an int8 copy of it: its weights stored as 8-bit integers, with its head (the layers that pick the class) kept fp32, calibrated on up to 512 training images and never a holdout one. With the stock head the copy is about a quarter of fp32's file; a bigger `head=` keeps more of it, since the whole head stays fp32 (four `linear(2048)` layers came to 56% to 66% of fp32's file at 10 classes). fp32 and int8 then predict the whole holdout on the CPU and are scored the way the run scored its own, and the copy is kept as `best_model.int8.pt` beside `best_model.pt` (or `<stem>.int8.pt` beside `--output`), read-only too, only when its score is under fp32's by no more than a quarter of fp32's distance from a perfect score (a quarter of its errors, on accuracy) and never by more than one point, and since v0.8 only when it breaks no bar of the run beside fp32's own answers; it is judged on the run's own metric when higher is better, and on accuracy when the run is scored on a loss such as log_loss. `load` opens it the same way, on the CPU only. It is priced as fp32: the serving line and the wall stay fp32's, since no int8 speed was measured on the machines the prices are for, x86 or Arm. The copy's score is from the machine the run is on, and on another kind of CPU it can score a few images apart. A step that would take over 10 minutes, or run past `--until`, is skipped with a line; `best.json` gets an `int8` block saying what was kept or skipped and why; `--no-int8` turns the step off.

**Say what the network should be.** An image `fit()` takes two more shapes, so the architecture the research names can actually be trained. `fit(layers=[("conv", 32), ("pool",), ("conv", 64), ("pool",), ("dropout", 0.3), ("linear", 256)])` trains that whole network from zero. `fit(head=[("linear", 512), ("dropout", 0.5)])` puts those layers where a pretrained backbone's single final layer was, which is the most common thing people do with a pretrained model. There are four layer names, `conv` (a convolution, batch norm and ReLU together), `pool`, `dropout` and `linear`; the harness works out every input and output size and always adds the final layer itself.

You can ask for one mid-run. Type `try conv(32) pool conv(64) pool linear(256)` or `use a head of linear(512) dropout(0.5)` into a running image session and the harness reads the stack itself, tells you what it understood, and opens that lever for the next experiment. An ask buys one experiment; after that the run's own evidence decides again. A "no" word anywhere in the ask ("never build from scratch") opens nothing, because a ban is not a request, and prose that merely says the word ("try a custom CNN") opens nothing either: only `name(number)` counts.

**Safety.** A run reads only the data you name (`--data`, or `--train` and `--holdout`, plus a `--labels` or `--prompt-file` file, and with `--spec` a `--source` file), and `--source` is read as text, never run. With a Kaggle link that data is a copy in `~/.cache/iterate/kaggle`, and the run asks nobody but Kaggle and its storage host for it. A Kaggle key goes to www.kaggle.com alone, not to the storage host either. An image path, or a symlink in your folder, that leads outside what you named is refused before any file opens. A refusal names the link a path leaves through, and for a folder or a CSV of relative paths it prints a quoted copy command to paste; a CSV row that leaves by `..` or an absolute path is told to move the images under the CSV's folder or drop the rows, and a link that leads nowhere or goes round in a loop is told to remove the link. On a Mac every local cell runs in the macOS sandbox: it opens its own folder, the files the run hands it, its Python and model weights under `~/.cache/iterate/weights`, and nothing else of yours. Your other terminals, your clipboard and your settings are closed to it too, and it cannot start an app. The network stays open so weights and packages can download. Linux and WSL2 have no sandbox yet: the run says its cells are not confined, and `--compute e2b` runs a table run's cells isolated. No API key is passed into a cell's environment except the one a prompt run's model needs and HF_TOKEN: a variable is left out when its name holds KEY, TOKEN, SECRET, PASSWORD, PWD, PAT, CREDENTIALS or WEBHOOK as a whole word. A cell that prints the key it was handed shows `[key hidden]` in its output and in the files the run reads back, which stops an accident, not a cell that sets out to hide it. Where cells are not confined, a cell can still read saved keys such as `~/.config/iterate/config.toml` or a project `.env`. A cell never installs anything. On a local run, with your consent (`--install`), the harness installs a missing import one of four ways, picked by a dry run: install it, restart the kernel with it, save it for the next run, or refuse and say why; torch and torchvision never change mid-run, and every install carries a constraints file. On e2b the harness installs into its disposable sandbox. The holdout labels are never handed to the kernel.

> **Note on the one-line form.** The `iterate "improve our churn baseline"` experience,
> where the agent discovers the data, baseline, and metric itself, is the **v1.0 vision**,
> not v0.7. Today you name the file, and since v0.8 one line can stand in the place of
> `--target` (`--task` for a prompt run); the inputs shrink release by release (see the roadmap).
> Auto-discovery is on the roadmap (v0.9), not shipped yet.

---

## Three target families (the v1.0 shape)

| Target | What it iterates on | Status |
|---|---|---|
| `ModelTarget` | Trains a tabular model, scores it on a sealed holdout | **shipped (v0.1, code-gen in v0.2)** |
| `DLModelTarget` | Trains an image model for classes or numbers, from a plain CNN baseline to fine-tuned pretrained backbones and the agent's own torch code, and scores it on a sealed holdout. `iterate run` starts it from a folder, a CSV of image paths, or a `--train` and `--holdout` pair | **shipped (v0.6)** |
| `PromptTarget` | Runs an LLM prompt against a labelled eval set, one model call per record, scored on a sealed holdout | **shipped (v0.5)** |

All three meet one contract, `BenchmarkTarget`. Same iteration loop, different execution path. (LLMs are **prompt-iteration only**; we don't fine-tune foundation models.)

---

## Pluggable data + tools via MCP (v0.9)

`iterate` will use **Model Context Protocol (MCP)** servers as its discovery layer, filesystem and Postgres first, so adding a data source is config, not code. Notion and GitHub servers are on the backlog. The discovery workflow (agent introspects your tables, past experiments, and notebooks, then pauses for your gap-fill) lands at v0.9. Today the data interface is a prepared CSV or a folder of images on this machine and, since v0.8, a link to a dataset or a competition on Kaggle: the loop had to be proven before the input surface grows.

---

## Architecture

```
src/iterate/
├── core/                 # the reasoning engine
│   ├── agent_loop        # v0.2 loop: Supervisor briefs -> coder runs -> Summarizer digests
│   ├── columns           # what the file holds: the column to predict, the ones to leave out, the lines typed about them
│   ├── eval_builder      # the agent that decides how every try is judged, and picks the column where code cannot tell
│   ├── eval_cells        # its own Python, on the training rows
│   ├── eval_words        # what you type in your own words, turned into lines code reads
│   ├── evals             # the evals: main score, bars and groups, and the judge that holds every try to them
│   ├── weak_spots        # the groups of rows the base gets wrong more often than luck would
│   ├── groups            # the rule of a group, read and written back, never run as code
│   ├── profile           # what the training rows hold
│   ├── supervisor        # strategist: grounded briefs + deterministic no-op guards
│   ├── coder             # cell-by-cell coding agent on a live stateful kernel
│   ├── summarizer        # per-experiment digest (cross-notebook knowledge transfer)
│   ├── researcher        # literature grounding with real citations (OpenAlex + arXiv)
│   ├── critic            # leak review before a score banks
│   ├── linker            # works out how a folder's images link to their labels
│   ├── prompt_runtime    # a prompt session's ask / evaluate / submit
│   ├── slices            # the balanced sample every prompt is ranked on, and the rows the top 2 are checked on
│   ├── call_settings     # the settings of each call to the model under test, and the rules that decide them
│   ├── candidates        # the models a prompt run may pick among, read free and priced live
│   ├── screen            # which model, or which (model, setting), a prompt run goes on to tune
│   ├── settings_search   # the setting the chosen model is tuned at
│   ├── switch            # the best prompt asked unchanged at another (model, setting) during the loop
│   ├── tuning            # what a prompt run is likely to pay the model under test
│   ├── spend             # what it does pay, per billed reply, held under --tuning-budget
│   ├── vision_session    # an image session's fit / evaluate / submit
│   ├── codegen           # code-gen contract, session preamble, floor submission
│   ├── orchestrator      # v0.1 spec-path loop (--spec)
│   ├── proposer          # spec-path proposer + dataset profiling
│   ├── reconstructor     # reads a --source file on the --spec path (as text, never run)
│   ├── memory            # persistent experiment store (sqlite)
│   ├── operating         # what the harness's own calls cost, by role and experiment (iterate cost)
│   ├── scoring           # sealed-holdout scoring, shared by both paths
│   ├── serving           # the Pricer: what the winner costs to serve, with a basis for every number
│   ├── prices            # the clouds' own price lists, fetched, reduced and cached; timm's network sizes
│   ├── api_prices        # an API model's price per token, read live from its provider's page
│   └── terminator        # deadline / patience / max-iterations gates
├── targets/              # BenchmarkTarget protocol + ModelTarget (tables), PromptTarget, DLModelTarget (images),
│                         #   the network code a saved image model opens with, and the int8 copy's torch side
├── adapters/
│   ├── data/             # csv loading + profiling, image loading, the folder linker, the monitor, the workspace
│   ├── models/           # estimator registry (spec path)
│   └── compute/          # LocalKernel + E2BKernel (Jupyter), runners, the macOS cell sandbox, harness-side installs
├── deliver/              # the runnable .ipynb (sessions, leaderboards), prompts.yaml, best_model.pt and its int8 copy
├── llm/                  # pluggable backends: native Ollama client + one
│                         #   OpenAI-compatible client (Groq/Together/Deepseek/OpenAI/vLLM),
│                         #   OpenAI's Responses API for its models that think, and
│                         #   Anthropic's own library for Claude (the model under test only)
├── prompts/              # every prompt in one yaml, versioned with the code
└── schemas/              # Pydantic types
```

**The LLM is plug-and-play; the harness does the lifting.** The same loop runs on a local 12B or a cloud 70B. The bet is that a good enough harness makes a weak local model work like a bigger one. One early test points that way: on churn in June 2026 a local 14B with a better harness prompt reached f1 0.6166, against 0.604 for a 70B on the old prompt. It is one run a side, from before the guard stack (both numbers are in [RESEARCH_LOG.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/RESEARCH_LOG.md)).

---

## Comparison with existing tools (the v1.0 target)

| Capability | AutoML (DataRobot/H2O) | W&B / MLflow | Braintrust / LangSmith | AIDE | **iterate** |
|---|---|---|---|---|---|
| Iterates ML models autonomously | ✓ | ✗ | ✗ | ✓ | **✓ shipped** |
| Agent writes its own training code | ✗ | ✗ | ✗ | ✓ | **✓ shipped** |
| Persistent memory across sessions | ✗ | log only | ✗ | ✗ | **✓ shipped** |
| Bounded autonomy (deadline / patience) | ✗ | ✗ | ✗ | partial | **✓ shipped** |
| Auditable reasoning trail (runnable notebooks) | ✗ | ✗ | ✗ | basic | **✓ shipped** |
| Iterates LLM prompts | ✗ | ✗ | eval only | ✗ | **✓ shipped** |
| Iterates DL / vision models | partial | ✗ | ✗ | partial | **✓ shipped** |
| Literature-aware proposals | ✗ | ✗ | ✗ | partial | **✓ shipped** |
| Cost-to-serve-aware optimization | ✗ | ✗ | ✗ | ✗ | **✓ shipped** |
| Auto-discovers data + context (MCP) | ✗ | ✗ | ✗ | partial | planned v0.9 |
| Open-source | mostly ✗ | MLflow yes | ✗ | ✓ | ✓ |

The other tools' columns are my reading of what each is built for, not a tested comparison; the iterate column says what ships and what is planned.

Known limits are documented honestly in [LIMITATIONS.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/LIMITATIONS.md), and the evaluation trail lives in [BUILD_LOG.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/BUILD_LOG.md). [evals/CLAIMS.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/main/evals/CLAIMS.md) puts this README's claims, in groups, beside the test, replay or live run behind each. [evals/RESULTS.md](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/blob/v0.7.1/evals/RESULTS.md) holds a measured ceiling for each of 12 datasets, so a flat result can be read as either a miss or an exhausted problem, and the captured headroom of one version (0.1.3) so far, on 4 of those datasets with gemma4:12b at 10 iterations, where one cell is readable (adult_income, 7%). That harness is internal development tooling and is not part of the installed package.

---

## License

MIT. The framework is open-source. Adapters for proprietary data sources can be built on top.

---

## Author

Anthony Rodrigues: [GitHub](https://github.com/anthonyrodrigues443)
