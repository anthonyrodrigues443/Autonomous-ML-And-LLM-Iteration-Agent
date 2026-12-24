# Churn tabular example

The headline demo: the agent autonomously iterates on the public **Telco
Customer Churn** dataset (IBM sample via Kaggle `blastchar/telco-customer-churn`,
7043 rows). It re-measures the baseline through its own eval, then loops. In v0.2
each iteration is a cell-by-cell coding session: a Supervisor briefs one
experiment, the coding agent writes and runs real notebook cells in a live kernel
(inspect, transform, fit, validate, submit), and the submission is scored on a
sealed holdout the agent never sees. Every attempt is recorded; the winner ships
as a runnable notebook.

## Run it

```bash
# 1. Prepare the data (standard ML prep, see note below). One-time.
python examples/churn_tabular/prepare.py

# 2. Run the agent (needs Ollama running with gemma4:12b, or pass --backend and --model).
iterate run --data examples/churn_tabular/data.clean.csv --target Churn --metric f1 --model gemma4:12b

# The full research journey, one notebook per iteration:
iterate run --data examples/churn_tabular/data.clean.csv --target Churn --metric f1 \
            --model gemma4:12b --notebooks all
```

What a run prints, trimmed: two iterations (`--max-iterations 2`) on 2026-12-24, on the
v0.8 code, with a local gemma4:12b on an Apple M5. Exact levers and scores vary run to
run; the loop and its guards are what is deterministic.

```
f1 of 1: 374 of the 1,409 holdout rows have Churn = 1, the label that sorts last. For the other label: --metric "f1 of 0"
...
agent loop: iteration 1 'Baseline Model' -> f1 of 1 = 0.5565
...
agent loop: iteration 2 'Class Weight Balancing' -> f1 of 1 = 0.6131
...
Run summary, 1,409 holdout rows. main: f1 of 1 (Churn = 1), higher is better

                                        main           measured
                                          f1                 f1  precision  recall
iter  what was tried                    of 1  vs base      of 0       of 1    of 1  accuracy
────────────────────────────────────────────────────────────────────────────────────────────
base  baseline                        0.5676             0.8643     0.6388  0.5107    0.7935
   1  Baseline Model                  0.5565  -0.0111    0.8611     0.6275  0.5000    0.7885
   2  Class Weight Balancing  ← best  0.6131  +0.0455    0.8232     0.5314  0.7246    0.7573

      precision  recall
iter       of 0    of 0
───────────────────────
base     0.8351  0.8957
   1     0.8317  0.8928
   2     0.8854  0.7691

only the baseline has roc_auc, average_precision of 1, log_loss, brier: no try wrote probabilities
...
stopped: max_iterations
operating: no API fees on ollama gemma4:12b, 39 harness calls, 234k tokens in and 6k out, 13 min in calls; by role and experiment: iterate cost 31ecbf18
best: Class Weight Balancing (f1 of 1 = 0.6131, +0.0455 vs baseline)
serving: about $6.13 a month at 1,000 requests an hour on aws t4g.micro, prices: aws refreshed 2026-12-24 (us-east-1), gcp shipped 2026-12-22 (us-central1)
  basis: boosting pipeline (HistGradientBoostingClassifier) on 19 features
```

The f1 is about `Churn = 1`, the customers who leave. The winner finds more of them
(recall 271 of 374, up from 191) and is right less often when it says one will leave
(271 of 510, down from 191 of 299); its accuracy fell. Every number is in
`leaderboard.csv` and `leaderboard_by_label.csv` in the run's folder.

Then open `.iterate/runs/<run_id>/best.ipynb`: the winning session as a runnable
notebook, with the hypothesis, every staged cell and its real output, the dead
ends labeled, and the findings.

Useful flags: `--max-iterations N`, `--patience N`, `--until 30m`,
`--notebooks best|all|none`, `--compute e2b` (isolated sandbox), `--backend groq
--model openai/gpt-oss-120b --api-key ...` (cloud model), `--fresh` (new chapter),
`--spec` (the v0.1 allow-list path).

## A serving budget seldom changes the pick here

`--serving-budget` holds the winner to what it costs a month to serve at
`--requests-per-hour` (1,000 by default). A table model is priced by its estimator
family, on the cheapest box that serves it. With no cloud saved that box is $12.23 a
month on gcp e2-small at the prices shipped in the package, or $6.13 on aws t4g.micro
once the run has fetched AWS's own list. Both pay for only a share of their CPU. One
e2-small serves 36,885 requests an hour for a tree ensemble, 100,000 for boosting and
155,172 for a linear model. One t4g.micro serves about 14,800, 40,000 and 62,100 before
AWS bills more. So at 1,000 an hour every churn winner costs the same box, and a churn
run gives one recommendation, budget or not: a budget at or over that box's price keeps
every winner, and one under it is refused before the loop starts.

Seen live on 2026-12-21, on the final v0.7 code: one command run twice, with
`--metric f1 --max-iterations 2`, the second with `--serving-budget 20` added.
gemma4:12b on Ollama ran the loop, on an Apple M5.

| | no budget | `--serving-budget 20` |
|---|---|---|
| baseline f1 | 0.5676 | 0.5676 |
| each experiment's f1 | 0.5620, 0.6169 | 0.6140, 0.5965 |
| best | a boosting pipeline, 0.6169 | a boosting pipeline, 0.6140 |
| serves for, a month | $6.13 on aws t4g.micro | $6.13 on aws t4g.micro |
| turned away by the budget | nothing: no budget | nothing |
| minutes, start to end | 16 | 15 |

The budget turned nothing away, so the gap between the two scores is one run against
another. It shows only on the serving line of the second run:

```
serving: about $6.13 a month at 1,000 requests an hour on aws t4g.micro, within the $20 serving budget, prices: aws refreshed 2026-12-21 (us-east-1), gcp shipped 2026-09-25 (us-central1)
  basis: boosting pipeline (HistGradientBoostingClassifier) on 19 features
  basis: one row predicts in about 4.5 ms, measured on the corpus on an Apple M5 with two threads and taken as a 2-vCPU box, with a 2x margin
  also: gcp e2-small $12.26
  cloud: none saved, so AWS and GCP were compared; save yours with `iterate setup` to price only there
```

A third run asked for less than the box costs, `--serving-budget 5`. It is refused
before it starts, with exit code 2 (this is v0.7.1's message, 2026-12-23):

```
╭─ Error ──────────────────────────────────────────────────────────────────────╮
│ Invalid value: the baseline alone (the default boosting pipeline on 19       │
│ features) costs about $12.23 a month at 1,000 requests an hour on gcp        │
│ e2-small, above your --serving-budget of $5; the cheapest machine that could │
│ hold it is gcp e2-small at $12.23 a month, so no request rate fits this      │
│ budget. Raise the budget                                                     │
╰──────────────────────────────────────────────────────────────────────────────╯
```

The refusal names $12.23 because it comes before a run fetches any price list: with
none cached yet it reads the shipped rows, which hold no t4g.micro. If your budget is
between the two, run `iterate prices refresh` first.

## What v0.2 does, and doesn't

The agent **writes its own training code**: any model, any preprocessing, its
call. The harness bounds the process (kernel budgets, sealed holdout, validity
gates, a floor submission), never the solution space. It does **not** clean your
data, and no release on the roadmap does. Auto-discovery is planned for v0.9 (see the
repo `README.md` roadmap table and `LIMITATIONS.md` for the honest boundary list).

## On data prep

The cleaning below is **standard ML prep, not part of `iterate`**; the same step
any ML workflow needs. It is dataset-specific, so it lives here in the example
rather than in the framework (which stays generic). `prepare.py`:

- drops `customerID` (an identifier, not a feature),
- coerces `TotalCharges` (it has ~11 blank strings) to numeric,
- encodes the `Churn` target `Yes`/`No` to `1`/`0`.

## On the baseline

We never trust a reported score. The baseline is **re-measured through our own
eval** (the factory's default `HistGradientBoosting`), so every candidate is
compared apples-to-apples against a number we computed the same way.

`data.csv` is the public IBM/Kaggle Telco sample; `data.clean.csv` is its prepared
form (committed so the demo runs on clone).
