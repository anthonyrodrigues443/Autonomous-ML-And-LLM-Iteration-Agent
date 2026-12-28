# Churn tabular example

The headline demo: the agent autonomously iterates on the public **Telco
Customer Churn** dataset (IBM sample via Kaggle `blastchar/telco-customer-churn`,
7043 rows). It re-measures the baseline through its own eval, then loops. In v0.2
each iteration is a cell-by-cell coding session: a Supervisor briefs one
experiment, the coding agent writes and runs real notebook cells in a live kernel
(inspect, transform, fit, validate, submit), and the submission is scored on a
sealed holdout the agent gets without its answers. Every attempt is recorded; the
winner ships as a runnable notebook.

## Run it

```bash
# 1. Prepare the data (standard ML prep, see note below). One-time.
python examples/churn_tabular/prepare.py

# 2. Run the agent (needs Ollama running with gemma4:12b, or pass --backend and --model).
#    It works out from the training rows how to judge every try, shows it, and waits for your yes.
iterate run --data examples/churn_tabular/data.clean.csv --target Churn --model gemma4:12b

# The full research journey, one notebook per iteration, and no question before the start:
iterate run --data examples/churn_tabular/data.clean.csv --target Churn \
            --model gemma4:12b --notebooks all --yes
```

What a run prints, trimmed: three iterations (`--max-iterations 3`) on 2026-12-27, on the
v0.8 code, with a local gemma4:12b on an Apple M5. The screen before that yes, how every try
will be judged, is in the repo's `README.md`. The tries' roc_auc, average_precision, log_loss
and brier were added a day later, by playing the same cells again. Exact levers and scores
vary run to run; the loop and its guards are what is deterministic.

```
yes to start, no to stop, or type a change (--yes skips this): yes
...
agent loop: iteration 1 'Baseline Model' -> f1 of 1 = 0.5651
...
agent loop: iteration 2 'Balanced Class Weights' -> f1 of 1 = 0.5965
...
agent loop: iteration 3 'Feature Selection - High Signal' -> f1 of 1 = 0.5965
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

every score of every try: .iterate/runs/<id>/leaderboard.csv
beside it: leaderboard_by_label.csv, leaderboard_by_group.csv, evals.json and eval_builder.ipynb

stopped: max_iterations
operating: no API fees on ollama gemma4:12b, 85 harness calls, 625k tokens in and 11k out, 35 min in calls; by role and experiment: iterate cost a41547aa
best: Balanced Class Weights (f1 of 1 = 0.5965, +0.0289 vs baseline)
serving: about $6.13 a month at 1,000 requests an hour on aws t4g.micro, prices: aws refreshed 2026-12-27 (us-east-1), gcp shipped 2026-12-22 (us-central1)
  basis: boosting pipeline (HistGradientBoostingClassifier) on 19 features
```

The f1 is about `Churn = 1`, the customers who leave. The winner finds more of them
(238 of 374, up from 191) and is right less often when it says one will leave
(238 of 424, down from 191 of 299); its accuracy fell. What it costs is in the second table:
78 more loyal customers are taken for leavers, 70 of them on a monthly contract. Every
number is in `leaderboard.csv`, `leaderboard_by_label.csv` and `leaderboard_by_group.csv` in
the run's folder, how the tries were judged in `evals.json` beside them, and what the Eval
Builder ran in its own Python in `eval_builder.ipynb`.

Then open `.iterate/runs/<run_id>/best.ipynb`: the winning session as a runnable
notebook, with the hypothesis, every staged cell and its real output, the dead
ends labeled, and the findings.

Useful flags: `--yes` (start without the question), `--metric f1_macro` (your own
main score), `--max-iterations N`, `--patience N`, `--until 30m`,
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
