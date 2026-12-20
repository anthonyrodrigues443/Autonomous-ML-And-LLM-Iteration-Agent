# Tweet irony: prompt iteration

Binary text classification on tweets. The agent writes a prompt that decides whether
a tweet is ironic, measures it on training rows, reads what it got wrong, and
rewrites it. The starting prompt and every prompt it submits are scored on the whole
sealed holdout, whose answers the session never sees.

It is the dataset of v0.5's certification run, picked for its headroom, and of
v0.7's live prompt checks. A minimal prompt built from the task line scored 0.7372
f1 on the holdout with gemma4:12b, and 0.7080 to 0.8421 with the paid models below.
The best tuned prompt below scored 0.8379, on claude-sonnet-5-5.

## Get the data

```bash
cd examples/tweet_irony
python prepare.py
```

The tweets are not in this repo. Their license is unknown (see the end of this
page), so `prepare.py` fetches them: the first 1,200 rows of the `train` split of the
`irony` config of `cardiffnlp/tweet_eval`, from Hugging Face's rows API, 100 rows a
request, no account needed. It writes `data.csv` with two columns, `tweet` and
`verdict`, and the verdict is `ironic` or `not ironic`. `python prepare.py --rows N`
takes the first N rows instead; the numbers on this page are for 1,200.

On 2026-12-20 the script rebuilt, byte for byte, the file the runs on this page read:
1,200 rows, 607 ironic and 593 not ironic, sha256
`23e60ad1f75ea8b700a70fd767690c5a7ba606c82d96c40bbe3522667be00fa7`. Built with the
default 1,200 rows, a copy with another hash means the source has changed, and these
numbers are not for it.

`data.csv` is gitignored. `prepare.py` is the tracked, reproducible artifact.

## What the prep does, and why

**The label hashtags are gone, and the script checks.** By the script's own note,
SemEval built this set from tweets tagged #irony, #sarcasm or #not, then removed
those tags. A tag left in would let a prompt score by reading it, so `prepare.py`
refuses to write `data.csv` if any row still holds `#irony`, `#sarcasm`,
`#sarcastic` or `#not`, in any case. Its rebuild on 2026-12-20 wrote the file, so
none of the 1,200 rows does.

**0/1 becomes words.** The model reads its answer options, and `ironic` carries
meaning that `1` does not.

**Nothing is resampled.** The 1,200 rows are 607 ironic and 593 not ironic, close to
even as the source comes, and a forced balance would be a different set from the one
the benchmark reports.

**One tweet, one line.** Line breaks and runs of spaces inside a tweet become single
spaces.

**The rows API, not the parquet file,** so the script needs the network and no
parquet engine.

## Run it

```bash
iterate run --data data.csv --target verdict \
  --task "decide whether this tweet is ironic" \
  --metric f1 --backend ollama --model gemma4:12b
```

With no list of providers saved by `iterate setup`, that is the free run: gemma4:12b
on Ollama runs the loop and is also the model whose prompt is tuned. Every run on
this page passed `--backend ollama --model gemma4:12b`. Leave them out and the run
uses the harness `iterate setup` saved, else Ollama with qwen3:14b, which scored
lower here: 0.6420 against gemma4:12b's 0.7664 on the first 100 training records.

To tune a paid model, name it and its provider, and cap what its calls cost. Its key
comes from your shell (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`) or from `iterate setup`,
and a Claude model needs `pip install 'iterate-ai[anthropic]'` (or pass `--install`):

```bash
iterate run --data data.csv --target verdict \
  --task "decide whether this tweet is ironic" --metric f1 \
  --backend ollama --model gemma4:12b \
  --target-backend anthropic --target-model claude-haiku-5-5 --tuning-budget 3
```

To let iterate pick the model, pass `--providers anthropic,openai` and a
`--tuning-budget` in place of `--target-backend` and `--target-model`, or narrow the
pick to a few names with `--target-model a,b,c`. The [main README](../../README.md)
says how the pick works.

## Runs on record

Every number here comes from the kept log of a live run on this file, made between
2026-12-09 and 2026-12-12 on that day's v0.7 code, before the release. The screen,
the settings search and the switch were built across those days, so the release
prints other lines than some of these runs did. gemma4:12b on Ollama ran the loop
each time, and every run was judged on the same 240 holdout records: iterate seals
240 of the 1,200 rows with a fixed seed. Each row is one run. Asked twice, one OpenAI
setting's score moved by up to 0.045 f1 on 100 training records, in a free replay of
recorded runs, so a small gap between two rows can be noise.

**Free, on gemma4:12b.** No API fees, and gemma4:12b was the model under test each
time.

| date | the run | iterations | holdout f1, start to best | minutes |
|---|---|---|---|---|
| 2026-12-09 | gemma4:12b, the harness's own model | 1 | 0.7372, no gain (0.7328) | 26 |
| 2026-12-10 | `--providers ollama`: gemma4:12b picked over qwen3:14b | 1 | 0.7372 to 0.7550 | 56 |
| 2026-12-11 | the same, with the settings search | 1 | 0.7372 to 0.7568 | 59 |
| 2026-12-12 | the same, 3 iterations, a switch to qwen3:14b tried | 3 | 0.7372 to 0.7542 | 89 |

At temperature 0 the starting prompt scored 0.7372 all four times, and the screen
gave gemma4:12b 0.7664 and qwen3:14b 0.6420 on the first 100 training records all
three times. The two later runs left thinking out on both models: one experiment
with it would have run past a session's 30 minutes. The switch asked gemma4:12b's
best prompt of qwen3:14b, which scored 0.6750 on the holdout, so the run stayed.
Priced as models you host, the runs put either one at about $383.98 a month for one
AWS g4dn.xlarge GPU box, and say that whether one box serves 1,000 requests an hour
is not estimated.

**Paid.** The tuning spend is what the run paid the models under test, screens
included, against its `--tuning-budget`. The serves for column is the best prompt's
price a month at 1,000 requests an hour, from the tokens it used on the holdout, at
that day's live price; where no prompt beat the start, it is the starting prompt's
price from the model screen or the settings search, on the training records it asked.

| date | model under test | iterations | holdout f1, start to best | tuning spend | serves for, a month | minutes |
|---|---|---|---|---|---|---|
| 2026-12-09 | openai gpt-4.1-mini, named | 4 | 0.7578 to 0.7881 | $0.668 of $3 | $60.30 | 64 |
| 2026-12-09 | anthropic claude-haiku-5-5, named, thinking off | 5 | 0.7080 to 0.7845 | $0.667 of $3 | $65.05 | 74 |
| 2026-12-09 | anthropic claude-sonnet-5-5, named | 1 | 0.8185 to 0.8379 | $3.23 of $6 | $1,471.45 | 11 |
| 2026-12-10 | anthropic claude-opus-5-5, picked from 10 models of both providers, none named | 2 | 0.8365, no gain | $14.56 of $15 | $2,826.56, the start | 43 |
| 2026-12-11 | openai gpt-6.1-terra, named; the settings search picked effort low | 1 | 0.8125, no gain | $0.791 of $2 | $287.20, the start | 12 |
| 2026-12-11 | anthropic claude-haiku-5-5, named; the settings search picked effort high | 1 | 0.7967 to 0.8088 | $0.428 of $2 | $122.65 | 17 |
| 2026-12-11 | openai gpt-6-luna at effort max, picked from three named models (1) | 1 | 0.7881 to 0.8031 | $0.177 of $3 | $73.50 | 16 |
| 2026-12-12 | openai gpt-4.1-mini, picked over claude-haiku-4-5, which a switch then tried | 3 | 0.7364 to 0.7619 | $0.743 of $3 | $50.66 | 18 |

(1) claude-haiku-5-5, gpt-6-luna and gpt-4.1-mini. It read a copy of the 2026-12-10
run's answers, so the passes that run had made cost it nothing.

Minutes run from the first to the last time stamp in each log. The last row's switch
asked gpt-4.1-mini's best prompt, unchanged, of claude-haiku-4-5: 0.7660 against
0.7619 on the holdout, then 0.6813 against 0.7563 on training rows 200 to 300, so the
run stayed. A prompt's score belongs to the model and setting it was tuned on; asked
of another model, it can move either way. The gpt-4.1 and gpt-4o models shut down on
2027-01-14 (OpenAI's date in these logs), so since 2026-12-15 a run that picks its
model leaves them out unless `--target-model` names them.

### A paid screen of ten models

On 2026-12-10 a run with both providers allowed and no model named screened ten
models on the same 100 training records, checked the top 2 on 100 more, and picked by
score:

```
chosen: anthropic claude-opus-5-5, 0.8911 on the first 100 records and 0.8670 over both chunks; runner-up anthropic claude-sonnet-5-5, 0.8462 on the first 100 records and 0.8230 over both chunks
serving the starting prompt a month at 1,000 requests an hour: anthropic claude-opus-5-5 about $2,826.56, anthropic claude-sonnet-5-5 about $1,587.02. Chosen on score alone: cost only breaks a tie
no --serving-budget: --serving-budget 2900 would hold every tuned prompt to about what this one costs to serve
```

Its leaderboard, each model at the setting it starts at:

| model | f1 on the first 100 records | the starting prompt serves for, a month |
|---|---|---|
| anthropic claude-opus-5-5, picked | 0.8911, then 0.8670 over both chunks | $2,826.56 |
| anthropic claude-sonnet-5-5 | 0.8462, then 0.8230 over both chunks | $1,587.02 |
| anthropic claude-opus-4-6 | 0.8393 | $3,149.95 |
| openai gpt-4.1-mini | 0.7629 | $49.06 |
| anthropic claude-opus-5 | 0.7586 | $2,748.45 |
| openai gpt-4.1 | 0.7500 | $245.28 |
| openai gpt-4o-mini | 0.7191 | $18.40 |
| anthropic claude-haiku-5-5, thinking off | 0.6593 | $55.04 |
| anthropic claude-sonnet-5 | 0.6582 | $1,198.66 |
| openai gpt-4o | 0.5479 | $306.60 |

That list is not what a run is offered today. It left out OpenAI's models that think,
which a later build lets in, and the gpt-4.x models now leave a run that picks, as
above. Haiku 5.5 scores higher when it thinks: in the 2026-12-11 settings search
claude-haiku-5-5 scored 0.7677 at effort high and 0.6374 with thinking off.

### A serving budget, on record

No pair of the runs above shows a serving budget changing which model a run picks;
the two pairs in the next section do. One pair above shows it changing the setting of
a named model. On 2026-12-11 claude-haiku-5-5 was named with `--tuning-budget 2` and
one iteration, and with no serving budget its settings search picked effort high:

```
  anthropic claude-haiku-5-5 (effort high): 0.7677, 0.7700 both chunks on 200 records; 200 calls, $0.0294; 190 tokens out a record; serves for about $103.94 a month  (chosen)
  anthropic claude-haiku-5-5 (effort medium): 0.7629, 0.7677 both chunks on 200 records; 200 calls, $0.0266; 165 tokens out a record; serves for about $94.65 a month
```

Its tuned prompt reached 0.8088 on the holdout and serves for about $122.65 a month.
The same command with `--serving-budget 100` ran later that day, on a later build of
the code, from a copy of the first run's answers, so most of its settings passes cost
nothing:

```
  anthropic claude-haiku-5-5 (effort medium): 0.7629, 0.7716 both chunks on 199 records; 0 calls, $0.00; 165 tokens out a record; serves for about $94.65 a month  (chosen)
  left out: anthropic claude-haiku-5-5 (effort high), no call: serves for about $103.94 a month at 1,000 requests an hour at the tokens its pass averaged a record, above your --serving-budget of $100
no candidate beat the baseline.
over the serving budget this run, trained, over the budget, never the winner: Baseline Evaluation ($119 against $100)
```

Its starting prompt at effort medium scored 0.8000 on the holdout. The one tuned
prompt scored 0.7929, under the start, and would serve for about $119 a month, so it
was stamped over the budget as well. The setting was picked at the starting prompt's
price; a tuned prompt can cost more to serve, and then the budget stamps it.

## With and without a serving budget

This is v0.7's prompt pair: one command run twice, the second with
`--serving-budget 100` added, to see a budget change which model a run picks. Both
runs were made on 2026-12-20, one after the other, on commit fe44953 (the same code
as main ceeafaa). Start to end, run A took 20 minutes and run B 16.

```bash
iterate run --data data.csv --target verdict \
  --task "decide whether this tweet is ironic" --metric f1 \
  --backend ollama --model gemma4:12b \
  --providers anthropic,openai \
  --target-model claude-sonnet-5-5,gpt-6.1-terra,gpt-6-luna,claude-haiku-5-5 \
  --tuning-budget 8 --max-iterations 1
```

Run B is the same line with `--serving-budget 100` added. Both ran as shown, on the
`data.csv` this page builds, with `--plain` and a memory file of their own added.

**Run B is not a fresh run.** It starts from a copy of run A's answer cache, with run
A's spend records deleted, and a memory of its own. So the screen passes both runs
make read the same answers, and a pass run B reads from that copy costs it nothing.
That pass is still priced, and still held to the $100 budget. Each run's one
experiment writes its own prompts. Run B's tuning spend, $0.212, is what it paid on
top of run A's answers: 7 of its 11 probes and its 7 first screen passes were read
from the copy and spent nothing. A fresh run B was not made, so what it would cost
on its own is not measured.

Under a serving budget the screen's choice line still ends "Chosen on score alone:
cost only breaks a tie". The budget acts first, by leaving models out, and the score
picks among the models left.

What run A printed, with no serving budget. Its one experiment scored 0.8421 on the
holdout, the same as the starting prompt, because it submitted that prompt unchanged
(its `prompts.yaml` lists the two with the same words), so the run printed no `best:`
or `serving:` line:

```
chosen: anthropic claude-sonnet-5-5, 0.8269 on the first 100 records and 0.8325 over both chunks; runner-up openai gpt-6.1-terra (thinking off), 0.8211 on the first 100 records and 0.8042 over both chunks
serving the starting prompt a month at 1,000 requests an hour: anthropic claude-sonnet-5-5 about $1,468.41, openai gpt-6.1-terra (thinking off) about $197.74. Chosen on score alone: cost only breaks a tie
settings: chosen anthropic claude-sonnet-5-5 (between tool calls, effort low), thinks only between tool calls, up to 512 tokens: 0.8738 on the first 100 records and 0.8447 over both chunks; runner-up anthropic claude-sonnet-5-5 (effort low), 0.8431 on the first 100 records and 0.8365 over both chunks; a setting of anthropic moved from itself by up to 0.039 f1 on 100 tweet_irony records (4 pairs) and 0.002 on 200 (1 pair), on recorded runs that asked one setting twice, replayed free
serving the starting prompt a month at 1,000 requests an hour: anthropic claude-sonnet-5-5 (between tool calls, effort low) about $1,434.61, anthropic claude-sonnet-5-5 (effort low) about $1,052.67. Chosen on score alone: cost only breaks a tie
no --serving-budget: --serving-budget 1500 would hold every tuned prompt to about what this one costs to serve
tuning spend: $3.81 on anthropic claude-sonnet-5-5, 1,946 calls, 986k tokens in and 184k out, calls to the model under test
  and 900 calls, $0.229, to probe, screen and search 3 other models before this one was chosen; $4.04 of $8 in all
no candidate beat the baseline.
```

Its settings search also left out three Sonnet 5.5 settings, effort medium, effort
high and effort medium between tool calls, that the rest of the $8 tuning budget
could not carry. Its screen, as the run's last lines list it:

```
model screen, f1 on the 100 of the first 100 training records every model answered, and for the top 2 over both chunks:
  anthropic claude-sonnet-5-5: 0.8269, 0.8325 both chunks on 200 records; 199 calls, $0.41; serves for about $1,468.41 a month  (chosen)
  openai gpt-6.1-terra (thinking off): 0.8211, 0.8042 both chunks on 200 records; 199 calls, $0.054; serves for about $197.74 a month
  openai gpt-6.1-terra (effort low): 0.8081; 99 calls, $0.041; serves for about $301.99 a month
  openai gpt-6-luna (thinking off): 0.7551; 99 calls, $0.00268; serves for about $19.77 a month
  openai gpt-6-luna (effort low): 0.7381; 99 calls, $0.00268; serves for about $19.77 a month
  anthropic claude-haiku-5-5 (effort low): 0.7308; 99 calls, $0.0117; serves for about $86.65 a month
  anthropic claude-haiku-5-5 (thinking off): 0.6374; 99 calls, $0.00743; serves for about $54.79 a month
```

What run B printed, with `--serving-budget 100`, its screen passes read from run A's
answers:

```
screen of openai gpt-6.1-terra (effort low) on the first 100 records: 0 calls, $0.00; left out: serves for about $301.99 a month at 1,000 requests an hour at the tokens its pass averaged a record, above your --serving-budget of $100
left out by the screen: anthropic claude-sonnet-5-5: serves for about $1,468.41 a month at 1,000 requests an hour at the tokens its pass averaged a record, above your --serving-budget of $100
left out by the screen: openai gpt-6.1-terra: serves for about $197.74 a month at 1,000 requests an hour at the tokens its pass averaged a record, above your --serving-budget of $100
settings search of anthropic claude-haiku-5-5 (effort high) on the first 100 records: 99 calls, $0.0136; left out: serves for about $100.05 a month at 1,000 requests an hour at the tokens its pass averaged a record, above your --serving-budget of $100
chosen: openai gpt-6-luna (thinking off), 0.7551 on the first 100 records and 0.7590 over both chunks; runner-up anthropic claude-haiku-5-5 (effort low), 0.7308 on the first 100 records and 0.7463 over both chunks
serving the starting prompt a month at 1,000 requests an hour: openai gpt-6-luna (thinking off) about $19.77, anthropic claude-haiku-5-5 (effort low) about $86.65. Chosen on score alone: cost only breaks a tie
settings: chosen openai gpt-6-luna (effort high), thinks first at effort high, up to 2,048 tokens: 0.8043 on the first 100 records and 0.8000 over both chunks; runner-up openai gpt-6-luna (effort medium), 0.8085 on the first 100 records and 0.7807 over both chunks; a setting of openai moved from itself by up to 0.045 f1 on 100 tweet_irony records (17 pairs) and 0.038 on 200 (6 pairs), on recorded runs that asked one setting twice, replayed free
serving the starting prompt a month at 1,000 requests an hour: openai gpt-6-luna (effort high) about $43.90, openai gpt-6-luna (effort medium) about $42.89. Chosen on score alone: cost only breaks a tie
tuning spend: $0.172 on openai gpt-6-luna, 2,680 calls, 572k tokens in and 231k out, calls to the model under test
  and 300 calls, $0.0391, to probe, screen and search 1 other model before this one was chosen; $0.212 of $8 in all
best: Baseline Evaluation (f1=0.7879, +0.0125 vs baseline)
serving: about $49.74 a month at 1,000 requests an hour on openai gpt-6-luna, within the $100 serving budget, prices: openai read live 2026-12-20
  basis: 213 tokens in and 94 out per record, measured on 240 holdout records
```

Run B's screen list at the end names only the four entrants the budget kept; the
models it left out are in its `left out by the screen` lines.

| | run A, no serving budget | run B, `--serving-budget 100` |
|---|---|---|
| model and setting picked | anthropic claude-sonnet-5-5, thinking only between tool calls, effort low | openai gpt-6-luna, thinking first at effort high |
| left out by the serving budget | nothing: it has no budget | claude-sonnet-5-5 ($1,468.41 a month); gpt-6.1-terra ($197.74, and $301.99 at effort low); claude-haiku-5-5 at effort high ($100.05) |
| holdout f1, start to best | 0.8421, no gain | 0.7753 to 0.7879 |
| serves for, a month at 1,000 requests an hour | $1,434.61, the starting prompt | $49.74 |
| tuning spend | $4.04 of $8 | $0.212 of $8, on run A's answers |

Side by side, run B's best prompt scored 0.0542 f1 lower on the holdout than run A's
(0.7879 against 0.8421) and serves for about $1,384.87 a month less ($49.74 against
$1,434.61). One run a side cannot say how much of that score gap the budget caused.
Run A's price is its starting prompt's, from the training records its settings
search asked, since no prompt beat it; run B's is its best prompt's, from the tokens
it used on the holdout. Haiku 5.5 at effort high missed the budget by 5 cents a month.

### The same, with no model named

The main README's headline run names no model: it reads both providers' lists of
models, leaves out what it cannot price or pay for, and screens the rest. Run U1 is
that line with a $3 tuning budget, and run U2 adds `--serving-budget 100`. Like run
B, run U2 starts from a copy of U1's answers with a memory of its own, so the screen
passes they share cost it nothing, and what a fresh U2 would cost is not measured
either. Both ran on 2026-12-20 right after run B, on the same commit. Start to end,
U1 took 16 minutes and U2 26.

```bash
iterate run --data data.csv --target verdict \
  --task "decide whether this tweet is ironic" --metric f1 \
  --backend ollama --model gemma4:12b \
  --providers anthropic,openai --tuning-budget 3 --max-iterations 1
```

Run U2 is the same line with `--serving-budget 100` added. Both also ran with
`--plain` and a memory file of their own.

U1 has no serving budget, but its $3 tuning budget still left the models dearest to
tune out before any probe, Sonnet 5.5 among them. What U1 printed, trimmed:

```
left out before any probe: openai gpt-4.1, gpt-4.1-mini, gpt-4o-mini, gpt-4o: shuts down 2027-01-14, within 30 days; name it in --target-model to try it
left out before any probe: anthropic claude-sonnet-5-5: needs about $4.60 for its probe, its screen, its baseline and its first experiment, and beside the others your --tuning-budget of $3 cannot carry it
settings search: every other setting was left out, so the model screen's choice stands
chosen: openai gpt-6-sol, 0.8485 on the first 100 records and 0.8265 over both chunks; runner-up openai gpt-5.1, 0.8400 on the first 100 records and 0.8060 over both chunks
serving the starting prompt a month at 1,000 requests an hour: openai gpt-6-sol about $395.48, openai gpt-5.1 about $339.81. Chosen on score alone: cost only breaks a tie
no --serving-budget: --serving-budget 400 would hold every tuned prompt to about what this one costs to serve
tuning spend: $1.01 on openai gpt-6-sol, 1,680 calls, 354k tokens in and 30k out, calls to the model under test
  and 1,702 calls, $0.473, to probe, screen and search 12 other models before this one was chosen; $1.48 of $3 in all
best: Baseline Evaluation (f1=0.8209, +0.0112 vs baseline)
serving: about $447.48 a month at 1,000 requests an hour on openai gpt-6-sol, prices: openai read live 2026-12-20
  basis: 216 tokens in and 18 out per record, measured on 240 holdout records
```

The `no --serving-budget` line prices the starting prompt; the tuned prompt serves
for more, $447.48 against $395.48.

What U2 printed, with `--serving-budget 100`, its screen passes read from U1's
answers, trimmed:

```
left out before any probe: anthropic claude-opus-5, claude-opus-4-8, claude-opus-4-7, claude-opus-4-6 (+1 more): even at its fewest tokens it serves for about $114.37 a month at 1,000 requests an hour, above your --serving-budget of $100
left out by the screen: openai gpt-6-sol: serves for about $395.48 a month at 1,000 requests an hour at the tokens its pass averaged a record, above your --serving-budget of $100
chosen: openai gpt-5.4-nano (effort low), 0.7863 on the first 100 records and 0.7627 over both chunks; runner-up openai gpt-5.6-luna (effort low), 0.7660 on the first 100 records and 0.7312 over both chunks
settings: chosen openai gpt-5.6-luna (effort high), thinks first at effort high, up to 2,048 tokens: 0.8000 on the first 100 records and 0.7937 over both chunks; runner-up openai gpt-5.4-nano (effort medium), 0.8070 on the first 100 records and 0.7598 over both chunks; a setting of openai moved from itself by up to 0.045 f1 on 100 tweet_irony records (17 pairs) and 0.038 on 200 (6 pairs), on recorded runs that asked one setting twice, replayed free
serving the starting prompt a month at 1,000 requests an hour: openai gpt-5.6-luna (effort high) about $89.06, openai gpt-5.4-nano (effort medium) about $92.64. Chosen on score alone: cost only breaks a tie
the settings search chose openai gpt-5.6-luna (effort high) over the model screen's openai gpt-5.4-nano
tuning spend: $0.227 on openai gpt-5.6-luna, 1,787 calls, 372k tokens in and 127k out, calls to the model under test
  and 400 calls, $0.0512, to probe, screen and search 1 other model before this one was chosen; $0.278 of $3 in all
best: Baseline Evaluation (f1=0.8000, +0.0101 vs baseline)
serving: about $95.36 a month at 1,000 requests an hour on openai gpt-5.6-luna, within the $100 serving budget, prices: openai read live 2026-12-20
  basis: 219 tokens in and 72 out per record, measured on 240 holdout records
```

| | run U1, no serving budget | run U2, `--serving-budget 100` |
|---|---|---|
| model and setting picked | openai gpt-6-sol, thinking off | openai gpt-5.6-luna, thinking first at effort high |
| left out by the serving budget | nothing: it has no budget | before any probe, three Claude Fable models, five Claude Opus models, gpt-5.5, gpt-5.6-sol and three astra models, each over $100 even at its fewest tokens; at the screen, gpt-6-sol ($395.48), gpt-5.4 ($527.21), gpt-5.6-terra ($421.76), gpt-6.1-terra ($197.74), gpt-5.4-mini ($158.16), gpt-5.1 ($339.81) and gpt-5.2 ($415.03); in the settings search, gpt-5.4-nano at effort high ($106.91) and gpt-5.6-luna at effort xhigh ($110.64) |
| holdout f1, start to best | 0.8097 to 0.8209 | 0.7899 to 0.8000 |
| serves for, a month at 1,000 requests an hour | $447.48 | $95.36 |
| tuning spend | $1.48 of $3 | $0.278 of $3, on run U1's answers |

Side by side, run U2's best prompt scored 0.0209 f1 lower on the holdout than run
U1's (0.8000 against 0.8209) and serves for about $352.12 a month less ($95.36
against $447.48), both priced from the tokens each best prompt used on the holdout.

**What the two pairs show, and what they do not.** In both, the serving budget
changed the model the run picked: claude-sonnet-5-5 became gpt-6-luna with four
models named, and gpt-6-sol became gpt-5.6-luna with none named. Each time the
budget run's best prompt scored lower on the holdout and costs less a month to serve.
Each pair is one run a side, on 1,200 tweets judged on 240, on one day, so it is not
a benchmark, and it cannot split that score gap between the budget and chance. Run B
and run U2 read their twin's answers, so the screen scores they share are the same
answers asked once, not a second draw. A setting asked twice moved by up to 0.045 f1
on 100 records, by the replay these runs print, so a gap that small between two rows
can be noise.

## Source

[cardiffnlp/tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) on
Hugging Face, `irony` config, `train` split: the tweets of SemEval-2018 Task 3A, as
`prepare.py` names them. No account needed.

**License:** the Hugging Face card of `cardiffnlp/tweet_eval` lists it as unknown
(read 2026-12-20). So this repo holds none of the tweets: `prepare.py` fetches them to
your machine, and `data.csv` stays out of git.
