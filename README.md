# iterate

**Autonomous research-aware iteration agent for ML models and LLM prompts.**

[![PyPI](https://img.shields.io/pypi/v/iterate-ai)](https://pypi.org/project/iterate-ai/)
[![CI](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/iterate-ai)](https://pypi.org/project/iterate-ai/)
[![License](https://img.shields.io/github/license/anthonyrodrigues443/Autonomous-ML-And-LLM-Iteration-Agent)](LICENSE)

```bash
pip install iterate-ai

# your CSV, your target column, your metric. LLM runs on local Ollama ($0)
# or any OpenAI-compatible endpoint. Full setup: Quick start below.
iterate run --data examples/churn_tabular/data.clean.csv --target Churn
# (--metric is optional now: omit it and the agent picks one from your data, and says why)

# the same loop on an LLM prompt: a labelled eval set plus one line saying what the job is
# (python examples/toxicity_jigsaw/prepare.py builds that eval set first, no account needed)
iterate run --data examples/toxicity_jigsaw/data.csv --target label \
            --task "decide whether this Wikipedia comment is toxic"

# the same loop on images: a CSV of image paths and labels, or a folder laid out however it came
# (python examples/flowers102/prepare.py builds that CSV first, no account needed)
iterate run --data examples/flowers102/data.csv --target label --metric accuracy
iterate run --data path/to/your_image_folder      # no --target: the labels are found for you
```

`iterate` runs an autonomous experiment loop on your ML problem. The agent **writes and runs its own training code**, cell by cell, in a live Jupyter kernel: a Supervisor reads the run history and briefs one experiment, a coding agent executes it against real cell outputs and real tracebacks, a Summarizer distills every finished notebook so the next one inherits what worked and what failed. In v0.3 you **talk to it while it runs**: a terminal UI streams the session as a live transcript (syntax-highlighted cells, scores, briefs) over a pinned input box, and anything you type in plain English becomes a question answered from the run's notebooks, a steer for the current experiment, or a standing rule every later experiment respects. In v0.5 the same loop iterates an **LLM prompt**: give it a labelled eval set and one line saying what the job is, and the agent writes a prompt, measures it, reads what it got wrong, and rewrites it. In v0.6 it trains an **image model**: give it a folder of images or a CSV of image paths, and the run starts from a plain CNN trained from zero, then the agent fine-tunes pretrained backbones or writes its own torch code, for classes or for numbers. Every submission is scored on a sealed holdout, every attempt persists in memory, and the winner ships as a runnable notebook, or as `prompts.yaml` on a prompt run. 2,163 unit tests across 75 files; CI runs 2,115 of them on every push, and the other 48 need torch or a Mac.

| v0.6 today | On the roadmap |
|---|---|
| **It trains image models, on the same loop.** Point `--data` at a folder of images laid out however it came, or at a CSV of image paths, and the run starts from a plain CNN trained from zero; the agent then fine-tunes pretrained backbones or writes its own torch code. Classes and numbers, scored on the same sealed holdout a table gets, delivered as a runnable notebook | Cost-to-serve recommendations (v0.7) |
| **It iterates LLM prompts, not only models.** Pass `--task` with a labelled eval set and the agent writes a prompt, measures it on training rows, reads the misses, and rewrites it. Classification and regression, scored on the same sealed holdout a model gets, delivered as `prompts.yaml` | Inferred inputs + MCP auto-discovery (v0.9) |
| **You no longer pick the metric.** Omit `--metric` and the agent reads your data, searches the literature, and chooses one, then tells you why. An explicit choice always wins | One-sentence input (v1.0) |
| **A Critic reviews every experiment for leakage**, so a pipeline that fits on the holdout does not get to bank its score; **a Researcher grounds proposals in real papers** (OpenAlex + arXiv, no API key), citing work it actually retrieved | |
| A deterministic guard stack converts weak-model waste and outranks everything else: a user steer can shape a brief but never bypass a gate, and no agent can overturn a guard; talk to the run while it runs; winner ships as a runnable notebook | |

## Why I built this

I kept seeing the same failure mode on small AI teams. A model or a prompt ships, and under delivery pressure nobody iterates on it again, so it sits in production for months while baselines move on. Experiments get re-run because nobody wrote down why they failed the first time. Teams pay frontier-model prices because nobody checked whether a cheaper model with a better prompt would do the job. `iterate` is the institutional memory, research desk, and experiment runner those teams don't have time to build.

> **How this gets built:** [WORKFLOW.md](WORKFLOW.md) (the method) · [DECISIONS.md](DECISIONS.md) (every call I made against the AI's default) · [BUILD_LOG.md](BUILD_LOG.md) (the daily trail)

---

## The full pitch

> Every YC batch ships 200+ AI startups with 2-3 engineer teams. Under shipping pressure, two things break: nobody re-iterates models against new baselines, and LLM prompts sit in production for months untouched. Engineers re-run failed experiments because nobody logged why. Teams pay frontier-model prices because nobody tested whether a smaller model with a better prompt would do the job for a fraction of the cost.
>
> AutoML brute-forces. Experiment trackers only log. Prompt evals only evaluate. AIDE iterates Kaggle problems once. `iterate` is being built as the system that runs an autonomous, literature-aware, memory-persistent improvement loop on **ML models, DL/vision models, AND LLM prompts** in production, optimizing for the best model you can actually **afford to serve**. That is the v1.0 vision; the releases below get there one dial at a time.

---

## Status

**v0.6 released: the same loop now trains image models.** v0.1 proved the autonomous loop, v0.2 made the agent write and run its own code, v0.3 put you in the loop without stopping it, v0.4 made `--metric` optional and added a Researcher and a Critic, v0.5 added LLM prompts as the second problem type, and v0.6 adds the third: images. Pass a folder of images or a CSV of image paths, and the run starts from a plain CNN trained from zero, then the agent fine-tunes pretrained backbones through a `fit()` helper or writes its own torch code, for classes and for numbers, scored on the same sealed holdout a table is. The honest floor: on a local 12B the agent mostly steers `fit()` (backbone, image size, learning rate, epochs, augmentation) and rarely writes torch of its own, and an image run is tens of minutes on a laptop GPU, not seconds. Behind every release there is an eval suite with a measured ceiling per dataset, so a flat result reads as a miss or as an exhausted problem instead of a guess.

**Agent-first:** the autonomous loop landed at v0.1, not as a late-stage add-on. Two dials turn release to release: the inputs you must give *shrink* (toward one-sentence input) and the problem types *grow* (tabular, then prompts, then DL/vision).

| Release | Phase | Status |
|---|---|---|
| v0.1 | **The agentic loop**: Proposer + Orchestrator + Terminator + Memory + CLI, first autonomous tabular run | shipped |
| v0.2 | **Sandboxed code-gen + the multi-agent cell-by-cell system** (Supervisor, coding agent, Summarizer) + notebook deliverable + the deterministic guard stack | shipped |
| v0.3 | **Interactive runs**: terminal UI (live transcript + input box), plain-English chat with queued delivery, pause / resume / stop, notebook Q&A, standing rules | shipped |
| v0.4 | **Researcher + Critic specialists**: literature-grounded proposals with real citations, leak review before a score banks; agent picks the metric + starting model; probability metrics | shipped |
| v0.5 | **`PromptTarget`: agentic prompt iteration** — you give a labelled eval set and a one-line task, the agent writes a prompt, reads what it got wrong, and rewrites it. Classification **and** regression, scored on a sealed holdout | shipped |
| v0.6 | **`DLModelTarget`: an image folder or a CSV of image paths runs the same loop a table does.** A plain CNN baseline, then briefed experiments that fine-tune pretrained backbones or write their own torch code, for classes and numbers, scored on a sealed holdout. **The winner is saved: `best_model.pt` plus a three-line loader**, and `best.ipynb` really runs again. **You can say what the network should be**: `layers=`, `head=` and `drop_stages=` on `fit()`, from a research finding or typed into a running run. GPU compatible: Apple (MPS) and NVIDIA (CUDA), with CPU as the fallback. Run live with a local 12B. | shipped |
| v0.7 | **Cost-constrained recommendation.** Give a serving budget and the run recommends the best-scoring model you can afford to run: the budget is a hard wall on what it costs to serve the winner, never a weight on the score; machine prices come from the clouds' own lists, read by `iterate prices refresh` (GCP's with a free Google key) and Azure's also in the background at the start of a run with `--cloud azure` once its copy is a day old, else from the rows shipped with the package, dated 2026-09-25; the Researcher names models with no cost in the question and the Pricer says which fit, back and forth until one does. On a prompt run the budget picks the model and its call settings too: the priced models of the providers you allow, those over the budget dropped, the starting prompt tried on each, the settings of the best two searched, and the winner tuned, all under `--tuning-budget`; the pair can change during the loop, when a tuned prompt does better at another (model, setting) of that leaderboard on the holdout and then on training rows neither was picked on; and the run delivers the model, its settings and the prompt together, because a prompt is best for the model and settings it was tuned on. Every winner leaves with a serving profile (cheapest machine or API, monthly cost, requests an hour, where each number came from), plus `iterate cost` and the cheaper prompt runs promised in v0.5: every prompt ranked on the same balanced sample (100 training records or 10%, whichever is more) and only the top 2 checked on as many rows again, so the same tuning budget tries more prompts | in progress, release Tue 2026-12-22 |
| v0.9 | Infer features/target from the data + a description; **MCP discovery** of the data/code itself (absorbs the v0.8 milestone) | planned |
| v1.0 | One-sentence input + multi-backend benchmark + read-only dashboard + docs + launch (absorbs the v0.10 milestone) | planned |

---

## What it does

You give it a prepared CSV, the target column, and a metric. The agent does the rest: builds its own baseline, then runs one briefed experiment per iteration, cell by cell, against a sealed holdout it never sees. The split is yours if you want it to be: pass `--train` and `--holdout` instead of `--data` and the holdout is sealed exactly as you gave it, its rows shuffled once so their order cannot carry a label. Since v0.6 the data can be images too: a folder laid out however it came, a CSV of image paths, or your own `--train` and `--holdout` pair goes through the same loop, from a plain CNN baseline to fine-tuned pretrained backbones and the agent's own torch code ([What v0.6 adds](#what-v06-adds-images-same-loop)).

What a live run looks like:

```
coder[iter-04]: cell 6 ok (1.7s, 4/300s budget)
coder[iter-04]: cell 7 error: NameError: name 'Xb_cat' is not defined
coder[iter-04]: cell 8 ok (0.1s, 5/300s budget)
agent loop: iteration 4 'Model Swap - XGBoost' -> f1=0.6312

                        Run summary
 iter   model                              f1   delta vs baseline
 base   baseline                       0.5676                   -
    1   Baseline Model                 0.6251             +0.0575
    2   Class Weight Balancing         0.6251             +0.0575
    3   Hyperparameter Tuning          0.6279             +0.0603
    4   Model Swap - XGBoost  <- best  0.6312             +0.0636
    ...
best: Model Swap - XGBoost (f1=0.6312, +0.0636 vs baseline)
```

Each iteration is a real R&D session, not a script dump:

1. The **Supervisor** compresses everything tried so far into a two-line brief: the banked best (exact config, threshold, components), the known dead ends, and exactly ONE new move to try.
2. The **coding agent** rebuilds the carried best, applies the brief's one change, measures it like-for-like on a validation split, and submits only what it can defend. Errors are debugged from real tracebacks, cell by cell.
3. The **Summarizer** digests the session (what helped, what hurt, the takeaway), so run 7 knows what run 3 learned.
4. The harness scores the submission on the sealed holdout and saves the notebook immediately. Ctrl-C keeps everything already earned.

**The harness is the moat, not the model.** Every fact in a brief is machine-derived from the actual banked code, never LLM recall. A stack of deterministic guards catches the failure modes weak models actually produce: briefs that re-commission already-banked work, submissions byte-identical to earlier ones, briefed changes that never reached a line of code, sessions that die without submitting (a floor submission banks automatically). Each guard exists because a live forensic run demonstrated the failure it prevents; the stack was validated across 21 instrumented runs on a local 12B model, which ties its all-time best score inside the guarded loop.

**Deliverables.** The winner is exported as `best.ipynb`: a runnable, annotated notebook of the actual winning session (hypothesis, staged cells with their real outputs, dead ends labeled, findings). Open it from the run folder and Run All really runs: the three files the session read are written beside it, and a cell that errored in the session is tagged so Jupyter carries on past it. `--notebooks all` keeps one notebook per iteration: the full research journey, kept for reading rather than for running. An image run also saves the winning network as `best_model.pt`, the one that was scored, and three lines load it in your app (see "Use the model" below). Every experiment also persists in `.iterate/memory.db`, so the next run builds on this one.

---

## What v0.3 adds: you, in the loop

On a terminal, `iterate run` now opens an interactive session view: the run streams as a live transcript (each executed cell as a syntax-highlighted block with its status, seconds, and budget; briefs and scores as styled rows) above an input box that is always yours. Type anything, anytime, in plain English:

- **Questions** ("did we complete an iteration?", "why did iteration 3 fail?") get answered by the Supervisor from the run's actual recorded notebooks, not from model recall.
- **Instructions** ("try a smaller learning rate") reach the RUNNING session at its next cell, and the next brief sees them too. "next run, try catboost" waits for the next experiment.
- **Standing rules** ("from now on, never use lightgbm") are carried into every later experiment's planning, capped and lean.
- **`pause` / `resume`** park and continue the run at the next cell boundary, kernel kept alive (e2b leases included) and every clock suspended. **`/stop`** (or a double Ctrl-C) quits immediately and still prints the run summary of everything finished so far; a single Ctrl-C winds down gracefully first (the in-flight attempt banks its floor). Type **`/`** for the command palette: arrow keys move, Enter completes into the input box, a second Enter sends.

Messages queue while a cell or an LLM call is in flight; you get an instant ack saying when they will land. The message routing is decided by the Supervisor but EXECUTED by the harness, and the guard stack outranks chat: a steer can shape a brief, it can never re-commission banked work, unseal the holdout, or bypass a gate. `--plain` keeps the classic scrolling output (chat still works, line by line); piped, scripted, CI, and backgrounded runs behave exactly as before, non-interactive.

---

## What v0.5 adds: prompts, same loop

A prompt eval set is a CSV like any other: input columns plus one column holding the right answer. Pass `--task` and the run switches to prompt iteration. Nothing about the loop changes. The Supervisor still briefs one change per experiment, the coding agent still measures like for like, the Critic still reviews, the Summarizer still hands on what was learned. What changes is what a cell does: one model call per record instead of one fit.

- **The harness owns the model call.** Inside a session the agent writes the prompt and calls `ask(prompt, rows)`; it cannot change the model, the temperature or the endpoint between experiments, so two experiments differ by the prompt and nothing else. The allowed answers are a tool schema built from the label set, so an answer outside it cannot happen. `evaluate(answers, truth)` scores with the run's metric, and `submit(prompt)` runs it over the holdout and writes the predictions and the prompt together.
- **The holdout is sealed the same way.** Training rows are written with answers, holdout rows without, and holdout rows never enter the session. Few-shot examples can only come from training rows, and only from `EXAMPLES`, the ones no prompt is ranked on.
- **Every prompt is ranked on the same balanced sample.** `rank(prompt)` scores it on `SAMPLE`: 100 training records or 10% of them, whichever is more, drawn in a seeded order that keeps every label's share and grown until it holds 5 of every label, checked against the whole training set before any call. Each prompt is asked on the sample only, and the line it prints gives its score and its place so far. `best()` takes the top 2 by that score, asks both on the next rows of the same order, as many again, and returns the one that scores higher on all of them; a tie keeps BASE, or the prompt ranked earlier. `submit(best())` sends it to the holdout; `submit` handed any other ranked prompt runs the same check first and sends its winner, saying so. 960 training rows rank on 100 and check on 200; 10,000 rank on 1,000 and check on 2,000. On a slow model `rank` and `best` stop before the cell's time limit and go on from the cached answers when the cell is sent again, a kernel restart included; near the session's end they decide on the rows they have.
- **Classification and regression.** A closed set of labels is scored with f1, accuracy and the rest; a numeric answer (a rating, a score on a scale) with rmse, pearson, spearman or kendall. Free text is refused rather than scored, unless you pass `--allow-free-text` and accept exact-string matching.
- **Every candidate is judged on the whole holdout.** The baseline and every experiment's submit are scored on all of it, so the winner's score in `prompts.yaml` is the number to quote, and no re-score runs at the end. `--loop-holdout N` scores each candidate on only N holdout records, the same every time, and re-scores the winner on the whole holdout; then `best_score_on_full_holdout` is the number to quote.
- **`prompts.yaml` is the deliverable.** Every version, what changed, its score, and `best: true` on the one to put in production. Written by the harness, never by the agent.

```bash
iterate run --data eval.csv --target label --task "decide whether this ticket is urgent"
iterate run --data eval.csv --target label --task "..." --prompt-file current_prompt.txt   # start from the prompt you ship today
iterate run --data pairs.csv --target score --task "rate how similar the two sentences are, 0 to 5" --metric pearson
iterate run --data eval.csv --target label --task "..." --target-model gemma4:12b --target-backend ollama --model openai/gpt-oss-120b --backend groq
```

The last form tunes a prompt for one model while a stronger model drives the run. The cost line is honest: a pass is one model call per record, so 100 records on a local 12B is minutes, not seconds. Ollama answers a local 12B about one call every 3.2 s whatever the workers, so on tweet_irony (960 training and 240 holdout records) a rank takes about 5 minutes, the first check about 11 and a submit over the whole holdout about 13, more than one 10-minute cell. A cell starts while the session's 30 minutes of kernel time last and runs to its own limit, so the session keeps only the submit's cells before its last one: about three ranks fit, the check decides on the rows it reached, and the submit is cut at the cell's limit and goes on from the cache in the next cell. At that rate, past about 335 holdout records a variant is ranked on part of the sample, and past about 505 none is and the session submits BASE from the cache; pass `--loop-holdout 100` well before that. Every answer is cached under the provider, the host, the model that gave it and any setting that differs from the plain request, so re-measuring a prompt the run has already tried is free; an answer the model gave that was unusable after its retries is cached too, so it is not paid for twice. On a paid API (a provider that takes a key, whose own price page lists the model) the run prints what it is likely to spend on the model under test before it starts: one answer's size, the baseline pass, one experiment and the first one (both of its top 2 checked fresh), the winner's re-score with `--loop-holdout`, and a low to high range for the whole run. An experiment is sized as paid sessions ran live, 8 to 14 prompts ranked and 1 to 2 submits, and the estimate says so. The range is not a bound; `--tuning-budget` is.

**The settings of the call, and the probe.** Every call to the model under test is sent with one set of settings, shown on a line of their own at the start (`gemma4:12b: thinking off, up to 64 tokens, temperature 0; rules from iterate's Ollama client` on Ollama) and kept in `prompts.yaml` as a `call` block. `--target-max-tokens N` sets how much the model may write for one record, its thinking included: 64 by default for a label or a number and 512 for free text where the answer tool is forced, or 512 and 2,048 where the model is left to call the answer tool itself, as a model that thinks first is, since it may think or write before it calls it. `--target-effort none|low|medium|high|xhigh|max` sets how hard it thinks. `none` turns thinking off and forces the answer tool where the model allows it, in each provider's own words (Ollama's `think`, OpenAI's effort `none`, Groq's `reasoning_effort`, DeepSeek's and Together's switches, Claude's `disabled`); a model that does not think, such as gpt-4.x, gets no thinking field, and the line says `thinking left to the model`. Any other level lets the model think first, at that effort, and each model takes the levels its provider's own record lists, read free before any call: Claude's Models API, OpenAI's model page, Groq's and Together's reasoning pages, DeepSeek's model list, Ollama's `/api/show`. With no flag, a model that can turn thinking off starts with it off, and one that cannot starts at the lowest level it takes, with room for 512 tokens. OpenAI's models that think are called through its Responses API, the only one that takes the answer tool at every effort; gpt-4.x stays on Chat Completions. Every OpenAI call asks for the standard price tier and asks OpenAI not to store it, and on gpt-5.6 and every gpt-6.x model turns off the prompt cache, whose writes bill 1.25x. An effort the model cannot take is refused before anything is written, naming the levels it does take, and so is a cap under 16 on an OpenAI model that thinks, since its Responses API takes 16 or more; a cap the provider will not take stops the run at the probe. Claude is never sent a temperature, nor an OpenAI model while it thinks, nor DeepSeek while it thinks; every other request is sent 0. Before the baseline, every prompt run makes one call, the probe: the first record of the sample, with the starting prompt, at the run's settings, on every provider, free ones included, counted in the tuning spend and cached for the first rank. It prints a line like `probe: 1 call on a training record, 33 tokens out of 64, $0.0001`, and the estimate is sized from it: its reply is the typical answer, and its billed input scales every call's input, which covers the tokenizer and any tool prompt the provider adds. A probe whose answer is unusable, or takes the whole cap, refuses the run before the memory is archived or a run folder is made, says what it cost, and names `--target-max-tokens` when the cap cut it (and `--target-effort` when the model thinks at a level it can lower). A reply the cap cut while the model thought is never asked again, on any provider. A free 400 for a temperature, an effort iterate chose or a forced answer tool is settled with one more call and a line, such as `probe: gpt-5.5 does not take a temperature at effort none (a 400, not billed); asked at its own`, and the run keeps what it learned; a 400 for any other setting refuses the run with the provider's own words. On Groq the probe reads the requests the key has left today, and a line says so before anything is written when the run's estimated calls pass them. With a `--serving-budget`, the starting prompt is priced after the probe, from the tokens it measured.

**Two sets of model settings.** The harness is the model that runs the loop: `--backend`, `--model`, `--base-url`, `--api-key`. The model under test is the one your prompt is tuned for: `--target-backend`, `--target-model`, `--target-base-url`. Named apart with `--target-backend`, it takes nothing from the harness, not its address and not its key. Its address is the flag, else the one you saved for that provider, else the provider's public address. Its key is looked up by the provider's name: `ITERATE_TARGET_API_KEY` if you exported one for this run, else the key you saved for that provider, else the provider's own variable (`GROQ_API_KEY` for groq, `OPENAI_API_KEY` for openai). It never takes the harness's `ITERATE_BACKEND_API_KEY`, and a server you run (`openai-compatible`, `vllm`) never takes OpenAI's key; aimed at a company's address it is that company, with that company's key. With no `--target-backend` and no list of allowed providers in force, the model under test runs on Ollama, whatever runs the loop: on an Ollama harness it is called at the harness's address, and it is the harness's own model unless `--target-model` names another; with the harness anywhere else `--target-model` names the Ollama model. Before anything is written, Ollama is asked for its model list, which is free and local, so a server that is not running or a model not pulled stops the run up front. A cloud model is only ever the model under test when `--target-backend` names its provider, and it never takes the harness's key. A line at the start of the run says which model is under test, where it is called and where its key came from.

`iterate setup` saves both sets, and the list of providers a prompt run may call. A provider outside the list is refused before its key is looked up, even when the key sits in the same file; `--providers openai,groq` replaces the list for one run. Before the memory is archived or the run folder is made, a run that pins its model needs every allowed provider's key (a run that picks leaves out a provider with no key, with a line), and the key of the model under test is checked with one free call to the provider; a plain no to the key stops the run, and so does a company that does not serve the model named. `iterate config` shows what is saved and where each key would come from, every key masked. The file is `~/.config/iterate/config.toml`, readable by you only.

**A run that picks its model.** Save the providers you allow once, then give the data, the task and your budgets, and iterate picks the model:

```bash
iterate setup        # the harness, and the prompt providers you allow, with their keys
iterate run --data tweets.csv --target label --task "say whether the tweet is ironic" \
  --tuning-budget 2 --serving-budget 100
```

With a list in force (saved by `iterate setup`, or `--providers`) and no `--target-model`, `--target-backend` or `--target-base-url`, a prompt run picks its model among the providers on the list: `iterate run --data tweets.csv --target label --task "say whether the tweet is ironic" --providers anthropic,openai --tuning-budget 2`. `--target-backend groq` with no `--target-model` picks among that one provider's models, with a list or without one, and only that provider gets records; a list that does not allow it refuses the run, as it refuses a pinned model there. Add `--target-base-url` to pick among the models served at that address, such as an Ollama box or an OpenAI-compatible server on your network: `--target-backend ollama --target-base-url http://gpu-box:11434`. `--target-base-url` alone still pins the model under test there, as before. First, for free, it reads each provider's list of the models your key is served, prices each one live from the provider's own page, and leaves out, each with its reason, what cannot work: embedding, audio and moderation models, models that shut down within 30 days, OpenAI's Pro models unless you name one (a request may take minutes), and an older Claude model when a newer one of the same line costs no more a record on your data, counted free by Anthropic (a run that names its models keeps every one). Then it leaves out what your budgets cannot carry: a model over `--serving-budget` even at its fewest tokens, and the dearest models until every probe and screen and the dearest one's baseline and first experiment fit `--tuning-budget`. A screen with any paid model needs `--tuning-budget`, and is refused up front with its estimate without one. A line names every provider that will get records, and how many each gets, before any probe; Anthropic's free token count, which prices a record on each Claude model, gets the one record the probes send, and a line says so before the count. The holdout goes to the model chosen, and to another model the screen kept only when the loop tries the best prompt there (a switch, below); no provider outside the screen gets records, and each switch sends the other model the holdout and one more base-sized chunk of training rows the screen did not send it (the rows the session ranked and checked when no fresh chunk is left), and the model the run is at that chunk too. Each model left is probed once at its own price, a probe cut at 64 tokens is asked again with room for 512, and the tuning budget is held again at what the probes measured; the serving budget is held at each model's first screen pass, at the tokens it averaged a record. One model left goes on as if you had pinned it. With more than one, the screen asks each the starting prompt on the same balanced training records every prompt is later ranked on (100, or 10% of the training rows when that is more, or all of them on a small set, grown until it holds 5 of every label), compared on the records every model answered, and asks the top 2 again on as many more; the higher score over both chunks wins. A model that starts with thinking off and can think is probed and screened once more at the lowest level it thinks at, an entrant of its own under the same money and time rules, left out for money before any model is and back in where leaving out a model that could not fit makes room, and the top 2 are the top 2 models, each by its best entrant. A free model is asked first, so a tuning budget that runs out never leaves one out. A model that leaves more than 1 record in 5 unanswered is left out. Cost never weighs on the score: an equal score goes to the cheaper to serve, then to the one ranked first. A line names the winner and the runner-up, their scores and what each costs to serve a month, and with no `--serving-budget` it suggests one. When what is left of `--tuning-budget` cannot carry the winner through its baseline and first experiment, the next best that fits is chosen and the better one named with the budget it needs; when the budget runs out during the screen a run on a terminal asks for "tuning $N", and one with no one to ask chooses among the models screened so far. The chosen model's first rank of the starting prompt then comes from the cache, free. The end lines carry the leaderboard (each model's score, what the screen spent on it and its serving cost a month), and `prompts.yaml` a `screen:` block with the models left out and why. `--target-model a,b,c` narrows the screen to those names on every allowed provider that serves each, and one name pins as before. A provider with no key is left out with a line; a key the provider refuses stops the run. `ITERATE_TARGET_API_KEY` is not read in a screen across the allowed providers. In a screen `--target-backend` narrows to one provider it is that provider's key, as on a pinned run, and no other provider is called, so it reaches no other; that one provider with no key refuses the run, as a pinned one does. Every prompt run keeps its history under `prompt <provider>/<model>`, each experiment under the model it ran at, so a later run of one model never reads another model's experiments. During the loop the run may switch: after each new best prompt it asks that prompt, unchanged, at the next (model, setting) the screen and the settings search kept (the runner-up, or the pair it came from), and after 2 experiments in a row with no gain at the next pair down. A switch counts as an experiment, runs no session, and wins only with a higher score on the holdout and then, alone, on a fresh chunk of training rows neither pair was picked on (with too few training rows, the rows the session ranked and checked), served under `--serving-budget`; an equal score goes to the cheaper to serve. Before any call a pair must fit the money left, one session's time, the serving budget and the requests its key has left today for the switch and one experiment after it. The run then goes on at that pair: its sessions get that pair's settings and only its provider's key, each pair keeps its own price average, and a tuned prompt the serving budget stamped that beat the best is tried once at a pair estimated to serve it under the budget. The end lines list every switch with both scores and how often one pair switched against itself in a free replay of recorded runs (4 of 26), `prompts.yaml` names each version's pair and keeps a `switches:` block, and a switch that wins leaves a `best.ipynb` that asks its prompt at its pair from the cache. A run that pins the model and its effort has one pair and never switches.

**Claude as the model under test.** `pip install 'iterate-ai[anthropic]'` (or pass `--install`, and iterate installs it before the run), set `ANTHROPIC_API_KEY` (or save it with `iterate setup`), and pass `--target-backend anthropic --target-model claude-haiku-5-5`. Claude is called through Anthropic's own library. How each model is asked is read from Anthropic's Models API, the free call the key check already makes, and not from a list shipped with iterate, so a Claude model works the day it ships: whether it can turn thinking off and how, the effort levels it takes, and the most it writes. Haiku 4.5 needs nothing turned off; Haiku 5.5, Sonnet 5, Opus 5, Opus 4.8 and Sonnet 4.6 have thinking turned off and the answer tool forced; Sonnet 5.5 thinks only between tool calls and calls the answer tool itself, with 512 tokens of room (2,048 for free text); Opus 5.5 and Fable 5.1 and 5.2 cannot stop thinking, so they think first at effort low with the same room unless you say otherwise. A model that thinks first is offered the answer tool as a strict tool it calls itself, and a model that answers a forced tool with Anthropic's free 400 is moved to that at the probe, once, for the whole run. The start line says what was settled, e.g. `claude-opus-5-5: tool auto (strict), thinks first at effort low, up to 512 tokens; rules from the Models API`. A reply the cap cuts where the model thought, or was left to call the tool itself, is not asked again, since the same cap cuts it again: it is scored as a wrong answer, and the pass line says to raise `--target-max-tokens`. When the Models API cannot be read, or a gateway in front of Claude does not pass it through, the run is refused before anything is written, with the reason; a model Anthropic has retired is refused, and one it retires within 30 days is named. A record Claude refuses for safety is not asked again: it is scored as a wrong answer, its category is named in the pass line (`2 refused by Claude (2 cyber)`), and a `reasoning_extraction` refusal tells the session its prompt asks the model to write out its reasoning; the same refusal of the starting prompt at the probe refuses the run, and any other is reported and the run goes on. Claude runs the loop in v1.0, not before: `--backend anthropic` is refused. The key check also asks whether your key is served the model you named, so a typo stops the run before anything is written.

**A record the provider never answered is not a wrong answer.** A reply that cannot be used is scored as wrong (on a numeric target, as the training median), as before: that is the prompt's fault. A record where every try failed at the provider (an outage, a rate limit that outlasts the retries, a key or a model it refuses) is asked once more 30 seconds after the pass. Still unanswered, it is left out of the score, and when the loop weighs this prompt against the best so far it scores both on the records both got an answer for, so neither side is judged on records the other skipped. A request the provider refuses as sent (a prompt too long for the context) is the prompt's answer, scored as wrong, not left out. More than one record in five unanswered, and the pass is not scored at all: `not scored: the provider did not answer 30 of 100 records, each asked twice (...); more than one in five is too many to score`; in the baseline that ends the run. Usable answers are cached, so running again asks only the rest.

**The tuning spend is counted, and `--tuning-budget` caps it.** A prompt run has three costs, never mixed. The serving cost is what the winner costs a month to serve (`--serving-budget`, the wall). The tuning spend is what this run pays the model under test: the probe, the baseline, every rank, check and submit a session makes, inspect sessions, and with `--loop-holdout` the winner's re-score. The harness's own calls (Supervisor, coder, Critic, Researcher) are the third, and are never counted here. Every billed reply is counted as it lands, retries included and cached answers free, at the rate the provider says it billed (1.1x for Anthropic's US-only inference, 2x for OpenAI's Fast tier). With `--loop-holdout`, the re-score's share is held back from the start; by default there is no re-score to hold. A pass starts only when what is left pays for it at the run's average call, and a call goes out only when it fits beside room kept for the calls already in flight, each as dear as the dearest reply so far or the pass's own dearest call, so the budget does not cut a pass half way. A rank too big for what is left is refused before its first call, and the session is told about how many calls it needed, so it can still submit what it has; a rank the cell's time splits is admitted a part at a time; a top-2 check the budget cannot finish decides on the rows both prompts have. When what is left cannot pay for another experiment (a session's ranks, its top-2 check and its submit, at the run's average call), weighed first as soon as the baseline has scored at the first experiment's size, both of its top 2 checked fresh, and after each experiment at the largest of a typical one's, what this run's experiments really averaged and what the last one made, a run on a terminal waits, clocks suspended, for you to type `tuning $N`, a budget that pays for another experiment, and goes on from where it is, or `stop` to end it with its best so far; when patience, `--max-iterations` or `--until` ends the run on the same check, it stops without asking. A run with no one to ask stops with its best so far: `stopped: tuning_budget`, then a line like `the tuning budget of $5 cannot pay for another experiment ($4.61 spent); the run kept its best so far. A new run with a higher --tuning-budget starts again from your starting prompt; answers already cached cost it nothing.` `tuning $N` typed at any point raises the budget the same way, from the session's next cell on, and keeps the re-score's share held; `budget $N` is always the serving budget. Every message about the budget names the one you typed, and a refusal during the loop says what of it is held for the re-score. Before the re-score its cost is worked out again from the tokens the winner used per record, with what its retries cost beside them; when what is left cannot cover it, the re-score is skipped with a note and the loop score stands. A budget that cannot pay for the baseline pass and the first experiment after it, with room for the calls in flight and any re-score's share, is refused once the probe has measured a call and before the memory is archived or a run folder is made, by the test pass admission applies, on what the probe spent and the dearer of its call and the estimate's, so a run does not pay for a baseline it cannot try to beat unless the baseline's calls cost more than that; the refusal says what the probe cost, and, under `--loop-holdout`, offers the whole holdout only where that run would start. A stop typed by hand stops the calls to the model under test first, and runs no re-score. A reply saying the account's own spend limit is reached (any 402, and the codes and words Anthropic, OpenAI and Groq use for it) stops every call at once: no record is asked again or scored as the model's answer, and the run ends with its best so far, `stopped: provider_spend_limit`. The end of the run prints a line like `tuning spend: $2.41 of $5 on anthropic claude-haiku-4-5, 3,812 calls, 2.6M tokens in and 61k out, calls to the model under test only`, and `prompts.yaml` keeps the same numbers in a `tuning` block. Ollama, and a server you run (`openai-compatible`, `vllm`) at an address on this machine or a private network (localhost, a loopback, private or link-local IP), key or no key, have no API fees: calls and tokens are still counted, `--tuning-budget` says there is nothing to count, and the run goes on. A server you run at any other address may be a gateway that bills, so it counts as a model with no price row. The model's price is read live when the run starts, from the provider's own page (Anthropic's page for the model, and the pricing pages of OpenAI, Groq, Together and DeepSeek), and printed with the page it came from; no model price ships with iterate. A model that takes a key and has no live price (the page could not be read, or does not list it), and such a server, are refused under `--tuning-budget`, and the refusal says why. `--task` with `--spec` is refused too, since the spec lane would spend paid passes on an empty prompt.

---

## What v0.6 adds: images, same loop

An image dataset is a table like any other: one column of image paths, one column holding the label. Nothing about the loop changes. The Supervisor still briefs one change per experiment, the coding agent still measures like for like, the Critic still reviews, the Summarizer still hands on what was learned, and the winner still ships as a runnable `best.ipynb`. What changes is what a cell does: it trains a network on your GPU instead of fitting a table model.

- **Three ways in.** A CSV of image paths with `--target`, your own split with `--train` and `--holdout`, or a folder laid out however it came with `--data <folder>` and no `--target`. For a folder, the run works out how the images link to their labels by rules (class folders, a table joined to the images on an exact key, one-hot columns, a split column, wrapper folders), shows what it found, and refuses what it cannot prove with the reason and the flags that would settle it. Where the rules can only say "one of these", the Linker, the sixth specialist, reads a listing of the folder and proposes which table, key and label column; the proposal is rebuilt and measured before you see it, and the pause takes yes, no, or a correction in plain English. A plan you accepted is remembered, so the same folder never goes through the model twice.
- **Seven checks before you say yes.** On a folder run, seven deterministic checks run on the rows it will write: coverage both ways, duplicate and conflicting labels, byte copies across the split, lookalikes, a second label source, class balance, and id-like columns that span the split. The report prints under the link block and lands as `monitor.json`. It reports and never relabels: a copy of a training image never stays in a holdout the run makes, and you can answer `drop` to take one out of a holdout you gave. The linked data lands in `.iterate/data/<name>/` with `raw_files/`, `train/`, `holdout/` and their CSVs.
- **The baseline is a plain CNN trained from zero**, the image twin of a table run's baseline: three conv blocks at 64 px, 20 epochs, no augmentation, the same model on every machine. Every pretrained model is a try the agent makes, so the gain over the baseline is the agent's.
- **`fit()` is the easy path, the agent's own torch code is the open one.** `fit()` trains one of three pinned pretrained backbones (resnet18, resnet50, convnext_tiny) or the plain CNN, plans its epochs against the cell's time budget, prints a line per epoch, and reports an out-of-memory error as a result instead of a crash. The agent moves the levers: backbone, image size, how much to unfreeze, learning rate and schedule, augmentation, epochs, label smoothing. When the research names a model `fit()` does not have, the agent writes its own torch code and the harness scores and submits it under that model's name. Either way the harness keeps the images, the holdout, the time limit and the submission.
- **Classes and numbers.** A label can be a class (a flower species, a land-use type) or a number (a storm's wind speed in knots). The run prints how it read the labels, and `--metric` settles it when whole-number labels could be either.
- **torch is installed for you, or up front.** An image run needs torch and torchvision. With install consent the harness installs them at the start of the run, before anything else trains; or install them yourself with `pip install 'iterate-ai[vision]'`. They never change mid-run.
- **It trains on this machine.** `--compute e2b` is refused for an image run: the sandbox has no GPU and none of your images. On a Mac every cell still runs inside the macOS sandbox.

```bash
iterate run --data examples/flowers102/data.csv --target label --metric accuracy     # a CSV of image paths, classes
iterate run --train examples/cyclone_wind/train.csv --holdout examples/cyclone_wind/holdout.csv \
            --target label --metric rmse                                             # your own split, a number label
iterate run --data path/to/image_folder                                              # a folder: the labels are found for you
iterate run --data path/to/image_folder --labels labels.csv --key image_id --target breed   # or name the label table yourself
```

The cost line is honest: an image run is tens of minutes, not seconds. Four live runs on a local gemma4:12b and an Apple M5 took 29 to 49 minutes for 2 or 3 iterations. EuroSAT, 27,000 satellite tiles, went from `f1_macro` 0.948 to 0.985 in a 3-iteration run of 43 minutes. Storm wind speed went from rmse 13.12 knots to 9.16 against a measured ceiling of 8.87, in 2 iterations and 48.5 minutes (main 6485be3, before the keep-best guard, machine under memory pressure). Flowers102, 102 flower species, went from accuracy 0.554 to 0.981 in 3 iterations and 39 minutes. That is past the 0.974 our own ceiling sweep had found, by 0.7 points where one standard error is 0.4: the agent fine-tuned convnext_tiny at 224 px, a pairing the sweep never ran. It is GPU compatible: Apple GPUs (MPS) and NVIDIA GPUs (CUDA), and it falls back to CPU. On a 12B the agent mostly steers `fit()`: across eleven live image sessions it wrote its own torch code in one, and that model scored below the `fit()` best, 0.9478 against 0.9848. Most of the gain is pretrained features, which is what transfer learning is. Labels are classes or numbers only: no detection, no segmentation.

---

## Quick start

**Local-first. $0. No API keys required.**

```bash
# 1. Install Ollama + a local model (one-time)
brew install ollama
ollama pull gemma4:12b         # the local model every release since v0.2 is validated on
ollama serve                   # background server at localhost:11434

# 2. Install iterate (pulls scikit-learn / XGBoost / LightGBM), then save your defaults once
pip install iterate-ai         # "iterate" was taken on PyPI; the command is still `iterate`
iterate setup                  # the harness, compute, prompt providers and keys; blank keeps the defaults

# 3. Prepare a tabular CSV (your standard ML data cleaning) and run
iterate run --data train.clean.csv --target churn --metric f1

# 3b. Or iterate a prompt: a labelled eval set + one line saying what the job is
python examples/toxicity_jigsaw/prepare.py     # builds examples/toxicity_jigsaw/data.csv, no account needed
iterate run --data examples/toxicity_jigsaw/data.csv --target label \
            --task "decide whether this Wikipedia comment is toxic" --metric f1

# 3c. Or train an image model: a CSV of image paths (or a folder of images, no --target)
python examples/flowers102/prepare.py          # downloads Oxford Flowers102 (329 MiB), no account needed
iterate run --data examples/flowers102/data.csv --target label --metric accuracy
#     needs torch: the run installs it at the start with your consent, or: pip install 'iterate-ai[vision]'
```

`iterate setup` asks for the harness backend and model, compute, install consent, the providers a prompt run may call with their keys, and a free Google API key for live GCP machine prices, checked with one free call to Google's catalog. Any key may be left blank, and it ends with one line per key: saved, kept, or skipped and what that leaves off (`gcp: skipped, so GCP machine prices are the shipped rows of 2026-09-25`). A first `iterate run` or `iterate prices refresh` on a terminal, with nothing saved yet, asks the same questions once; one in the background, in CI or with its output going to a file or a pipe asks nothing and prints what it always printed. After that, flags override saved defaults per run. What is saved for the harness belongs to the backend it was saved for: `--backend groq` on a file saved for openai reads groq's own key, never the saved one.

```bash
# Run the generated code in an isolated cloud sandbox instead of locally:
iterate run --data train.clean.csv --target churn --metric f1 --compute e2b

# Use a cloud LLM backend (aliases: groq, together, deepseek, openai):
iterate run --data train.clean.csv --target churn --metric f1 \
            --backend groq --model openai/gpt-oss-120b --api-key "$GROQ_API_KEY"

# Seed the baseline from an existing notebook/script (read as text, never executed):
iterate run --data train.clean.csv --target churn --metric f1 \
            --source baseline_notebook.ipynb --baseline 0.78

# Bound the whole run; keep every iteration's notebook:
iterate run --data train.clean.csv --target churn --metric f1 \
            --until 30m --notebooks all
```

Useful flags: `--train` + `--holdout` instead of `--data` (bring your own split: the holdout is sealed exactly as given; code path only, the `--spec` lane keeps `--data`), `--max-iterations`, `--patience`, `--until` (wall-clock bound), `--notebooks best|all|none`, `--compute local|e2b` (a prompt run and an image run are local only), `--install/--no-install` (package-install consent), `--think` (reasoning mode for the coder, Ollama only), `--fresh` (archive memory, start a new chapter), `--plain` (classic output instead of the interactive UI), `--requests-per-hour` (how many predictions an hour the winner will serve, default 1,000; the end of the run prices the winner at that rate), `--cloud aws|gcp|azure` (price the winner on one cloud; omitted, the run compares AWS and GCP and shows the cheapest first), `--region` (the cloud region the prices are for, with `--cloud`), `--serving-budget` (dollars a month you can spend serving the winner at that rate; a hard wall, not a weight on the score: a model that costs more to serve is never banked or recommended, and on an image run never briefed either; among the models that fit, the best score wins; a budget under even the baseline's price is refused before the run starts; type `budget $80` or `no budget` mid-run to move it, since a typed `budget` is always the serving one; when nothing fits, a run on a terminal waits for you to type one), `--spec` (the v0.1 allow-list path, kept as the fast lane). Prompt runs: `--task` (switches to prompt iteration), `--prompt-file` (your current prompt as the baseline), `--target-model` / `--target-backend` / `--target-base-url` (the model whose prompt is tuned, separate from the one driving the run, with its own address and its own key), `--providers` (the providers this run may call as the model under test, in place of the saved list; with no `--target-model`, `--target-backend` or `--target-base-url` the run picks its model among theirs), `--loop-holdout` (opt-in: score each candidate on only this many holdout records during the search and re-score the winner on all of them; by default every candidate is judged on the whole holdout), `--target-max-tokens` (the most the model under test may write for one record; 64 for a label or a number, 512 for free text), `--target-effort` (how hard the model under test thinks, `none` to `max`, checked against the levels the model's own record lists, on every provider), `--tuning-budget` (dollars this run may spend calling the model under test: the probe, the baseline, every rank, check and submit, and the winner's re-score with `--loop-holdout`, never the harness; when what is left cannot pay for another experiment, a run on a terminal waits for you to type `tuning $N` and one with no one to ask stops with its best so far; a paid API whose price page lists the model only). Image folders: `--labels` (the table that holds the labels, when the rules should not pick one), `--key` (the column in `--labels` that names each image), `--yes` (accept a link the rules could not fully prove, or one the Linker proposed, without the pause). Full reference: `iterate run --help`

**Where things land:** `.iterate/runs/<run_id>/best.ipynb` (the runnable winner), `meta.json` + `train.csv` + `holdout.csv` beside it (the bytes the session read; the holdout has no labels in it), `notebooks/` (with `--notebooks all`), `best.json` (config + score sidecar, and a `serving` block: what the winner costs a month to serve at your request rate, on the cheapest machine or API that can, with where each number came from; the same line prints after `best:` at the end of the run, says which price list it used, and with `--serving-budget` says whether the winner is within it), `prompts.yaml` on a prompt run (every version with its score, the best marked, a version over `--serving-budget` marked with its price and never the best, the same `serving` block, and a `tuning` block: the calls, tokens and dollars the run spent on the model under test, beside the budget), `best_model.pt` on an image run (the winning network, read-only). Prices come from the clouds' own lists: `iterate prices refresh` fetches them into `~/.cache/iterate/prices/` (AWS's list is about 300 MB and is streamed and reduced once; Azure's open API is walked page by page, and also in the background at the start of a run with `--cloud azure` once its copy is a day old; GCP's catalog, about 45 MB in 7 pages, is walked with a free Google API key, `GCP_PRICING_API_KEY` or the one `iterate setup` saves, made in a Google Cloud project with the Cloud Billing API enabled and restricted to it, by that command only and never in the background, and with no key its shipped rows stand) along with timm's published table of network sizes, `iterate prices show` says what the Pricer would read right now, and offline with no cache the snapshot shipped in the package stands in, dated. API model prices are never stored: a prompt run reads its model's price from the provider's own page when it starts. `.iterate/` is git-ignored by a `.gitignore` written when the folder is first made, since a run folder holds a copy of your training rows. Code-path winners ship as notebooks by design; `--spec` winners also save `best_model.joblib`. `--output` moves the model file, and `best.json` goes beside it.

**The serving budget is a wall.** With `--serving-budget 50`, the run never banks or recommends a model that would cost more than $50 a month to serve at your `--requests-per-hour`, and on an image run never briefs one. Before the loop the baseline itself is priced (the plain CNN at its size, the default boosting pipeline on your feature count, the starting prompt on the model under test), and a budget under even that is refused before a folder is made, with the price, the budget and, when the baseline runs on a machine rather than an API, the cheapest machine that could hold it. On an image run every entry on the supervisor's ready line is priced before the brief: the entries over the budget move under their own heading with their monthly price, and a brief naming one anyway is rejected with the first affordable entry named, top down, never the cheapest. Each model a finding names is its own entry, priced at the size the finding states, else at the size the run trains at; one the Pricer cannot size goes under the heading as not priced and cannot be briefed, rather than passing as affordable. When the wall takes every entry off the line, the supervisor stops without a model call and the run goes back to the Researcher for the next best models (unless `--no-research` is set), with the refused ones ruled out, nothing about money in the question, and a longer paper search so it reads past the papers it already had. When the papers name no model iterate can load, it asks for pretrained networks from the catalog iterate ships (`timm_models.txt`), keeps only names the catalog has, and cites the catalog, not a paper. What comes back is priced like any other entry, and when something fits, the supervisor briefs from the line in the same iteration. These rounds, up to two each time the line empties, spend none of the run's research passes and none of its patience. When they come back with nothing that fits, a run on a terminal prints what was refused with prices and waits, its clocks suspended, for you to type `budget $N`, `no budget` or `stop`; a scripted run stops with `stopped: over_budget` and says how to open the wall: raise `--serving-budget`, lower `--requests-per-hour`, or run it on a terminal and type a budget. The end of the run lists what the wall turned away. On every family each finished experiment is priced from what it actually did (the recipe an image session submitted, the estimator classes a table session used, the tokens a prompt spent per record), and one over the budget is stamped with its price on the run's history and can never become the best, whatever it scored. The objective stays the score: the budget decides what is in the running, never the ranking, and nothing is rewarded for being cheaper. Type `budget $80` mid-run to move the wall from the next brief on, or `no budget` to take it down; only you can move it. A typed `budget $N` is always the serving budget; the tuning budget moves only when you type `tuning $N`. Prices are the Pricer's estimates from the same table the serving line uses. Once a network has trained, one the table cannot size is not walled, and the serving line says so.

**Use the model.** An image run's `best_model.pt` holds the weights, the recipe, the class names, the image size and the label scale. Loading it downloads nothing, and it resizes your images the way training did.

```python
from iterate.vision import load

model = load(".iterate/runs/<run_id>/best_model.pt")
model.predict(["a.jpg", "b.jpg"])        # class names, or numbers in the label's own units
model.predict_proba(["a.jpg", "b.jpg"])  # one row per image, one column per entry of model.classes
```

Run All on an image `best.ipynb` trains the recipe again and writes its own network file. It never touches `best_model.pt`, which is read-only and is the network that was scored. `predict` takes a list of paths, PIL images or arrays. Your app needs `iterate-ai[vision]` installed, which brings iterate, torch and torchvision; `load` itself imports only numpy, PIL and torch, and it refuses a torch older than 2.6. The file is opened as plain weights (`weights_only=True`), so opening it runs no code, and a file that is not an iterate network is refused. If no try beat the baseline, or the winner is the agent's own torch code, no network is saved in v0.6.0 and the run says so at the end; `best.ipynb` holds the code that built it.

**Say what the network should be.** An image `fit()` takes two more shapes, so the architecture the research names can actually be trained. `fit(layers=[("conv", 32), ("pool",), ("conv", 64), ("pool",), ("dropout", 0.3), ("linear", 256)])` trains that whole network from zero. `fit(head=[("linear", 512), ("dropout", 0.5)])` puts those layers where a pretrained backbone's single final layer was, which is the most common thing people do with a pretrained model. There are four layer names, `conv` (a convolution, batch norm and ReLU together), `pool`, `dropout` and `linear`; the harness works out every input and output size and always adds the final layer itself.

You can ask for one mid-run. Type `try conv(32) pool conv(64) pool linear(256)` or `use a head of linear(512) dropout(0.5)` into a running image session and the harness reads the stack itself, tells you what it understood, and opens that lever for the next experiment. An ask buys one experiment; after that the run's own evidence decides again. A "no" word anywhere in the ask ("never build from scratch") opens nothing, because a ban is not a request, and prose that merely says the word ("try a custom CNN") opens nothing either: only `name(number)` counts.

**Safety.** A run reads only the data you name (`--data`, or `--train` and `--holdout`, plus a `--labels`, `--prompt-file` or `--source` file), and `--source` is read as text, never run. An image path or a link that leads outside what you named is refused before any file opens. A refusal names the link a path leaves through, and for a folder or a CSV of relative paths it prints a quoted copy command to paste; a CSV row that leaves by `..` or an absolute path is told to move the images under the CSV's folder or drop the rows, and a link that leads nowhere or goes round in a loop is told to remove the link. On a Mac every local cell runs in the macOS sandbox: it opens its own folder, the files the run hands it, its Python and model weights under `~/.cache/iterate/weights`, and nothing else, while the network stays open so weights and packages can download. Linux and WSL2 have no sandbox yet: the run says its cells are not confined, and `--compute e2b` runs a table run's cells isolated. No API key is passed into a cell's environment except the one a prompt run's model needs and HF_TOKEN: a variable is left out when its name holds KEY, TOKEN, SECRET, PASSWORD, PWD, PAT, CREDENTIALS or WEBHOOK as a whole word. A cell that prints the key it was handed shows `[key hidden]` in its output and in the files the run reads back, which stops an accident, not a cell that sets out to hide it. Where cells are not confined, a cell can still read saved keys such as `~/.config/iterate/config.toml` or a project `.env`. A cell never installs anything. On a local run, with your consent (`--install`), the harness installs a missing import one of four ways, picked by a dry run: install it, restart the kernel with it, save it for the next run, or refuse and say why; torch and torchvision never change mid-run, and every install carries a constraints file. On e2b the harness installs into its disposable sandbox. The holdout labels never enter the kernel.

> **Note on the one-line form.** The `iterate "improve our churn baseline"` experience,
> where the agent discovers the data, baseline, and metric itself, is the **v1.0 vision**,
> not v0.6. Today you pass `--data`/`--target` explicitly (`--task` for a prompt run, and no
> `--target` for a folder of images); the inputs shrink release by release (see the roadmap).
> Auto-discovery and cost-constrained serving are on the roadmap, not shipped yet.

---

## Three target families (the v1.0 shape)

| Target | What it iterates on | Status |
|---|---|---|
| `ModelTarget` | Trains a tabular model, scores it on a sealed holdout | **shipped (v0.1, code-gen in v0.2)** |
| `DLModelTarget` | Trains an image model for classes or numbers, from a plain CNN baseline to fine-tuned pretrained backbones and the agent's own torch code, and scores it on a sealed holdout. `iterate run` starts it from a folder, a CSV of image paths, or a `--train` and `--holdout` pair | **shipped (v0.6)** |
| `PromptTarget` | Runs an LLM prompt against a labelled eval set, one model call per record, scored on a sealed holdout | **shipped (v0.5)** |

All inherit from `BenchmarkTarget`. Same iteration loop, different execution path. (LLMs are **prompt-iteration only**; we don't fine-tune foundation models.)

---

## Pluggable data + tools via MCP (v0.9)

`iterate` will use **Model Context Protocol (MCP)** servers as its discovery layer: filesystem, Postgres, Notion and friends, so adding a data source is config, not code. The discovery workflow (agent introspects your tables, past experiments, and notebooks, then pauses for your gap-fill) lands at v0.9. Today the data interface is a prepared CSV, deliberately: the loop had to be proven before the input surface grows.

---

## Architecture

```
src/iterate/
├── core/                 # the reasoning engine
│   ├── agent_loop        # v0.2 loop: Supervisor briefs -> coder runs -> Summarizer digests
│   ├── supervisor        # strategist: grounded briefs + deterministic no-op guards
│   ├── coder             # cell-by-cell coding agent on a live stateful kernel
│   ├── summarizer        # per-experiment digest (cross-notebook knowledge transfer)
│   ├── researcher        # literature grounding with real citations (OpenAlex + arXiv)
│   ├── critic            # leak review before a score banks
│   ├── linker            # works out how a folder's images link to their labels
│   ├── prompt_runtime    # a prompt session's ask / evaluate / submit
│   ├── vision_session    # an image session's fit / evaluate / submit
│   ├── codegen           # code-gen contract, session preamble, floor submission
│   ├── orchestrator      # v0.1 spec-path loop (--spec)
│   ├── proposer          # spec-path proposer + dataset profiling
│   ├── reconstructor     # rebuild a baseline from --source (text only, never executed)
│   ├── memory            # persistent experiment store (sqlite)
│   ├── scoring           # sealed-holdout scoring, shared by both paths
│   ├── serving           # the Pricer: what the winner costs to serve, with a basis for every number
│   ├── prices            # the clouds' own price lists, fetched, reduced and cached; timm's network sizes
│   └── terminator        # deadline / patience / max-iterations gates
├── targets/              # BenchmarkTarget protocol + ModelTarget (tables), PromptTarget, DLModelTarget (images)
├── adapters/
│   ├── data/             # csv loading + profiling, image loading, the folder linker, the monitor, the workspace
│   ├── models/           # estimator registry (spec path)
│   └── compute/          # LocalKernel + E2BKernel (Jupyter), runners, the macOS cell sandbox, harness-side installs
├── deliver/              # runnable .ipynb rendering (sessions, leaderboards)
├── llm/                  # pluggable backends: native Ollama client + one
│                         #   OpenAI-compatible client (Groq/Together/Deepseek/OpenAI/vLLM)
├── prompts/              # every prompt in one yaml, versioned with the code
└── schemas/              # Pydantic types
```

**The LLM is plug-and-play; the harness does the lifting.** The same loop runs on a local 12B or a cloud 70B. The bet (the infra-over-model A/B is logged in [DECISIONS.md](DECISIONS.md) and [BUILD_LOG.md](BUILD_LOG.md)): a good enough harness makes weak local models perform like much bigger ones, and the guard stack is what closed that gap.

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
| Literature-aware proposals | ✗ | ✗ | ✗ | partial | ✓ |
| Cost-to-serve-aware optimization | ✗ | ✗ | ✗ | ✗ | planned v0.7 |
| Auto-discovers data + context (MCP) | ✗ | ✗ | ✗ | partial | planned v0.9 |
| Open-source | mostly ✗ | MLflow yes | ✗ | ✓ | ✓ |

Known limits are documented honestly in [LIMITATIONS.md](LIMITATIONS.md); the evaluation trail lives in [BUILD_LOG.md](BUILD_LOG.md), and version-over-version measurements in [evals/RESULTS.md](evals/RESULTS.md) — same datasets, same floor model, same budget, with a brute-force ceiling per dataset so a flat result can be read as either a miss or an exhausted problem. That harness is internal development tooling and is not part of the installed package.

---

## License

MIT. The framework is open-source. Adapters for proprietary data sources can be built on top.

---

## Author

Anthony Rodrigues: [GitHub](https://github.com/anthonyrodrigues443)
