Real run dbs, cut small, for `iterate cost` (tests/unit/test_cost_command.py).

Source: Tony's evidence folder ~/iterate-evidence-20260921/. Each file was copied to a
scratch folder and cut there with sqlite on 2026-12-19; the originals were never opened
for writing (their sha1 was the same before and after).

How they were cut: every run, experiment, proposer failure and tuning row is kept as
it was. Only long text is shorter: in the stored experiment and baseline json, each
string over 240 characters keeps its first 240 and each list keeps its first 3 items
(the metrics, ids, iterations, statuses and times are untouched); a proposer failure's
error keeps its first 240 characters; an answer cache keeps 3 of its cached answers,
each cut to 240 characters. Then VACUUM. Today's `SqliteMemory.history()` still parses
every experiment, and `read_run` and `read_tuning` give the same result on each cut
file as on its full copy.

Memory dbs (made before iterate recorded the harness's calls):

- memory-pre-day11.db: from memory.db, the evidence folder's own, 6 runs from
  2026-08-01 to 2026-09-21 (19 experiments, 2 proposer failures). Run b97a1900 (prompt,
  2026-08-11) recorded the coder timing out at iterations 1 and 3; runs 9d10c050 and
  c7370dbb have no end recorded. 1,519,616 bytes before, 155,648 after.
- memory.20260718-140832.bak.db: from memory.20260718-140832.bak.db, an archive `--fresh`
  made on 2026-07-18: one table run of 10 experiments that stopped on max_iterations.
  368,640 bytes before, 86,016 after.

Answer caches, one per era of the tuning ledger, each with the run token whose spend it
holds and the run's own `tuning spend:` line in its run.log:

- prompt-answers-pre-day7.db: from prompt-answers.db, the evidence folder's own (copied
  there 2026-09-21): answers only, no ledger. 2,830,336 bytes before, 12,288 after.
- prompt-answers-day7.db: from dec07-haiku55-run1/.iterate/prompt-answers.db, the run
  opened 2026-12-07 13:11 UTC, token d5d6ad22e53749009f09deabfb75610a. Day 7's columns:
  no max_tokens, no scope, no thinking_tokens, no tuning_prices. run.log line 117:
  "tuning spend: $0.158 of $15 on anthropic claude-haiku-5-5, 1,890 calls, 1.3M tokens
  in and 61k out, calls to the model under test only".
- prompt-answers-day7-ollama.db: from dec07-gemma-day7live2/.iterate/prompt-answers.db,
  opened 2026-12-07 08:41 UTC, token 7f29656e52e6446ea611f9617e0ab303, a pinned Ollama
  run with no price row. run.log line 69: "tuning spend: no API fees on ollama
  gemma4:12b, 769 calls, 123k tokens in and 11k out, calls to the model under test only".
- prompt-answers-day8.db: from day8-live/runs/anthropic-haiku55/.iterate/prompt-answers.db,
  opened 2026-12-09 09:18 UTC, token 5d92b1009cd54b6da00c437e154bf47a. Day 8 adds
  max_tokens and in_factor. run.log line 101: "tuning spend: $0.27 of $2 on anthropic
  claude-haiku-5-5, 2,920 calls, 2.2M tokens in and 95k out, calls to the model under
  test only".
- prompt-answers-day10c.db: from day10c/live/runs/c-l4-cross/.iterate/prompt-answers.db,
  opened 2026-12-11 20:32 UTC, token 7c8cdc46b1d242a6881312b5fe4c3f5d, a run that chose
  gpt-4.1-mini over claude-haiku-4-5. Every column, with scope, thinking_tokens and
  tuning_prices. run.log line 238: "tuning spend: $0.278 on openai gpt-4.1-mini, 3,560
  calls, 495k tokens in and 50k out, calls to the model under test", then "and 540
  calls, $0.466, to probe and screen 1 other model, and in the loop at a pair it
  switched from or tried; $0.743 of $3 in all" (the cache does not say how the other
  model was called, so `iterate cost` says "to 1 other model").
