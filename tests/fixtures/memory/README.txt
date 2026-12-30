fresh-db-supervisor.json: what the Supervisor's model was sent over one table run, one
prompt run and one image run, each on a fresh memory db, for
tests/unit/test_supervisor_frozen.py. Per family: every request whole (the messages, the
plan_next tool, the temperature and the token cap) and what the Researcher was told the
run had tried.

Recorded on 2026-12-20 on main db90147, before runs were kept apart in memory: a scratch
copy of that commit's src first on PYTHONPATH, the worktree root after it, and the test's
own `_sent_to_the_supervisor` called for each family by a scratch script that wrote this
file. Recorded twice, with PYTHONHASHSEED 1 and 2; the two files were byte-identical.

Recorded again on 2026-12-21, when the Supervisor lost its say in ending a run: the same
way, from the branch that took the stop rule out of the four system prompts and the stop
field out of plan_next. Both seeds were byte-identical again, and equal to the 2026-12-20
file with only those bytes changed in each of its 13 requests: the STOP paragraph cut to
"Call plan_next.", the stop property and its place in required gone, the tool described
as "Brief the coding agent for the next experiment.", and "Required unless stopping." off
the end of the brief field.

Recorded again on 2026-12-28, the same way. Two things changed, in 8 of the 13 requests: the
validation scores beside a table's try are the ones the Critic reads, with four decimals
(`0.58 -> 0.60` is `0.5800 -> 0.6000`), and in the image system prompt the try that opens
only its repair is one that failed, ran out of memory or was "stopped part way by the
budget", where it said "budget-cut". Both seeds were byte-identical again.

Recorded again on 2026-12-28, when the ideas of the papers began to stay in front of the
Supervisor of a table run: the same way, from that branch. Both seeds were byte-identical
again, and equal to the 2026-12-21 file with only these lines changed. Table run, requests 2
to 6: the list of ideas and what became of each, in request 2 in place of the line of that
search; and the validation scores of the history with four decimals. Image run, all three
requests: what a failed or stopped try opens, in the words of the system prompt. The four
requests of the prompt run did not change.

Recorded again on 2026-12-29, the same way: in the six requests of the table run the system
prompt says what the coding agent sees now, "seeing only it, the best working code so far and
one line on each earlier try". Both seeds were byte-identical again, and nothing else changed.

Recorded again on 2026-12-29, the same way: in requests 2 to 6 of the table run the scoreboard
credits a score to what the answers of that try rest on, read off its code, where it listed
every technique the try had named. Both seeds were byte-identical again, and nothing else changed.

Recorded again on 2026-12-29, when a prompt run began to keep the ideas of its papers in view:
in its requests 2 to 4 the list of those ideas, in request 2 in place of the line of that
search. The table run and the image run did not change.

Changed on 2026-12-29, when the coder of an image run began to read a line on each earlier
try: in the three requests of the image run the system prompt says so, "seeing only the brief,
the best recipe so far and one line on each earlier try". Nothing else changed.

Changed by hand on 2026-12-29: in requests 2 to 6 of the table run the line above the list of
ideas says that a score is that of the whole try. The test holds the file against what the code
sends, byte for byte.
