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
