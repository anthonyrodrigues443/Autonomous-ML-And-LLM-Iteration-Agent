fresh-db-supervisor.json: what the Supervisor's model was sent over one table run, one
prompt run and one image run, each on a fresh memory db, for
tests/unit/test_supervisor_frozen.py. Per family: every request whole (the messages, the
plan_next tool, the temperature and the token cap) and what the Researcher was told the
run had tried.

Recorded on 2026-12-20 on main db90147, before runs were kept apart in memory: a scratch
copy of that commit's src first on PYTHONPATH, the worktree root after it, and the test's
own `_sent_to_the_supervisor` called for each family by a scratch script that wrote this
file. Recorded twice, with PYTHONHASHSEED 1 and 2; the two files were byte-identical.
