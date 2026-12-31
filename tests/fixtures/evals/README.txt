table-runs.json: what a table run sends its Eval Builder, shows at its pause and keeps, for
tests/unit/test_evals_of_tables_frozen.py. Three tables beside a made-up base: two labels
(the churn example), three labels and a number. Per table: code's own evals, a dozen typed
lines, the evals the agent writes, weighs again and changes after words of the user's own,
each with the screen, the screen where nobody is asked, the screen as a model reads it, what
is kept, and every message, tool and token cap its model was sent.

Recorded on main d80819e, before a prompt run and a photo run had evals: that commit's src
and root first on PYTHONPATH, and the test's own `_all_of` called for each table by a scratch
script that wrote this file. Recorded twice, with PYTHONHASHSEED 1 and 2; the two files were
byte-identical.

Recorded again on 2026-12-29, the same way, from the branch of Day 4's second part, still before
a prompt run and a photo run had evals. What moved on a table since: the second line on what is
measured (roc_auc and the other scores that read probabilities), and `lenient` beside each bar
that is kept. Both seeds were byte-identical again.

Recorded again on 2026-12-30, the same way, once a typed line could leave a column out or have
another one predicted. What moved on a table since: under `own words`, the rules for the lines no
longer say that they cannot change the data, but what to type for it, with one more example. Both
seeds were byte-identical again.

A change that is meant to move what a table run asks, shows or keeps records it again the
same way, and says in its own words which lines moved.
