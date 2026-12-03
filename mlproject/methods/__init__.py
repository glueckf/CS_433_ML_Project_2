"""Strategies that learn which option to choose, one module per method.

Every method returns the same kind of table, so all of them plug into the same
evaluation. It has one row per ``(model, question_id, action)`` and two
prediction columns, ``predicted_brier`` and ``predicted_agent_cost``. This is
the shape of ``data/submission_template.csv`` and of ``SCORE_COLUMNS`` in
``policies.py``. From there, ``select_actions(scores, lam)`` in
``evaluation.py`` turns it into a policy, and ``frontier`` into a cost vs.
quality curve.

The four methods:

* A, predict how each option will do (#12).
* B, predict the gain over the direct answer (#13).
* C, predict which of two options is better (#14).
* D, predict the best option directly (#15).

A and B predict real Brier scores and costs. C and D only rank the options:
their cost column is 0 and the cost penalty is already part of their training
labels. So pick their options with ``lam=0`` and train one model per penalty.

Every method takes its inputs from ``build_features`` in ``features.py`` and
fits on training rows only. The first version of each method is in
``policies.py``.
"""
