"""The four strategies that learn which option to choose, and what they return.

The first version of every method is already in ``policies.py``:

* A, predict how each option will do (#12):
  :func:`mlproject.policies.fit_outcome_models` and
  :func:`mlproject.policies.predict_action_scores`.
* B, predict the gain over the direct answer (#13):
  :func:`mlproject.policies.fit_incremental_models` and
  :func:`mlproject.policies.predict_incremental_scores`.
* C, predict which of two options is better (#14):
  :func:`mlproject.policies.fit_pairwise_models` and
  :func:`mlproject.policies.predict_pairwise_scores`.
* D, predict the best option directly (#15):
  :func:`mlproject.policies.fit_cost_sensitive_classifier` and
  :func:`mlproject.policies.predict_cost_sensitive_scores`.

Every ``predict_*`` function returns the same kind of table, so all methods
plug into the same evaluation. It has one row per
``(model, question_id, action)`` and two prediction columns,
``predicted_brier`` and ``predicted_agent_cost`` (``SCORE_COLUMNS`` in
``policies.py``). This is also the shape of ``data/submission_template.csv``.
:func:`mlproject.evaluation.select_actions` turns it into a policy, and
:func:`mlproject.evaluation.frontier` into a cost vs. quality curve.

A and B predict real Brier scores and costs. C and D only rank the options:
their cost column is 0 and the cost penalty is already part of their training
labels. So pick their options with ``lam=0`` and train one model per penalty.

New code for one method, such as its tuning, goes in its own module here
(for example ``methods/outcome.py``). Then the four method issues don't edit
the same file.
"""
