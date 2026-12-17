"""The four learned methods, one file each.

* ``outcome.py``, method A: predict the Brier score and cost of every option.
* ``incremental.py``, method B: predict how much better and costlier D2 and
  D3 are than the direct answer.
* ``pairwise.py``, method C: for every pair of options, predict which one is
  better.
* ``best_option.py``, method D: predict the best option directly.
* ``common.py``: the input checks and the score table all four share, and
  ``fit_per_llm`` and ``predict_per_llm`` to train any method once per LLM.

Every method has a ``fit_*`` function that trains on train or validation rows
(never test) and a ``predict_*`` function that scores other rows. Every
``fit_*`` function takes ``new_features`` (inputs from ``features.py``),
``estimator`` and ``settings`` (the model from ``estimators.py``), so no
combination needs its own code.

Every ``predict_*`` function returns the same kind of table, so all methods
plug into the same evaluation. It has one row per ``(model, question_id,
action)`` with ``predicted_brier`` and ``predicted_agent_cost``
(``SCORE_COLUMNS``), the shape of ``data/submission_template.csv``.
``select_actions`` and ``frontier`` in ``evaluation.py`` take it from there.

Methods C and D only rank the options. Their cost column is 0, so pick with
``lam=0``. Which scikit-learn model learns each target is decided in
``estimators.py``.
"""

from mlproject.methods.best_option import (
    CostSensitiveModels,
    best_option_labels,
    fit_cost_sensitive_classifier,
    predict_cost_sensitive_scores,
)
from mlproject.methods.cautious import cautious_scores, cautious_scores_grid
from mlproject.methods.common import SCORE_COLUMNS, fit_per_llm, predict_per_llm
from mlproject.methods.incremental import (
    IncrementalModels,
    fit_incremental_models,
    predict_incremental_scores,
)
from mlproject.methods.outcome import (
    OutcomeModels,
    brier_error,
    fit_outcome_models,
    predict_action_scores,
)
from mlproject.methods.pairwise import (
    PairwiseModels,
    fit_pairwise_models,
    predict_pair_probabilities,
    predict_pairwise_scores,
)

__all__ = [
    "SCORE_COLUMNS",
    "brier_error",
    "cautious_scores",
    "cautious_scores_grid",
    "CostSensitiveModels",
    "IncrementalModels",
    "OutcomeModels",
    "PairwiseModels",
    "best_option_labels",
    "fit_cost_sensitive_classifier",
    "fit_incremental_models",
    "fit_outcome_models",
    "fit_pairwise_models",
    "fit_per_llm",
    "predict_action_scores",
    "predict_cost_sensitive_scores",
    "predict_incremental_scores",
    "predict_pair_probabilities",
    "predict_pairwise_scores",
    "predict_per_llm",
]
