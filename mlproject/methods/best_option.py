"""Method D: a classifier picks the best option directly, for one fixed lam.

The label of a context is the option with the lowest ``Brier + lam * cost``.
Often the second-best option is almost as good, so the label is nearly random.
With ``weight_by_margin=True``, each context counts as much as the gap between
the best and second-best option, so near-ties count very little.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, CONTEXT_KEYS
from mlproject.estimators import make_classifier
from mlproject.features import build_features
from mlproject.methods.common import (
    SCORE_COLUMNS,
    _require_complete_actions,
    _require_training_data,
    _validate_score_rows,
)


@dataclass
class CostSensitiveModels:
    """A fitted method D classifier and the settings it was trained with."""

    classifier: Pipeline
    lam: float
    estimator: str
    new_features: bool = False
    weight_by_margin: bool = False
    market: bool = True


def best_option_labels(df: pd.DataFrame, lam: float) -> pd.DataFrame:
    """Best option and margin of every context.

    Args:
        df: Rows with outcomes, all three options for every context.
        lam: Cost penalty in Brier points per USD.

    Returns:
        One row per context, indexed by ``(model, question_id)``. ``label`` is
        the option with the lowest ``Brier + lam * cost``. ``margin`` is how
        much worse the second-best option is (0 for a tie). A tie goes to the
        option that comes first in ``ACTIONS``, like in ``oracle_policy``.
    """
    # One row per context, one column per option, in the order of ACTIONS.
    wide = df.pivot(
        index=CONTEXT_KEYS, columns="action", values=["brier", "agent_cost"]
    )
    losses = (wide["brier"] + lam * wide["agent_cost"]).reindex(columns=ACTIONS)
    # For a tie, idxmin takes the first column.
    labels = losses.idxmin(axis=1)
    lowest_two = np.sort(losses.to_numpy(), axis=1)[:, :2]
    margins = lowest_two[:, 1] - lowest_two[:, 0]
    return pd.DataFrame({"label": labels, "margin": margins}, index=losses.index)


def fit_cost_sensitive_classifier(
    train_df: pd.DataFrame,
    lam: float,
    *,
    new_features: bool = False,
    market: bool = True,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    settings: dict | None = None,
    weight_by_margin: bool = False,
) -> CostSensitiveModels:
    """Train a classifier that predicts the best option from the features.

    Args:
        train_df: Training rows with outcomes, one row per context and option.
        lam: Cost penalty used for the labels.
        new_features: Also use ``NEW_FEATURE_COLUMNS`` (see ``features.py``).
        market: Keep the market columns. ``False`` leaves out
            ``MARKET_COLUMNS`` (see ``features.py``).
        estimator: ``"random_forest"`` or ``"decision_tree"``.
        seed: Random seed of the classifier.
        settings: Changes to the default settings in ``estimators.py``, such
            as ``{"max_depth": 4}``.
        weight_by_margin: Weight each context by its margin from
            :func:`best_option_labels`.

    Returns:
        The fitted classifier.
    """
    _require_training_data(train_df, "fit_cost_sensitive_classifier")
    _require_complete_actions(train_df)
    # Only features known before any option runs.
    x = build_features(train_df, new_features=new_features, market=market)
    labels = best_option_labels(train_df, lam).reindex(x.index)
    classifier = make_classifier(estimator, seed=seed, **(settings or {}))
    # The pipeline step that gets the weights is called "estimator".
    weights = (
        {"estimator__sample_weight": labels["margin"].to_numpy()}
        if weight_by_margin
        else {}
    )
    classifier.fit(x, labels["label"].to_numpy(), **weights)
    return CostSensitiveModels(
        classifier, lam, estimator, new_features, weight_by_margin, market
    )


def predict_cost_sensitive_scores(
    models: CostSensitiveModels, df: pd.DataFrame
) -> pd.DataFrame:
    """Turn the classifier's probabilities into scores for ``select_actions``.

    The scores only rank the options, they are not real Brier predictions.
    ``lam`` is already in the labels, so pick with ``select_actions(scores,
    lam=0)``. For another ``lam``, train another classifier.

    Args:
        models: Output of :func:`fit_cost_sensitive_classifier`.
        df: Rows to score, one per context and option.

    Returns:
        One row per row of ``df``. ``predicted_brier`` is 1 minus the
        probability of that option, ``predicted_agent_cost`` is 0.
    """
    _validate_score_rows(df)
    # One prediction per context.
    x = build_features(df, new_features=models.new_features, market=models.market)
    probabilities = models.classifier.predict_proba(x)
    classes = list(models.classifier.named_steps["estimator"].classes_)
    probability_by_context = dict(zip(x.index, probabilities, strict=True))
    # Give every row the probability of its own option.
    rows = []
    for _, row in df[[*CONTEXT_KEYS, "action"]].iterrows():
        p = probability_by_context[(row["model"], row["question_id"])]
        action_probability = (
            p[classes.index(row["action"])] if row["action"] in classes else 0.0
        )
        rows.append(
            {
                "model": row["model"],
                "question_id": row["question_id"],
                "action": row["action"],
                "predicted_brier": 1 - action_probability,
                "predicted_agent_cost": 0.0,
            }
        )
    return pd.DataFrame(rows)[SCORE_COLUMNS]
