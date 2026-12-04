"""Method A: predict the Brier score and cost of every option."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.data import FEATURE_COLUMNS
from mlproject.estimators import make_regressor
from mlproject.methods.common import (
    _assemble_scores,
    _require_training_data,
    _select_features,
    _validate_score_rows,
)

REGRESSION_CATEGORICAL_COLUMNS = ["model", "source", "action", "action_type"]


@dataclass
class OutcomeModels:
    """Brier and cost predictors for outcome modeling."""

    brier: Pipeline
    agent_cost: Pipeline
    estimator: str


def fit_outcome_models(
    train_df: pd.DataFrame,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    settings: dict | None = None,
) -> OutcomeModels:
    """Train one regressor for Brier score and one for agent cost.

    Args:
        train_df: Training rows, one per context-action pair, with observed
            Brier and agent-cost outcomes.
        estimator: Regressor factory name supported by ``make_regressor``.
        seed: Base random seed; each fitted model receives a distinct seed.
        settings: Overrides for the model's default settings, such as
            ``{"max_depth": 4}``. See ``estimators.py``.

    Returns:
        Fitted Brier and cost pipelines. At scoring time they predict one
        absolute outcome for every supplied context-action row.
    """
    _require_training_data(train_df, "fit_outcome_models")
    brier_model = make_regressor(
        estimator,
        seed=seed,
        categorical_columns=REGRESSION_CATEGORICAL_COLUMNS,
        **(settings or {}),
    )
    cost_model = make_regressor(
        estimator,
        seed=seed + 1,
        categorical_columns=REGRESSION_CATEGORICAL_COLUMNS,
        **(settings or {}),
    )
    x = _select_features(train_df, FEATURE_COLUMNS)
    brier_model.fit(x, train_df["brier"])
    cost_model.fit(x, train_df["agent_cost"])
    return OutcomeModels(brier_model, cost_model, estimator)


def predict_action_scores(models: OutcomeModels, df: pd.DataFrame) -> pd.DataFrame:
    """Predict absolute Brier and cost for each supplied context-action row.

    Args:
        models: Fitted models returned by :func:`fit_outcome_models`.
        df: Rows to score, with policy features and one row per candidate
            context-action pair.

    Returns:
        A score table with the same context-action rows and predicted Brier
        and agent-cost columns.
    """
    _validate_score_rows(df)
    x = _select_features(df, FEATURE_COLUMNS)
    predicted_brier = np.clip(models.brier.predict(x), 0, 1)
    predicted_cost = np.maximum(models.agent_cost.predict(x), 0)
    return _assemble_scores(df, predicted_brier, predicted_cost)
