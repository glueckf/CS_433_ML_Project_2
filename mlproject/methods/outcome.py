"""Method A: predict the Brier score and cost of every option."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.estimators import make_regressor
from mlproject.features import build_option_features
from mlproject.methods.common import (
    _assemble_scores,
    _require_training_data,
    _validate_score_rows,
)


@dataclass
class OutcomeModels:
    """Brier and cost predictors for outcome modeling.

    With ``estimator="multi_output"``, both fields reference the same fitted
    Ridge pipeline, which predicts the two outcomes in column order.
    """

    brier: Pipeline
    agent_cost: Pipeline
    estimator: str
    new_features: bool = False


def fit_outcome_models(
    train_df: pd.DataFrame,
    *,
    new_features: bool = False,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    settings: dict | None = None,
) -> OutcomeModels:
    """Train one regressor for Brier score and one for agent cost.

    Args:
        train_df: Training rows, one per context-action pair, with observed
            Brier and agent-cost outcomes.
        new_features: Also give the models ``NEW_FEATURE_COLUMNS``, see
            ``features.py``.
        estimator: Regressor factory name supported by ``make_regressor``.
        seed: Base random seed; each fitted model receives a distinct seed.
        settings: Overrides for the model's default settings, such as
            ``{"max_depth": 4}``. See ``estimators.py``.

    Returns:
        Fitted Brier and cost pipelines. At scoring time they predict one
        absolute outcome for every supplied context-action row.
    """
    _require_training_data(train_df, "fit_outcome_models")
    x = build_option_features(train_df, new_features=new_features)
    if estimator == "multi_output":
        # Fit once on the two outcomes in a stable order. Ridge supports a
        # target matrix directly, so the shared pipeline can predict both
        # columns without wrapping it in one estimator per target.
        joint_model = make_regressor(estimator, seed=seed, **(settings or {}))
        joint_model.fit(x, train_df[["brier", "agent_cost"]].to_numpy())
        return OutcomeModels(joint_model, joint_model, estimator, new_features)

    brier_model = make_regressor(estimator, seed=seed, **(settings or {}))
    cost_model = make_regressor(estimator, seed=seed + 1, **(settings or {}))
    brier_model.fit(x, train_df["brier"].to_numpy())
    cost_model.fit(x, train_df["agent_cost"].to_numpy())
    return OutcomeModels(brier_model, cost_model, estimator, new_features)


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
    x = build_option_features(df, new_features=models.new_features)
    if models.estimator == "multi_output":
        # A single predict call returns [Brier, agent_cost] for every row.
        # Clip each column using the same physical bounds as the separate
        # outcome models below.
        predictions = models.brier.predict(x)
        predicted_brier = np.clip(predictions[:, 0], 0, 1)
        predicted_cost = np.maximum(predictions[:, 1], 0)
    else:
        predicted_brier = np.clip(models.brier.predict(x), 0, 1)
        predicted_cost = np.maximum(models.agent_cost.predict(x), 0)
    return _assemble_scores(df, predicted_brier, predicted_cost)
