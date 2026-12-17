"""Method A: predict the Brier score and cost of every option.

By default one model learns all options together and gets the option as a 0/1
input. With ``per_option=True`` every option gets its own model instead.

The difference matters for ridge. A shared linear model can only add the same
amount to every context's Brier per option. So it ranks the options the same
way for every context, and at ``lam=0`` it always picks the same option. One
model per option lets the effect of routing depend on the context. Trees can
learn that from a shared model too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, CONTEXT_KEYS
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

    ``brier`` and ``agent_cost`` are separate models for ordinary estimators.
    For ``multi_output`` they both reference the same model, which predicts
    both outcomes. With ``per_option=True``, the model or models are keyed by
    action.
    """

    brier: Pipeline | dict[str, Pipeline]
    agent_cost: Pipeline | dict[str, Pipeline]
    estimator: str
    new_features: bool = False
    market: bool = True


def fit_outcome_models(
    train_df: pd.DataFrame,
    *,
    new_features: bool = False,
    market: bool = True,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    settings: dict | None = None,
    per_option: bool = False,
) -> OutcomeModels:
    """Train regressors for the Brier score and the agent cost.

    Args:
        train_df: Training rows, one per context-action pair, with observed
            Brier and agent-cost outcomes.
        new_features: Also give the models ``NEW_FEATURE_COLUMNS``, see
            ``features.py``.
        market: Keep the market columns. ``False`` leaves out
            ``MARKET_COLUMNS`` (see ``features.py``).
        estimator: Regressor factory name supported by ``make_regressor``.
        seed: Base random seed; each fitted model receives a distinct seed.
        settings: Overrides for the model's default settings, such as
            ``{"max_depth": 4}``. See ``estimators.py``.
        per_option: Train one Brier and one cost model per option instead of
            one shared model each. See the module docstring for why.

    Returns:
        Fitted pipelines for Brier and cost, or joint multi-output pipelines.
        With ``per_option=True``, the returned models are keyed by action.
        At scoring time they predict the absolute outcomes for every supplied
        context-action row.
    """
    _require_training_data(train_df, "fit_outcome_models")
    x = build_option_features(train_df, new_features=new_features, market=market)

    if estimator == "multi_output":
        targets = train_df[["brier", "agent_cost"]].to_numpy()

        def fit_joint(rows: np.ndarray, model_seed: int) -> Pipeline:
            """Fit one model to both outcomes on the selected rows."""
            model = make_regressor(estimator, seed=model_seed, **(settings or {}))
            model.fit(x[rows], targets[rows])
            return model

        if not per_option:
            rows = np.ones(len(train_df), dtype=bool)
            model = fit_joint(rows, seed)
            return OutcomeModels(model, model, estimator, new_features, market)

        joint_models: dict[str, Pipeline] = {}
        for number, action in enumerate(ACTIONS):
            rows = (train_df["action"] == action).to_numpy()
            joint_models[action] = fit_joint(rows, seed + number)
        # Both fields reference the same per-action models; each predicts
        # [Brier, agent_cost] for the rows belonging to that action.
        return OutcomeModels(
            joint_models, joint_models, estimator, new_features, market
        )

    def fit_pair(rows: np.ndarray, seed: int) -> tuple[Pipeline, Pipeline]:
        """Fit a Brier and a cost model on the rows marked in ``rows``."""
        brier = make_regressor(estimator, seed=seed, **(settings or {}))
        cost = make_regressor(estimator, seed=seed + 1, **(settings or {}))
        brier.fit(x[rows], train_df["brier"].to_numpy()[rows])
        cost.fit(x[rows], train_df["agent_cost"].to_numpy()[rows])
        return brier, cost

    if not per_option:
        brier, cost = fit_pair(np.ones(len(train_df), dtype=bool), seed)
        return OutcomeModels(brier, cost, estimator, new_features, market)

    brier, cost = {}, {}
    for number, action in enumerate(ACTIONS):
        rows = (train_df["action"] == action).to_numpy()
        brier[action], cost[action] = fit_pair(rows, seed + 2 * number)
    return OutcomeModels(brier, cost, estimator, new_features, market)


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
    x = build_option_features(
        df, new_features=models.new_features, market=models.market
    )
    actions = df["action"].to_numpy()
    if models.estimator == "multi_output":
        predictions = _predict_multi_output(models.brier, x, actions)
        predicted_brier = np.clip(predictions[:, 0], 0, 1)
        predicted_cost = np.maximum(predictions[:, 1], 0)
    else:
        predicted_brier = np.clip(_predict(models.brier, x, actions), 0, 1)
        predicted_cost = np.maximum(_predict(models.agent_cost, x, actions), 0)
    return _assemble_scores(df, predicted_brier, predicted_cost)


def _predict(
    model: Pipeline | dict[str, Pipeline], x: pd.DataFrame, actions: np.ndarray
) -> np.ndarray:
    """Predict with one shared model, or with each row's option model."""
    if not isinstance(model, dict):
        return model.predict(x)
    predictions = np.zeros(len(x))
    for action, option_model in model.items():
        rows = actions == action
        if rows.any():
            predictions[rows] = option_model.predict(x[rows])
    return predictions


def _predict_multi_output(
    model: Pipeline | dict[str, Pipeline], x: pd.DataFrame, actions: np.ndarray
) -> np.ndarray:
    """Predict both outcomes with one shared model or one model per action."""
    if not isinstance(model, dict):
        return model.predict(x)

    predictions = np.zeros((len(x), 2))
    for action, option_model in model.items():
        rows = actions == action
        if rows.any():
            predictions[rows] = option_model.predict(x[rows])
    return predictions


def brier_error(scores: pd.DataFrame, df: pd.DataFrame) -> float:
    """Mean squared error of the predicted Brier, averaged over the folds."""
    keys = [*CONTEXT_KEYS, "action"]
    rows = scores.merge(df[[*keys, "brier"]], on=keys, validate="many_to_one")
    squared = (rows["predicted_brier"] - rows["brier"]) ** 2
    return float(squared.groupby(rows["fold"]).mean().mean())
