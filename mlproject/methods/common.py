"""Input checks and the score table that all four methods share.

Also :func:`fit_per_llm` and :func:`predict_per_llm`, which train any method
once per LLM instead of once for all LLMs together (#18).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.data import ACTIONS, CONTEXT_KEYS, FEATURE_COLUMNS

TARGET_COLUMNS = ("brier", "agent_cost")
SCORE_COLUMNS = [*CONTEXT_KEYS, "action", "predicted_brier", "predicted_agent_cost"]


def _require_inputs(df: pd.DataFrame) -> None:
    """Check that every column a method may read is there and filled.

    Raises:
        ValueError: If a column of ``FEATURE_COLUMNS`` is missing or has
            missing values.
    """
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing policy feature columns: {sorted(missing)}")
    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Policy features contain missing values.")


def _require_training_data(df: pd.DataFrame, method: str) -> None:
    """Check that fitting inputs contain no test rows, targets, and features.

    Train and validation rows are both allowed. Cross-validation mixes them
    (#8), and before predicting test we refit on both.

    Args:
        df: Candidate fitting rows.
        method: Calling function's name, included in split-related errors.

    Returns:
        ``None`` when the input is valid.

    Raises:
        ValueError: If a row is from the test split or has no split, targets
            are missing, or required policy features are absent or null.
    """
    if "split" not in df or not df["split"].isin(["train", "validation"]).all():
        raise ValueError(f"{method} accepts train and validation rows only.")
    if df[list(TARGET_COLUMNS)].isna().any().any():
        raise ValueError("Training rows must have Brier and agent-cost outcomes.")
    _require_inputs(df)


def _require_complete_actions(df: pd.DataFrame) -> None:
    """Require each context to contain every eligible action exactly once.

    Args:
        df: Training context-action rows.

    Returns:
        ``None`` when action coverage is complete.

    Raises:
        ValueError: If a context is missing an action or has duplicate actions.
    """
    counts = df.groupby(CONTEXT_KEYS)["action"].agg(["nunique", "size"])
    complete = (counts["nunique"] == len(ACTIONS)) & (counts["size"] == len(ACTIONS))
    if not complete.all():
        raise ValueError("Training data must contain each action once per context.")


def _validate_score_rows(df: pd.DataFrame) -> None:
    """Validate the keys, action labels, and features needed for scoring.

    Args:
        df: Context-action rows to pass to a prediction function.

    Returns:
        ``None`` when the scoring rows are valid.

    Raises:
        ValueError: If required columns or feature values are missing, an
            action is unknown, or a context-action row is duplicated.
    """
    required = {
        *CONTEXT_KEYS,
        "action",
        "delegation_budget_D",
        "subagent_tool_budget_T",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing scoring columns: {sorted(missing)}")
    if not set(df["action"]).issubset(ACTIONS):
        raise ValueError("Scoring data contains an unknown action.")
    if df.duplicated([*CONTEXT_KEYS, "action"]).any():
        raise ValueError("Scoring data has duplicate context-action rows.")
    _require_inputs(df)


def _positive_probability(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    """Return the classifier probability for the positive label ``1``.

    Args:
        model: Fitted classifier pipeline with ``predict_proba`` support.
        x: Feature rows to score.

    Returns:
        One probability per row. If the fitted classifier saw no positive
        examples, returns zeros for all rows.
    """
    probabilities = model.predict_proba(x)
    classes = model.named_steps["estimator"].classes_
    if 1 not in classes:
        return np.zeros(len(x))
    return probabilities[:, list(classes).index(1)]


def fit_per_llm(
    fit: Callable[[pd.DataFrame], Any], train: pd.DataFrame
) -> dict[str, Any]:
    """Train a method once per LLM, each time on that LLM's rows only.

    By default a method learns from all five LLMs together and sees the LLM
    only as an input. Here every LLM gets its own model, so it can learn its
    own patterns, but from a fifth of the data.

    Args:
        fit: One of the ``fit_*`` functions with its settings filled in, for
            example ``partial(fit_outcome_models, estimator="ridge")``.
        train: Training rows of any number of LLMs.

    Returns:
        The fitted models, keyed by LLM (the ``model`` column).
    """
    return {llm: fit(rows) for llm, rows in train.groupby("model")}


def predict_per_llm(
    predict: Callable[[Any, pd.DataFrame], pd.DataFrame],
    models: dict[str, Any],
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Score every row with the model of its own LLM.

    Args:
        predict: The ``predict_*`` function that matches the ``fit`` passed
            to :func:`fit_per_llm`.
        models: The output of :func:`fit_per_llm`.
        df: Rows to score.

    Returns:
        One score table for all rows, as ``predict`` returns it.

    Raises:
        ValueError: If ``df`` has an LLM that no model was trained for.
    """
    unknown = set(df["model"]) - set(models)
    if unknown:
        raise ValueError(f"No model was trained for LLMs {sorted(unknown)}.")
    parts = [predict(models[llm], rows) for llm, rows in df.groupby("model")]
    return pd.concat(parts, ignore_index=True)


def _assemble_scores(
    df: pd.DataFrame, brier: np.ndarray, cost: np.ndarray
) -> pd.DataFrame:
    """Format aligned predictions as the shared per-action score table.

    Args:
        df: Context-action rows whose keys and actions label each prediction.
        brier: Predicted Brier score for each row of ``df``.
        cost: Predicted agent cost for each row of ``df``.

    Returns:
        A dataframe with context keys, action, ``predicted_brier``, and
        ``predicted_agent_cost`` columns.
    """
    return pd.DataFrame(
        {
            "model": df["model"].to_numpy(),
            "question_id": df["question_id"].to_numpy(),
            "action": df["action"].to_numpy(),
            "predicted_brier": brier,
            "predicted_agent_cost": cost,
        }
    )[SCORE_COLUMNS]
