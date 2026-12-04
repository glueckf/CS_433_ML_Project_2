"""Input checks and the score table that all four methods share."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.data import ACTIONS, CONTEXT_COLUMNS, CONTEXT_KEYS, FEATURE_COLUMNS

CONTEXT_FEATURE_COLUMNS = ["model", *CONTEXT_COLUMNS]
CONTEXT_CATEGORICAL_COLUMNS = ["model", "source"]
TARGET_COLUMNS = ("brier", "agent_cost")
SCORE_COLUMNS = [*CONTEXT_KEYS, "action", "predicted_brier", "predicted_agent_cost"]


def _select_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select and validate a requested set of model-input columns.

    Args:
        df: Source table containing candidate feature columns.
        columns: Exact ordered list of columns the model expects.

    Returns:
        A copy containing only ``columns``, in the requested order.

    Raises:
        ValueError: If a requested column is missing or contains null values.
    """
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing policy feature columns: {sorted(missing)}")
    x = df[columns].copy()
    if x.isna().any().any():
        raise ValueError("Policy features contain missing values.")
    return x


def _context_base_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one context-feature row for each context in the long table.

    Args:
        df: Context-action rows containing context keys and context features.

    Returns:
        One row per ``(model, question_id)``, with context keys and model
        features, in first-seen order.
    """
    # Reduce the long context-action table to one feature row per context.
    columns = list(dict.fromkeys([*CONTEXT_KEYS, *CONTEXT_FEATURE_COLUMNS]))
    return df[columns].drop_duplicates(CONTEXT_KEYS).reset_index(drop=True)


def _require_training_data(df: pd.DataFrame, method: str) -> None:
    """Check that fitting inputs contain training rows, targets, and features.

    Args:
        df: Candidate fitting rows.
        method: Calling function's name, included in split-related errors.

    Returns:
        ``None`` when the input is valid.

    Raises:
        ValueError: If rows are not all from the training split, targets are
            missing, or required policy features are absent or null.
    """
    if "split" not in df or not df["split"].eq("train").all():
        raise ValueError(f"{method} accepts training rows only.")
    if df[list(TARGET_COLUMNS)].isna().any().any():
        raise ValueError("Training rows must have Brier and agent-cost outcomes.")
    _select_features(df, FEATURE_COLUMNS)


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
    _select_features(df, FEATURE_COLUMNS)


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
