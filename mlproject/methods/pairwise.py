"""Method C: for every pair of options, predict which one is better."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, CONTEXT_KEYS
from mlproject.estimators import make_classifier
from mlproject.methods.common import (
    CONTEXT_CATEGORICAL_COLUMNS,
    CONTEXT_FEATURE_COLUMNS,
    SCORE_COLUMNS,
    _context_base_rows,
    _positive_probability,
    _require_complete_actions,
    _require_training_data,
    _validate_score_rows,
)

PAIR_CATEGORICAL_COLUMNS = [*CONTEXT_CATEGORICAL_COLUMNS, "action_a", "action_b"]
PAIR_FEATURE_COLUMNS = [
    *CONTEXT_FEATURE_COLUMNS,
    "action_a",
    "action_b",
    "budget_a",
    "tools_a",
    "budget_b",
    "tools_b",
]


@dataclass
class PairwiseModels:
    """Pairwise preference classifier and the penalty used to form labels."""

    classifier: Pipeline
    lam: float
    estimator: str


def _pair_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Build one feature row per context and eligible action pair.

    Args:
        df: Context-action rows containing each eligible action at least
            once, with its budget attributes.

    Returns:
        A long table with one row per context and unordered pair of actions,
        containing context metadata, context features, both action labels,
        and both actions' budget attributes.

    Raises:
        ValueError: If an eligible action is absent or its budget attributes
            vary between contexts.
    """
    base = _context_base_rows(df)
    # These budget attributes describe the action itself, so the pair table
    # uses one action-to-attributes mapping shared by every context.
    action_attribute_columns = ["delegation_budget_D", "subagent_tool_budget_T"]
    attribute_counts = df.groupby("action")[action_attribute_columns].nunique(
        dropna=False
    )
    if attribute_counts.gt(1).any().any():
        raise ValueError("Action budget attributes must be constant for each action.")
    attrs = df.drop_duplicates("action").set_index("action")
    if not set(ACTIONS).issubset(attrs.index):
        raise ValueError("Pairwise ranking needs all eligible action attributes.")
    rows = []
    for action_a, action_b in combinations(ACTIONS, 2):
        # Each generated table has one row per context for this particular
        # action pair. Concatenating them yields one row per context-pair.
        pair = base.copy()
        pair["action_a"], pair["action_b"] = action_a, action_b
        pair["budget_a"] = float(attrs.loc[action_a, "delegation_budget_D"])
        pair["tools_a"] = float(attrs.loc[action_a, "subagent_tool_budget_T"])
        pair["budget_b"] = float(attrs.loc[action_b, "delegation_budget_D"])
        pair["tools_b"] = float(attrs.loc[action_b, "subagent_tool_budget_T"])
        rows.append(pair)
    # Keep the context keys alongside model features so labels can be looked
    # up without accidentally passing identifiers to the classifier.
    metadata_columns = [
        column for column in CONTEXT_KEYS if column not in PAIR_FEATURE_COLUMNS
    ]
    return pd.concat(rows, ignore_index=True)[
        [*metadata_columns, *PAIR_FEATURE_COLUMNS]
    ]


def fit_pairwise_models(
    train_df: pd.DataFrame,
    lam: float = 0.0,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    settings: dict | None = None,
) -> PairwiseModels:
    """Fit a classifier to prefer the lower-loss action in every pair.

    Args:
        train_df: Complete training outcomes, one row per context-action.
        lam: Cost penalty in Brier points per ``agent_cost`` unit for forming
            pair labels.
        estimator: Classifier factory name supported by ``make_classifier``.
        seed: Random seed passed to the classifier factory.
        settings: Overrides for the model's default settings, such as
            ``{"max_depth": 4}``. See ``estimators.py``.

    Returns:
        A fitted pairwise classifier. Its positive class means the first
        action in a pair has lower training loss (or wins a tie).
    """
    _require_training_data(train_df, "fit_pairwise_models")
    _require_complete_actions(train_df)
    # Collapse the long action table into one row per context, with one column
    # per action and outcome; this makes each action's loss directly comparable.
    wide = train_df.pivot(
        index=CONTEXT_KEYS, columns="action", values=["brier", "agent_cost"]
    )
    losses = wide["brier"] + lam * wide["agent_cost"]
    # Expand contexts to one row per action pair. Each row keeps context
    # features and both actions' known attributes, but no observed outcomes.
    pair_features = _pair_rows(train_df)
    labels = []
    for _, row in pair_features.iterrows():
        context_key = (row["model"], row["question_id"])
        loss_a = losses.at[context_key, row["action_a"]]
        loss_b = losses.at[context_key, row["action_b"]]
        labels.append(int(loss_a <= loss_b))  # ties favor the cheaper first action
    classifier = make_classifier(
        estimator,
        seed=seed,
        categorical_columns=PAIR_CATEGORICAL_COLUMNS,
        **(settings or {}),
    )
    classifier.fit(pair_features[PAIR_FEATURE_COLUMNS], np.asarray(labels))
    return PairwiseModels(classifier, lam, estimator)


def predict_pairwise_scores(models: PairwiseModels, df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pairwise win probabilities into action ranking scores.

    ``predicted_brier`` is a ranking surrogate, not a calibrated outcome.
    Choose with ``select_actions(scores, lam=0)``.

    Args:
        models: Fitted pairwise model returned by :func:`fit_pairwise_models`.
        df: Rows to score, including all eligible action attributes per
            context.

    Returns:
        One score row per supplied context-action. The predicted Brier column
        encodes average pairwise rank; predicted cost is zero because this
        formulation ranks actions directly.
    """
    _validate_score_rows(df)
    pairs = _pair_rows(df)
    p_a_wins = _positive_probability(models.classifier, pairs[PAIR_FEATURE_COLUMNS])
    contexts = _context_base_rows(df)
    n_contexts = len(contexts)
    wins = {action: np.zeros(n_contexts) for action in ACTIONS}
    # Pair rows are concatenated in combinations() order, with all contexts
    # for each pair. Sum each action's win probability across its opponents.
    for pair_i, (action_a, action_b) in enumerate(combinations(ACTIONS, 2)):
        start, stop = pair_i * n_contexts, (pair_i + 1) * n_contexts
        wins[action_a] += p_a_wins[start:stop]
        wins[action_b] += 1 - p_a_wins[start:stop]
    positions = {
        (row["model"], row["question_id"]): i
        for i, (_, row) in enumerate(contexts.iterrows())
    }
    rows = []
    for _, row in df[[*CONTEXT_KEYS, "action"]].iterrows():
        i = positions[(row["model"], row["question_id"])]
        rows.append(
            {
                "model": row["model"],
                "question_id": row["question_id"],
                "action": row["action"],
                "predicted_brier": 1 - wins[row["action"]][i] / (len(ACTIONS) - 1),
                "predicted_agent_cost": 0.0,
            }
        )
    return pd.DataFrame(rows)[SCORE_COLUMNS]
