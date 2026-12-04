"""Method D: predict the best option directly, for one fixed cost penalty."""

from __future__ import annotations

from dataclasses import dataclass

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
    _require_complete_actions,
    _require_training_data,
    _select_features,
    _validate_score_rows,
)


@dataclass
class CostSensitiveModels:
    """Classifier predicting the best action for one cost penalty."""

    classifier: Pipeline
    lam: float
    estimator: str


def fit_cost_sensitive_classifier(
    train_df: pd.DataFrame,
    lam: float,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    max_depth: int = 2,
    min_samples_leaf: int = 10,
) -> CostSensitiveModels:
    """Fit a context-only classifier for the action with lowest penalized loss.

    Args:
        train_df: Complete training outcomes, one row per context-action.
        lam: Cost penalty in Brier points per ``agent_cost`` unit used to
            create labels.
        estimator: Classifier factory name supported by ``make_classifier``.
        seed: Random seed passed to the classifier factory.
        max_depth: Maximum decision-tree depth when using that estimator.
        min_samples_leaf: Minimum leaf size when using a decision tree.

    Returns:
        A fitted classifier that predicts one optimal action label per
        context.
    """
    _require_training_data(train_df, "fit_cost_sensitive_classifier")
    _require_complete_actions(train_df)
    # Pivot to one row per context, then compute one penalized loss per action.
    wide = train_df.pivot(
        index=CONTEXT_KEYS, columns="action", values=["brier", "agent_cost"]
    )
    losses = (wide["brier"] + lam * wide["agent_cost"]).reindex(columns=ACTIONS)
    labels = losses.idxmin(axis=1)
    # Keep only context features: the classifier must choose before observing
    # which action's outcomes would result.
    context_rows = _context_base_rows(train_df).set_index(CONTEXT_KEYS)
    x = _select_features(context_rows.reset_index(), CONTEXT_FEATURE_COLUMNS)
    # Give features and labels the same context index before fitting; the
    # model still receives only the context feature columns in x.
    x.index = context_rows.index
    classifier = make_classifier(
        estimator,
        seed=seed,
        categorical_columns=CONTEXT_CATEGORICAL_COLUMNS,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    classifier.fit(x, labels.reindex(x.index))
    return CostSensitiveModels(classifier, lam, estimator)


def predict_cost_sensitive_scores(
    models: CostSensitiveModels, df: pd.DataFrame
) -> pd.DataFrame:
    """Repeat each predicted action probability across its candidate rows.

    These are ranking surrogates, not calibrated outcome predictions. Use
    ``select_actions(scores, lam=0)``: the trained classifier already encodes
    its fixed ``models.lam`` in the action labels. To sweep cost penalties,
    fit one classifier per penalty rather than passing these scores to
    ``frontier``.

    Args:
        models: Fitted classifier returned by
            :func:`fit_cost_sensitive_classifier`.
        df: Context-action rows to score.

    Returns:
        One score row per supplied context-action. The classifier's
        probability for that action becomes its ranking score; cost is zero.
    """
    _validate_score_rows(df)
    context_rows = _context_base_rows(df)
    # The classifier predicts once per distinct context, not once per action.
    probabilities = models.classifier.predict_proba(
        _select_features(context_rows, CONTEXT_FEATURE_COLUMNS)
    )
    classes = list(models.classifier.named_steps["estimator"].classes_)
    probability_by_context = {
        (row["model"], row["question_id"]): probabilities[i]
        for i, (_, row) in enumerate(context_rows.iterrows())
    }
    # Map each context's probability vector back onto its candidate action
    # rows, selecting the probability column matching that row's action.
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
