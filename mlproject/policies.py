"""Policy-learning formulations for multi-budget routing.

Each formulation builds its training target and translates estimator outputs
into per-action scores. Estimator implementations live in ``estimators.py``.
Only decision-time context and known action attributes are model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.data import (
    ACTION_ATTRIBUTE_COLUMNS,
    ACTIONS,
    CONTEXT_COLUMNS,
    CONTEXT_KEYS,
    DIRECT_ACTION,
)
from mlproject.estimators import make_classifier, make_regressor

FEATURE_COLUMNS = ["model", *CONTEXT_COLUMNS, *ACTION_ATTRIBUTE_COLUMNS]
REGRESSION_CATEGORICAL_COLUMNS = ["model", "source", "action", "action_type"]
CONTEXT_FEATURE_COLUMNS = ["model", *CONTEXT_COLUMNS]
CONTEXT_CATEGORICAL_COLUMNS = ["model", "source"]
TARGET_COLUMNS = ("brier", "agent_cost")
SCORE_COLUMNS = [*CONTEXT_KEYS, "action", "predicted_brier", "predicted_agent_cost"]


# --- Outcome modeling -------------------------------------------------------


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
) -> OutcomeModels:
    """Predict Brier and cost for each action from training action rows."""
    _require_training_data(train_df, "fit_outcome_models")
    brier_model = make_regressor(
        estimator, seed=seed, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
    )
    cost_model = make_regressor(
        estimator, seed=seed + 1, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
    )
    x = _features(train_df)
    brier_model.fit(x, train_df["brier"])
    cost_model.fit(x, train_df["agent_cost"])
    return OutcomeModels(brier_model, cost_model, estimator)


def predict_action_scores(models: OutcomeModels, df: pd.DataFrame) -> pd.DataFrame:
    """Predict absolute Brier and cost for each supplied context-action row."""
    _validate_score_rows(df)
    x = _features(df)
    predicted_brier = np.clip(models.brier.predict(x), 0, 1)
    predicted_cost = np.maximum(models.agent_cost.predict(x), 0)
    return _assemble_scores(df, predicted_brier, predicted_cost)


# --- Incremental modeling ---------------------------------------------------


@dataclass
class IncrementalModels:
    """Direct-outcome and routed-improvement regressors."""

    direct_brier: Pipeline
    direct_cost: Pipeline
    delta_brier: Pipeline
    delta_cost: Pipeline
    estimator: str


def fit_incremental_models(
    train_df: pd.DataFrame,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
) -> IncrementalModels:
    """Predict direct outcomes and routed-action changes relative to direct."""
    _require_training_data(train_df, "fit_incremental_models")
    _require_complete_actions(train_df)
    direct = train_df[train_df["action"] == DIRECT_ACTION].copy()
    routed = train_df[train_df["action"] != DIRECT_ACTION].copy()
    direct_targets = direct.set_index(CONTEXT_KEYS)[list(TARGET_COLUMNS)]
    paired = routed.join(direct_targets, on=CONTEXT_KEYS, rsuffix="_direct")
    if paired[["brier_direct", "agent_cost_direct"]].isna().any().any():
        raise ValueError("Every routed training row needs a matching direct row.")

    paired["delta_brier"] = paired["brier"] - paired["brier_direct"]
    paired["delta_cost"] = paired["agent_cost"] - paired["agent_cost_direct"]
    models = IncrementalModels(
        direct_brier=make_regressor(
            estimator, seed=seed, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
        ),
        direct_cost=make_regressor(
            estimator, seed=seed + 1, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
        ),
        delta_brier=make_regressor(
            estimator, seed=seed + 2, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
        ),
        delta_cost=make_regressor(
            estimator, seed=seed + 3, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
        ),
        estimator=estimator,
    )
    direct_x, routed_x = _features(direct), _features(routed)
    models.direct_brier.fit(direct_x, direct["brier"])
    models.direct_cost.fit(direct_x, direct["agent_cost"])
    models.delta_brier.fit(routed_x, paired["delta_brier"])
    models.delta_cost.fit(routed_x, paired["delta_cost"])
    return models


def predict_incremental_scores(
    models: IncrementalModels, df: pd.DataFrame
) -> pd.DataFrame:
    """Add predicted routed changes to a predicted direct baseline."""
    _validate_score_rows(df)
    direct = df[df["action"] == DIRECT_ACTION].copy()
    if direct.empty or direct.duplicated(CONTEXT_KEYS).any():
        raise ValueError("Scoring rows must contain one direct action per context.")
    baseline = pd.DataFrame(
        {
            "brier": models.direct_brier.predict(_features(direct)),
            "cost": models.direct_cost.predict(_features(direct)),
        },
        index=pd.MultiIndex.from_frame(direct[CONTEXT_KEYS]),
    )
    keys = pd.MultiIndex.from_frame(df[CONTEXT_KEYS])
    brier = baseline["brier"].reindex(keys).to_numpy()
    cost = baseline["cost"].reindex(keys).to_numpy()
    routed_mask = df["action"].to_numpy() != DIRECT_ACTION
    delta_brier, delta_cost = np.zeros(len(df)), np.zeros(len(df))
    if routed_mask.any():
        routed_x = _features(df.loc[routed_mask])
        delta_brier[routed_mask] = models.delta_brier.predict(routed_x)
        delta_cost[routed_mask] = models.delta_cost.predict(routed_x)
    return _assemble_scores(
        df, np.clip(brier + delta_brier, 0, 1), np.maximum(cost + delta_cost, 0)
    )


# --- Pairwise ranking -------------------------------------------------------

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


def _context_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(CONTEXT_FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing context feature columns: {sorted(missing)}")
    x = df[CONTEXT_FEATURE_COLUMNS].copy()
    if x.isna().any().any():
        raise ValueError("Context features contain missing values.")
    return x


def _context_base_rows(df: pd.DataFrame) -> pd.DataFrame:
    columns = list(dict.fromkeys([*CONTEXT_KEYS, *CONTEXT_FEATURE_COLUMNS]))
    return df[columns].drop_duplicates(CONTEXT_KEYS).reset_index(drop=True)


def _pair_rows(df: pd.DataFrame) -> pd.DataFrame:
    base = _context_base_rows(df)
    attrs = df.drop_duplicates("action").set_index("action")
    if not set(ACTIONS).issubset(attrs.index):
        raise ValueError("Pairwise ranking needs all eligible action attributes.")
    rows = []
    for action_a, action_b in combinations(ACTIONS, 2):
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
) -> PairwiseModels:
    """Learn which action wins each pair under training Brier + lambda cost."""
    _require_training_data(train_df, "fit_pairwise_models")
    _require_complete_actions(train_df)
    wide = train_df.pivot(
        index=CONTEXT_KEYS, columns="action", values=["brier", "agent_cost"]
    )
    losses = wide["brier"] + lam * wide["agent_cost"]
    pair_features = _pair_rows(train_df)
    labels = []
    for _, row in pair_features.iterrows():
        context_key = (row["model"], row["question_id"])
        loss_a = losses.at[context_key, row["action_a"]]
        loss_b = losses.at[context_key, row["action_b"]]
        labels.append(int(loss_a <= loss_b))  # ties favor the cheaper first action
    classifier = make_classifier(
        estimator, seed=seed, categorical_columns=PAIR_CATEGORICAL_COLUMNS
    )
    classifier.fit(pair_features[PAIR_FEATURE_COLUMNS], np.asarray(labels))
    return PairwiseModels(classifier, lam, estimator)


def predict_pairwise_scores(models: PairwiseModels, df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pairwise win probabilities into action ranking scores.

    ``predicted_brier`` is a ranking surrogate, not a calibrated outcome.
    Choose with ``select_actions(scores, lam=0)``.
    """
    _validate_score_rows(df)
    pairs = _pair_rows(df)
    p_a_wins = _positive_probability(models.classifier, pairs[PAIR_FEATURE_COLUMNS])
    contexts = _context_base_rows(df)
    n_contexts = len(contexts)
    wins = {action: np.zeros(n_contexts) for action in ACTIONS}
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


# --- Cost-sensitive classification ----------------------------------------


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
    """Learn the training-optimal action label for the selected penalty."""
    _require_training_data(train_df, "fit_cost_sensitive_classifier")
    _require_complete_actions(train_df)
    wide = train_df.pivot(
        index=CONTEXT_KEYS, columns="action", values=["brier", "agent_cost"]
    )
    losses = (wide["brier"] + lam * wide["agent_cost"]).reindex(columns=ACTIONS)
    labels = losses.idxmin(axis=1)
    context_rows = _context_base_rows(train_df).set_index(CONTEXT_KEYS)
    x = _context_features(context_rows.reset_index())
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
    """Return action probabilities as ranking scores for ``select_actions``."""
    _validate_score_rows(df)
    context_rows = _context_base_rows(df)
    probabilities = models.classifier.predict_proba(_context_features(context_rows))
    classes = list(models.classifier.named_steps["estimator"].classes_)
    probability_by_context = {
        (row["model"], row["question_id"]): probabilities[i]
        for i, (_, row) in enumerate(context_rows.iterrows())
    }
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


# --- Shared input checks and score formatting ------------------------------


def _features(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing policy feature columns: {sorted(missing)}")
    x = df[FEATURE_COLUMNS].copy()
    if x.isna().any().any():
        raise ValueError("Policy features contain missing values.")
    return x


def _require_training_data(df: pd.DataFrame, method: str) -> None:
    if "split" not in df or not df["split"].eq("train").all():
        raise ValueError(f"{method} accepts training rows only.")
    if df[list(TARGET_COLUMNS)].isna().any().any():
        raise ValueError("Training rows must have Brier and agent-cost outcomes.")
    _features(df)


def _require_complete_actions(df: pd.DataFrame) -> None:
    counts = df.groupby(CONTEXT_KEYS)["action"].agg(["nunique", "size"])
    complete = (counts["nunique"] == len(ACTIONS)) & (counts["size"] == len(ACTIONS))
    if not complete.all():
        raise ValueError("Training data must contain each action once per context.")


def _validate_score_rows(df: pd.DataFrame) -> None:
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
    _features(df)


def _positive_probability(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(x)
    classes = model.named_steps["estimator"].classes_
    if 1 not in classes:
        return np.zeros(len(x))
    return probabilities[:, list(classes).index(1)]


def _assemble_scores(
    df: pd.DataFrame, brier: np.ndarray, cost: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": df["model"].to_numpy(),
            "question_id": df["question_id"].to_numpy(),
            "action": df["action"].to_numpy(),
            "predicted_brier": brier,
            "predicted_agent_cost": cost,
        }
    )[SCORE_COLUMNS]
