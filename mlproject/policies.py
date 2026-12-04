"""Policy-learning formulations for multi-budget routing.

Each formulation builds its training target and translates estimator outputs
into per-action scores. Estimator implementations live in ``estimators.py``.
Only decision-time context and known action attributes are model inputs.

Every ``predict_*`` function returns the same kind of table, so all methods
plug into the same evaluation. It has one row per ``(model, question_id,
action)`` with ``predicted_brier`` and ``predicted_agent_cost``
(``SCORE_COLUMNS``), the shape of ``data/submission_template.csv``.
``select_actions`` and ``frontier`` in ``evaluation.py`` take it from there.
Pairwise ranking and cost-sensitive classification only rank the options:
their cost column is 0, so pick with ``lam=0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.data import (
    ACTIONS,
    CONTEXT_COLUMNS,
    CONTEXT_KEYS,
    DIRECT_ACTION,
    FEATURE_COLUMNS,
)
from mlproject.estimators import make_classifier, make_regressor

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
    """Train one regressor for Brier score and one for agent cost.

    Args:
        train_df: Training rows, one per context-action pair, with observed
            Brier and agent-cost outcomes.
        estimator: Regressor factory name supported by ``make_regressor``.
        seed: Base random seed; each fitted model receives a distinct seed.

    Returns:
        Fitted Brier and cost pipelines. At scoring time they predict one
        absolute outcome for every supplied context-action row.
    """
    _require_training_data(train_df, "fit_outcome_models")
    brier_model = make_regressor(
        estimator, seed=seed, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
    )
    cost_model = make_regressor(
        estimator, seed=seed + 1, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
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


# --- Incremental modeling ---------------------------------------------------


@dataclass
class IncrementalModels:
    """Direct-Brier and routed-improvement regressors."""

    direct_brier: Pipeline
    delta_brier: Pipeline
    delta_cost: Pipeline
    estimator: str


def fit_incremental_models(
    train_df: pd.DataFrame,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
) -> IncrementalModels:
    """Train direct-outcome regressors and routed-delta regressors.

    Args:
        train_df: Complete training data with each action once per context.
        estimator: Regressor factory name supported by ``make_regressor``.
        seed: Base random seed; each fitted model receives a distinct seed.

    Returns:
        Three fitted regressors: direct Brier, plus routed-action changes in
        Brier and cost relative to the direct action. Direct cost is already
        observed in ``direct_agent_cost`` and is used as the baseline.
    """
    _require_training_data(train_df, "fit_incremental_models")
    _require_complete_actions(train_df)
    direct = train_df[train_df["action"] == DIRECT_ACTION].copy()
    routed = train_df[train_df["action"] != DIRECT_ACTION].copy()
    # Collapse the direct rows to one baseline per context. After set_index,
    # (model, question_id) is the index and brier/agent_cost are the two values
    # stored for that context. For example, this table has one row for model A
    # answering question 1, regardless of how many routed actions it has.
    direct_targets = direct.set_index(CONTEXT_KEYS)[list(TARGET_COLUMNS)]
    # Match each routed row to the direct baseline for the same context:
    # left_on uses the keys on routed, while right_index uses the MultiIndex
    # created above. A context with two routed actions therefore produces two
    # paired rows, each carrying its own outcome and the shared direct outcome.
    paired = routed.merge(
        direct_targets,
        left_on=CONTEXT_KEYS,
        right_index=True,
        how="left",  # Keep routed rows even if a direct baseline is missing.
        sort=False,  # Preserve routed row order so targets align with routed_x.
        suffixes=("", "_direct"),  # Name copied targets brier_direct, etc.
        validate="many_to_one",  # Many routed rows may match one direct row.
    )
    # A missing match makes the copied direct target null; fail before those
    # nulls become invalid delta targets for the regressors.
    if paired[["brier_direct", "agent_cost_direct"]].isna().any().any():
        raise ValueError("Every routed training row needs a matching direct row.")

    # Learn the routed outcome change, rather than its absolute outcome, so
    # predictions can be anchored to the context's direct-action baseline.
    paired["delta_brier"] = paired["brier"] - paired["brier_direct"]
    paired["delta_cost"] = paired["agent_cost"] - paired["agent_cost_direct"]
    models = IncrementalModels(
        direct_brier=make_regressor(
            estimator, seed=seed, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
        ),
        delta_brier=make_regressor(
            estimator, seed=seed + 1, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
        ),
        delta_cost=make_regressor(
            estimator, seed=seed + 2, categorical_columns=REGRESSION_CATEGORICAL_COLUMNS
        ),
        estimator=estimator,
    )
    direct_x = _select_features(direct, FEATURE_COLUMNS)
    routed_x = _select_features(routed, FEATURE_COLUMNS)
    models.direct_brier.fit(direct_x, direct["brier"])
    models.delta_brier.fit(routed_x, paired["delta_brier"])
    models.delta_cost.fit(routed_x, paired["delta_cost"])
    return models


def predict_incremental_scores(
    models: IncrementalModels, df: pd.DataFrame
) -> pd.DataFrame:
    """Combine direct baselines with predicted routed-action changes.

    Args:
        models: Fitted regressors returned by :func:`fit_incremental_models`.
        df: Context-action rows to score. Every context must include exactly
            one direct-action row so it has a baseline prediction.

    Returns:
        A score table with the same rows and predicted absolute Brier and
        agent-cost outcomes. Direct cost is read from the known
        ``direct_agent_cost`` input column, and routed costs add a predicted
        change to that baseline.
    """
    _validate_score_rows(df)
    direct = df[df["action"] == DIRECT_ACTION].copy()
    if direct.empty or direct.duplicated(CONTEXT_KEYS).any():
        raise ValueError("Scoring rows must contain one direct action per context.")
    if "direct_agent_cost" not in df.columns:
        raise ValueError("Scoring rows must include the known direct_agent_cost.")
    if df["direct_agent_cost"].isna().any():
        raise ValueError("Scoring rows must have a known direct_agent_cost.")
    # Predict one direct baseline per context and index it by the context key,
    # so reindexing below can broadcast the baseline to every action row.
    baseline = pd.DataFrame(
        {
            "brier": models.direct_brier.predict(
                _select_features(direct, FEATURE_COLUMNS)
            ),
            # Direct execution happens before routing, so its realized cost is
            # known at decision time and does not need to be estimated.
            "cost": direct["direct_agent_cost"].to_numpy(),
        },
        index=pd.MultiIndex.from_frame(direct[CONTEXT_KEYS]),
    )
    keys = pd.MultiIndex.from_frame(df[CONTEXT_KEYS])
    # These arrays now align positionally with df: each action row gets its
    # context's baseline, including repeated baselines for routed actions.
    brier = baseline["brier"].reindex(keys).to_numpy()
    cost = baseline["cost"].reindex(keys).to_numpy()
    routed_mask = df["action"].to_numpy() != DIRECT_ACTION
    delta_brier, delta_cost = np.zeros(len(df)), np.zeros(len(df))
    if routed_mask.any():
        routed_x = _select_features(df.loc[routed_mask], FEATURE_COLUMNS)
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
) -> PairwiseModels:
    """Fit a classifier to prefer the lower-loss action in every pair.

    Args:
        train_df: Complete training outcomes, one row per context-action.
        lam: Cost penalty in Brier points per ``agent_cost`` unit for forming
            pair labels.
        estimator: Classifier factory name supported by ``make_classifier``.
        seed: Random seed passed to the classifier factory.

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
        estimator, seed=seed, categorical_columns=PAIR_CATEGORICAL_COLUMNS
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


# --- Shared input checks and score formatting ------------------------------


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
