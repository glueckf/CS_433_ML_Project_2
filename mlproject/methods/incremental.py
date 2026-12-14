"""Method B: predict how much better and costlier D2 and D3 are than direct."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlproject.config import RANDOM_SEED
from mlproject.data import CONTEXT_KEYS, DIRECT_ACTION
from mlproject.estimators import make_regressor
from mlproject.features import build_option_features
from mlproject.methods.common import (
    TARGET_COLUMNS,
    _assemble_scores,
    _require_complete_actions,
    _require_training_data,
    _validate_score_rows,
)


@dataclass
class IncrementalModels:
    """Direct-Brier and routed-improvement regressors."""

    direct_brier: Pipeline
    delta_brier: Pipeline
    delta_cost: Pipeline
    estimator: str
    new_features: bool = False
    market: bool = True


def fit_incremental_models(
    train_df: pd.DataFrame,
    *,
    new_features: bool = False,
    market: bool = True,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    settings: dict | None = None,
) -> IncrementalModels:
    """Train direct-outcome regressors and routed-delta regressors.

    Args:
        train_df: Complete training data with each action once per context.
        new_features: Also give the models ``NEW_FEATURE_COLUMNS``, see
            ``features.py``.
        market: Keep the market columns. ``False`` leaves out
            ``MARKET_COLUMNS`` (see ``features.py``).
        estimator: Regressor factory name supported by ``make_regressor``.
        seed: Base random seed; each fitted model receives a distinct seed.
        settings: Overrides for the model's default settings, such as
            ``{"max_depth": 4}``. See ``estimators.py``.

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
        direct_brier=make_regressor(estimator, seed=seed, **(settings or {})),
        delta_brier=make_regressor(estimator, seed=seed + 1, **(settings or {})),
        delta_cost=make_regressor(estimator, seed=seed + 2, **(settings or {})),
        estimator=estimator,
        new_features=new_features,
        market=market,
    )
    direct_x = build_option_features(direct, new_features=new_features, market=market)
    routed_x = build_option_features(routed, new_features=new_features, market=market)
    models.direct_brier.fit(direct_x, direct["brier"].to_numpy())
    models.delta_brier.fit(routed_x, paired["delta_brier"].to_numpy())
    models.delta_cost.fit(routed_x, paired["delta_cost"].to_numpy())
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
    n_contexts = df[CONTEXT_KEYS].drop_duplicates().shape[0]
    # Checking only that some direct row exists let a context without one
    # through, and its scores came out as NaN.
    if len(direct) != n_contexts or direct.duplicated(CONTEXT_KEYS).any():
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
                build_option_features(
                    direct, new_features=models.new_features, market=models.market
                )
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
        routed_x = build_option_features(
            df.loc[routed_mask],
            new_features=models.new_features,
            market=models.market,
        )
        delta_brier[routed_mask] = models.delta_brier.predict(routed_x)
        delta_cost[routed_mask] = models.delta_cost.predict(routed_x)
    return _assemble_scores(
        df, np.clip(brier + delta_brier, 0, 1), np.maximum(cost + delta_cost, 0)
    )
