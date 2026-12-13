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
from mlproject.features import OPTION_COLUMNS, build_features, build_option_features
from mlproject.methods.common import (
    _assemble_scores,
    _positive_probability,
    _require_complete_actions,
    _require_training_data,
    _validate_score_rows,
)

# Every unordered pair of options, the cheaper option first.
PAIRS = list(combinations(ACTIONS, 2))


@dataclass
class PairwiseModels:
    """Pairwise preference classifier and the penalty used to form labels."""

    classifier: Pipeline
    lam: float
    estimator: str
    new_features: bool = False
    market: bool = True


def _pair_rows(df: pd.DataFrame, new_features: bool, market: bool) -> pd.DataFrame:
    """Build one input row per context and pair of options.

    Args:
        df: Context-action rows with every option once per context.
        new_features: Also add ``NEW_FEATURE_COLUMNS`` to the context part.
        market: Keep ``MARKET_COLUMNS`` in the context part.

    Returns:
        A float table indexed by ``(action_a, action_b, model, question_id)``,
        one block of all contexts per pair in ``PAIRS`` order. The columns are
        those of ``build_features``, then ``OPTION_COLUMNS`` of the first
        option with prefix ``a_`` and of the second with prefix ``b_``.

    Raises:
        ValueError: If a context does not have every option.
    """
    context = build_features(df, new_features=new_features, market=market)
    options = build_option_features(df)[OPTION_COLUMNS]
    blocks = [
        pd.concat(
            [
                context,
                options.xs(a, level="action").reindex(context.index).add_prefix("a_"),
                options.xs(b, level="action").reindex(context.index).add_prefix("b_"),
            ],
            axis=1,
        )
        for a, b in PAIRS
    ]
    pairs = pd.concat(blocks, keys=PAIRS, names=["action_a", "action_b"])
    if pairs.isna().any().any():
        raise ValueError("Pairwise ranking needs every option for every context.")
    return pairs


def fit_pairwise_models(
    train_df: pd.DataFrame,
    lam: float = 0.0,
    *,
    new_features: bool = False,
    market: bool = True,
    estimator: str = "random_forest",
    seed: int = RANDOM_SEED,
    settings: dict | None = None,
) -> PairwiseModels:
    """Fit a classifier to prefer the lower-loss action in every pair.

    Args:
        train_df: Complete training outcomes, one row per context-action.
        lam: Cost penalty in Brier points per USD of ``agent_cost`` for
            forming pair labels.
        new_features: Also give the model ``NEW_FEATURE_COLUMNS``, see
            ``features.py``.
        market: Keep the market columns. ``False`` leaves out
            ``MARKET_COLUMNS`` (see ``features.py``).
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
    # One row per context and one column per action, so losses compare directly.
    wide = train_df.pivot(
        index=CONTEXT_KEYS, columns="action", values=["brier", "agent_cost"]
    )
    losses = wide["brier"] + lam * wide["agent_cost"]
    pairs = _pair_rows(train_df, new_features, market)
    # Label 1 when the first option is at least as good. Ties go to the first,
    # which is the cheaper one.
    labels = np.concatenate(
        [
            (losses[a] <= losses[b]).reindex(pairs.loc[(a, b)].index).to_numpy()
            for a, b in PAIRS
        ]
    ).astype(int)
    classifier = make_classifier(estimator, seed=seed, **(settings or {}))
    classifier.fit(pairs, labels)
    return PairwiseModels(classifier, lam, estimator, new_features, market)


def predict_pair_probabilities(models: PairwiseModels, df: pd.DataFrame) -> pd.Series:
    """Predict, for every context and pair, the chance that the first option wins.

    Args:
        models: Fitted pairwise model returned by :func:`fit_pairwise_models`.
        df: Rows to score, with every option once per context.

    Returns:
        One probability per context and pair in ``PAIRS``, indexed by
        ``(action_a, action_b, model, question_id)``.
    """
    _validate_score_rows(df)
    pairs = _pair_rows(df, models.new_features, models.market)
    return pd.Series(
        _positive_probability(models.classifier, pairs),
        index=pairs.index,
        name="p_first_wins",
    )


def predict_pairwise_scores(models: PairwiseModels, df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pairwise win probabilities into action ranking scores.

    ``predicted_brier`` is a ranking surrogate, not a calibrated outcome.
    Choose with ``select_actions(scores, lam=0)``.

    Args:
        models: Fitted pairwise model returned by :func:`fit_pairwise_models`.
        df: Rows to score, with every option once per context.

    Returns:
        One score row per supplied context-action. The predicted Brier column
        encodes average pairwise rank; predicted cost is zero because this
        formulation ranks actions directly.
    """
    p_a_wins = predict_pair_probabilities(models, df)
    # Sum each option's win probability over its opponents, per context.
    wins = {action: 0.0 for action in ACTIONS}
    for a, b in PAIRS:
        wins[a] = wins[a] + p_a_wins.loc[(a, b)]
        wins[b] = wins[b] + 1 - p_a_wins.loc[(a, b)]
    wins_per_row = (
        pd.DataFrame(wins)
        .stack()
        .reindex(pd.MultiIndex.from_frame(df[[*CONTEXT_KEYS, "action"]]))
        .to_numpy()
    )
    return _assemble_scores(
        df, 1 - wins_per_row / (len(ACTIONS) - 1), np.zeros(len(df))
    )
