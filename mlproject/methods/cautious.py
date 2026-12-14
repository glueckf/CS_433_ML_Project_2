"""Conservative action scores from question-bootstrap model refits.

The wrapped method is refit on bootstrap samples of whole questions. For each
action, we estimate its Brier improvement over direct execution on every
refit, then use a lower percentile of that improvement as the score. A routed
action is therefore only attractive when its predicted gain survives model
uncertainty.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from mlproject.config import RANDOM_SEED
from mlproject.data import CONTEXT_KEYS, DIRECT_ACTION

__all__ = ["cautious_scores", "cautious_scores_grid"]


def _bootstrap_questions(train_df: pd.DataFrame, rng: np.random.Generator, n_boot: int):
    """Yield full bootstrap samples, keeping all models for each question."""
    question_ids = train_df["question_id"].drop_duplicates().to_numpy()
    for bootstrap_id in range(n_boot):
        sampled = rng.choice(question_ids, size=len(question_ids), replace=True)
        blocks = []
        for occurrence, question_id in enumerate(sampled):
            block = train_df.loc[train_df["question_id"] == question_id].copy()
            # Keep repeated questions as distinct groups in the bootstrap fit.
            block["question_id"] = f"bootstrap-{bootstrap_id}-{occurrence}"
            blocks.append(block)
        yield pd.concat(blocks, ignore_index=True)


def cautious_scores(
    train_df: pd.DataFrame,
    score_df: pd.DataFrame,
    fit: Callable[[pd.DataFrame], Any],
    predict: Callable[[Any, pd.DataFrame], pd.DataFrame],
    *,
    n_boot: int = 100,
    gain_quantile: float = 0.1,
    seed: int = RANDOM_SEED,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Wrap a fitted method with a lower-confidence estimate of Brier gain.

    ``fit`` and ``predict`` are the paired functions of any of methods A–D.
    They are fit on bootstrap samples of question IDs, then predict the same
    rows in ``score_df``. The returned table has the standard action-score
    columns: its Brier value is the direct prediction minus the requested
    lower percentile of predicted gain; cost is averaged over refits.

    Args:
        train_df: Train/validation rows used to fit the wrapped method.
        score_df: Context-action rows to score.
        fit: Wrapped method's fit function, with settings already applied.
        predict: Wrapped method's matching prediction function.
        n_boot: Number of question bootstrap refits.
        gain_quantile: Lower percentile used as the conservative gain bound.
        seed: Random seed for reproducible question resampling.
        progress: Optional callback called after each bootstrap refit with
            ``(completed, total)``.

    Returns:
        Standard score table with conservative Brier predictions.
    """
    return cautious_scores_grid(
        train_df,
        score_df,
        fit,
        predict,
        (gain_quantile,),
        n_boot=n_boot,
        seed=seed,
        progress=progress,
    )[gain_quantile]


def cautious_scores_grid(
    train_df: pd.DataFrame,
    score_df: pd.DataFrame,
    fit: Callable[[pd.DataFrame], Any],
    predict: Callable[[Any, pd.DataFrame], pd.DataFrame],
    gain_quantiles: Sequence[float],
    *,
    n_boot: int = 100,
    seed: int = RANDOM_SEED,
    progress: Callable[[int, int], None] | None = None,
) -> dict[float, pd.DataFrame]:
    """Score several caution percentiles using one shared bootstrap run.

    Each refit trains on a full sample of question IDs drawn with replacement;
    all model/action rows for a question stay together. For every candidate row,
    the gain is paired with that refit's direct prediction. A lower gain
    percentile is subtracted from the mean direct prediction, while cost is
    averaged across refits and remains available to the usual cost-penalty
    selector.

    Sharing refits across percentiles matters because changing the caution
    threshold should not multiply the expensive model-fitting work.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    quantiles = tuple(dict.fromkeys(gain_quantiles))
    if not quantiles or any(not 0 <= q <= 0.5 for q in quantiles):
        raise ValueError("Provide gain quantiles between 0 and 0.5.")
    if train_df["question_id"].nunique() < 2:
        raise ValueError("At least two questions are required for bootstrapping.")

    rng = np.random.default_rng(seed)
    predictions = []
    for completed, sample in enumerate(
        _bootstrap_questions(train_df, rng, n_boot), start=1
    ):
        predictions.append(predict(fit(sample), score_df))
        if progress is not None:
            progress(completed, n_boot)

    keys = [*CONTEXT_KEYS, "action"]
    reference = score_df[keys].reset_index(drop=True)
    stack_brier = np.stack(
        [
            reference.merge(
                pred[keys + ["predicted_brier"]], on=keys, validate="one_to_one"
            )["predicted_brier"].to_numpy()
            for pred in predictions
        ]
    )
    stack_cost = np.stack(
        [
            reference.merge(
                pred[keys + ["predicted_agent_cost"]], on=keys, validate="one_to_one"
            )["predicted_agent_cost"].to_numpy()
            for pred in predictions
        ]
    )
    direct_scores = reference.loc[
        reference["action"] == DIRECT_ACTION, CONTEXT_KEYS
    ].copy()
    gains = []
    for pred in predictions:
        direct_values = pred.loc[
            pred["action"] == DIRECT_ACTION, [*CONTEXT_KEYS, "predicted_brier"]
        ].rename(columns={"predicted_brier": "_direct_brier"})
        direct_values = direct_scores.merge(
            direct_values, on=CONTEXT_KEYS, validate="one_to_one"
        )
        per_row = reference.merge(
            pred[keys + ["predicted_brier"]], on=keys, validate="one_to_one"
        )
        per_row = per_row.merge(
            direct_values[[*CONTEXT_KEYS, "_direct_brier"]],
            on=CONTEXT_KEYS,
            validate="many_to_one",
        )
        gains.append(
            per_row["_direct_brier"].to_numpy() - per_row["predicted_brier"].to_numpy()
        )
    gain_matrix = np.stack(gains)
    results = {}
    for quantile in quantiles:
        conservative_gain = np.quantile(gain_matrix, quantile, axis=0)
        mean_direct_brier = stack_brier.mean(axis=0) + gain_matrix.mean(axis=0)
        conservative_brier = np.clip(mean_direct_brier - conservative_gain, 0, 1)
        results[quantile] = pd.DataFrame(
            {
                **{key: reference[key].to_numpy() for key in CONTEXT_KEYS},
                "action": reference["action"].to_numpy(),
                "predicted_brier": conservative_brier,
                "predicted_agent_cost": stack_cost.mean(axis=0),
            }
        )
    return results
