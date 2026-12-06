"""Reusable grouped cross-validation helpers for policy-learning methods."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

import pandas as pd

from mlproject.config import RANDOM_SEED
from mlproject.evaluation import frontier
from mlproject.validation import question_folds

Model = TypeVar("Model")
FittedModel = TypeVar("FittedModel")


@dataclass
class FoldPredictions:
    """In-fold and held-out predictions produced by one CV rotation."""

    train_rows: pd.DataFrame
    train_scores: pd.DataFrame
    heldout_rows: pd.DataFrame
    heldout_scores: pd.DataFrame


def grouped_cv_predictions(  # noqa: UP047 -- also supports local Python 3.11
    df: pd.DataFrame,
    fit_model: Callable[[pd.DataFrame, int], Model],
    predict_scores: Callable[[Model, pd.DataFrame], pd.DataFrame],
    *,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
    folds: Sequence[tuple[object, object]] | None = None,
) -> list[FoldPredictions]:
    """Fit and score each question-grouped cross-validation rotation.

    All rows for a question stay in one fold, so another model or action for
    the same question cannot leak from the training rows into validation.
    Training copies are marked ``split="train"`` for estimators that guard
    against fitting on the chronological validation or test split.

    Args:
        df: Development rows with outcomes and a ``question_id`` column.
        fit_model: Callback taking a training dataframe and random seed.
        predict_scores: Callback returning one prediction row per input row.
        n_splits: Number of grouped folds.
        seed: Base seed controlling both fold assignment and fit callbacks.
        folds: Optional precomputed fold positions shared across candidates.

    Returns:
        One result per rotation, with in-fold and held-out data and scores.
        Each context appears once among held-out rows and in ``n_splits - 1``
        in-fold training results.
    """
    rotations = []
    fold_positions = (
        folds if folds is not None else question_folds(df, n_splits=n_splits, seed=seed)
    )
    for fold_index, (train_positions, heldout_positions) in enumerate(fold_positions):
        train_rows = df.iloc[train_positions].copy()
        if "split" in train_rows:
            # Model fit functions accept only the training split. A CV fold is
            # training data even when its original rows came from validation.
            train_rows["split"] = "train"
        heldout_rows = df.iloc[heldout_positions]
        model = fit_model(train_rows, seed + fold_index)
        rotations.append(
            FoldPredictions(
                train_rows=train_rows,
                train_scores=predict_scores(model, train_rows),
                heldout_rows=heldout_rows,
                heldout_scores=predict_scores(model, heldout_rows),
            )
        )
    return rotations


def cross_validate_candidates(  # noqa: UP047 -- also supports local Python 3.11
    development: pd.DataFrame,
    candidates: Iterable[Model],
    fit_candidate: Callable[[Model, pd.DataFrame, int], FittedModel],
    predict_scores: Callable[[FittedModel, pd.DataFrame], pd.DataFrame],
    lambdas: Sequence[float],
    *,
    candidate_metadata: Callable[[Model], Mapping[str, object]],
    candidate_name: Callable[[Model], str],
    candidate_id: Callable[[Model], Hashable] | None = None,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compare model candidates using pooled grouped out-of-fold predictions.

    The callbacks provide the model-specific fitting and candidate metadata;
    this function handles fold reuse, prediction pooling, policy frontiers, and
    selection at each cost preference. Candidate IDs must be unique; display
    names may repeat when metadata such as feature settings distinguishes them.

    Args:
        development: Training rows used for grouped cross-validation.
        candidates: Candidate configurations to compare.
        fit_candidate: Fits one candidate on one training fold.
        predict_scores: Scores rows with a fitted candidate model.
        lambdas: Cost preferences evaluated on each candidate's predictions.
        candidate_metadata: Returns extra columns to include in the result.
        candidate_name: Returns the display name for each candidate; names may
            repeat when metadata distinguishes configurations.
        candidate_id: Returns its unique selection identity. Defaults to name.
        n_splits: Number of question-grouped folds.
        seed: Seed used for fold assignment and fold-specific model fits.

    Returns:
        A row per candidate and lambda, including in-fold and out-of-fold
        metrics and a ``selected`` flag based on minimum cross-validated loss.

    Raises:
        ValueError: If rows include a non-training split or candidate IDs are
            not unique.
    """
    candidates = list(candidates)
    if development.empty or (
        "split" in development and not development["split"].eq("train").all()
    ):
        raise ValueError("Candidate selection CV accepts training rows only.")
    identity = candidate_id or candidate_name
    candidate_ids = [identity(candidate) for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Candidate IDs must be unique for cross-validation.")

    folds = question_folds(development, n_splits=n_splits, seed=seed)
    metric_rows: list[dict[str, object]] = []
    for candidate in candidates:

        def fit_one(
            rows: pd.DataFrame,
            fold_seed: int,
            candidate: Model = candidate,
        ) -> FittedModel:
            """Fit the current candidate on one fold's training rows."""
            return fit_candidate(candidate, rows, fold_seed)

        rotations = grouped_cv_predictions(
            development,
            fit_one,
            predict_scores,
            n_splits=n_splits,
            seed=seed,
            folds=folds,
        )
        train_curve = (
            pd.concat(
                [
                    frontier(fold.train_rows, fold.train_scores, lambdas)
                    for fold in rotations
                ]
            )
            .groupby(level=0)
            .mean()
        )
        pooled_oof = pd.concat(
            [fold.heldout_scores for fold in rotations], ignore_index=True
        )
        cv_curve = frontier(development, pooled_oof, lambdas)
        metadata = dict(candidate_metadata(candidate))
        for lam in lambdas:
            metric_rows.append(
                {
                    **metadata,
                    "candidate": candidate_name(candidate),
                    "_candidate_id": identity(candidate),
                    "lam": lam,
                    "train_brier": train_curve.loc[lam, "brier"],
                    "train_cost": train_curve.loc[lam, "cost"],
                    "cv_brier": cv_curve.loc[lam, "brier"],
                    "cv_cost": cv_curve.loc[lam, "cost"],
                    "cv_loss": cv_curve.loc[lam, "brier"]
                    + lam * cv_curve.loc[lam, "cost"],
                }
            )

    metrics = pd.DataFrame(metric_rows)
    winners = metrics.loc[
        metrics.groupby("lam")["cv_loss"].idxmin(), ["lam", "_candidate_id"]
    ].assign(selected=True)
    metrics = metrics.merge(winners, how="left", on=["lam", "_candidate_id"])
    metrics["selected"] = metrics["selected"].fillna(False)
    metrics = metrics.drop(columns="_candidate_id")
    return metrics


def find_selected_candidate(  # noqa: UP047 -- also supports local Python 3.11
    metrics: pd.DataFrame,
    candidates: Iterable[Model],
    lam: float,
    *,
    candidate_name: Callable[[Model], str],
    candidate_features: Callable[[Model], object] | None = None,
) -> Model:
    """Return the candidate selected by cross-validation at one lambda.

    Args:
        metrics: Results returned by :func:`cross_validate_candidates`.
        candidates: Candidate configurations that were evaluated.
        lam: Cost preference whose selected candidate should be recovered.
        candidate_name: Returns the candidate's unique display name.
        candidate_features: Optional callback for matching a feature flag
            stored in the metrics as ``new_features``.

    Returns:
        The candidate marked selected at ``lam``.

    Raises:
        IndexError: If no selected candidate exists for ``lam``.
        ValueError: If the selected row does not match exactly one candidate.
    """
    selected = metrics.loc[(metrics["lam"] == lam) & metrics["selected"]].iloc[0]
    matches = [
        candidate
        for candidate in candidates
        if candidate_name(candidate) == selected["candidate"]
        and (
            candidate_features is None
            or candidate_features(candidate) == selected.get("new_features")
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one selected candidate at lambda {lam}, found {len(matches)}."
        )
    return matches[0]
