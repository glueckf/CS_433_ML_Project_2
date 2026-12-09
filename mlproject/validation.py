"""Cross-validation that respects question groups.

All rows of one question (every model, every action) share the question's
difficulty and outcome. If some of them were in the training fold and others in
the validation fold, the model would be validated on questions it has already
seen, and the score would be too optimistic. Folds are therefore built from
whole questions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from mlproject.config import RANDOM_SEED


def question_folds(
    df: pd.DataFrame, n_splits: int = 5, seed: int = RANDOM_SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split rows into K folds so that every question lies in exactly one fold.

    Args:
        df: Any table with a ``question_id`` column (long or one row per
            context).
        n_splits: Number of folds.
        seed: Random seed for assigning questions to folds.

    Returns:
        A list of ``(train_positions, validation_positions)`` pairs of integer
        row positions, usable with ``df.iloc``.
    """
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(df, groups=df["question_id"]))


def cross_validate(
    df: pd.DataFrame,
    fit: Callable[[pd.DataFrame], Any],
    predict: Callable[[Any, pd.DataFrame], pd.DataFrame],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every row with a model that never saw its question.

    Works with any method: ``fit`` is one of the ``fit_*`` functions with its
    settings filled in, ``predict`` the matching ``predict_*`` function.

    Args:
        df: The rows to cross-validate on, usually train and validation.
        fit: Takes the training rows of a fold and returns a fitted model.
        predict: Takes the fitted model and rows, returns a score table.
        folds: Row positions, for example from :func:`question_folds`.

    Returns:
        ``(held_out, in_sample)``. ``held_out`` has one score row per row of
        ``df``, each from the model that left that row's fold out.
        ``in_sample`` has the scores each model gives its own training rows,
        for comparing the training score with the held-out score. Both have a
        ``fold`` column and a fresh index.
    """
    held_out, in_sample = [], []
    for fold, (train_positions, check_positions) in enumerate(folds):
        train, check = df.iloc[train_positions], df.iloc[check_positions]
        model = fit(train)
        held_out.append(predict(model, check).assign(fold=fold))
        in_sample.append(predict(model, train).assign(fold=fold))
    return (
        pd.concat(held_out, ignore_index=True),
        pd.concat(in_sample, ignore_index=True),
    )
