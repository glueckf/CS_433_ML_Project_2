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


def subsample_folds(
    df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fraction: float,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Keep a random share of the training questions in every fold.

    The held-out positions stay as they are, so a model trained on less data
    is still scored on the same questions. Whole questions are kept or
    dropped, because the contexts of one question share its outcome.

    Args:
        df: The table the folds index into, with a ``question_id`` column.
        folds: Row positions, for example from :func:`question_folds`.
        fraction: Share of each fold's training questions to keep, in (0, 1].
        seed: Random seed for which questions are kept.

    Returns:
        Folds in the same format, with fewer training positions.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}.")
    rng = np.random.default_rng(seed)
    question_ids = df["question_id"].to_numpy()
    subsampled = []
    for train_positions, check_positions in folds:
        questions = np.unique(question_ids[train_positions])
        n_keep = max(1, round(fraction * len(questions)))
        kept = rng.choice(questions, size=n_keep, replace=False)
        keep = np.isin(question_ids[train_positions], kept)
        subsampled.append((train_positions[keep], check_positions))
    return subsampled


def leave_one_llm_out(
    df: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split every fold further, so that each LLM is held out once (#18).

    For each fold and each LLM, the model trains on the fold's training
    questions of the other LLMs and is scored on the fold's held-out
    questions of that LLM. It never sees the LLM, and never sees the
    question through another LLM either.

    Args:
        df: The table the folds index into, with a ``model`` column.
        folds: Row positions, for example from :func:`question_folds`.

    Returns:
        Folds in the same format, one per fold and LLM. Every held-out
        position of ``folds`` is held out exactly once.
    """
    llms = df["model"].to_numpy()
    split = []
    for train_positions, check_positions in folds:
        for llm in np.unique(llms):
            split.append(
                (
                    train_positions[llms[train_positions] != llm],
                    check_positions[llms[check_positions] == llm],
                )
            )
    return split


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
