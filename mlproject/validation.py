"""Cross-validation that respects question groups.

All rows of one question (every model, every action) share the question's
difficulty and outcome. If some of them were in the training fold and others in
the validation fold, the model would be validated on questions it has already
seen, and the score would be too optimistic. Folds are therefore built from
whole questions.
"""

from __future__ import annotations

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
