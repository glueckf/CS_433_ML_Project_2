from __future__ import annotations

import pandas as pd

from mlproject.data import ACTIONS, CONTEXT_KEYS
from mlproject.methods.cautious import cautious_scores_grid


def test_cautious_grid_fits_full_question_bootstraps(toy_train: pd.DataFrame) -> None:
    fitted_rows = []

    def fit(sample: pd.DataFrame) -> int:
        fitted_rows.append(sample)
        return len(sample)

    def predict(model: int, rows: pd.DataFrame) -> pd.DataFrame:
        result = rows[[*CONTEXT_KEYS, "action"]].copy()
        result["predicted_brier"] = result["action"].map(
            {action: 0.2 + i / 100 for i, action in enumerate(ACTIONS)}
        )
        result["predicted_agent_cost"] = 0.01
        return result

    result = cautious_scores_grid(
        toy_train,
        toy_train,
        fit,
        predict,
        (0.05, 0.2),
        n_boot=3,
        seed=4,
    )

    assert len(fitted_rows) == 3
    assert all(len(sample) == len(toy_train) for sample in fitted_rows)
    assert all(sample["question_id"].nunique() == 2 for sample in fitted_rows)
    assert set(result) == {0.05, 0.2}
    assert all(len(scores) == len(toy_train) for scores in result.values())
