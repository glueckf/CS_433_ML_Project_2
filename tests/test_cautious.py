from __future__ import annotations

import numpy as np
import pandas as pd

from mlproject.data import ACTIONS, CONTEXT_KEYS, DIRECT_ACTION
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


def test_cautious_score_does_not_count_certain_gain_twice(
    toy_train: pd.DataFrame,
) -> None:
    def fit(sample: pd.DataFrame) -> None:
        return None

    def predict(model: None, rows: pd.DataFrame) -> pd.DataFrame:
        result = rows[[*CONTEXT_KEYS, "action"]].copy()
        result["predicted_brier"] = result["action"].map(
            {DIRECT_ACTION: 0.20, ACTIONS[1]: 0.15, ACTIONS[2]: 0.15}
        )
        result["predicted_agent_cost"] = 0.01
        return result

    scores = cautious_scores_grid(
        toy_train,
        toy_train,
        fit,
        predict,
        (0.1,),
        n_boot=3,
        seed=4,
    )[0.1]

    routed = scores.loc[scores["action"] == ACTIONS[1], "predicted_brier"]
    np.testing.assert_allclose(routed, 0.15)
