"""Tests for reusable grouped-CV helpers and Method B analysis functions."""

import numpy as np
import pandas as pd
import pytest

from mlproject.model_selection import grouped_cv_predictions
from scripts.run_method_b import (
    LAMBDA_GRID,
    Candidate,
    candidates,
    cross_validate,
    validation_frontier,
)

TOY_TO_REAL_MODEL = {"a": "deepseek", "b": "gemini"}


def _development_data(toy_train: pd.DataFrame) -> pd.DataFrame:
    """Create six train and two validation groups for a fast CV smoke test."""
    blocks = []
    for question_number in range(8):
        block = toy_train.replace({"model": TOY_TO_REAL_MODEL}).copy()
        block["question_id"] = block["question_id"].map(
            lambda question, number=question_number: f"q{number}_{question}"
        )
        block["split"] = "train" if question_number < 6 else "validation"
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def test_grouped_cv_predictions_keep_questions_in_one_fold() -> None:
    rows = pd.DataFrame(
        {
            "question_id": np.repeat([f"q{i}" for i in range(10)], 2),
            "split": ["train", "validation"] * 10,
            "value": np.arange(20, dtype=float),
        }
    )
    original_rows = rows.copy(deep=True)
    observed_seeds = []

    def fit_model(train_rows: pd.DataFrame, seed: int) -> set[str]:
        assert train_rows["split"].eq("train").all()
        observed_seeds.append(seed)
        return set(train_rows["question_id"])

    def predict(model: set[str], scored_rows: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "question_id": scored_rows["question_id"].to_numpy(),
                "was_seen": scored_rows["question_id"].isin(model).to_numpy(),
            }
        )

    folds = grouped_cv_predictions(rows, fit_model, predict, seed=10)

    assert len(folds) == 5
    assert observed_seeds == [10, 11, 12, 13, 14]
    heldout_questions = pd.concat(
        [fold.heldout_rows["question_id"] for fold in folds]
    ).drop_duplicates()
    assert heldout_questions.nunique() == rows["question_id"].nunique()
    assert heldout_questions.is_unique
    for fold in folds:
        assert set(fold.train_rows["question_id"]).isdisjoint(
            fold.heldout_rows["question_id"]
        )
        assert fold.train_scores["was_seen"].all()
        assert not fold.heldout_scores["was_seen"].any()
    # Relabeling training copies must not alter the source development table.
    pd.testing.assert_frame_equal(rows, original_rows)


def test_candidate_grid_includes_refined_settings() -> None:
    grid = candidates()

    assert any(
        candidate.estimator == "ridge" and candidate.settings["alpha"] == 0.5
        for candidate in grid
    )
    assert any(
        candidate.estimator == "random_forest"
        and candidate.settings.get("max_features") == 0.9
        and candidate.settings.get("max_depth") is None
        for candidate in grid
    )
    assert any(
        candidate.estimator == "gradient_boosting"
        and candidate.settings.get("n_estimators") == 300
        and candidate.settings.get("min_samples_leaf") == 20
        for candidate in grid
    )


def test_method_b_cross_validation_rejects_validation_rows(
    toy_train: pd.DataFrame,
) -> None:
    development = _development_data(toy_train)
    validation = development[development["split"] == "validation"].reset_index(
        drop=True
    )
    candidate = Candidate("ridge smoke test", "ridge", {"alpha": 1.0}, False)

    with pytest.raises(ValueError, match="training rows only"):
        cross_validate(validation, [candidate])


def test_method_b_cross_validation_selects_and_scores_a_candidate(
    toy_train: pd.DataFrame,
) -> None:
    development = _development_data(toy_train)
    train = development[development["split"] == "train"].reset_index(drop=True)
    validation = development[development["split"] == "validation"].reset_index(
        drop=True
    )
    candidate = Candidate("ridge smoke test", "ridge", {"alpha": 1.0}, False)

    metrics = cross_validate(train, [candidate])

    assert len(metrics) == len(LAMBDA_GRID)
    assert metrics["selected"].all()
    assert metrics[["train_brier", "cv_brier", "cv_loss"]].notna().all().all()

    curve, policies = validation_frontier(
        train,
        validation,
        metrics,
        [candidate],
    )
    assert curve.index.tolist() == LAMBDA_GRID.tolist()
    assert len(policies) == len(LAMBDA_GRID)
    assert all(policy.index.is_unique for policy in policies.values())
