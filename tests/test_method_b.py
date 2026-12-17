"""Tests for Method B's candidate search and evaluation."""

import pandas as pd

from scripts.run_method_b import (
    LAMBDA_GRID,
    Candidate,
    candidates,
    choose_operating_lambdas,
    cross_validate_candidates,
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


def test_method_b_cross_validation_uses_train_and_validation_questions(
    toy_train: pd.DataFrame,
) -> None:
    development = _development_data(toy_train)
    candidate = Candidate("ridge smoke test", "ridge", {"alpha": 1.0}, False)

    metrics = cross_validate_candidates(development, [candidate])
    assert len(metrics) == len(LAMBDA_GRID)
    assert metrics["selected"].all()
    assert metrics[["train_brier", "cv_brier", "cv_loss"]].notna().all().all()


def test_method_b_cross_validation_selects_and_scores_a_candidate(
    toy_train: pd.DataFrame,
) -> None:
    development = _development_data(toy_train)
    train = development[development["split"] == "train"].reset_index(drop=True)
    validation = development[development["split"] == "validation"].reset_index(
        drop=True
    )
    candidate = Candidate("ridge smoke test", "ridge", {"alpha": 1.0}, False)

    metrics = cross_validate_candidates(development, [candidate])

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

    chosen = choose_operating_lambdas(development, metrics)
    assert set(chosen) == {"D2 budget", "simple-rule budget"}
    assert all(lam in LAMBDA_GRID for lam in chosen.values())
