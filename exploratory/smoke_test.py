"""Run a quick end-to-end check of the four implemented policy formulations.

From the repository root, run ``python exploratory/smoke_test.py``.
This checks loading, preprocessing, fitting and scoring; it does not compare
policy performance or produce a final experiment result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow direct execution from the repository without an editable installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAMBDA = 0.1


def main() -> None:
    """Fit each policy on train data and check its validation scores."""
    from mlproject.data import ACTIONS, load_core, select_split
    from mlproject.evaluation import select_actions
    from mlproject.methods import (
        fit_cost_sensitive_classifier,
        fit_incremental_models,
        fit_outcome_models,
        fit_pairwise_models,
        predict_action_scores,
        predict_cost_sensitive_scores,
        predict_incremental_scores,
        predict_pairwise_scores,
    )

    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    if train.empty or validation.empty:
        raise ValueError("The core dataset must contain train and validation rows.")

    # Regression policies use Ridge; classification policies use random forest.
    # The last number is the lambda to pick with. Pairwise and cost-sensitive
    # already used LAMBDA for their labels, so they pick with 0.
    policies = {
        "outcome_modeling": (
            fit_outcome_models(train, estimator="ridge"),
            predict_action_scores,
            LAMBDA,
        ),
        "incremental_modeling": (
            fit_incremental_models(train, estimator="ridge"),
            predict_incremental_scores,
            LAMBDA,
        ),
        "pairwise_ranking": (
            fit_pairwise_models(train, lam=LAMBDA, estimator="random_forest", seed=42),
            predict_pairwise_scores,
            0.0,
        ),
        "cost_sensitive_classification": (
            fit_cost_sensitive_classifier(
                train, lam=LAMBDA, estimator="random_forest", seed=42
            ),
            predict_cost_sensitive_scores,
            0.0,
        ),
    }

    results: list[dict[str, object]] = []
    for name, (model, predict, pick_lam) in policies.items():
        scores = predict(model, validation)
        expected_rows = len(validation)
        required_scores = ["predicted_brier", "predicted_agent_cost"]
        if len(scores) != expected_rows or scores[required_scores].isna().any().any():
            raise RuntimeError(f"{name} returned missing or incomplete scores.")

        selected = select_actions(scores, lam=pick_lam)
        expected_contexts = (
            validation[["model", "question_id"]].drop_duplicates().shape[0]
        )
        if len(selected) != expected_contexts:
            raise RuntimeError(f"{name} did not select one action per context.")
        results.append(
            {
                "policy": name,
                "contexts_scored": len(selected),
                "score_rows": len(scores),
                "selected_actions": selected.value_counts()
                .reindex(ACTIONS, fill_value=0)
                .to_dict(),
                "status": "OK",
            }
        )

    print(
        f"Loaded {len(core):,} rows; trained on {len(train):,} train rows; "
        f"scored {len(validation):,} validation rows."
    )
    print(pd.DataFrame(results).to_string(index=False))
    print(
        "Smoke test complete; this is a functionality check, "
        "not a performance evaluation."
    )


if __name__ == "__main__":
    main()
