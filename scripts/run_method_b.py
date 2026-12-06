"""Select and evaluate Method B with question-grouped cross-validation.

Run from the repository root with::

  python -m scripts.run_method_b
  python -W "ignore::UserWarning:sklearn.utils.parallel" -m scripts.run_method_b

The script selects model settings on five grouped folds of the training
questions, reports the selected models on the chronological validation split,
and adds Method B to the shared cost-quality plot. Results are written under
``results/``; the source dataset remains unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures without opening a window.

import numpy as np
import pandas as pd

from mlproject.baselines import (
    RULE_ACTION,
    RULE_FEATURE,
    choose_threshold,
    fixed_policy,
    oracle_policy,
    threshold_router,
)
from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import (
    bootstrap_draws,
    chosen_rows,
    evaluate_policy,
    select_actions,
    summarize_bootstrap,
)
from mlproject.methods import fit_incremental_models, predict_incremental_scores
from mlproject.methods.method_b_incremental_plotting import (
    plot_fit_vs_cv,
    plot_method_b_frontier,
)
from mlproject.model_selection import (
    cross_validate_candidates,
    find_selected_candidate,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


# Lambda is an operating preference, not a model hyperparameter.
LAMBDA_GRID = np.round(np.arange(0, 5.0001, 0.25), 2)
# Sweep the full lambda grid; bootstrap intervals focus on two representatives.
BOOTSTRAP_LAMBDAS = (0.0, 1.0)
N_BOOT = 2_000


@dataclass(frozen=True)
class Candidate:
    """One feature/model-size combination considered by cross-validation."""

    name: str
    estimator: str
    settings: dict[str, object]
    new_features: bool


def candidates() -> list[Candidate]:
    """Build the explicit candidate grid for the current Method B search."""
    grid = [
        Candidate(f"ridge alpha={alpha}", "ridge", {"alpha": alpha}, features)
        # The first pass selected alpha=1 near lambda=1 and alpha=10 near
        # lambda=0. Refine between and around those values on a log-like grid.
        for alpha in (0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0)
        for features in (False, True)
    ]
    # Focus the second search around the best earlier RF settings. Keeping
    # engineered features and tree count fixed isolates three regularization
    # knobs: samples per leaf, features considered per split, and tree depth.
    grid += [
        Candidate(
            f"random forest leaf={leaf} max_features={max_features:g} "
            f"depth={'none' if depth is None else depth}",
            "random_forest",
            {
                "n_estimators": 150,
                "min_samples_leaf": leaf,
                "max_features": max_features,
                "max_depth": depth,
            },
            True,
        )
        for leaf in (6, 10, 14)
        for max_features in (0.5, 0.7, 0.9)
        for depth in (None, 8)
    ]
    # Retain the previous less-regularized CV winner as an anchor for the
    # targeted candidates above.
    grid.append(
        Candidate(
            "random forest leaf=3 max_features=1 depth=none",
            "random_forest",
            {
                "n_estimators": 150,
                "min_samples_leaf": 3,
                "max_features": 1.0,
                "max_depth": None,
            },
            True,
        )
    )
    # Include the focused regularization sweep here so one complete run
    # reproduces both the original search and the stronger depth/leaf tests.
    # Tree count stays at 150; only leaf size, depth, and feature sampling vary.
    grid += [
        Candidate(
            f"random forest leaf={leaf} max_features={max_features:g} depth={depth}",
            "random_forest",
            {
                "n_estimators": 150,
                "min_samples_leaf": leaf,
                "max_features": max_features,
                "max_depth": depth,
            },
            True,
        )
        for leaf in (14, 20, 30)
        for max_features in (0.7, 0.9)
        for depth in (4, 6)
    ]
    # Refine the shallow boosting models that performed best in the first
    # pass. Paired tree-count/rate settings vary training time and shrinkage
    # together, while min_samples_leaf adds a capacity control.
    grid += [
        Candidate(
            f"gradient boosting depth={depth} leaf={leaf} "
            f"trees={n_estimators} lr={learning_rate:g}",
            "gradient_boosting",
            {
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
                "max_depth": depth,
                "min_samples_leaf": leaf,
            },
            True,
        )
        for depth in (1, 2)
        for leaf in (5, 10, 20)
        for n_estimators, learning_rate in (
            (100, 0.05),
            (200, 0.03),
            (200, 0.05),
            (300, 0.03),
        )
    ]
    # Keep raw-feature baselines to compare the engineered inputs under the
    # refined boosting settings.
    grid += [
        Candidate(
            f"gradient boosting depth={depth} raw baseline",
            "gradient_boosting",
            {"n_estimators": 100, "learning_rate": 0.05, "max_depth": depth},
            False,
        )
        for depth in (1, 2)
    ]
    return grid


def validation_frontier(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    metrics: pd.DataFrame,
    grid: list[Candidate],
) -> tuple[pd.DataFrame, dict[float, pd.Series]]:
    """Refit CV-selected settings on train and evaluate their policies on validation.

    Validation outcomes are read only by ``evaluate_policy`` after prediction;
    fitting and action selection use training outcomes and decision-time inputs.

    Args:
        train: Chronological training rows used to refit each selected model.
        validation: Held-out chronological rows used to score the policies.
        metrics: Per-candidate CV results, including the selected flag per lambda.
        grid: Candidate configurations corresponding to the CV results.

    Returns:
        A validation cost-quality curve and the selected action policy at each
        lambda value.

    Raises:
        ValueError: If either input dataframe contains the wrong split.
    """
    if train.empty or not train["split"].eq("train").all():
        raise ValueError("The refit data must contain training rows only.")
    if validation.empty or not validation["split"].eq("validation").all():
        raise ValueError("The scoring data must contain validation rows only.")
    selected = {
        lam: find_selected_candidate(
            metrics,
            grid,
            lam,
            candidate_name=lambda candidate: candidate.name,
            candidate_features=lambda candidate: candidate.new_features,
        )
        for lam in LAMBDA_GRID
    }
    # Reuse validation predictions whenever several lambda values select the
    # same model settings. This also keeps the policy's target outcomes hidden.
    predictions: dict[str, pd.DataFrame] = {}
    rows, policies = [], {}
    for lam, config in selected.items():
        key = config.name + f" | new_features={config.new_features}"
        if key not in predictions:
            fitted = fit_incremental_models(
                train,
                estimator=config.estimator,
                settings=config.settings,
                new_features=config.new_features,
                seed=RANDOM_SEED,
            )
            predictions[key] = predict_incremental_scores(fitted, validation)
        scores = predictions[key]
        policies[lam] = select_actions(scores, lam)
        observed = evaluate_policy(validation, policies[lam])
        rows.append(
            {
                "lam": lam,
                "candidate": config.name,
                "estimator": config.estimator,
                "settings": repr(config.settings),
                "new_features": config.new_features,
                "brier": observed["brier"],
                "cost": observed["cost"],
            }
        )
    return pd.DataFrame(rows).set_index("lam"), policies


def cross_validate(development: pd.DataFrame, grid: list[Candidate]) -> pd.DataFrame:
    """Run shared grouped CV using Method B's estimator and candidate settings.

    Args:
        development: Training rows used for candidate selection.
        grid: Candidate configurations to evaluate at every lambda.

    Returns:
        One row per candidate and lambda, with training and held-out metrics.
    """

    def fit_candidate(candidate: Candidate, fold_train: pd.DataFrame, seed: int):
        """Fit one Method B candidate on the current training fold."""
        return fit_incremental_models(
            fold_train,
            estimator=candidate.estimator,
            settings=candidate.settings,
            new_features=candidate.new_features,
            seed=seed,
        )

    return cross_validate_candidates(
        development,
        grid,
        fit_candidate,
        predict_incremental_scores,
        LAMBDA_GRID,
        candidate_name=lambda candidate: candidate.name,
        candidate_id=lambda candidate: (candidate.name, candidate.new_features),
        candidate_metadata=lambda candidate: {
            "estimator": candidate.estimator,
            "settings": repr(candidate.settings),
            "new_features": candidate.new_features,
        },
        n_splits=5,
        seed=RANDOM_SEED,
    )


def main() -> None:
    """Run selection, validation, bootstrap, and shared-plot reporting."""
    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    # Keep the final validation outcomes out of candidate selection.
    grid = candidates()

    cv_metrics = cross_validate(train, grid)
    val_curve, method_b_policies = validation_frontier(
        train, validation, cv_metrics, grid
    )
    RESULTS.mkdir(exist_ok=True)
    cv_metrics.to_csv(RESULTS / "method_b_cv.csv", index=False)
    val_curve.to_csv(RESULTS / "method_b_validation_frontier.csv")

    # Use the same baselines and validation population as the original plot.
    threshold = choose_threshold(train, feature=RULE_FEATURE, routed_action=RULE_ACTION)

    # Bootstrap whole questions, pairing all policies on the same resamples.
    bootstrap_policies = {
        f"method B lambda={lam:g}": method_b_policies[lam] for lam in BOOTSTRAP_LAMBDAS
    }
    bootstrap_policies.update(
        {
            "always direct": fixed_policy(validation, DIRECT_ACTION),
            "always D2": fixed_policy(validation, ACTIONS[1]),
            "always D3": fixed_policy(validation, ACTIONS[2]),
            "simple rule": threshold_router(
                validation, threshold, RULE_FEATURE, RULE_ACTION
            ),
            "oracle": oracle_policy(validation),
        }
    )
    estimates, draws = bootstrap_draws(
        validation,
        bootstrap_policies,
        n_boot=N_BOOT,
        seed=RANDOM_SEED,
    )
    fixed_actions = {
        "always direct": DIRECT_ACTION,
        "always D2": ACTIONS[1],
        "always D3": ACTIONS[2],
    }
    best_fixed = min(
        fixed_actions,
        key=lambda name: chosen_rows(train, fixed_policy(train, fixed_actions[name]))[
            "brier"
        ].mean(),
    )
    bootstrap = summarize_bootstrap(estimates, draws, reference=best_fixed)
    versus_rule = summarize_bootstrap(estimates, draws, reference="simple rule")[
        ["diff", "diff_low", "diff_high"]
    ].rename(
        columns={
            "diff": "diff_to_simple_rule",
            "diff_low": "diff_to_simple_rule_ci_low",
            "diff_high": "diff_to_simple_rule_ci_high",
        }
    )
    bootstrap = bootstrap.join(versus_rule)
    bootstrap.to_csv(RESULTS / "method_b_bootstrap.csv")

    figure = plot_method_b_frontier(val_curve, bootstrap, train, validation, threshold)

    # The overfitting diagnostic is separate so it can also be regenerated
    # from the saved CV CSV without rerunning the full hyperparameter search.
    fit_check_figures = [plot_fit_vs_cv(cv_metrics, lam) for lam in BOOTSTRAP_LAMBDAS]

    selected = cv_metrics.loc[
        cv_metrics["selected"] & cv_metrics["lam"].isin(BOOTSTRAP_LAMBDAS)
    ]
    print("Cross-validation-selected settings at lambda 0 and 1:")
    print(selected[["lam", "candidate", "new_features"]].to_string(index=False))
    print("Validation frontier (parameters chosen by grouped CV):")
    print(val_curve.loc[list(BOOTSTRAP_LAMBDAS)].to_string())
    print(f"Best fixed baseline chosen on train: {best_fixed}")
    print("Bootstrap intervals at lambda 0 and 1:")
    print(
        bootstrap.loc[
            [
                (f"method B lambda={lam:g}", metric)
                for lam in BOOTSTRAP_LAMBDAS
                for metric in ("brier", "cost")
            ]
        ].to_string()
    )
    print("Method B Brier differences versus the simple rule (95% bootstrap CI):")
    print(
        bootstrap.loc[
            [(f"method B lambda={lam:g}", "brier") for lam in BOOTSTRAP_LAMBDAS],
            [
                "diff_to_simple_rule",
                "diff_to_simple_rule_ci_low",
                "diff_to_simple_rule_ci_high",
            ],
        ].to_string()
    )
    fit_check_paths = ", ".join(map(str, fit_check_figures))
    print(
        f"Wrote {figure} and {fit_check_paths}, plus CV, validation, and "
        f"bootstrap tables under {RESULTS}"
    )


if __name__ == "__main__":
    main()
