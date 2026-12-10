"""Select and evaluate Method B with question-grouped cross-validation.

Run from the repository root with::

  python -m scripts.run_method_b
  python -W "ignore::UserWarning:sklearn.utils.parallel" -m scripts.run_method_b

The script selects model settings and operating points on five grouped folds of
all development questions (train and validation), then refits on train and
reports on chronological validation. Because validation informs selection, its
reported score is not an independent post-selection estimate.
Results are written under ``results/``; the source dataset remains unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures without opening a window.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mlproject.baselines import (
    RULE_ACTION,
    RULE_FEATURE,
    choose_threshold,
    fixed_policy,
    market_rows,
    oracle_policy,
    threshold_frontier,
    threshold_router,
)
from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import (
    best_within_budget,
    bootstrap_draws,
    chosen_rows,
    evaluate_policy,
    frontier,
    select_actions,
    summarize_bootstrap,
)
from mlproject.methods import fit_incremental_models, predict_incremental_scores
from mlproject.plotting import (
    ACTION_LABELS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    plot_frontier,
    save_figure,
)
from mlproject.validation import cross_validate as cross_validate_rows
from mlproject.validation import question_folds

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


# Lambda is an operating preference, not a model hyperparameter.
LAMBDA_GRID = np.round(np.arange(0, 5.0001, 0.25), 2)
# Budgets are defined using training outcomes; CV selects the lambda per budget.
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
    """Refit CV-selected settings on train and evaluate policies on validation.

    Settings are selected using grouped CV on training questions only. The
    final refit uses train rows; validation outcomes are used only to calculate
    metrics after predictions and actions are fixed.

    Args:
        train: Chronological training rows used to refit selected models.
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
    selected_rows = metrics.loc[metrics["selected"]].set_index("lam")
    selected = {
        lam: grid[int(selected_rows.loc[lam, "candidate_id"])] for lam in LAMBDA_GRID
    }
    # Reuse scores when several lambdas choose the same candidate: lambda only
    # changes action selection. The selected settings already used validation
    # questions in CV; this final pass reads their outcomes only for reporting.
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


def choose_operating_lambdas(
    development: pd.DataFrame, cv_metrics: pd.DataFrame
) -> dict[str, float]:
    """Choose representative lambdas using CV and development-set cost budgets."""
    cv_curve = (
        cv_metrics.loc[cv_metrics["selected"], ["lam", "cv_brier", "cv_cost"]]
        .set_index("lam")
        .rename(columns={"cv_brier": "brier", "cv_cost": "cost"})
    )
    d2_budget = evaluate_policy(development, fixed_policy(development, ACTIONS[1]))[
        "cost"
    ]
    rule_costs = []
    for train_positions, check_positions in question_folds(development):
        fold_train = development.iloc[train_positions].copy()
        fold_check = development.iloc[check_positions]
        if "split" in fold_train:
            fold_train["split"] = "train"
        threshold = choose_threshold(
            fold_train, feature=RULE_FEATURE, routed_action=RULE_ACTION
        )
        rule_costs.append(
            evaluate_policy(
                fold_check,
                threshold_router(fold_check, threshold, RULE_FEATURE, RULE_ACTION),
            )["cost"]
        )
    rule_budget = float(np.mean(rule_costs))
    return {
        "D2 budget": float(best_within_budget(cv_curve, d2_budget).name),
        "simple-rule budget": float(best_within_budget(cv_curve, rule_budget).name),
    }


def plot_fit_vs_cv(cv_metrics: pd.DataFrame, lam: float = 1.0) -> Path:
    """Plot training and held-out loss for the four best candidates per family.

    The figure is a compact overfitting diagnostic; the CV CSV retains the full
    candidate search.
    """
    fit_check = cv_metrics.loc[cv_metrics["lam"] == lam].copy()
    fit_check["train_loss"] = fit_check["train_brier"] + lam * fit_check["train_cost"]
    fit_check["cv_loss"] = fit_check["cv_brier"] + lam * fit_check["cv_cost"]
    fit_figure, fit_axes = plt.subplots(1, 3, figsize=(13.0, 5.0), sharey=True)
    family_names = {
        "gradient_boosting": "Gradient Boosting",
        "random_forest": "Random Forest",
        "ridge": "Ridge",
    }
    family_colors = {
        "gradient_boosting": OTHER_COLORS[2],
        "random_forest": OTHER_COLORS[1],
        "ridge": OTHER_COLORS[0],
    }

    for fit_ax, estimator in zip(
        fit_axes, ("gradient_boosting", "random_forest", "ridge"), strict=True
    ):
        # Show the four best candidates per family; the CSV keeps every candidate.
        family = fit_check[fit_check["estimator"] == estimator].nsmallest(4, "cv_loss")
        family_x = np.arange(len(family))
        family_labels = []
        for row in family.itertuples():
            label = row.candidate
            if estimator == "gradient_boosting":
                label = label.removeprefix("gradient boosting ")
                label = (
                    label.replace("depth=", "d")
                    .replace(" leaf=", "\nl")
                    .replace(" trees=", "\nn")
                    .replace(" lr=", "\nlr")
                    .replace(" raw baseline", "\nraw")
                )
            elif estimator == "random_forest":
                label = label.removeprefix("random forest ")
                label = (
                    label.replace("leaf=", "l")
                    .replace(" max_features=", "\nmf=")
                    .replace(" depth=none", "\nd=∞")
                    .replace(" depth=", "\nd=")
                )
            else:
                label = label.replace("ridge alpha=", "α=")

            if row.new_features:
                label += "\n+feat"
            elif "raw" not in label:
                label += "\nraw"
            family_labels.append(label)

        color = family_colors[estimator]
        fit_ax.plot(
            family_x,
            family["train_loss"],
            marker="o",
            label="in-fold training",
            color=color,
        )
        fit_ax.plot(
            family_x,
            family["cv_loss"],
            marker="s",
            linestyle="--",
            label="pooled out-of-fold CV",
            color=color,
        )
        fit_ax.set_xticks(family_x, family_labels, fontsize=6.5)
        fit_ax.set_title(family_names[estimator])
        fit_ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)

    # Keep one scale across operating points so their losses are comparable.
    fit_axes[0].set_ylabel(f"Brier + λ × cost loss (λ={lam:g})")
    fit_axes[0].set_ylim(0.08, 0.16)
    fit_axes[0].set_yticks((0.08, 0.10, 0.12, 0.14, 0.16))
    fit_axes[1].set_xlabel("Four best candidates per family, ranked by CV loss")
    fit_figure.suptitle(f"Method B: four best candidates per family (λ={lam:g})")
    fit_figure.legend(
        *fit_axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncols=2,
        frameon=False,
    )
    fit_figure.tight_layout(rect=(0, 0.16, 1, 0.93))
    return save_figure(fit_figure, f"method_b_fit_vs_cv_lambda_{lam:g}")


def plot_method_b_frontier(
    val_curve: pd.DataFrame,
    bootstrap: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    threshold: float,
) -> Path:
    """Draw Method B's validation frontier and question-bootstrap intervals.

    The oracle curve uses validation outcomes as a hindsight-only reference;
    it is not a policy that could be deployed.
    """
    # Evaluate the simple-rule frontier at training-derived feature quantiles.
    thresholds = np.r_[
        -np.inf,
        np.quantile(
            train.drop_duplicates(["model", "question_id"])[RULE_FEATURE],
            np.linspace(0, 1, 41),
        ),
        np.inf,
        threshold,
    ]
    simple_curve = threshold_frontier(
        validation, np.unique(thresholds), RULE_FEATURE, RULE_ACTION
    )
    oracle_curve = frontier(
        validation,
        validation,
        np.r_[0.0, np.geomspace(0.1, 100, 40)],
        brier_col="brier",
        cost_col="agent_cost",
    )
    fixed_points = {
        ACTION_LABELS[action]: evaluate_policy(
            validation, fixed_policy(validation, action)
        )
        for action in ACTIONS
    }
    rule_point = threshold_frontier(
        validation, [threshold], RULE_FEATURE, RULE_ACTION
    ).iloc[0]
    bootstrap_lambdas = sorted(
        {
            float(name.removeprefix("method B lambda="))
            for name, _ in bootstrap.index
            if str(name).startswith("method B lambda=")
        }
    )
    method_points = {
        f"Method B, lambda={lam:g}": val_curve.loc[lam] for lam in bootstrap_lambdas
    }
    method_styles = {}
    method_colors = {}
    markers = ("*", "X")
    for index, lam in enumerate(bootstrap_lambdas):
        label = f"Method B, lambda={lam:g}"
        color = OTHER_COLORS[2 + index % max(1, len(OTHER_COLORS) - 2)]
        method_colors[lam] = color
        method_styles[label] = {
            "color": color,
            "marker": markers[index % len(markers)],
            "markersize": 10,
            "markeredgecolor": "black",
            "markeredgewidth": 1.3,
            "zorder": 5,
        }
    ax = plot_frontier(
        curves={
            "Method B": val_curve,
            "simple rule": simple_curve,
            "oracle (hindsight)": oracle_curve,
        },
        points={
            **fixed_points,
            **method_points,
            "simple rule, train setting": rule_point,
        },
        references={"market (no agent cost)": market_rows(validation)["brier"].mean()},
        styles={
            "oracle (hindsight)": {"color": REFERENCE_COLOR, "linestyle": "--"},
            "Method B": {"color": OTHER_COLORS[1]},
            "simple rule": {"color": OTHER_COLORS[0]},
            **method_styles,
            "simple rule, train setting": {"color": OTHER_COLORS[0], "marker": "*"},
        },
    )

    # Draw paired bootstrap uncertainty around the two reported operating points.
    for lam in bootstrap_lambdas:
        name = f"method B lambda={lam:g}"
        interval_brier = bootstrap.loc[(name, "brier")]
        interval_cost = bootstrap.loc[(name, "cost")]
        point = val_curve.loc[lam]
        ax.errorbar(
            point["cost"],
            point["brier"],
            xerr=[
                [point["cost"] - interval_cost["ci_low"]],
                [interval_cost["ci_high"] - point["cost"]],
            ],
            yerr=[
                [point["brier"] - interval_brier["ci_low"]],
                [interval_brier["ci_high"] - point["brier"]],
            ],
            color=method_colors[lam],
            capsize=3,
            linewidth=1.1,
            zorder=4,
            label="_nolegend_",
        )
    ax.set_title("Method B compared with the simple rule")
    return save_figure(ax.figure, "frontier_method_b")


def regenerate_frontier_from_saved_results() -> Path:
    """Recreate the validation frontier from saved CSVs without refitting CV."""
    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    val_curve = pd.read_csv(
        RESULTS / "method_b_validation_frontier.csv", index_col="lam"
    )
    bootstrap = pd.read_csv(RESULTS / "method_b_bootstrap.csv", index_col=[0, 1])
    threshold = choose_threshold(train, feature=RULE_FEATURE, routed_action=RULE_ACTION)
    return plot_method_b_frontier(val_curve, bootstrap, train, validation, threshold)


def cross_validate(development: pd.DataFrame, grid: list[Candidate]) -> pd.DataFrame:
    """Run shared grouped CV using Method B's estimator and candidate settings.

    Args:
        development: Train and validation rows used for grouped CV.
        grid: Candidate configurations to evaluate at every lambda.

    Returns:
        One row per candidate and lambda, with training and held-out metrics.
    """
    if development.empty or (
        "split" in development
        and not development["split"].isin(["train", "validation"]).all()
    ):
        raise ValueError("Method B CV accepts train and validation rows only.")

    # Reuse the same question assignments for every candidate so their CV
    # losses are compared on paired held-out questions.
    folds = question_folds(development, n_splits=5, seed=RANDOM_SEED)
    metric_rows = []
    for candidate_id, candidate in enumerate(grid):
        # Give each fold a stable seed, reset for every candidate to make the
        # stochastic estimators comparable across the same fold assignments.
        fold_seeds = count(RANDOM_SEED)

        def fit_one(
            fold_train: pd.DataFrame,
            candidate: Candidate = candidate,
            fold_seeds=fold_seeds,
        ):
            """Fit this candidate using the seed assigned to each fold."""
            fold_train = fold_train.copy()
            if "split" in fold_train:
                fold_train["split"] = "train"
            return fit_incremental_models(
                fold_train,
                estimator=candidate.estimator,
                settings=candidate.settings,
                new_features=candidate.new_features,
                seed=next(fold_seeds),
            )

        held_out, in_sample = cross_validate_rows(
            development, fit_one, predict_incremental_scores, folds
        )
        # In-sample scores repeat a question for each fold model that trained
        # on it. Evaluate one fold at a time, then average the training curves.
        train_curves = []
        for fold in sorted(in_sample["fold"].unique()):
            train_scores = in_sample.loc[in_sample["fold"] == fold].drop(columns="fold")
            train_questions = train_scores["question_id"].unique()
            fold_train = development[development["question_id"].isin(train_questions)]
            train_curves.append(frontier(fold_train, train_scores, LAMBDA_GRID))
        train_curve = pd.concat(train_curves).groupby(level=0).mean()
        cv_curve = frontier(development, held_out, LAMBDA_GRID)

        for lam in LAMBDA_GRID:
            metric_rows.append(
                {
                    "estimator": candidate.estimator,
                    "settings": repr(candidate.settings),
                    "new_features": candidate.new_features,
                    "candidate": candidate.name,
                    "candidate_id": candidate_id,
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
    # Choose the lowest pooled out-of-fold loss independently at each lambda.
    winners = metrics.loc[
        metrics.groupby("lam")["cv_loss"].idxmin(), ["lam", "candidate_id"]
    ].assign(selected=True)
    metrics = metrics.merge(winners, how="left", on=["lam", "candidate_id"])
    metrics["selected"] = metrics["selected"].fillna(False)
    return metrics


def main() -> None:
    """Run selection, validation, bootstrap, and shared-plot reporting."""
    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    # The agreed small-data protocol uses all development questions for CV.
    development = select_split(core, "train", "validation")
    grid = candidates()

    cv_metrics = cross_validate(development, grid)
    operating_lambdas = choose_operating_lambdas(development, cv_metrics)
    bootstrap_lambdas = tuple(dict.fromkeys(operating_lambdas.values()))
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
        f"method B lambda={lam:g}": method_b_policies[lam] for lam in bootstrap_lambdas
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
    # Pick the strongest fixed action using train outcomes as the reference.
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
    fit_check_figures = [plot_fit_vs_cv(cv_metrics, lam) for lam in bootstrap_lambdas]

    selected = cv_metrics.loc[
        cv_metrics["selected"] & cv_metrics["lam"].isin(bootstrap_lambdas)
    ]
    print("Settings selected by grouped CV on train and validation questions.")
    print("Budget-selected operating points:")
    print(operating_lambdas)
    print(selected[["lam", "candidate", "new_features"]].to_string(index=False))
    print("Validation frontier (parameters chosen by grouped CV):")
    print(val_curve.loc[list(bootstrap_lambdas)].to_string())
    print(f"Best fixed baseline chosen on train: {best_fixed}")
    print("Bootstrap intervals at budget-selected lambda values:")
    print(
        bootstrap.loc[
            [
                (f"method B lambda={lam:g}", metric)
                for lam in bootstrap_lambdas
                for metric in ("brier", "cost")
            ]
        ].to_string()
    )
    print("Method B Brier differences versus the simple rule (95% bootstrap CI):")
    print(
        bootstrap.loc[
            [(f"method B lambda={lam:g}", "brier") for lam in bootstrap_lambdas],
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
