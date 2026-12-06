"""Method B report plots and saved-result plot regeneration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mlproject.baselines import (
    RULE_ACTION,
    RULE_FEATURE,
    choose_threshold,
    fixed_policy,
    market_rows,
    threshold_frontier,
)
from mlproject.data import ACTIONS, load_core, select_split
from mlproject.evaluation import evaluate_policy, frontier
from mlproject.plotting import (
    ACTION_LABELS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    plot_frontier,
    save_figure,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def plot_fit_vs_cv(cv_metrics: pd.DataFrame, lam: float = 1.0) -> Path:
    """Plot training and held-out loss for the four best candidates per family.

    Candidates are ranked by pooled out-of-fold loss at ``lam``. The plot is
    only a compact overfitting diagnostic; the CSV retains the full search.

    Args:
        cv_metrics: Full candidate metrics returned by Method B cross-validation.
        lam: Cost preference used to rank and display candidates.

    Returns:
        The path of the saved PDF. A PNG is saved beside it.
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
        # Keep the four lowest-loss candidates from this family at this lambda;
        # the table in results/method_b_cv.csv includes the entire grid.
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
        # Each line is confined to one model family; points are never joined
        # across Gradient Boosting, Random Forest, and Ridge panels.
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

    # Use the same truncated scale for lambda 0 and 1, with rounded ticks.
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
    name = "method_b_fit_vs_cv" if lam == 1.0 else f"method_b_fit_vs_cv_lambda_{lam:g}"
    return save_figure(fit_figure, name)


def plot_method_b_frontier(
    val_curve: pd.DataFrame,
    bootstrap: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    threshold: float,
) -> Path:
    """Draw and save Method B's validation frontier with bootstrap ranges.

    Simple-rule thresholds are derived from training data, then evaluated on
    validation. The oracle curve is a hindsight reference computed on
    validation outcomes and is not a deployable policy.

    Args:
        val_curve: Validation metrics for Method B across lambda values.
        bootstrap: Grouped-bootstrap estimates and intervals for policies.
        train: Training rows used to derive simple-rule thresholds.
        validation: Held-out rows used to evaluate all plotted policies.
        threshold: Simple-rule threshold selected using training data.

    Returns:
        The path of the saved PDF. A PNG is saved beside it.
    """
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
            # Contrasting colors and black outlines keep both lambda points
            # visible over their bootstrap bars, even when they nearly overlap.
            "Method B, lambda=0": {
                "color": OTHER_COLORS[2],
                "marker": "*",
                "markersize": 10,
                "markeredgecolor": "black",
                "markeredgewidth": 1.3,
                "zorder": 5,
            },
            "Method B, lambda=1": {
                "color": OTHER_COLORS[3],
                "marker": "X",
                "markersize": 8,
                "markeredgecolor": "black",
                "markeredgewidth": 1.3,
                "zorder": 5,
            },
            "simple rule, train setting": {"color": OTHER_COLORS[0], "marker": "*"},
        },
    )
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
            color=OTHER_COLORS[2] if lam == 0 else OTHER_COLORS[3],
            capsize=3,
            linewidth=1.1,
            zorder=4,
            label="_nolegend_",
        )
    ax.set_title("Method B on validation, with grouped bootstrap intervals")
    return save_figure(ax.figure, "frontier_method_b")


def regenerate_frontier_from_saved_results() -> Path:
    """Recreate the frontier PNG/PDF from saved CSVs without refitting CV models.

    Returns:
        The path of the saved PDF. A PNG is saved beside it.
    """
    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    val_curve = pd.read_csv(
        RESULTS / "method_b_validation_frontier.csv", index_col="lam"
    )
    bootstrap = pd.read_csv(RESULTS / "method_b_bootstrap.csv", index_col=[0, 1])
    threshold = choose_threshold(train, feature=RULE_FEATURE, routed_action=RULE_ACTION)
    return plot_method_b_frontier(val_curve, bootstrap, train, validation, threshold)
