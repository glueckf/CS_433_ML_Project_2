"""Method A: choose its settings and check how well it works (issue #12).

Run from the repository root:

    python -m scripts.run_method_a

Method A predicts the Brier score and the cost of every option, then picks
the option with the lowest ``Brier + lam * cost``. This script first chooses
its settings with cross-validation on the 185 train and validation questions,
as decided in #8. For every variant and model size it compares the error of
the Brier predictions on the training folds with the error on the held-out
fold. That table goes to ``results/method_a_cv.csv`` and the over/underfitting
figure to ``reports/figures/method_a_fit_check``.

Then it refits the chosen variants on train and draws them on validation,
next to the baselines, in ``reports/figures/frontier_method_a``. At two
values of ``lam``, both picked on the held-out folds, it compares them with
the simple rule using the question bootstrap. That table goes to
``results/method_a_validation.csv``.
"""

from __future__ import annotations

import itertools
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mlproject.baselines import (
    choose_threshold,
    fixed_policy,
    market_rows,
    rule_held_out,
    threshold_frontier,
    threshold_router,
)
from mlproject.data import ACTIONS, CONTEXT_KEYS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import (
    best_within_budget,
    bootstrap_draws,
    evaluate_policy,
    frontier,
    select_actions,
    summarize_bootstrap,
)
from mlproject.methods import fit_outcome_models, predict_action_scores
from mlproject.plotting import (
    ACTION_LABELS,
    DOUBLE_COLUMN,
    OTHER_COLORS,
    REFERENCE_COLOR,
    STYLE,
    VALIDATION_YLIM,
    plot_frontier,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds
from scripts.make_frontier_figure import ORACLE_LAMBDAS, rule_thresholds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# The one setting per model type that controls how flexible it is. A smaller
# weight penalty alpha (Ridge, neural net) or tree leaf size, or a greater
# boosting depth, increases capacity. The net keeps its one hidden layer of
# 16 units, so like Ridge only its weight penalty is tuned (#43).
SIZE_SETTING = {
    "ridge": "alpha",
    "random_forest": "min_samples_leaf",
    "gradient_boosting": "max_depth",
    "mlp": "alpha",
}
# How the size settings read in the figures.
SIZE_NAMES = {
    "ridge": "penalty α",
    "random_forest": "min. leaf size",
    "gradient_boosting": "max. depth",
    "mlp": "penalty α",
}
SIZES = {
    "ridge": [0.1, 1, 10, 100, 1_000, 10_000],
    "random_forest": [1, 3, 5, 10, 20, 50, 100],
    "gradient_boosting": [1, 2, 3],
    "mlp": [0.01, 0.1, 1, 10, 100, 1_000],
}
VARIANT_COLUMNS = ["estimator", "new_features", "per_option"]
# Cost penalties in Brier points per USD. At 100 every variant stays direct.
LAMBDAS = np.r_[0.0, np.geomspace(0.1, 100, 30)]
N_BOOT = 2_000


def estimator_label(estimator: str) -> str:
    """Name of a model type in figures, for example ``random forest``."""
    return "neural net" if estimator == "mlp" else estimator.replace("_", " ")


def brier_error(scores: pd.DataFrame, df: pd.DataFrame) -> float:
    """Mean squared error of the predicted Brier, averaged over the folds."""
    keys = [*CONTEXT_KEYS, "action"]
    rows = scores.merge(df[[*keys, "brier"]], on=keys, validate="many_to_one")
    squared = (rows["predicted_brier"] - rows["brier"]) ** 2
    return float(squared.groupby(rows["fold"]).mean().mean())


def cross_validation_table(
    development: pd.DataFrame, estimators: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Cross-validate every variant and size for selected Method A estimators.

    If ``estimators`` is omitted, cross-validate every estimator family.

    Returns:
        One row per variant and size with the training and held-out error of
        the Brier predictions, and the held-out Brier and cost of the policy
        at ``lam=0``. Every variant uses the same five folds.
    """
    folds = question_folds(development)
    rows = []
    # Keep the full Method A search as the default; callers such as cautious
    # routing can reuse this implementation for only their approved models.
    estimators = tuple(SIZES) if estimators is None else estimators
    for estimator, new_features, per_option in itertools.product(
        estimators, (False, True), (False, True)
    ):
        for size in SIZES[estimator]:
            fit = partial(
                fit_outcome_models,
                estimator=estimator,
                new_features=new_features,
                per_option=per_option,
                settings={SIZE_SETTING[estimator]: size},
            )
            held_out, in_sample = cross_validate(
                development, fit, predict_action_scores, folds
            )
            policy = evaluate_policy(development, select_actions(held_out, lam=0))
            rows.append(
                {
                    "estimator": estimator,
                    "new_features": new_features,
                    "per_option": per_option,
                    "size": size,
                    "train_error": brier_error(in_sample, development),
                    "held_out_error": brier_error(held_out, development),
                    "held_out_brier_lam0": policy["brier"],
                    "held_out_cost_lam0": policy["cost"],
                }
            )
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def choose_variants(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the best layout and size per estimator and feature set.

    Best means the lowest held-out error of the Brier predictions.
    """
    best = table.loc[
        table.groupby(["estimator", "new_features"])["held_out_error"].idxmin()
    ]
    return best.reset_index(drop=True)


def plot_fit_check(
    table: pd.DataFrame, chosen: pd.DataFrame, constant_error: float
) -> plt.Figure:
    """Training vs held-out error over model size, one panel per estimator.

    Each panel shows the layout and feature set chosen for that estimator.
    The x-axis runs from simple (left) to flexible (right).
    """
    with plt.rc_context(STYLE):
        ncols = 2
        nrows = (len(SIZES) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(DOUBLE_COLUMN, 2.2 * nrows),
            sharey=True,
            layout="constrained",
        )
        axes = np.asarray(axes).reshape(-1)
        for index, estimator in enumerate(SIZES):
            ax = axes[index]
            best = chosen[chosen["estimator"] == estimator]
            best = best.loc[best["held_out_error"].idxmin()]
            same = (table[VARIANT_COLUMNS] == best[VARIANT_COLUMNS]).all(axis=1)
            rows = table[same].sort_values("size")
            ax.plot(
                rows["size"],
                rows["train_error"],
                "o-",
                color=OTHER_COLORS[2],
                markersize=3,
                label="training folds",
            )
            ax.plot(
                rows["size"],
                rows["held_out_error"],
                "o-",
                color=OTHER_COLORS[0],
                markersize=3,
                label="held-out fold",
            )
            ax.axhline(
                constant_error,
                color=REFERENCE_COLOR,
                linestyle=":",
                linewidth=1.2,
                label="predict the mean",
            )
            ax.axvline(best["size"], color=REFERENCE_COLOR, linewidth=0.8)
            ax.set_xscale("log")
            if estimator != "gradient_boosting":
                ax.invert_xaxis()
            layout = "per option" if best["per_option"] else "shared"
            features = "+ new features" if best["new_features"] else "CSV features"
            ax.set_title(f"{estimator_label(estimator)}, {layout}, {features}")
            ax.set_xlabel(f"{SIZE_NAMES[estimator]} (right = more flexible)")
        for ax in axes[len(SIZES) :]:
            ax.set_visible(False)
        for ax in axes[::ncols]:
            if ax.get_visible():
                ax.set_ylabel("MSE of predicted Brier")
        axes[0].legend(frameon=False)
    return fig


def variant_name(variant: pd.Series) -> str:
    """Short label such as ``A*, ridge``. The star marks the new features."""
    star = "*" if variant["new_features"] else ""
    return f"A{star}, {estimator_label(variant['estimator'])}"


def size_of(variant: pd.Series) -> float | int:
    """Return integer leaf sizes and floating-point Ridge regularization."""
    size = variant["size"]
    return (
        int(size)
        if variant["estimator"] in {"random_forest", "gradient_boosting"}
        else float(size)
    )


def fit_variant(variant: pd.Series, train: pd.DataFrame):
    """Fit method A with the settings of one row of the chosen table."""
    return fit_outcome_models(
        train,
        estimator=variant["estimator"],
        new_features=bool(variant["new_features"]),
        per_option=bool(variant["per_option"]),
        settings={SIZE_SETTING[variant["estimator"]]: size_of(variant)},
    )


def choose_lambdas(
    development: pd.DataFrame, variant: pd.Series, budgets: dict[str, float]
) -> dict[str, float]:
    """Pick ``lam`` on the held-out folds, once per budget.

    For each budget it takes the ``lam`` with the lowest held-out Brier among
    those whose held-out cost stays within the budget.
    """
    held_out, _ = cross_validate(
        development,
        partial(fit_variant, variant),
        predict_action_scores,
        question_folds(development),
    )
    curve = frontier(development, held_out, LAMBDAS)
    return {
        name: best_within_budget(curve, budget).name for name, budget in budgets.items()
    }


def bootstrap_table(
    estimates: pd.DataFrame, draws: pd.DataFrame, reference: str, short: str
) -> pd.DataFrame:
    """Brier and cost per policy with ranges, and the difference to a reference.

    The differences are in the columns ending in ``_vs_<short>``.
    """
    summary = summarize_bootstrap(estimates, draws, reference=reference)
    columns = {}
    for metric in ("brier", "cost"):
        part = summary.xs(metric, level="metric")
        columns[metric] = part["estimate"]
        columns[f"{metric}_low"] = part["ci_low"]
        columns[f"{metric}_high"] = part["ci_high"]
        columns[f"{metric}_vs_{short}"] = part["diff"]
        columns[f"{metric}_vs_{short}_low"] = part["diff_low"]
        columns[f"{metric}_vs_{short}_high"] = part["diff_high"]
    return pd.DataFrame(columns)


def in_range(row: pd.Series, column: str) -> str:
    """Format a number with its range, for example ``0.164 [0.112, 0.223]``."""
    style = "+.3f" if "_vs_" in column else ".3f"
    low, high = row[f"{column}_low"], row[f"{column}_high"]
    return f"{row[column]:{style}} [{low:{style}}, {high:{style}}]"


def validation_part(core: pd.DataFrame, chosen: pd.DataFrame) -> None:
    """Refit the chosen variants on train, draw and bootstrap them on validation."""
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    development = select_split(core, "train", "validation")

    threshold = choose_threshold(train)
    rule = threshold_router(validation, threshold)
    rule_cv = rule_held_out(development)
    print(
        f"\nSimple rule on the held-out folds: Brier {rule_cv['brier']:.4f}, ", end=""
    )
    print(f"cost ${rule_cv['cost']:.4f}")
    budgets = {
        "best Brier within the D2 budget": evaluate_policy(
            development, fixed_policy(development, "routed_D2_T2")
        )["cost"],
        "best Brier within the rule's cost": rule_cv["cost"],
    }

    curves, policies, picked_for = {}, {}, {}
    policies["always direct"] = fixed_policy(validation, DIRECT_ACTION)
    policies["simple rule"] = rule
    for _, variant in chosen.iterrows():
        name = variant_name(variant)
        scores = predict_action_scores(fit_variant(variant, train), validation)
        curves[name] = frontier(validation, scores, LAMBDAS)
        for budget, lam in choose_lambdas(development, variant, budgets).items():
            label = f"{name}, lam={lam:.3g}"
            policies[label] = select_actions(scores, lam)
            # Both budgets can pick the same lam. Then the row serves both.
            picked_for[label] = " and ".join(
                filter(None, [picked_for.get(label), budget])
            )

    estimates, draws = bootstrap_draws(validation, policies, n_boot=N_BOOT)
    table = pd.concat(
        [
            bootstrap_table(estimates, draws, "simple rule", "rule"),
            bootstrap_table(estimates, draws, "always direct", "direct").filter(
                like="_vs_"
            ),
            pd.Series(picked_for, name="picked_for"),
        ],
        axis=1,
    )
    table.to_csv(RESULTS_DIR / "method_a_validation.csv")
    print("\nValidation, Brier with 95% bootstrap ranges:")
    print(
        pd.DataFrame(
            {
                "Brier": table.apply(lambda r: in_range(r, "brier"), axis=1),
                "cost": table["cost"].map("${:.4f}".format),
                "vs. rule": table.apply(lambda r: in_range(r, "brier_vs_rule"), axis=1),
                "vs. direct": table.apply(
                    lambda r: in_range(r, "brier_vs_direct"), axis=1
                ),
            }
        ).to_string()
    )

    # One curve per estimator: the feature set with the lower held-out error.
    best = chosen.loc[chosen.groupby("estimator")["held_out_error"].idxmin()]
    shown = {variant_name(v): curves[variant_name(v)] for _, v in best.iterrows()}
    fixed = {
        ACTION_LABELS[a]: evaluate_policy(validation, fixed_policy(validation, a))
        for a in ACTIONS
    }
    rule_curve = threshold_frontier(validation, rule_thresholds(train, threshold))
    oracle = frontier(
        validation, validation, ORACLE_LAMBDAS, brier_col="brier", cost_col="agent_cost"
    )
    ax = plot_frontier(
        curves={"simple rule": rule_curve, **shown, "oracle (hindsight)": oracle},
        points={
            **fixed,
            "simple rule, train threshold": evaluate_policy(validation, rule),
        },
        references={"market (no agent cost)": market_rows(validation)["brier"].mean()},
        styles={
            "oracle (hindsight)": {"color": REFERENCE_COLOR, "linestyle": "--"},
            "simple rule, train threshold": {
                "color": OTHER_COLORS[0],
                "marker": "*",
                "markersize": 9,
                "markeredgecolor": "white",
            },
        },
        ylim=VALIDATION_YLIM,
    )
    path = save_figure(ax.figure, "frontier_method_a")
    print(f"Wrote {path} and .png")


def main() -> None:
    """Choose the settings, then check the chosen variants on validation."""
    core = load_core()
    development = select_split(core, "train", "validation")

    table = cross_validation_table(development)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "method_a_cv.csv", index=False)
    chosen = choose_variants(table)
    print("\nChosen by held-out error of the Brier predictions:")
    print(chosen.round(4).to_string(index=False))

    constant_error = float(development["brier"].var(ddof=0))
    fig = plot_fit_check(table, chosen, constant_error)
    path = save_figure(fig, "method_a_fit_check")
    print(f"Wrote {path} and .png")

    validation_part(core, chosen)


if __name__ == "__main__":
    main()
