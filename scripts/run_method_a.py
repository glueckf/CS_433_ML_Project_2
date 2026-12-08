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
"""

from __future__ import annotations

import itertools
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import pandas as pd

from mlproject.data import CONTEXT_KEYS, load_core, select_split
from mlproject.evaluation import evaluate_policy, select_actions
from mlproject.methods import fit_outcome_models, predict_action_scores
from mlproject.plotting import (
    OTHER_COLORS,
    REFERENCE_COLOR,
    SINGLE_COLUMN,
    STYLE,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# The one setting per model type that controls how flexible it is. Ridge gets
# more flexible as alpha falls, the forest as min_samples_leaf falls.
SIZE_SETTING = {"ridge": "alpha", "random_forest": "min_samples_leaf"}
SIZES = {
    "ridge": [0.1, 1, 10, 100, 1_000, 10_000],
    "random_forest": [1, 3, 5, 10, 20, 50, 100],
}
VARIANT_COLUMNS = ["estimator", "new_features", "per_option"]


def brier_error(scores: pd.DataFrame, df: pd.DataFrame) -> float:
    """Mean squared error of the predicted Brier, averaged over the folds."""
    keys = [*CONTEXT_KEYS, "action"]
    rows = scores.merge(df[[*keys, "brier"]], on=keys, validate="many_to_one")
    squared = (rows["predicted_brier"] - rows["brier"]) ** 2
    return float(squared.groupby(rows["fold"]).mean().mean())


def cross_validation_table(development: pd.DataFrame) -> pd.DataFrame:
    """Cross-validate every variant and model size of method A.

    Returns:
        One row per variant and size with the training and held-out error of
        the Brier predictions, and the held-out Brier and cost of the policy
        at ``lam=0``. Every variant uses the same five folds.
    """
    folds = question_folds(development)
    rows = []
    for estimator, new_features, per_option in itertools.product(
        SIZES, (False, True), (False, True)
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
        fig, axes = plt.subplots(
            1, 2, figsize=(SINGLE_COLUMN * 2, 2.4), sharey=True, layout="constrained"
        )
        for ax, estimator in zip(axes, SIZES, strict=True):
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
            ax.invert_xaxis()
            layout = "per option" if best["per_option"] else "shared"
            features = "+ new features" if best["new_features"] else "CSV features"
            ax.set_title(f"{estimator.replace('_', ' ')}, {layout}, {features}")
            ax.set_xlabel(f"{SIZE_SETTING[estimator]} (right = more flexible)")
        axes[0].set_ylabel("MSE of predicted Brier")
        axes[0].legend(frameon=False)
    return fig


def main() -> None:
    """Run the cross-validation, write the table and the fit-check figure."""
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


if __name__ == "__main__":
    main()
