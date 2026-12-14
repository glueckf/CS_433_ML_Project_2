"""Would more questions help? A learning curve for method A (issue #42).

Run from the repository root:

    python -m scripts.run_learning_curve

We train the simple rule and method A on 25%, 50%, 75% and 100% of the
training questions in each cross-validation fold, and score their picks on the
held-out fold, which always stays whole. If the held-out Brier still falls at
100%, more data would help. If it is flat, the data is the limit, not the
model.

Every repeat draws new folds and new subsets, so each point gets a range.
Method A keeps the settings cross-validation chose for it in #12. The table
goes to ``results/learning_curve.csv`` and the figure to
``reports/figures/learning_curve``.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mlproject.baselines import choose_threshold, fixed_policy, threshold_router
from mlproject.config import RANDOM_SEED
from mlproject.data import DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import evaluate_policy, select_actions
from mlproject.methods import fit_outcome_models, predict_action_scores
from mlproject.plotting import (
    ACTION_COLORS,
    ACTION_LABELS,
    OTHER_COLORS,
    SINGLE_COLUMN,
    STYLE,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds, subsample_folds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
N_REPEATS = 10
# Both rules pick on Brier alone: the threshold of the simple rule is chosen
# for the lowest training Brier, so method A gets lam = 0 as well.
LAM = 0.0

# The best size per estimator from results/method_a_cv.csv (#12): one model
# per option, CSV features only.
METHOD_A = {
    "A, ridge": {"estimator": "ridge", "settings": {"alpha": 100.0}},
    "A, random forest": {
        "estimator": "random_forest",
        "settings": {"min_samples_leaf": 10},
    },
}
COLORS = {
    "simple rule": OTHER_COLORS[0],
    "A, ridge": OTHER_COLORS[2],
    "A, random forest": OTHER_COLORS[1],
}


def rule_scores(
    development: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[pd.Series, pd.Series]:
    """Held-out and training-fold metrics of the simple rule on these folds.

    The threshold is chosen on each fold's training rows only.
    """
    held_out, in_sample = [], []
    for train_positions, check_positions in folds:
        train = development.iloc[train_positions]
        threshold = choose_threshold(train)
        held_out.append(threshold_router(development.iloc[check_positions], threshold))
        in_sample.append(evaluate_policy(train, threshold_router(train, threshold)))
    return (
        evaluate_policy(development, pd.concat(held_out)),
        pd.DataFrame(in_sample).mean(),
    )


def method_a_scores(
    development: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    estimator: str,
    settings: dict,
) -> tuple[pd.Series, pd.Series]:
    """Held-out and training-fold metrics of method A's picks at ``LAM``.

    The training-fold metrics are averaged over the folds, because every
    context is in four of the five training sets.
    """
    fit = partial(
        fit_outcome_models,
        estimator=estimator,
        per_option=True,
        settings=settings,
    )
    held_out, in_sample = cross_validate(development, fit, predict_action_scores, folds)
    per_fold = [
        evaluate_policy(development, select_actions(scores, LAM))
        for _, scores in in_sample.groupby("fold")
    ]
    return (
        evaluate_policy(development, select_actions(held_out, LAM)),
        pd.DataFrame(per_fold).mean(),
    )


def learning_curve_table(development: pd.DataFrame) -> pd.DataFrame:
    """Score every strategy at every training size and repeat.

    Returns:
        One row per strategy, fraction and repeat with the held-out and
        training-fold Brier and cost, and the mean number of training
        questions per fold.
    """
    rows = []
    for repeat in range(N_REPEATS):
        # Repeat 0 uses the folds of every other script, so its 100% row
        # matches the method A table of #12.
        folds = question_folds(development, seed=RANDOM_SEED + repeat)
        for fraction in FRACTIONS:
            subsets = subsample_folds(
                development, folds, fraction, seed=RANDOM_SEED + repeat
            )
            n_questions = np.mean(
                [
                    development.iloc[train]["question_id"].nunique()
                    for train, _ in subsets
                ]
            )
            scored = {"simple rule": rule_scores(development, subsets)}
            for name, variant in METHOD_A.items():
                scored[name] = method_a_scores(development, subsets, **variant)
            for name, (held_out, in_sample) in scored.items():
                rows.append(
                    {
                        "strategy": name,
                        "fraction": fraction,
                        "repeat": repeat,
                        "n_questions": n_questions,
                        "held_out_brier": held_out["brier"],
                        "held_out_cost": held_out["cost"],
                        "train_brier": in_sample["brier"],
                        "train_cost": in_sample["cost"],
                    }
                )
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def plot_learning_curve(table: pd.DataFrame, references: dict[str, float]):
    """Held-out Brier of the picks against the number of training questions.

    Every repeat is a small dot, the mean over repeats a line. Dashed lines
    show the same strategies scored on their own training questions.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(SINGLE_COLUMN, 3.3), layout="constrained")
        offsets = np.linspace(-2, 2, len(COLORS))
        for offset, (name, color) in zip(offsets, COLORS.items(), strict=True):
            rows = table[table["strategy"] == name]
            means = rows.groupby("fraction")[
                ["n_questions", "held_out_brier", "train_brier"]
            ].mean()
            ax.scatter(
                rows["n_questions"] + offset,
                rows["held_out_brier"],
                s=4,
                color=color,
                alpha=0.35,
                linewidths=0,
            )
            ax.plot(
                means["n_questions"] + offset,
                means["held_out_brier"],
                "o-",
                color=color,
                markersize=3,
                label=f"{name}, held out",
            )
            ax.plot(
                means["n_questions"] + offset,
                means["train_brier"],
                "--",
                color=color,
                linewidth=1,
            )
        for action, value in references.items():
            ax.axhline(
                value,
                color=ACTION_COLORS[action],
                linestyle=":",
                linewidth=1.2,
                label=ACTION_LABELS[action],
            )
        ax.plot([], [], "k--", linewidth=1, label="dashed: on own training folds")
        ax.set_xlabel("Training questions per fold")
        ax.set_ylabel("Brier of the picks at λ = 0")
        ax.set_title("The simple rule stays ahead at every size")
        fig.legend(loc="outside lower center", ncols=2, frameon=False)
    return fig


def main() -> None:
    """Run the learning curve, save the table and draw the figure."""
    development = select_split(load_core(), "train", "validation")
    table = learning_curve_table(development)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "learning_curve.csv", index=False)

    summary = table.groupby(["strategy", "fraction"])[
        ["n_questions", "held_out_brier", "train_brier", "held_out_cost"]
    ].agg(["mean", "min", "max"])
    print(summary.round(4).to_string())

    references = {
        action: evaluate_policy(development, fixed_policy(development, action))["brier"]
        for action in (DIRECT_ACTION, "routed_D3_T2")
    }
    path = save_figure(plot_learning_curve(table, references), "learning_curve")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    main()
