"""Method C: choose its settings and check how well it works (issue #14).

Run from the repository root:

    python -m scripts.run_method_c

Method C looks at every pair of options and predicts which one is better
after the cost penalty. The option that wins the most pairs gets picked.
Because ``lam`` decides who wins a pair, every ``lam`` needs its own model.

This script first chooses the settings with cross-validation on the 185 train
and validation questions, as decided in #8. Method A was chosen by how well it
predicts the Brier score. Method C predicts no Brier score, so we judge it by
the options it picks: their mean ``Brier + lam * cost`` on the held-out fold.
For every variant, model size and ``lam``, the table in
``results/method_c_cv.csv`` has that number on the training folds and on the
held-out fold. The over/underfitting figure is
``reports/figures/method_c_fit_check``.
"""

from __future__ import annotations

import itertools
from functools import partial

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import pandas as pd

from mlproject.baselines import fixed_policy
from mlproject.data import DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import evaluate_policy, select_actions
from mlproject.methods import fit_pairwise_models, predict_pairwise_scores
from mlproject.plotting import (
    OTHER_COLORS,
    REFERENCE_COLOR,
    SINGLE_COLUMN,
    STYLE,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds
from scripts.run_method_a import RESULTS_DIR, rule_held_out

# The one setting per model type that controls how flexible it is. The tree
# gets more flexible as max_depth grows, the forest as min_samples_leaf falls.
SIZE_SETTING = {"decision_tree": "max_depth", "random_forest": "min_samples_leaf"}
SIZES = {
    "decision_tree": [1, 2, 3, 4, 6, 8],
    "random_forest": [1, 3, 5, 10, 20, 50, 100],
}
FLEXIBLE_WHEN_SMALL = {"random_forest"}
VARIANT_COLUMNS = ["estimator", "new_features"]
# Cost penalties in Brier points per USD, one model each. At 0 only quality
# counts and the three options are each best for about a third of the
# contexts. At 30 the direct answer is best for about 85 percent.
LAMBDAS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0]


def policy_result(
    scores: pd.DataFrame, df: pd.DataFrame, lam: float, per_fold: bool
) -> dict[str, float]:
    """Brier, cost and ``Brier + lam * cost`` of the options method C picks.

    Args:
        scores: Score table from :func:`cross_validate`, with a ``fold`` column.
        df: The core rows the scores belong to.
        lam: Cost penalty the model was trained with. It is only used to add
            up the loss, the pick itself is always made at ``lam=0``.
        per_fold: Average over the folds instead of pooling all rows. Needed
            for the training scores, where every context shows up four times.

    Returns:
        ``brier``, ``cost`` and ``loss``.
    """
    groups = scores.groupby("fold") if per_fold else [(None, scores)]
    results = pd.DataFrame(
        [evaluate_policy(df, select_actions(part, lam=0)) for _, part in groups]
    ).mean()
    return {
        "brier": results["brier"],
        "cost": results["cost"],
        "loss": results["brier"] + lam * results["cost"],
    }


def fit_c(train: pd.DataFrame, estimator: str, new_features: bool, size, lam: float):
    """Fit method C with one model size at one cost penalty.

    Both size settings are whole numbers. ``int`` keeps them so when they are
    read back from a table as floats.
    """
    return fit_pairwise_models(
        train,
        lam=lam,
        estimator=estimator,
        new_features=new_features,
        settings={SIZE_SETTING[estimator]: int(size)},
    )


def cross_validation_table(development: pd.DataFrame) -> pd.DataFrame:
    """Cross-validate every variant, model size and ``lam`` of method C.

    Returns:
        One row per variant, size and ``lam`` with the Brier, cost and loss
        of the picked options, on the training folds (``train_*``) and on
        the held-out fold (``held_out_*``). Every row uses the same five folds.
    """
    folds = question_folds(development)
    rows = []
    for estimator, new_features in itertools.product(SIZES, (False, True)):
        for size, lam in itertools.product(SIZES[estimator], LAMBDAS):
            fit = partial(
                fit_c,
                estimator=estimator,
                new_features=new_features,
                size=size,
                lam=lam,
            )
            held_out, in_sample = cross_validate(
                development, fit, predict_pairwise_scores, folds
            )
            train = policy_result(in_sample, development, lam, per_fold=True)
            check = policy_result(held_out, development, lam, per_fold=False)
            rows.append(
                {
                    "estimator": estimator,
                    "new_features": new_features,
                    "size": size,
                    "lam": lam,
                    **{f"train_{key}": value for key, value in train.items()},
                    **{f"held_out_{key}": value for key, value in check.items()},
                }
            )
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def choose_sizes(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the best size per estimator, feature set and ``lam``.

    Best means the lowest held-out ``Brier + lam * cost``. Each ``lam`` is
    its own model, so each gets its own size.
    """
    best = table.loc[table.groupby([*VARIANT_COLUMNS, "lam"])["held_out_loss"].idxmin()]
    return best.reset_index(drop=True)


def plot_fit_check(
    table: pd.DataFrame, chosen: pd.DataFrame, references: dict[str, float]
) -> plt.Figure:
    """Training vs held-out Brier of the picks over model size, at ``lam=0``.

    One panel per estimator, each with the feature set that did better on
    the held-out folds. The x-axis runs from simple (left) to flexible
    (right). ``references`` are drawn as horizontal lines.
    """
    at_zero = chosen[chosen["lam"] == 0]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(SINGLE_COLUMN * 2, 2.4), sharey=True, layout="constrained"
        )
        for ax, estimator in zip(axes, SIZES, strict=True):
            options = at_zero[at_zero["estimator"] == estimator]
            best = options.loc[options["held_out_loss"].idxmin()]
            same = (table[VARIANT_COLUMNS] == best[VARIANT_COLUMNS]).all(axis=1)
            rows = table[same & (table["lam"] == 0)].sort_values("size")
            for column, color, label in (
                ("train_brier", OTHER_COLORS[2], "training folds"),
                ("held_out_brier", OTHER_COLORS[0], "held-out fold"),
            ):
                ax.plot(
                    rows["size"],
                    rows[column],
                    "o-",
                    color=color,
                    markersize=3,
                    label=label,
                )
            for (label, value), linestyle in zip(
                references.items(), (":", "--"), strict=True
            ):
                ax.axhline(
                    value,
                    color=REFERENCE_COLOR,
                    linestyle=linestyle,
                    linewidth=1.2,
                    label=label,
                )
            ax.axvline(best["size"], color=REFERENCE_COLOR, linewidth=0.8)
            ax.set_xscale("log")
            # Plain numbers at the sizes we tried, not powers of ten.
            ax.set_xticks(SIZES[estimator], [str(s) for s in SIZES[estimator]])
            ax.minorticks_off()
            if estimator in FLEXIBLE_WHEN_SMALL:
                ax.invert_xaxis()
            features = "+ new features" if best["new_features"] else "CSV features"
            ax.set_title(f"{estimator.replace('_', ' ')}, {features}")
            ax.set_xlabel(f"{SIZE_SETTING[estimator]} (right = more flexible)")
        axes[0].set_ylabel("Brier of the picked options")
        axes[0].legend(frameon=False)
    return fig


def main() -> None:
    """Choose the settings and draw the over/underfitting check."""
    core = load_core()
    development = select_split(core, "train", "validation")

    table = cross_validation_table(development)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "method_c_cv.csv", index=False)
    chosen = choose_sizes(table)
    print("\nChosen by held-out Brier + lam * cost:")
    print(chosen.round(4).to_string(index=False))

    rule = rule_held_out(development)
    direct = evaluate_policy(development, fixed_policy(development, DIRECT_ACTION))
    references = {
        "simple rule, held-out": rule["brier"],
        "always direct": direct["brier"],
    }
    fig = plot_fit_check(table, chosen, references)
    path = save_figure(fig, "method_c_fit_check")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    main()
