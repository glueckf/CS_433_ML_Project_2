"""Draw the baselines in the cost-quality plane (issue #7).

Run from the repository root:

    python scripts/make_frontier_figure.py

It writes ``frontier_baselines.pdf/.png`` into ``reports/figures/`` and prints
the one-number summary of each curve. Everything is drawn on validation. The
simple rule's threshold and the chosen point of each curve are picked on train.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import numpy as np
import pandas as pd

from mlproject.baselines import (
    RULE_ACTION,
    RULE_D2_ACTION,
    RULE_FEATURE,
    choose_threshold,
    fixed_policy,
    market_rows,
    threshold_frontier,
)
from mlproject.data import ACTIONS, load_core, select_split
from mlproject.evaluation import best_within_budget, evaluate_policy, frontier
from mlproject.plotting import (
    ACTION_LABELS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    plot_frontier,
    save_figure,
)

# Cost penalties for the oracle curve, in Brier points per USD. At 0 the
# oracle ignores cost. At 100 it still routes 5% of validation contexts, where
# routing fixes a badly wrong answer.
ORACLE_LAMBDAS = np.r_[0.0, np.geomspace(0.1, 100, 40)]
BUDGET_ACTION = "routed_D2_T2"


def rule_thresholds(train: pd.DataFrame, chosen: float) -> np.ndarray:
    """Thresholds for the simple-rule curve, from always-D3 to always-direct.

    Quantiles of the training signal give evenly spaced points along the
    curve. The two infinities add the end points. The threshold picked by
    ``choose_threshold()`` is added too, so that ``best_within_budget()`` can
    land on the same point as the star instead of a neighbour on the grid.
    """
    signal = train.drop_duplicates(["model", "question_id"])[RULE_FEATURE]
    quantiles = np.quantile(signal, np.linspace(0, 1, 41))
    return np.r_[-np.inf, np.unique(np.r_[quantiles, chosen]), np.inf]


def main() -> None:
    """Build the curves, print their summary numbers and save the figure."""
    core = load_core()
    splits = {name: select_split(core, name) for name in ("train", "validation")}
    # Tune both binary rules on train; validation outcomes only score them.
    threshold = choose_threshold(splits["train"], RULE_FEATURE, RULE_ACTION)
    d2_threshold = choose_threshold(splits["train"], RULE_FEATURE, RULE_D2_ACTION)
    thresholds = rule_thresholds(splits["train"], threshold)
    d2_thresholds = rule_thresholds(splits["train"], d2_threshold)

    curves, budgets = {}, {}
    for name, df in splits.items():
        curves[name] = {
            "simple rule": threshold_frontier(
                df, thresholds, RULE_FEATURE, RULE_ACTION
            ),
            "binary direct-D2": threshold_frontier(
                df, d2_thresholds, RULE_FEATURE, RULE_D2_ACTION
            ),
            # The oracle knows each outcome, so it scores with the realized
            # Brier and cost. It is the best any router could do.
            "oracle (hindsight)": frontier(
                df, df, ORACLE_LAMBDAS, brier_col="brier", cost_col="agent_cost"
            ),
        }
        budgets[name] = evaluate_policy(df, fixed_policy(df, BUDGET_ACTION))["cost"]

    validation = splits["validation"]
    fixed = {
        ACTION_LABELS[a]: evaluate_policy(validation, fixed_policy(validation, a))
        for a in ACTIONS
    }
    rule_point = threshold_frontier(
        validation, [threshold], RULE_FEATURE, RULE_ACTION
    ).iloc[0]
    d2_rule_point = threshold_frontier(
        validation, [d2_threshold], RULE_FEATURE, RULE_D2_ACTION
    ).iloc[0]

    print(f"Simple-rule threshold, chosen on train: {threshold:.3g}")
    print(f"Direct-versus-D2 threshold, chosen on train: {d2_threshold:.3g}")
    print(f"Budget = always-D2 cost: train ${budgets['train']:.4f}, ", end="")
    print(f"validation ${budgets['validation']:.4f}")
    print("Best validation Brier (setting chosen on train under the train D=2 budget):")
    for label, curve in curves["validation"].items():
        best = best_within_budget(
            curve, budgets["train"], choose_on=curves["train"][label]
        )
        print(f"  {label:20s} {best['brier']:.4f} at ${best['cost']:.4f}")

    chosen = "simple rule, threshold from train"
    ax = plot_frontier(
        curves=curves["validation"],
        points={
            **fixed,
            chosen: rule_point,
            "direct-D2 rule, train threshold": d2_rule_point,
        },
        references={"market (no agent cost)": market_rows(validation)["brier"].mean()},
        styles={
            "oracle (hindsight)": {"color": REFERENCE_COLOR, "linestyle": "--"},
            # A star on the rule's own curve, in the curve's colour.
            chosen: {
                "color": OTHER_COLORS[0],
                "marker": "*",
                "markersize": 9,
                "markeredgecolor": "white",
            },
            "binary direct-D2": {"color": OTHER_COLORS[1], "linestyle": "--"},
            "direct-D2 rule, train threshold": {
                "color": OTHER_COLORS[1],
                "marker": "*",
                "markersize": 9,
                "markeredgecolor": "white",
            },
        },
    )
    ax.set_title("The simple rule beats every fixed option")
    path = save_figure(ax.figure, "frontier_baselines")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    main()
