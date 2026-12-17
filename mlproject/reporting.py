"""Steps that the method scripts share when they report on validation.

Methods A, C and D (and the cautious version of A) end the same way. They
compare their picks with the simple rule using the question bootstrap, print
the table and draw their curves next to the baselines. The shared parts live
here so that every script reports in the same format.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from mlproject.baselines import (
    RULE_FEATURE,
    fixed_policy,
    market_rows,
    threshold_frontier,
    threshold_router,
)
from mlproject.config import N_BOOT
from mlproject.data import ACTIONS
from mlproject.evaluation import (
    bootstrap_draws,
    evaluate_policy,
    frontier,
    summarize_bootstrap,
)
from mlproject.plotting import (
    ACTION_LABELS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    VALIDATION_YLIM,
    plot_frontier,
)

# Cost penalties for the oracle curve, in Brier points per USD. At 0 the
# oracle ignores cost. At 100 it still routes 5% of validation contexts, where
# routing fixes a badly wrong answer.
ORACLE_LAMBDAS = np.r_[0.0, np.geomspace(0.1, 100, 40)]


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


def cost_budgets(development: pd.DataFrame, rule_cost: float) -> dict[str, float]:
    """The two cost limits under which methods A, C and D pick their ``lam``.

    Args:
        development: Train and validation rows.
        rule_cost: Mean cost of the simple rule on the held-out folds.

    Returns:
        The cost of always D2 on ``development`` and ``rule_cost``, keyed by
        the label that goes into the ``picked_for`` column.
    """
    always_d2 = fixed_policy(development, "routed_D2_T2")
    d2_cost = evaluate_policy(development, always_d2)["cost"]
    return {
        "best Brier within the D2 budget": d2_cost,
        "best Brier within the rule's cost": rule_cost,
    }


def validation_table(
    validation: pd.DataFrame,
    policies: dict[str, pd.Series],
    picked_for: dict[str, str],
    n_boot: int = N_BOOT,
) -> pd.DataFrame:
    """Bootstrap every policy on validation against the rule and always direct.

    Args:
        validation: Validation rows.
        policies: Chosen action per context, keyed by policy name. Must
            include ``"simple rule"`` and ``"always direct"``.
        picked_for: Which budget each method policy was picked for.
        n_boot: Number of question-bootstrap replicates.

    Returns:
        One row per policy with Brier and cost and their ranges, the
        differences to the rule (``_vs_rule``) and to always direct
        (``_vs_direct``), and the ``picked_for`` column.
    """
    estimates, draws = bootstrap_draws(validation, policies, n_boot=n_boot)
    return pd.concat(
        [
            bootstrap_table(estimates, draws, "simple rule", "rule"),
            bootstrap_table(estimates, draws, "always direct", "direct").filter(
                like="_vs_"
            ),
            pd.Series(picked_for, name="picked_for"),
        ],
        axis=1,
    )


def print_validation_table(table: pd.DataFrame) -> None:
    """Print the output of ``validation_table()`` with one range per column."""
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


def plot_validation_frontier(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    threshold: float,
    curves: dict[str, pd.DataFrame],
) -> Axes:
    """Draw a method's curves on validation next to the baselines.

    The baselines are the simple rule (curve and train threshold as a star),
    the three fixed options, the market and the hindsight oracle. Methods A,
    C and D all draw this figure. Only their own curves differ.

    Args:
        train: Training rows, which set the points along the rule's curve.
        validation: Validation rows, on which everything is drawn.
        threshold: The rule's threshold chosen on train.
        curves: The method's curves from ``frontier()``, keyed by legend label.

    Returns:
        The axes, ready for ``save_figure()``.
    """
    rule = threshold_router(validation, threshold)
    fixed = {
        ACTION_LABELS[a]: evaluate_policy(validation, fixed_policy(validation, a))
        for a in ACTIONS
    }
    rule_curve = threshold_frontier(validation, rule_thresholds(train, threshold))
    oracle = frontier(
        validation, validation, ORACLE_LAMBDAS, brier_col="brier", cost_col="agent_cost"
    )
    return plot_frontier(
        curves={"simple rule": rule_curve, **curves, "oracle (hindsight)": oracle},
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
