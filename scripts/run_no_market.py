"""Does routing still help without the market price (issue #36)?

Run from the repository root:

    python -m scripts.run_no_market

The market price is our strongest signal: the simple rule only looks at how
far the direct answer is from it. Here every strategy runs twice, with and
without the market:

* The simple rule uses ``direct_market_disagreement`` with the market, and
  ``direct_uncertainty`` without it.
* Methods A to D are trained with ``market=True`` and ``market=False`` (see
  ``MARKET_COLUMNS`` in ``features.py``). Each keeps the settings its own
  cross-validation chose at ``lam=0``, so only the market columns change.

All strategies pick on Brier alone (``lam=0``), like the simple rule's
threshold. The results are reported twice, as Atin asked: on held-out
cross-validation folds of the 185 train and validation questions (the same
folds for every strategy), and on the fixed validation set after training on
train. The table goes to ``results/no_market.csv`` and the figure to
``reports/figures/no_market``.
"""

from __future__ import annotations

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
    threshold_router,
)
from mlproject.data import DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import bootstrap_draws, evaluate_policy, select_actions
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
from mlproject.plotting import (
    GAIN_LABEL,
    OTHER_COLORS,
    REFERENCE_COLOR,
    SINGLE_COLUMN,
    STYLE,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
N_BOOT = 2_000
LAM = 0.0
# The rule's signal with and without the market.
RULE_FEATURE = {True: "direct_market_disagreement", False: "direct_uncertainty"}

# The best setting of each method at lam = 0, from its own cross-validation
# table in results/ (A by prediction error, B to D by held-out loss).
METHODS = {
    "A*, random forest": (
        partial(
            fit_outcome_models,
            estimator="random_forest",
            new_features=True,
            per_option=True,
            settings={"min_samples_leaf": 20},
        ),
        predict_action_scores,
    ),
    "B*, random forest": (
        partial(
            fit_incremental_models,
            estimator="random_forest",
            new_features=True,
            settings={
                "n_estimators": 150,
                "min_samples_leaf": 6,
                "max_features": 0.7,
                "max_depth": 8,
            },
        ),
        predict_incremental_scores,
    ),
    "C*, random forest": (
        partial(
            fit_pairwise_models,
            lam=LAM,
            estimator="random_forest",
            new_features=True,
            settings={"min_samples_leaf": 1},
        ),
        predict_pairwise_scores,
    ),
    "D, random forest, weighted": (
        partial(
            fit_cost_sensitive_classifier,
            lam=LAM,
            estimator="random_forest",
            weight_by_margin=True,
            settings={"min_samples_leaf": 20},
        ),
        predict_cost_sensitive_scores,
    ),
}
STRATEGIES = ["simple rule", *METHODS]
LAYOUT = {True: "with market", False: "without market"}


def rule_cv(development: pd.DataFrame, folds, market: bool) -> pd.Series:
    """Held-out picks of the simple rule, threshold chosen per training fold."""
    feature = RULE_FEATURE[market]
    picks = []
    for train_positions, check_positions in folds:
        threshold = choose_threshold(development.iloc[train_positions], feature)
        picks.append(
            threshold_router(development.iloc[check_positions], threshold, feature)
        )
    return pd.concat(picks)


def method_cv(development: pd.DataFrame, folds, name: str, market: bool) -> pd.Series:
    """Held-out picks of one method, trained on the other folds."""
    fit, predict = METHODS[name]
    held_out, _ = cross_validate(
        development, partial(fit, market=market), predict, folds
    )
    return select_actions(held_out, LAM)


def cross_validation_policies(development: pd.DataFrame) -> dict[str, pd.Series]:
    """Every strategy with and without the market, on the same folds."""
    folds = question_folds(development)
    policies = {}
    for market in (True, False):
        policies[f"simple rule|{LAYOUT[market]}"] = rule_cv(development, folds, market)
        for name in METHODS:
            policies[f"{name}|{LAYOUT[market]}"] = method_cv(
                development, folds, name, market
            )
            print(f"cross-validation: {name}, {LAYOUT[market]} done", flush=True)
    return policies


def validation_policies(
    train: pd.DataFrame, validation: pd.DataFrame
) -> dict[str, pd.Series]:
    """Every strategy with and without the market, trained on train."""
    policies = {}
    for market in (True, False):
        feature = RULE_FEATURE[market]
        threshold = choose_threshold(train, feature)
        policies[f"simple rule|{LAYOUT[market]}"] = threshold_router(
            validation, threshold, feature
        )
        for name, (fit, predict) in METHODS.items():
            model = fit(train, market=market)
            policies[f"{name}|{LAYOUT[market]}"] = select_actions(
                predict(model, validation), LAM
            )
        print(f"validation: {LAYOUT[market]} done", flush=True)
    return policies


def comparison_table(
    df: pd.DataFrame, policies: dict[str, pd.Series], part: str
) -> pd.DataFrame:
    """Brier and cost with ranges, and the change from dropping the market.

    Every range is a 95% bootstrap range over questions. ``vs_direct`` is the
    Brier minus that of always answering directly, ``no_market_change`` the
    Brier without the market minus with it.
    """
    direct = {"always direct": fixed_policy(df, DIRECT_ACTION)}
    estimates, draws = bootstrap_draws(df, {**direct, **policies}, n_boot=N_BOOT)

    def brier_range(values: pd.Series) -> tuple[float, float]:
        return np.quantile(values, 0.025), np.quantile(values, 0.975)

    rows = []
    for key in policies:
        strategy, layout = key.split("|")
        row = {
            "part": part,
            "strategy": strategy,
            "market": layout,
            "brier": estimates.loc[key, "brier"],
            "cost": estimates.loc[key, "cost"],
            "share_routed": 1 - (policies[key] == DIRECT_ACTION).mean(),
        }
        row["brier_low"], row["brier_high"] = brier_range(draws[key, "brier"])
        vs_direct = draws[key, "brier"] - draws["always direct", "brier"]
        row["vs_direct"] = row["brier"] - estimates.loc["always direct", "brier"]
        row["vs_direct_low"], row["vs_direct_high"] = brier_range(vs_direct)
        if layout == LAYOUT[False]:
            with_market = f"{strategy}|{LAYOUT[True]}"
            change = draws[key, "brier"] - draws[with_market, "brier"]
            row["no_market_change"] = row["brier"] - estimates.loc[with_market, "brier"]
            row["no_market_change_low"], row["no_market_change_high"] = brier_range(
                change
            )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(table: pd.DataFrame):
    """Brier gain over always answering directly, with and without the market.

    One panel per part. Dots are estimates, bars 95% bootstrap ranges of the
    paired difference over questions. The table stores Brier minus direct,
    the figure shows the gain (direct minus Brier), so that right of the line
    means routing helps, as in every other gain figure.
    """
    colors = {LAYOUT[True]: OTHER_COLORS[0], LAYOUT[False]: OTHER_COLORS[2]}
    offsets = {LAYOUT[True]: -0.15, LAYOUT[False]: 0.15}
    parts = list(dict.fromkeys(table["part"]))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(parts),
            1,
            figsize=(SINGLE_COLUMN, 4.6),
            sharex=True,
            layout="constrained",
        )
        for ax, part in zip(axes, parts, strict=True):
            rows = table[table["part"] == part]
            for layout, color in colors.items():
                shown = rows[rows["market"] == layout].set_index("strategy")
                shown = shown.loc[STRATEGIES]
                gain = -shown["vs_direct"]
                ax.errorbar(
                    gain,
                    np.arange(len(STRATEGIES)) + offsets[layout],
                    xerr=[
                        gain + shown["vs_direct_high"],
                        -shown["vs_direct_low"] - gain,
                    ],
                    fmt="o",
                    color=color,
                    markersize=3.5,
                    elinewidth=1,
                    label=layout,
                )
            ax.axvline(0, color=REFERENCE_COLOR, linewidth=1)
            ax.set_yticks(np.arange(len(STRATEGIES)), STRATEGIES)
            ax.invert_yaxis()
            ax.set_title(part)
        axes[-1].set_xlabel(GAIN_LABEL.replace("\n", " ") + ", λ = 0")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    return fig


def main() -> None:
    """Run both parts, save the table and draw the figure."""
    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    development = select_split(core, "train", "validation")

    parts = {
        "Cross-validation, 185 questions": (
            development,
            cross_validation_policies(development),
        ),
        "Validation, 34 questions": (
            validation,
            validation_policies(train, validation),
        ),
    }
    table = pd.concat(
        [
            comparison_table(df, policies, part)
            for part, (df, policies) in parts.items()
        ],
        ignore_index=True,
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "no_market.csv", index=False)

    for part, (df, _) in parts.items():
        direct = evaluate_policy(df, fixed_policy(df, DIRECT_ACTION))["brier"]
        market = market_rows(df)["brier"].mean()
        print(f"{part}: always direct {direct:.4f}, market price {market:.4f}")
    shown = table.set_index(["part", "strategy", "market"])
    print(
        shown[
            [
                "brier",
                "brier_low",
                "brier_high",
                "cost",
                "share_routed",
                "vs_direct",
                "vs_direct_low",
                "vs_direct_high",
                "no_market_change",
                "no_market_change_low",
                "no_market_change_high",
            ]
        ]
        .round(4)
        .to_string()
    )

    path = save_figure(plot_comparison(table), "no_market")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    main()
