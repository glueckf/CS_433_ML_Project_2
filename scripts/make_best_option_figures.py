"""Issue #16: where does the best option change?

Run from the repository root:

    python -m scripts.make_best_option_figures

On average D2 and D3 are barely better than the direct answer. This script
splits the 185 train and validation questions into groups and asks where the
extra effort pays off. The groups are bins of how unsure the direct answer is,
bins of how far it is from the market, the platform and the model.

For every group it shows the mean Brier gain of D2 and D3 over the direct
answer, with a range from the question bootstrap. A single context's best
option is very noisy, so we look at mean gains rather than at which option
happened to win. The figure is ``reports/figures/best_option_gain`` and the
numbers are in ``results/best_option_gain.csv``.

Then it asks whether methods A and C, and the simple rule, spend more in the
groups where it pays off. Every context gets the pick of the model that did
not see its question in cross-validation, with the settings the method's own
script chose. Each method's ``lam`` is set so it spends about as much as the
simple rule. For every group the figure ``reports/figures/best_option_picks``
shows how often each strategy does not answer directly, and how much it gains
over always answering directly (``results/best_option_picks.csv``). It reads
the cross-validation tables of ``scripts.run_method_a`` and
``scripts.run_method_c``, so run those first.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from mlproject.baselines import rule_held_out_policy
from mlproject.data import ACTIONS, DIRECT_ACTION, contexts, load_core, select_split
from mlproject.evaluation import (
    best_within_budget,
    bootstrap_group_means,
    evaluate_policy,
    frontier,
    select_actions,
)
from mlproject.methods import predict_action_scores, predict_pairwise_scores
from mlproject.plotting import (
    ACTION_COLORS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    SINGLE_COLUMN,
    STYLE,
    save_figure,
)
from mlproject.validation import cross_validate, question_folds
from scripts import run_method_a, run_method_c
from scripts.run_method_a import N_BOOT, RESULTS_DIR

# Bin edges close to the quartiles of the 884 contexts, rounded so the labels
# are easy to read. Both features run from 0 to 1.
BIN_EDGES = {
    "direct_uncertainty": [0, 0.2, 0.5, 0.7, 1],
    "direct_market_disagreement": [0, 0.1, 0.2, 0.4, 1],
}
# The four ways we split the contexts, with the panel titles.
GROUPINGS = {
    "direct_uncertainty": "Direct answer unsure",
    "direct_market_disagreement": "Distance to market",
    "source": "Platform",
    "model": "Model",
}
ROUTED = ACTIONS[1:]
SHORT = {"routed_D2_T2": "D2", "routed_D3_T2": "D3"}


def context_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per context with its group columns and the gain of each option.

    ``gain_D2`` is the direct answer's Brier minus D2's Brier, so a positive
    gain means D2 was better. The two feature columns are cut into the bins of
    ``BIN_EDGES``.
    """
    table = contexts(df).reset_index()
    brier = df.pivot(index=["model", "question_id"], columns="action", values="brier")
    brier = brier.reindex(pd.MultiIndex.from_frame(table[["model", "question_id"]]))
    for action in ROUTED:
        gain = brier[DIRECT_ACTION] - brier[action]
        table[f"gain_{SHORT[action]}"] = gain.to_numpy()
    for feature, edges in BIN_EDGES.items():
        labels = [f"{lo:g}-{hi:g}" for lo, hi in zip(edges, edges[1:], strict=False)]
        table[feature] = pd.cut(
            table[feature], edges, labels=labels, include_lowest=True
        )
    return table


def gain_table(table: pd.DataFrame) -> pd.DataFrame:
    """Mean gain of D2 and D3 per group, with bootstrap ranges.

    Returns:
        One row per ``(grouping, group)``.
    """
    metrics = [f"gain_{SHORT[a]}" for a in ROUTED]
    parts = {
        grouping: bootstrap_group_means(table, grouping, metrics, n_boot=N_BOOT)
        for grouping in GROUPINGS
    }
    return pd.concat(parts, names=["grouping", "group"])


def draw_groups(
    axes: np.ndarray,
    results: dict[str, pd.DataFrame],
    metric: str,
    styles: dict[str, dict],
) -> None:
    """Draw one panel per grouping: a point with a range per group and series.

    Args:
        axes: One axes per grouping, in the order of ``GROUPINGS``.
        results: Series label to a table like :func:`gain_table`'s, with
            ``<metric>``, ``<metric>_low`` and ``<metric>_high`` columns. Here
            ``metric`` may contain ``{}``, which is filled with the label.
        metric: Column name pattern, for example ``"gain_{}"``.
        styles: Series label to keyword arguments for ``ax.errorbar``.
    """
    offsets = np.linspace(-0.15, 0.15, len(results)) if len(results) > 1 else [0]
    for ax, grouping in zip(axes, GROUPINGS, strict=True):
        for offset, (label, result) in zip(offsets, results.items(), strict=True):
            part = result.loc[grouping]
            column = metric.format(label)
            x = np.arange(len(part)) + offset
            ax.errorbar(
                x,
                part[column],
                yerr=[
                    part[column] - part[f"{column}_low"],
                    part[f"{column}_high"] - part[column],
                ],
                fmt="o",
                markersize=3.5,
                capsize=0,
                elinewidth=1,
                label=label,
                **styles.get(label, {}),
            )
        # Bins get the number of contexts below their label. Names are longer,
        # so they are tilted and get the number next to them.
        counts = next(iter(results.values())).loc[grouping, "n"]
        if grouping in BIN_EDGES:
            ax.set_xticks(
                np.arange(len(counts)),
                [f"{group}\n({n})" for group, n in counts.items()],
            )
        else:
            ax.set_xticks(
                np.arange(len(counts)),
                [f"{group} ({n})" for group, n in counts.items()],
                rotation=30,
                ha="right",
                rotation_mode="anchor",
            )
        ax.set_title(GROUPINGS[grouping])
        ax.grid(axis="x", visible=False)


def plot_gains(gains: pd.DataFrame) -> plt.Figure:
    """Mean Brier gain of D2 and D3 over direct, one panel per grouping."""
    results = {SHORT[a]: gains for a in ROUTED}
    styles = {SHORT[a]: {"color": ACTION_COLORS[a]} for a in ROUTED}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1,
            len(GROUPINGS),
            figsize=(SINGLE_COLUMN * 2.1, 2.3),
            sharey=True,
            layout="constrained",
        )
        draw_groups(axes, results, "gain_{}", styles)
        for ax in axes:
            ax.axhline(0, color=REFERENCE_COLOR, linewidth=0.8)
        axes[0].yaxis.set_major_locator(MultipleLocator(0.1))
        axes[0].set_ylabel("Brier gain over direct\n(higher = option is better)")
        axes[0].legend(frameon=False, loc="upper left")
        fig.suptitle(
            "D2 and D3 pay off when the direct answer is far from the market",
            fontsize=9,
        )
    return fig


def read_cv_table(name: str, script: str) -> pd.DataFrame:
    """Read a saved cross-validation table, or say which script makes it."""
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run python -m scripts.{script}.")
    return pd.read_csv(path)


def method_a_picks(
    development: pd.DataFrame, folds: list, budget: float
) -> tuple[str, pd.Series]:
    """Held-out picks of method A at the ``lam`` that stays within ``budget``.

    The variant is the one with the lowest held-out error of the Brier
    predictions, the same criterion ``scripts.run_method_a`` uses.
    """
    chosen = run_method_a.choose_variants(
        read_cv_table("method_a_cv.csv", "run_method_a")
    )
    variant = chosen.loc[chosen["held_out_error"].idxmin()]
    held_out, _ = cross_validate(
        development,
        lambda train: run_method_a.fit_variant(variant, train),
        predict_action_scores,
        folds,
    )
    curve = frontier(development, held_out, run_method_a.LAMBDAS)
    lam = best_within_budget(curve, budget).name
    name = f"{run_method_a.variant_name(variant)}, lam={lam:.2g}"
    return name, select_actions(held_out, lam)


def method_c_picks(
    development: pd.DataFrame, folds: list, budget: float
) -> tuple[str, pd.Series]:
    """Held-out picks of method C at the ``lam`` that stays within ``budget``.

    The variant is the one with the lowest held-out loss averaged over
    ``lam``, the same criterion ``scripts.run_method_c`` uses for its figure.
    Each ``lam`` has its own model size, taken from the saved table.
    """
    chosen = run_method_c.choose_sizes(read_cv_table("method_c_cv.csv", "run_method_c"))
    mean_loss = chosen.groupby(run_method_c.VARIANT_COLUMNS)["held_out_loss"].mean()
    estimator, new_features = mean_loss.idxmin()
    rows = chosen[
        (chosen["estimator"] == estimator) & (chosen["new_features"] == new_features)
    ].set_index("lam")
    curve = rows[["held_out_brier", "held_out_cost"]].set_axis(
        ["brier", "cost"], axis=1
    )
    lam = best_within_budget(curve, budget).name
    held_out, _ = cross_validate(
        development,
        lambda train: run_method_c.fit_c(
            train, estimator, bool(new_features), rows.loc[lam, "size"], lam
        ),
        predict_pairwise_scores,
        folds,
    )
    name = f"{run_method_c.variant_name(estimator, new_features)}, lam={lam:.2g}"
    # C's model already has lam built in, so the pick itself uses lam=0.
    return name, select_actions(held_out, lam=0)


def strategy_picks(development: pd.DataFrame) -> dict[str, pd.Series]:
    """Held-out picks of the simple rule, method A and method C.

    All three use the same five folds. A and C get the ``lam`` whose held-out
    cost stays within the simple rule's held-out cost.
    """
    folds = question_folds(development)
    rule = rule_held_out_policy(development)
    budget = evaluate_policy(development, rule)["cost"]
    picks = {"simple rule": rule}
    for method_picks in (method_a_picks, method_c_picks):
        name, policy = method_picks(development, folds, budget)
        picks[name] = policy
    return picks


def picks_table(
    table: pd.DataFrame, df: pd.DataFrame, picks: dict[str, pd.Series]
) -> pd.DataFrame:
    """Per group and strategy: share not answered directly, and gain over direct.

    Args:
        table: Output of :func:`context_table`.
        df: The core rows of the same contexts.
        picks: Strategy name to policy.

    Returns:
        One row per ``(strategy, grouping, group)`` with ``n`` and the means
        and ranges of ``escalated`` (share not answered directly),
        ``picked_D3`` and ``gain`` (direct Brier minus the picked Brier).
    """
    brier = df.pivot(index=["model", "question_id"], columns="action", values="brier")
    keys = pd.MultiIndex.from_frame(table[["model", "question_id"]])
    brier = brier.reindex(keys)
    parts = {}
    for name, policy in picks.items():
        action = policy.reindex(keys).to_numpy()
        picked = brier.to_numpy()[
            np.arange(len(keys)), brier.columns.get_indexer(action)
        ]
        rows = table.assign(
            escalated=(action != DIRECT_ACTION).astype(float),
            picked_D3=(action == ACTIONS[-1]).astype(float),
            gain=brier[DIRECT_ACTION].to_numpy() - picked,
        )
        for grouping in GROUPINGS:
            parts[name, grouping] = bootstrap_group_means(
                rows, grouping, ["escalated", "picked_D3", "gain"], n_boot=N_BOOT
            )
    return pd.concat(parts, names=["strategy", "grouping", "group"])


def plot_picks(picks: pd.DataFrame) -> plt.Figure:
    """How often each strategy spends more, and what it gains, per group.

    Top row: share of contexts not answered directly. Bottom row: mean Brier
    gain over always answering directly.
    """
    names = list(dict.fromkeys(picks.index.get_level_values("strategy")))
    results = {name: picks.loc[name] for name in names}
    styles = {
        name: {"color": color} for name, color in zip(names, OTHER_COLORS, strict=False)
    }
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            2,
            len(GROUPINGS),
            figsize=(SINGLE_COLUMN * 2.1, 4.2),
            sharex="col",
            sharey="row",
            layout="constrained",
        )
        draw_groups(axes[0], results, "escalated", styles)
        draw_groups(axes[1], results, "gain", styles)
        for ax in axes[0]:
            ax.tick_params(labelbottom=False)
        for ax in axes[1]:
            ax.set_title("")
            ax.axhline(0, color=REFERENCE_COLOR, linewidth=0.8)
        axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0, 0].set_ylabel("Not answered directly")
        axes[1, 0].set_ylabel("Brier gain over direct\n(higher = better)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        fig.suptitle(
            "All three spend most far from the market, "
            "A and C also spend where it does not pay off",
            fontsize=9,
        )
    return fig


def main() -> None:
    """Draw both figures and save their numbers."""
    core = load_core()
    development = select_split(core, "train", "validation")
    table = context_table(development)

    gains = gain_table(table)
    RESULTS_DIR.mkdir(exist_ok=True)
    gains.to_csv(RESULTS_DIR / "best_option_gain.csv")
    print("Mean Brier gain over direct, with 95% bootstrap ranges:")
    print(gains.round(3).to_string())
    path = save_figure(plot_gains(gains), "best_option_gain")
    print(f"Wrote {path} and .png")

    picks = picks_table(table, development, strategy_picks(development))
    picks.to_csv(RESULTS_DIR / "best_option_picks.csv")
    print("\nPer strategy and group, held-out picks with 95% bootstrap ranges:")
    columns = ["n", "escalated", "picked_D3", "gain", "gain_low", "gain_high"]
    print(picks[columns].round(3).to_string())
    path = save_figure(plot_picks(picks), "best_option_picks")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    main()
