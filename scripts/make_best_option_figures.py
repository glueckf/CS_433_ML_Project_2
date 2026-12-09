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
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from mlproject.data import ACTIONS, DIRECT_ACTION, contexts, load_core, select_split
from mlproject.evaluation import bootstrap_group_means
from mlproject.plotting import (
    ACTION_COLORS,
    REFERENCE_COLOR,
    SINGLE_COLUMN,
    STYLE,
    save_figure,
)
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


def main() -> None:
    """Draw the gain figure and save its numbers."""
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


if __name__ == "__main__":
    main()
