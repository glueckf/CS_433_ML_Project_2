"""Make the data-overview figures for the report (issue #4).

Run from the repository root:

    python scripts/make_data_figures.py

It writes three figures into ``reports/figures/`` (``FIGURES_DIR``), each as
PDF for LaTeX and PNG for quick viewing, and prints the numbers behind them.
Only train and validation rows are used: test outcomes are withheld.

1. ``data_cost_quality_by_model``: mean Brier against mean cost of the three
   actions, one line per base model.
2. ``data_brier_by_date``: mean Brier of each action per benchmark date, with
   the validation dates shaded. Shows whether validation differs from train
   gradually or only on a few dates.
3. ``data_market_and_disagreement``: (a) market vs. direct Brier per source,
   (b) mean Brier change from routing (routed minus direct) per bin of
   direct-market disagreement.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt
import pandas as pd

from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.data_overview import (
    gain_by_disagreement,
    hindsight_best_shares,
    market_vs_direct,
    mean_by_action,
)
from mlproject.plotting import (
    ACTION_COLORS,
    OTHER_COLORS,
    REFERENCE_COLOR,
    STYLE,
    save_figure,
)

# Width of a double column in the report template, in inches.
DOUBLE_COLUMN = 7.0

# Colours, style and saving come from plotting.py, shared with every figure.
# The labels differ on purpose: plotting.py names strategies ("always D=2"),
# these figures show single actions.
ACTION_LABELS = dict(
    zip(ACTIONS, ("direct (D=0)", "routed D=2", "routed D=3"), strict=True)
)
# The five base models take the first five palette slots, in a fixed order.
MODEL_COLORS = (*ACTION_COLORS.values(), *OTHER_COLORS[:2])


def save(fig: plt.Figure, name: str) -> None:
    """Save ``fig`` as PDF and PNG with ``save_figure`` and say where."""
    path = save_figure(fig, name)
    print(f"Wrote {path.with_suffix('')}.pdf/.png")


def plot_cost_quality_by_model(dev: pd.DataFrame) -> None:
    """Figure 1: each model's three actions in the cost-quality plane."""
    brier = mean_by_action(dev, "model", "brier")
    cost = mean_by_action(dev, "model", "agent_cost")

    # Wider than one column: the five lines need horizontal room, and the
    # legend sits to the right of the plot.
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for color, model in zip(MODEL_COLORS, brier.index, strict=True):
        # Three points per model, cheapest (direct) first, joined by a line.
        ax.plot(cost.loc[model], brier.loc[model], marker="o", color=color, label=model)
        # Hollow marker on the direct point, so the line's start is visible.
        ax.plot(
            cost.loc[model, DIRECT_ACTION],
            brier.loc[model, DIRECT_ACTION],
            marker="o",
            markerfacecolor="white",
            color=color,
        )
    # Costs span two orders of magnitude (deepseek vs. sonnet), hence log scale.
    # Only the powers of ten get a tick, written in dollars, because the small
    # in-between ticks of a log axis look uneven and confuse readers.
    ax.set_xscale("log")
    ax.set_xlim(5e-4, 0.5)
    ax.set_xticks([0.001, 0.01, 0.1], ["$0.001", "$0.01", "$0.1"])
    ax.minorticks_off()
    ax.set_xlabel("Mean cost per context (log scale)")
    ax.set_ylabel("Mean Brier (lower = better)")
    ax.set_title("Routing helps some models, hurts others")
    # Outside the plot on the right, so it never covers a line. The title
    # explains the markers: each line goes from direct (hollow) to D=3.
    ax.legend(
        title="Model\n○ direct → ● D=2 → ● D=3",
        title_fontsize=7,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        alignment="left",
        labelspacing=0.6,
    )
    save(fig, "data_cost_quality_by_model")

    print("\nMean Brier per model and action:\n", brier.round(3))
    print("\nMean agent cost (USD) per model and action:\n", cost.round(4))


def plot_brier_by_date(dev: pd.DataFrame) -> None:
    """Figure 2: mean Brier of each action per benchmark date."""
    brier = mean_by_action(dev, "date", "brier")  # one row per date, oldest first
    questions = dev.groupby("date")["question_id"].nunique()
    split_of_date = dev.groupby("date")["split"].first()

    positions = range(len(brier))
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN, 2.6))

    # Shade the validation dates. They are the newest, so they form one block.
    validation = [
        i for i, d in enumerate(brier.index) if split_of_date[d] == "validation"
    ]
    ax.axvspan(min(validation) - 0.5, max(validation) + 0.5, color="#f2f2f2", zorder=0)
    ax.text(
        (min(validation) + max(validation)) / 2,
        0.02,  # near the bottom, where no line passes
        "validation",
        ha="center",
        va="bottom",
        transform=ax.get_xaxis_transform(),
        color="#555555",
    )

    for action in ACTIONS:  # one line per action
        ax.plot(
            positions,
            brier[action],
            marker="o",
            color=ACTION_COLORS[action],
            label=ACTION_LABELS[action],
        )

    # Tick label: the date as "Oct 26" (the raw "2025-10-26-llm" is too long;
    # the years go in the axis label), plus the number of questions, because
    # some dates have only 8 questions and their means are noisy.
    dates = pd.to_datetime(brier.index.str[:10])
    labels = [
        f"{date:%b %d}\n({questions[d]} q.)"
        for date, d in zip(dates, brier.index, strict=True)
    ]
    ax.set_xticks(list(positions), labels)
    ax.set_xlabel(f"Benchmark date ({dates[0]:%Y}–{dates[-1]:%y}), number of questions")
    ax.set_ylabel("Mean Brier (lower = better)")
    ax.set_title("Difficulty jumps between dates, within train too")
    ax.legend(frameon=False, ncols=3, loc="upper left")
    save(fig, "data_brier_by_date")

    table = brier.assign(questions=questions, split=split_of_date)
    print("\nMean Brier per date and action:\n", table.round(3))


def plot_market_and_disagreement(dev: pd.DataFrame) -> None:
    """Figure 3: where the market beats the AI, and when routing pays off."""
    by_source = market_vs_direct(dev, by="source").sort_values(
        "n_contexts", ascending=False
    )
    by_gap = gain_by_disagreement(dev)

    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.6))
    fig.subplots_adjust(wspace=0.5)  # room between the two panels
    width = 0.38
    # A thin white edge leaves a small gap between neighbouring bars.
    bar_style = {"edgecolor": "white", "linewidth": 1}

    # (a) Market vs. direct Brier per source, as two bars side by side.
    x = range(len(by_source))
    left.bar(
        [i - width / 2 for i in x],
        by_source["market_brier"],
        width,
        color=REFERENCE_COLOR,
        label="market probability",
        **bar_style,
    )
    left.bar(
        [i + width / 2 for i in x],
        by_source["direct_brier"],
        width,
        color=ACTION_COLORS[DIRECT_ACTION],
        label="direct AI answer",
        **bar_style,
    )
    left.set_xticks(list(x), by_source.index)
    left.set_ylim(0, 0.25)  # headroom for the legend above the bars
    left.set_ylabel("Mean Brier (lower = better)")
    left.set_title("(a) The market beats the AI on most sources")
    left.legend(frameon=False, loc="upper left")

    # (b) Brier change per disagreement bin: routed minus direct, i.e. minus
    # the gain. Lower = better, as in panel (a).
    x = range(len(by_gap))
    for offset, action in zip((-width / 2, width / 2), ACTIONS[1:], strict=True):
        right.bar(
            [i + offset for i in x],
            -by_gap[f"gain_{action}"],
            width,
            color=ACTION_COLORS[action],
            label=ACTION_LABELS[action],
            **bar_style,
        )
    right.axhline(0, color="#333333", linewidth=0.8)
    # pd.cut makes the first bin start just below 0 (-0.001); show it as 0.
    bin_labels = [f"{max(b.left, 0):g}–{b.right:g}" for b in by_gap.index]
    right.set_xticks(list(x), bin_labels, fontsize=6.5)  # five labels, narrow panel
    right.set_xlabel("Gap between AI and market, |p_direct − p_market|")
    right.set_ylabel("Brier change vs. direct (lower = better)")
    right.set_title("(b) Routing helps when AI and market disagree")
    right.legend(frameon=False)

    save(fig, "data_market_and_disagreement")

    print("\nMarket vs. direct Brier per source:\n", by_source.round(3))
    print("\nMean gain over direct per disagreement bin:\n", by_gap.round(3))


def main() -> None:
    """Load the development rows and write every figure."""
    plt.rcParams.update(STYLE)
    dev = select_split(load_core(), "train", "validation")

    plot_cost_quality_by_model(dev)
    plot_brier_by_date(dev)
    plot_market_and_disagreement(dev)

    # Not a figure, but quoted in the report text.
    print("\nShare of contexts where each action was best in hindsight:")
    print(hindsight_best_shares(dev, by="model").round(2))


if __name__ == "__main__":
    main()
