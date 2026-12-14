"""The cost-quality plot that every strategy in the report is drawn on.

Each strategy is a point or a curve, with mean agent cost on the x-axis and
mean Brier on the y-axis. Lower left is better: cheaper and more accurate. A
fixed action (always D2) is a point. A strategy with a knob, like the cost
penalty ``lam`` or the threshold of the simple rule, is a curve. Things that
cost no agent money, like the market forecast, are horizontal lines.

All four methods draw this same plot, so the style lives here once. The labels
use the report's words (action, D2, base model, λ), so that figures and text
read the same.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import cycle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mlproject.config import FIGURES_DIR
from mlproject.data import ACTIONS

# Width of one column and of the full page in the report template, in inches.
# Figures are drawn at the width they are printed at, so the font sizes in
# ``STYLE`` are the sizes the reader sees.
SINGLE_COLUMN = 3.35
DOUBLE_COLUMN = 7.0

# Same colours and labels as the data figures (issue #4), so "blue = direct"
# means the same thing everywhere. Slots of a colour-blind-safe palette.
ACTION_COLORS = dict(zip(ACTIONS, ("#257de0", "#f47230", "#00b894"), strict=True))
ACTION_LABELS = dict(
    zip(ACTIONS, ("always direct", "always D2", "always D3"), strict=True)
)
# Curves and points that are not fixed actions take the next palette slots.
OTHER_COLORS = ("#f2a600", "#ee7fac", "#8e6cef", "#2bb3c0", "#a0522d")
# References (market, oracle) are grey: they are not strategies we could run.
REFERENCE_COLOR = "#6b6b6b"

# One font size for every text in every figure. At 7 pt it is just below the
# report's caption size, so figures never shout over the text.
FONT_SIZE = 7
STYLE = {
    "font.size": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "legend.title_fontsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "figure.titlesize": FONT_SIZE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
}

COST_LABEL = "Mean agent cost per context (USD)"
BRIER_LABEL = "Mean Brier score (lower is better)"
# Every figure that compares with the direct forecast shows the gain, so that
# higher is always better and the reader never has to flip the direction.
GAIN_LABEL = "Brier gain over always direct\n(higher is better)"
# Validation frontiers share one y-range, so they can be compared side by side.
VALIDATION_YLIM = (0.075, 0.235)


def lower_envelope(curve: pd.DataFrame) -> pd.DataFrame:
    """Keep the points of a curve that no cheaper point beats on Brier.

    Args:
        curve: Table with ``cost`` and ``brier`` columns.

    Returns:
        The rows, sorted by cost, whose Brier is lower than that of every
        cheaper row. Connecting them gives a line that only goes down.
    """
    curve = curve.sort_values(["cost", "brier"])
    best_so_far = curve["brier"].cummin().shift(fill_value=float("inf"))
    return curve[curve["brier"] < best_so_far]


def plot_frontier(
    curves: Mapping[str, pd.DataFrame] | None = None,
    points: Mapping[str, pd.Series] | None = None,
    references: Mapping[str, float] | None = None,
    styles: Mapping[str, dict[str, Any]] | None = None,
    ax: Axes | None = None,
    legend_loc: str | None = None,
    ylim: tuple[float, float] | None = None,
) -> Axes:
    """Draw strategies in the cost-quality plane.

    Colours are assigned automatically: a label from ``ACTION_LABELS`` gets
    its action's colour, references are grey, everything else takes the next
    slot of ``OTHER_COLORS`` in order. Pass ``styles`` to override any of it.

    Args:
        curves: Label to a table with ``cost`` and ``brier`` columns, one row
            per setting, for example the output of
            :func:`mlproject.evaluation.frontier`.
        points: Label to anything with ``cost`` and ``brier`` entries, for
            example the output of :func:`mlproject.evaluation.evaluate_policy`.
        references: Label to a Brier score drawn as a horizontal line, for
            forecasts without agent cost such as the market.
        styles: Label to extra keyword arguments for ``ax.plot``, which win
            over the defaults (for example ``{"linestyle": "--"}``).
        ax: Axes to draw on. By default a new single-column figure.
        legend_loc: Where to put the legend inside the axes, for example
            ``"upper right"``. By default it goes below the plot.
        ylim: Limits of the y-axis, for example ``VALIDATION_YLIM``.

    Returns:
        The axes, with labels, axis limits and a legend. A curve's line only
        connects the points no cheaper point beats (:func:`lower_envelope`),
        the other points are drawn as small open markers in the same colour.
        There is no title: the report's caption states the takeaway.
    """
    curves, points, references = curves or {}, points or {}, references or {}
    styles = styles or {}
    other_colors = cycle(OTHER_COLORS)
    action_of_label = {name: action for action, name in ACTION_LABELS.items()}

    def style_for(label: str, defaults: dict[str, Any]) -> dict[str, Any]:
        """Combine defaults and caller overrides, then fill in a colour."""
        style = {"label": label, **defaults, **styles.get(label, {})}
        if "color" not in style:
            action = action_of_label.get(label)
            style["color"] = ACTION_COLORS[action] if action else next(other_colors)
        return style

    with plt.rc_context(STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(SINGLE_COLUMN, 2.6))

        for label, curve in curves.items():
            envelope = lower_envelope(curve)
            style = style_for(label, {"marker": "o", "markersize": 2})
            ax.plot(envelope["cost"], envelope["brier"], **style)
            rest = curve.drop(index=envelope.index)
            ax.scatter(
                rest["cost"],
                rest["brier"],
                s=6,
                facecolors="none",
                edgecolors=style["color"],
                linewidths=0.6,
                label="_nolegend_",
            )
        for label, point in points.items():
            ax.plot(
                point["cost"],
                point["brier"],
                **style_for(label, {"marker": "o", "linestyle": "none"}),
            )
        for label, brier in references.items():
            ax.axhline(
                brier,
                **style_for(
                    label,
                    {"color": REFERENCE_COLOR, "linestyle": ":", "linewidth": 1.2},
                ),
            )

        # Cost starts at zero, the price of a forecast without any agent run.
        ax.set_xlim(left=0)
        ax.margins(y=0.08)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlabel(COST_LABEL)
        ax.set_ylabel(BRIER_LABEL)
        if legend_loc is None:
            # Below the plot, so the legend never hides a curve. Two columns
            # keep it short at single-column width.
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.22),
                ncols=2,
                frameon=False,
                handlelength=1.8,
            )
        else:
            ax.legend(loc=legend_loc, frameon=False, handlelength=1.8)
    return ax


def save_figure(fig: Figure, name: str, directory: Path = FIGURES_DIR) -> Path:
    """Save ``fig`` as PDF (for LaTeX) and PNG (for a quick look) and close it.

    Args:
        fig: The figure to save.
        name: File name without suffix.
        directory: Target folder, created if needed.

    Returns:
        The path of the PDF.
    """
    directory.mkdir(parents=True, exist_ok=True)
    # Without a creation date the PDF is byte-identical on every run, so git
    # only shows a changed figure when the plot itself changed.
    fig.savefig(
        directory / f"{name}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None},
    )
    fig.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return directory / f"{name}.pdf"
