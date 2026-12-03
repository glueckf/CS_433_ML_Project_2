"""The cost-quality plot that every strategy in the report is drawn on.

Each strategy is a point or a curve, with mean agent cost on the x-axis and
mean Brier on the y-axis. Lower left is better: cheaper and more accurate. A
fixed option (always D=2) is a point. A strategy with a knob, like the cost
penalty ``lam`` or the threshold of the simple rule, is a curve. Things that
cost no agent money, like the market forecast, are horizontal lines.

All four methods draw this same plot, so the style lives here once.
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

# Width of one column in the report template (8.5 cm), in inches.
SINGLE_COLUMN = 3.35

# Same colours and labels as the data figures (issue #4), so "blue = direct"
# means the same thing everywhere. Slots of a colour-blind-safe palette.
ACTION_COLORS = dict(zip(ACTIONS, ("#257de0", "#f47230", "#00b894"), strict=True))
ACTION_LABELS = dict(
    zip(ACTIONS, ("always direct", "always D=2", "always D=3"), strict=True)
)
# Curves and points that are not fixed actions take the next palette slots.
OTHER_COLORS = ("#f2a600", "#ee7fac", "#8e6cef", "#2bb3c0", "#a0522d")
# References (market, oracle) are grey: they are not strategies we could run.
REFERENCE_COLOR = "#6b6b6b"

STYLE = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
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


def plot_frontier(
    curves: Mapping[str, pd.DataFrame] | None = None,
    points: Mapping[str, pd.Series] | None = None,
    references: Mapping[str, float] | None = None,
    styles: Mapping[str, dict[str, Any]] | None = None,
    ax: Axes | None = None,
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

    Returns:
        The axes, with labels, axis limits and a legend below the plot. The
        title is left to the caller, since it should state the takeaway.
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
            curve = curve.sort_values("cost")
            ax.plot(
                curve["cost"],
                curve["brier"],
                **style_for(label, {"marker": "o", "markersize": 2}),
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
        ax.set_xlabel(COST_LABEL)
        ax.set_ylabel(BRIER_LABEL)
        # Below the plot, so the legend never hides a curve. Two columns keep
        # it short at single-column width.
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncols=2,
            frameon=False,
            handlelength=1.8,
        )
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
