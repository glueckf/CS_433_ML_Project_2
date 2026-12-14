import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from mlproject.data import DIRECT_ACTION  # noqa: E402
from mlproject.plotting import (  # noqa: E402
    ACTION_COLORS,
    ACTION_LABELS,
    BRIER_LABEL,
    COST_LABEL,
    lower_envelope,
    plot_frontier,
    save_figure,
)


def test_plot_frontier_draws_every_item_once(tmp_path) -> None:
    curve = pd.DataFrame({"brier": [0.2, 0.1], "cost": [0.03, 0.01]})
    point = pd.Series({"brier": 0.2, "cost": 0.01})
    ax = plot_frontier(
        curves={"rule": curve},
        points={ACTION_LABELS[DIRECT_ACTION]: point},
        references={"market": 0.12},
    )
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["rule", ACTION_LABELS[DIRECT_ACTION], "market"]
    assert ax.get_xlabel() == COST_LABEL
    assert ax.get_ylabel() == BRIER_LABEL
    assert ax.get_xlim()[0] == 0
    # Fixed actions keep their colour from the data figures.
    assert ax.lines[1].get_color() == ACTION_COLORS[DIRECT_ACTION]
    # The line only connects points no cheaper point beats. The dearer and
    # worse point is still drawn, as a marker without a line.
    assert list(ax.lines[0].get_xdata()) == [0.01]
    assert len(ax.collections[0].get_offsets()) == 1

    path = save_figure(ax.figure, "frontier", directory=tmp_path)
    assert path.exists()
    assert path.with_suffix(".png").exists()
    plt.close("all")


def test_lower_envelope_keeps_points_no_cheaper_point_beats() -> None:
    curve = pd.DataFrame(
        {"cost": [0.03, 0.01, 0.02, 0.04], "brier": [0.15, 0.20, 0.18, 0.16]}
    )
    envelope = lower_envelope(curve)
    assert list(envelope["cost"]) == [0.01, 0.02, 0.03]
    assert list(envelope["brier"]) == [0.20, 0.18, 0.15]
