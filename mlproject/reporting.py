"""Steps that the method scripts share when they report on validation.

Methods A, C and D (and the cautious version of A) end the same way. They
compare their picks with the simple rule using the question bootstrap, print
the table and draw their curves next to the baselines. The shared parts live
here so that every script reports in the same format.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlproject.baselines import RULE_FEATURE
from mlproject.evaluation import summarize_bootstrap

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
