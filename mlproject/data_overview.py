"""Summary tables that describe the data before any policy is trained.

These feed the data section of the report (``scripts/make_data_figures.py``)
and answer four questions:

* How accurate and how expensive is each action, per model or per date?
* How often was each action the best one in hindsight?
* Where is the market a better forecast than the direct answer?
* Does upgrading pay off more when the direct answer disagrees with the market?
* Do the routed actions move towards the market when the direct answer is far
  from it?

Every function needs realized outcomes, so it only accepts train and
validation rows. All averages are over contexts (one model on one question),
so a question answered by five models counts five times.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from mlproject.baselines import oracle_policy
from mlproject.data import ACTIONS, CONTEXT_KEYS, DIRECT_ACTION, contexts, to_wide

# Default bins for the gap between the direct answer and the market,
# ``direct_market_disagreement`` = |p_direct - p_market|. 0.35 is roughly the
# cut-off the simple routing rule picks (PR #27, issue #8).
DISAGREEMENT_BINS = (0.0, 0.1, 0.2, 0.35, 0.5, 1.0)

# Contexts with a larger disagreement count as far from the market in the
# report's Discussion, where D2 and D3 gain the most (Figure 4b).
FAR_FROM_MARKET = 0.4


def _require_outcomes(df: pd.DataFrame) -> None:
    """Raise if ``df`` contains rows without outcomes, i.e. test rows."""
    if df["brier"].isna().any():
        raise ValueError("Rows without outcomes found. Is this the test split?")


def mean_by_action(df: pd.DataFrame, by: str, value: str = "brier") -> pd.DataFrame:
    """Average one column per group and action.

    Args:
        df: The core table (train and/or validation rows).
        by: Column to group by, for example ``"model"`` or ``"date"``.
        value: Column to average, for example ``"brier"`` or ``"agent_cost"``.

    Returns:
        One row per group (sorted), one column per action (cheapest first).
        For example ``mean_by_action(df, "model").loc["mini", "routed_D3_T2"]``
        is mini's mean Brier when it always routes with D=3.
    """
    _require_outcomes(df)
    table = df.pivot_table(index=by, columns="action", values=value, aggfunc="mean")
    return table.reindex(columns=list(ACTIONS)).sort_index()


def hindsight_best_shares(df: pd.DataFrame, by: str = "model") -> pd.DataFrame:
    """Share of contexts in which each action had the lowest realized Brier.

    Ties go to the cheaper action, as in the rest of the pipeline. This uses
    the outcome, so it describes the data; it is not something a policy could
    know in advance.

    Args:
        df: The core table (train and/or validation rows).
        by: Context-level column to group by, for example ``"model"``.

    Returns:
        One row per group, one column per action (cheapest first). Each row
        sums to 1.
    """
    _require_outcomes(df)
    # The oracle (baselines.py) picks the action with the lowest realized
    # Brier in each context, ties to the cheaper one. Result: one action per
    # context, indexed by (model, question_id).
    best = oracle_policy(df).rename("best_action")
    # ``model`` is part of the context index, other columns like ``source``
    # are ordinary columns. Turning the index into columns handles both.
    groups = contexts(df).reset_index().set_index(CONTEXT_KEYS, drop=False)[by]
    shares = pd.crosstab(groups.reindex(best.index), best, normalize="index")
    return shares.reindex(columns=list(ACTIONS), fill_value=0.0)


def context_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per context with the quantities the overview figures need.

    Args:
        df: The core table (train and/or validation rows).

    Returns:
        A table indexed by ``(model, question_id)`` with the pre-routing
        context columns plus:

        * ``direct_brier``: realized Brier of the direct answer
        * ``market_brier``: Brier the market probability would have scored
        * ``gain_<action>``: direct Brier minus that action's Brier, so a
          positive value means the routed action was more accurate
    """
    _require_outcomes(df)
    table = contexts(df)
    # One row per context, columns (value, action), in the order of ``table``.
    wide = to_wide(df, values=("brier", "brier_improvement_vs_direct"))
    wide = wide.reindex(table.index)
    # y is the same for every action of a context, so take it from any row.
    outcome = df.drop_duplicates(CONTEXT_KEYS).set_index(CONTEXT_KEYS)["y"]

    table["direct_brier"] = wide["brier", DIRECT_ACTION]
    table["market_brier"] = (
        table["external_market_probability"] - outcome.reindex(table.index)
    ) ** 2
    # The data already has the gain: direct Brier minus this action's Brier.
    for action in ACTIONS[1:]:
        table[f"gain_{action}"] = wide["brier_improvement_vs_direct", action]
    return table


def market_vs_direct(df: pd.DataFrame, by: str = "source") -> pd.DataFrame:
    """Compare the market's Brier with the direct answer's Brier per group.

    Args:
        df: The core table (train and/or validation rows).
        by: Context-level column to group by, for example ``"source"``.

    Returns:
        One row per group with ``market_brier``, ``direct_brier`` (both means
        over contexts) and ``n_contexts``.
    """
    table = context_table(df)
    return table.groupby(by).agg(
        market_brier=("market_brier", "mean"),
        direct_brier=("direct_brier", "mean"),
        n_contexts=("direct_brier", "size"),
    )


def gain_by_disagreement(
    df: pd.DataFrame, bins: Sequence[float] = DISAGREEMENT_BINS
) -> pd.DataFrame:
    """Mean gain from each routed action, by how far direct and market disagree.

    The disagreement is known before routing, so this shows whether it is a
    useful signal for when to spend more compute.

    Args:
        df: The core table (train and/or validation rows).
        bins: Bin edges for ``direct_market_disagreement``. The first bin
            includes its lower edge.

    Returns:
        One row per bin with ``n_contexts``, ``direct_brier`` and one
        ``gain_<action>`` column per routed action (mean direct Brier minus
        that action's Brier; positive favours routing).
    """
    table = context_table(df)
    table["disagreement_bin"] = pd.cut(
        table["direct_market_disagreement"], bins=list(bins), include_lowest=True
    )
    gain_columns = [f"gain_{action}" for action in ACTIONS[1:]]
    grouped = table.groupby("disagreement_bin", observed=True)
    result = grouped[["direct_brier", *gain_columns]].mean()
    result.insert(0, "n_contexts", grouped.size())
    return result


def shift_toward_market(
    df: pd.DataFrame, threshold: float = FAR_FROM_MARKET
) -> pd.DataFrame:
    """How far each action's forecast is from the market, near and far from it.

    A routed action moves towards the market when its forecast changes the
    direct forecast in the market's direction. It does not have to end up
    closer than the direct forecast was.

    Args:
        df: The core table (train and/or validation rows).
        threshold: Contexts with ``direct_market_disagreement`` above this are
            "far", the rest "near".

    Returns:
        One row per group (``near``, ``far``) with ``n_contexts``, one
        ``distance_<action>`` column per action (mean |p_action - p_market|)
        and one ``toward_<action>`` column per routed action (share of
        contexts where it moves towards the market).
    """
    _require_outcomes(df)
    table = contexts(df)
    forecasts = to_wide(df, values=("forecast_probability",)).reindex(table.index)
    forecasts = forecasts["forecast_probability"]
    market = table["external_market_probability"]
    direct = forecasts[DIRECT_ACTION]

    columns = {}
    for action in ACTIONS:
        columns[f"distance_{action}"] = (forecasts[action] - market).abs()
    for action in ACTIONS[1:]:
        step = forecasts[action] - direct
        # sign() is 0 for no change, so an unchanged forecast never counts.
        columns[f"toward_{action}"] = (step != 0) & (
            np.sign(step) == np.sign(market - direct)
        )
    values = pd.DataFrame(columns, index=table.index)

    group = np.where(table["direct_market_disagreement"] > threshold, "far", "near")
    result = values.groupby(group).mean().reindex(["near", "far"])
    result.insert(0, "n_contexts", values.groupby(group).size())
    return result
