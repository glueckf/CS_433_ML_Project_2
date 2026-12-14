"""Build the inputs a method sees before it chooses an option.

Today every method trains on the pre-routing columns from the CSV
(``CONTEXT_COLUMNS`` in ``data.py``, described in ``data_dictionary.csv``).
``build_features(df)`` gives exactly those, one row per model and question, as
numbers. Model and source become 0/1 columns.

``build_features(df, new_features=True)`` adds a few columns we built
ourselves. Running a method both ways shows whether they help.

``build_features(df, market=False)`` leaves out ``MARKET_COLUMNS``, every
column that uses the market price. It shows what a method can do without the
market (#36).

The new columns, with ``p`` the direct answer's probability and ``q`` the
market price:

* ``direct_minus_market``: ``p - q``. The CSV only has the size of the gap
  (``direct_market_disagreement``), not its direction. An AI that is too high
  might go wrong differently from one that is too low.
* ``market_implied_direct_brier``: ``q(1 - q) + (p - q)^2``. If the market
  price were the true chance, this is the Brier score we'd expect from the
  direct answer. A high value suggests a second opinion is worth paying for.
* ``log_direct_agent_cost`` and ``log_direct_filter_cost``:
  ``log(cost + COST_FLOOR_USD)``, with cost in USD. The floor is there because
  some filter costs are 0.
* ``log_direct_completion_tokens``, ``log_direct_prompt_tokens`` and
  ``log_direct_reasoning_tokens``: ``log(1 + tokens)``.

Why the logs: a few runs cost far more than the rest. On a log scale a
doubling counts the same everywhere, so these few runs don't dominate a linear
model like ridge. Tree models are not affected.

Methods A and B score every option separately, so they also need to know
which option a row is about. ``build_option_features(df)`` gives one row per
model, question and option: the columns of ``build_features`` plus
``OPTION_COLUMNS``, a 0/1 column per option and its budgets D and T.

``build_features`` learns nothing from the data. Each row depends only on its
own context, so building the features once, before splitting into folds, is
safe. Anything that does learn from the data, such as scaling, stays in the
model's scikit-learn ``Pipeline``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from mlproject.data import (
    ACTIONS,
    CONTEXT_COLUMNS,
    CONTEXT_KEYS,
    MODELS,
    SOURCES,
    contexts,
)

# Added to every USD cost before taking the log. It is a hundredth of a cent,
# below the smallest non-zero cost in the data (about $0.0004).
COST_FLOOR_USD = 1e-4

# The CSV's pre-routing columns that are already numbers. ``source`` is text
# and becomes one 0/1 column per source instead.
CSV_NUMBER_COLUMNS = [column for column in CONTEXT_COLUMNS if column != "source"]
LOG_COST_COLUMNS = ["direct_agent_cost", "direct_filter_cost"]
LOG_TOKEN_COLUMNS = [
    "direct_completion_tokens",
    "direct_prompt_tokens",
    "direct_reasoning_tokens",
]
NEW_FEATURE_COLUMNS = [
    "direct_minus_market",
    "market_implied_direct_brier",
    *(f"log_{column}" for column in LOG_COST_COLUMNS + LOG_TOKEN_COLUMNS),
]
# Every column that uses the market price, from the CSV or built by us.
MARKET_COLUMNS = [
    "external_market_probability",
    "external_market_uncertainty",
    "direct_market_disagreement",
    "direct_minus_market",
    "market_implied_direct_brier",
]
OPTION_COLUMNS = [
    *(f"action_{action}" for action in ACTIONS),
    "delegation_budget_D",
    "subagent_tool_budget_T",
]


def build_features(
    df: pd.DataFrame,
    *,
    new_features: bool = False,
    market: bool = True,
    models: Sequence[str] = MODELS,
    sources: Sequence[str] = SOURCES,
) -> pd.DataFrame:
    """Build the decision-time inputs of every context in ``df``.

    Args:
        df: The core table, or any subset of its rows. Test rows work too,
            since no outcome column is read.
        new_features: Also add ``NEW_FEATURE_COLUMNS``, described in the
            module docstring.
        market: Keep ``MARKET_COLUMNS``. With ``False`` they are left out.
        models: Base models that get a ``model_<name>`` column.
        sources: Question sources that get a ``source_<name>`` column.

    Returns:
        A float table indexed by ``(model, question_id)``, one row per
        context, with the same columns for any subset of rows.

    Raises:
        ValueError: If ``df`` contains a model or source not listed in
            ``models`` or ``sources``.
    """
    ctx = contexts(df)
    model = pd.Series(ctx.index.get_level_values("model"), index=ctx.index)
    parts = [
        ctx[CSV_NUMBER_COLUMNS],
        _one_hot(ctx["source"], sources, prefix="source"),
        _one_hot(model, models, prefix="model"),
    ]
    if new_features:
        parts.append(_new_features(ctx))
    x = pd.concat(parts, axis=1).astype(float)
    if not market:
        x = x.drop(columns=MARKET_COLUMNS, errors="ignore")
    return x


def build_option_features(
    df: pd.DataFrame,
    *,
    new_features: bool = False,
    market: bool = True,
    models: Sequence[str] = MODELS,
    sources: Sequence[str] = SOURCES,
) -> pd.DataFrame:
    """Build the inputs of every (context, option) row in ``df``.

    Args:
        df: The core table, or any subset of its rows.
        new_features: Also add ``NEW_FEATURE_COLUMNS``.
        market: Keep ``MARKET_COLUMNS``. With ``False`` they are left out.
        models: Base models that get a ``model_<name>`` column.
        sources: Question sources that get a ``source_<name>`` column.

    Returns:
        A float table with one row per row of ``df``, in the same order,
        indexed by ``(model, question_id, action)``. The columns are those of
        :func:`build_features` followed by ``OPTION_COLUMNS``.
    """
    context = build_features(
        df,
        new_features=new_features,
        market=market,
        models=models,
        sources=sources,
    )
    index = pd.MultiIndex.from_frame(df[[*CONTEXT_KEYS, "action"]])
    # Copy each context's row to every option of that context.
    rows = context.reindex(index.droplevel("action")).set_axis(index)
    budgets = df[OPTION_COLUMNS[-2:]].set_axis(index)
    option = _one_hot(df["action"].set_axis(index), ACTIONS, prefix="action")
    return pd.concat([rows, option, budgets], axis=1).astype(float)


def _new_features(ctx: pd.DataFrame) -> pd.DataFrame:
    """Compute ``NEW_FEATURE_COLUMNS`` from the context table."""
    p = ctx["p_direct"]
    q = ctx["external_market_probability"]
    new = pd.concat(
        [
            pd.DataFrame(
                {
                    "direct_minus_market": p - q,
                    "market_implied_direct_brier": q * (1 - q) + (p - q) ** 2,
                }
            ),
            np.log(ctx[LOG_COST_COLUMNS] + COST_FLOOR_USD).add_prefix("log_"),
            np.log1p(ctx[LOG_TOKEN_COLUMNS]).add_prefix("log_"),
        ],
        axis=1,
    )
    return new[NEW_FEATURE_COLUMNS]


def _one_hot(values: pd.Series, categories: Sequence[str], prefix: str) -> pd.DataFrame:
    """Encode ``values`` as one 0/1 column per category, named ``prefix_<c>``.

    The columns come from ``categories``, not from ``values``, so every subset
    of rows gets the same columns.
    """
    unknown = set(values) - set(categories)
    if unknown:
        raise ValueError(
            f"Unknown {prefix} values {sorted(unknown)}; "
            f"expected one of {list(categories)}."
        )
    return pd.DataFrame(
        {f"{prefix}_{category}": values == category for category in categories},
        index=values.index,
    )
