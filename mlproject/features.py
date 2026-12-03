"""Build the features a routing strategy may look at before it chooses.

``build_features(df)`` turns the core table into one row per context, that is
one base model answering one question. Every column is something we know
before choosing an action: the direct answer, the market price and what the
direct run cost. No outcome of any action goes in.

Direct answer and market. ``p`` is the direct answer's probability and ``q``
the market price.

* ``p_direct``: ``p`` as given. Unparsable answers have ``p = 0.5``.
* ``direct_uncertainty``: ``1 - |2p - 1|``, so 1 at ``p = 0.5``, 0 at 0 or 1.
* ``external_market_probability``: ``q`` as given.
* ``external_market_uncertainty``: ``1 - |2q - 1|``.
* ``direct_market_disagreement``: ``|p - q|``, how far apart the two are.
* ``direct_minus_market``: ``p - q``. Positive when the AI is above the market.
* ``market_implied_direct_brier``: ``q(1 - q) + (p - q)^2``. This is the
  expected Brier of the direct answer if ``q`` were the true chance. It is a
  guess at how wrong the direct answer is before we know the outcome.
* ``yhat_direct``: the direct run's yes/no answer as 0/1. Unparsable answers
  (``-1`` in the data) become 0, since ``parsable_direct`` marks them. It
  disagrees with ``p > 0.5`` on about 8% of contexts, so we keep both.
* ``parsable_direct``: 1 if the direct answer could be parsed.

Question.

* ``is_augmented``: 1 for a label-flipped copy of a benchmark question.
* ``question_word_count`` and ``question_char_count``: question length.
* ``source_<name>``: one-hot of the platform, one column per entry of
  ``SOURCES`` in ``data.py``.

Direct run effort. Costs and token counts have a long right tail, so they are
on a log scale.

* ``log_direct_agent_cost`` and ``log_direct_filter_cost``:
  ``log(cost + COST_FLOOR_USD)`` with cost in USD. The floor keeps zero
  filter costs finite. ``direct_total_cost`` is left out because it is
  exactly agent plus filter cost.
* ``log_direct_completion_tokens``, ``log_direct_prompt_tokens`` and
  ``log_direct_reasoning_tokens``: ``log(1 + tokens)``.
* ``direct_tool_calls`` and ``direct_llm_calls``: counts as given (0 to 3).

Model.

* ``model_<name>``: one-hot of the base model, one column per entry of
  ``MODELS`` in ``data.py``.

``build_features`` fits nothing. Each row depends only on its own context, so
building the features once for all splits is safe. Anything that learns from
data, such as scaling, belongs in the estimator's scikit-learn ``Pipeline``
(see ``make_regressor`` in ``estimators.py``). Cross-validation then fits it on
the training folds only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from mlproject.data import MODELS, SOURCES, contexts

# Added to every USD cost before taking the log. It is a hundredth of a cent,
# below the smallest non-zero cost in the data (about $0.0004).
COST_FLOOR_USD = 1e-4

# Pre-routing columns, grouped by how they are transformed. The order here is
# the column order of the output.
DIRECT_AND_MARKET_COLUMNS = [
    "p_direct",
    "direct_uncertainty",
    "external_market_probability",
    "external_market_uncertainty",
    "direct_market_disagreement",
]
QUESTION_COLUMNS = ["is_augmented", "question_word_count", "question_char_count"]
LOG_COST_COLUMNS = ["direct_agent_cost", "direct_filter_cost"]
LOG_TOKEN_COLUMNS = [
    "direct_completion_tokens",
    "direct_prompt_tokens",
    "direct_reasoning_tokens",
]
CALL_COUNT_COLUMNS = ["direct_tool_calls", "direct_llm_calls"]


def build_features(
    df: pd.DataFrame,
    models: Sequence[str] = MODELS,
    sources: Sequence[str] = SOURCES,
) -> pd.DataFrame:
    """Build the decision-time features of every context in ``df``.

    The module docstring lists every feature and how it is computed.

    Args:
        df: The core table, or any subset of its rows. Test rows work too,
            since no outcome column is read.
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
    p = ctx["p_direct"]
    q = ctx["external_market_probability"]
    model = pd.Series(ctx.index.get_level_values("model"), index=ctx.index)

    parts = [
        ctx[DIRECT_AND_MARKET_COLUMNS],
        pd.DataFrame(
            {
                "direct_minus_market": p - q,
                "market_implied_direct_brier": q * (1 - q) + (p - q) ** 2,
                "yhat_direct": ctx["yhat_direct"].clip(lower=0),
                "parsable_direct": ctx["parsable_direct"],
            }
        ),
        ctx[QUESTION_COLUMNS],
        _one_hot(ctx["source"], sources, prefix="source"),
        np.log(ctx[LOG_COST_COLUMNS] + COST_FLOOR_USD).add_prefix("log_"),
        np.log1p(ctx[LOG_TOKEN_COLUMNS]).add_prefix("log_"),
        ctx[CALL_COUNT_COLUMNS],
        _one_hot(model, models, prefix="model"),
    ]
    return pd.concat(parts, axis=1).astype(float)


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
