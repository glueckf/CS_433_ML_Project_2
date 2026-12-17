"""Load the multi-budget routing data and keep features apart from outcomes.

The core table has one row per (context, action). A *context* is one base model
facing one forecasting question; for each context all three actions were run.

Every column has one of four roles, taken from ``data/data_dictionary.csv``:

* identifiers: which row this is (model, question, date, split)
* pre-routing context: known before an action is chosen. This includes every
  result of the direct run, which always happens first.
* known action attributes: what the action is (its label and budgets)
* action outcomes: what happened after taking the action

Only the middle two may be used as features to choose an action. Using an
outcome column as a feature is leakage: the policy would look good on paper
and be impossible to deploy. ``model`` is listed as an identifier but is known
before routing, so a policy may use it as a feature too; ``question_id``,
``date`` and ``split`` may not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mlproject.config import CORE_ACTIONS_CSV, OPTIONAL_ACTIONS_CSV

DIRECT_ACTION = "direct_D0_T2"
# Ordered from cheapest to most expensive. Ties between actions are always
# broken towards the cheaper one, so this order matters.
ACTIONS = (DIRECT_ACTION, "routed_D2_T2", "routed_D3_T2")
# The optional table adds a cheaper tool budget (T1) and a bigger delegation
# budget (D5). Also ordered from cheapest to most expensive by mean agent cost.
OPTIONAL_ACTIONS = (
    "direct_D0_T1",
    DIRECT_ACTION,
    "routed_D2_T1",
    "routed_D2_T2",
    "routed_D3_T2",
    "routed_D5_T2",
)
SPLITS = ("train", "validation", "test")
CONTEXT_KEYS = ["model", "question_id"]
# Every base model and question source in the dataset. They are fixed here
# rather than read from the data, so that one-hot columns are the same for
# every split.
MODELS = ("deepseek", "gemini", "mini", "nano", "sonnet")
SOURCES = ("infer", "manifold", "metaculus", "polymarket")

IDENTIFIER_COLUMNS = ["model", "question_id", "date", "split"]
CONTEXT_COLUMNS = [
    "source",
    "is_augmented",
    "question_word_count",
    "question_char_count",
    "external_market_probability",
    "external_market_uncertainty",
    "p_direct",
    "direct_uncertainty",
    "direct_market_disagreement",
    "yhat_direct",
    "parsable_direct",
    "direct_agent_cost",
    "direct_filter_cost",
    "direct_total_cost",
    "direct_completion_tokens",
    "direct_prompt_tokens",
    "direct_reasoning_tokens",
    "direct_tool_calls",
    "direct_llm_calls",
]
ACTION_ATTRIBUTE_COLUMNS = [
    "action",
    "action_type",
    "delegation_budget_D",
    "subagent_tool_budget_T",
]
OUTCOME_COLUMNS = [
    "forecast_probability",
    "parsable",
    "binary_prediction",
    "y",
    "brier",
    "correct",
    "agent_cost",
    "filter_cost",
    "total_cost",
    "completion_tokens",
    "prompt_tokens",
    "reasoning_tokens",
    "delegation_count",
    "tool_calls",
    "llm_calls",
    "incremental_agent_cost_from_direct",
    "incremental_total_cost_from_direct",
    "brier_improvement_vs_direct",
]

# The columns a policy may base its decision on.
# ``model`` is known before routing and is a valid feature despite also being
# part of the context key. Keep the complete model-input list here so policy
# code and leakage checks use the same definition.
FEATURE_COLUMNS = ["model"] + CONTEXT_COLUMNS + ACTION_ATTRIBUTE_COLUMNS

ALL_COLUMNS = (
    IDENTIFIER_COLUMNS + CONTEXT_COLUMNS + ACTION_ATTRIBUTE_COLUMNS + OUTCOME_COLUMNS
)


class DataContractError(ValueError):
    """Raised when the core table violates an assumption the pipeline relies on."""


def load_core(path: Path = CORE_ACTIONS_CSV, validate: bool = True) -> pd.DataFrame:
    """Load the core three-action table in a fixed, reproducible row order.

    Args:
        path: Location of ``multibudget_core_3actions.csv``.
        validate: Check the table with :func:`validate_core` before returning.

    Returns:
        One row per (context, action), sorted by split, model, question and
        action (cheapest action first).
    """
    df = pd.read_csv(path)
    if validate:
        validate_core(df)
    return sort_rows(df)


def load_optional(
    path: Path = OPTIONAL_ACTIONS_CSV, complete_only: bool = True
) -> pd.DataFrame:
    """Load the optional six-action table.

    Some actions were never run for some models (D5 for deepseek and gemini).
    A missing run is unknown, not a failure, so we never fill it in. Instead
    we keep only the models that have every action for every question.

    Args:
        path: Location of ``multibudget_optional_6actions.csv``.
        complete_only: Keep only fully covered models and check them with
            :func:`validate_core`. ``False`` returns every row unchecked, for
            counting the coverage.

    Returns:
        One row per (context, action), sorted like :func:`load_core`.
    """
    df = pd.read_csv(path)
    if complete_only:
        df = fully_covered(df)
        validate_core(df, OPTIONAL_ACTIONS)
    return sort_rows(df, OPTIONAL_ACTIONS)


def fully_covered(
    df: pd.DataFrame, actions: tuple[str, ...] = OPTIONAL_ACTIONS
) -> pd.DataFrame:
    """Keep the models that have every action for every one of their contexts.

    We drop whole models rather than single contexts, because which runs are
    missing may not be random.

    Args:
        df: A long table with ``model``, ``question_id`` and ``action``.
        actions: The actions every context must have.

    Returns:
        The rows of the fully covered models, index reset.
    """
    has_all = df.groupby(CONTEXT_KEYS)["action"].agg(lambda a: set(actions) <= set(a))
    complete = has_all.groupby(level="model").all()
    models = complete[complete].index
    return df[df["model"].isin(models)].reset_index(drop=True)


def sort_rows(df: pd.DataFrame, actions: tuple[str, ...] = ACTIONS) -> pd.DataFrame:
    """Sort rows by split, model, question and action, with a fresh index."""
    split_rank = {split: rank for rank, split in enumerate(SPLITS)}
    action_rank = {action: rank for rank, action in enumerate(actions)}
    order = (
        df.assign(
            _split=df["split"].map(split_rank), _action=df["action"].map(action_rank)
        )
        .sort_values(["_split", "model", "question_id", "_action"], kind="stable")
        .index
    )
    return df.loc[order].reset_index(drop=True)


def validate_core(df: pd.DataFrame, actions: tuple[str, ...] = ACTIONS) -> None:
    """Check every structural assumption the rest of the pipeline relies on.

    All problems are collected and reported together.

    Args:
        df: The core table as loaded from csv.
        actions: The actions every context must have exactly once.

    Raises:
        DataContractError: If any check fails.
    """
    problems: list[str] = []

    if set(df.columns) != set(ALL_COLUMNS):
        missing = sorted(set(ALL_COLUMNS) - set(df.columns))
        extra = sorted(set(df.columns) - set(ALL_COLUMNS))
        raise DataContractError(f"Unexpected columns: missing {missing}, extra {extra}")

    if not set(df["action"]) <= set(actions):
        problems.append(f"unknown actions {sorted(set(df['action']) - set(actions))}")
    if not set(df["split"]) <= set(SPLITS):
        problems.append(f"unknown splits {sorted(set(df['split']) - set(SPLITS))}")

    actions_per_context = df.groupby(CONTEXT_KEYS)["action"].agg(["nunique", "size"])
    incomplete = actions_per_context[
        (actions_per_context["nunique"] != len(actions))
        | (actions_per_context["size"] != len(actions))
    ]
    if len(incomplete):
        problems.append(
            f"{len(incomplete)} contexts do not have each action exactly once"
        )

    splits_per_question = df.groupby("question_id")["split"].nunique()
    if (splits_per_question > 1).any():
        problems.append(
            f"{int((splits_per_question > 1).sum())} questions span several splits"
        )

    per_context = df.groupby(CONTEXT_KEYS)[IDENTIFIER_COLUMNS[2:] + CONTEXT_COLUMNS]
    varying = per_context.nunique(dropna=False).max()
    varying = sorted(varying[varying > 1].index)
    if varying:
        problems.append(f"context columns vary within a context: {varying}")

    required_non_null = list(dict.fromkeys([*IDENTIFIER_COLUMNS, *FEATURE_COLUMNS]))
    if df[required_non_null].isna().any().any():
        problems.append("identifier, context or action columns have missing values")

    is_test = df["split"] == "test"
    if df.loc[is_test, OUTCOME_COLUMNS].notna().any().any():
        problems.append("test rows contain outcome values")
    if df.loc[~is_test, OUTCOME_COLUMNS].isna().any().any():
        problems.append("train or validation rows have missing outcomes")

    dev = df[~is_test]
    if not np.allclose(dev["brier"], (dev["forecast_probability"] - dev["y"]) ** 2):
        problems.append("brier is not (forecast_probability - y)^2")
    direct = dev[dev["action"] == DIRECT_ACTION]
    if not np.allclose(direct["forecast_probability"], direct["p_direct"]):
        problems.append("direct forecast_probability differs from p_direct")
    if not np.allclose(direct["agent_cost"], direct["direct_agent_cost"]):
        problems.append("direct agent_cost differs from direct_agent_cost")

    if problems:
        raise DataContractError("Core table failed validation: " + "; ".join(problems))


def select_split(df: pd.DataFrame, *splits: str) -> pd.DataFrame:
    """Return the rows belonging to the given splits.

    Args:
        df: Any table with a ``split`` column.
        *splits: One or more of ``"train"``, ``"validation"``, ``"test"``.

    Returns:
        The matching rows, index reset.
    """
    unknown = set(splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown splits {sorted(unknown)}; choose from {SPLITS}.")
    return df[df["split"].isin(splits)].reset_index(drop=True)


def contexts(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per context with its identifiers and pre-routing features.

    This is the information available at decision time, before any action is
    chosen, so it is safe to use as model input.

    Args:
        df: The core table (or a subset of its rows).

    Returns:
        A table indexed by ``(model, question_id)``.
    """
    columns = IDENTIFIER_COLUMNS + CONTEXT_COLUMNS
    return df[columns].drop_duplicates(CONTEXT_KEYS).set_index(CONTEXT_KEYS)


def context_index(df: pd.DataFrame) -> pd.MultiIndex:
    """Return the ``(model, question_id)`` index of every context in ``df``."""
    return contexts(df).index


def to_wide(
    df: pd.DataFrame, values: tuple[str, ...] = ("brier", "agent_cost")
) -> pd.DataFrame:
    """Pivot to one row per context with one column per (value, action).

    Args:
        df: The core table.
        values: Columns to spread across actions.

    Returns:
        A table indexed by ``(model, question_id)`` with columns
        ``(value, action)``, actions ordered cheapest first. For example
        ``wide["brier", "routed_D2_T2"]``.
    """
    wide = df.pivot(index=CONTEXT_KEYS, columns="action", values=list(values))
    return wide.reindex(columns=pd.MultiIndex.from_product([values, ACTIONS]))
