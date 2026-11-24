"""Shared fixtures: a tiny synthetic core table with hand-checkable numbers.

The real dataset is not available in CI, so the pipeline is tested on this toy
table. It has the exact columns of the real one, two models, three development
questions (q1 and q2 train, q3 validation) and one test question (q4).
"""

import numpy as np
import pandas as pd
import pytest

from mlproject.config import CORE_ACTIONS_CSV
from mlproject.data import (
    ACTIONS,
    ALL_COLUMNS,
    DIRECT_ACTION,
    OUTCOME_COLUMNS,
    sort_rows,
)

SPLIT_OF = {"q1": "train", "q2": "train", "q3": "validation", "q4": "test"}
OUTCOME_OF = {"q1": 1.0, "q2": 0.0, "q3": 1.0, "q4": np.nan}
AGENT_COST = dict(zip(ACTIONS, (0.01, 0.04, 0.06), strict=True))

# Forecast probability of (direct, D=2, D=3) for each context.
FORECASTS = {
    ("a", "q1"): (0.6, 0.8, 0.9),  # Brier 0.16, 0.04, 0.01
    ("a", "q2"): (0.4, 0.3, 0.5),  # Brier 0.16, 0.09, 0.25
    ("b", "q1"): (0.5, 0.5, 0.7),  # Brier 0.25, 0.25, 0.09
    ("b", "q2"): (0.2, 0.4, 0.1),  # Brier 0.04, 0.16, 0.01
    ("a", "q3"): (0.7, 0.9, 0.6),  # Brier 0.09, 0.01, 0.16
    ("b", "q3"): (0.3, 0.6, 0.8),  # Brier 0.49, 0.16, 0.04
    ("a", "q4"): (0.5, 0.5, 0.5),
    ("b", "q4"): (0.5, 0.5, 0.5),
}

requires_data = pytest.mark.skipif(
    not CORE_ACTIONS_CSV.exists(), reason="dataset not downloaded (run make data)"
)


def toy_row(model: str, question: str, action_index: int) -> dict:
    """Build one (context, action) row with every column of the real table."""
    action = ACTIONS[action_index]
    p_direct = FORECASTS[model, question][0]
    p = FORECASTS[model, question][action_index]
    y = OUTCOME_OF[question]
    cost = AGENT_COST[action]
    direct_brier = (p_direct - y) ** 2
    row = {
        "model": model,
        "question_id": question,
        "date": f"2026-01-{int(question[1:]):02d}-llm",
        "split": SPLIT_OF[question],
        "source": "polymarket",
        "is_augmented": 0,
        "question_word_count": 10,
        "question_char_count": 50,
        "external_market_probability": 0.5,
        "external_market_uncertainty": 1.0,
        "p_direct": p_direct,
        "direct_uncertainty": 1 - abs(2 * p_direct - 1),
        "direct_market_disagreement": abs(p_direct - 0.5),
        "yhat_direct": int(p_direct > 0.5),
        "parsable_direct": True,
        "direct_agent_cost": AGENT_COST[DIRECT_ACTION],
        "direct_filter_cost": 0.0,
        "direct_total_cost": AGENT_COST[DIRECT_ACTION],
        "direct_completion_tokens": 100,
        "direct_prompt_tokens": 1000,
        "direct_reasoning_tokens": 0,
        "direct_tool_calls": 2,
        "direct_llm_calls": 3,
        "action": action,
        "action_type": "direct" if action == DIRECT_ACTION else "routed",
        "delegation_budget_D": (0, 2, 3)[action_index],
        "subagent_tool_budget_T": 2,
        "forecast_probability": p,
        "parsable": 1.0,
        "binary_prediction": float(p > 0.5),
        "y": y,
        "brier": (p - y) ** 2,
        "correct": float(float(p > 0.5) == y),
        "agent_cost": cost,
        "filter_cost": 0.0,
        "total_cost": cost,
        "completion_tokens": 100.0,
        "prompt_tokens": 1000.0,
        "reasoning_tokens": 0.0,
        "delegation_count": float(action_index),
        "tool_calls": 2.0,
        "llm_calls": 3.0,
        "incremental_agent_cost_from_direct": cost - AGENT_COST[DIRECT_ACTION],
        "incremental_total_cost_from_direct": cost - AGENT_COST[DIRECT_ACTION],
        "brier_improvement_vs_direct": direct_brier - (p - y) ** 2,
    }
    if row["split"] == "test":
        row.update(dict.fromkeys(OUTCOME_COLUMNS, np.nan))
    return row


@pytest.fixture
def toy_core() -> pd.DataFrame:
    """The toy core table, in the same row order load_core() produces."""
    rows = [
        toy_row(model, question, i)
        for (model, question) in FORECASTS
        for i in range(len(ACTIONS))
    ]
    return sort_rows(pd.DataFrame(rows, columns=ALL_COLUMNS))


@pytest.fixture
def toy_train(toy_core: pd.DataFrame) -> pd.DataFrame:
    """Only the training rows of the toy table."""
    return toy_core[toy_core["split"] == "train"].reset_index(drop=True)
