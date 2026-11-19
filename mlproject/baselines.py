"""Reference policies every learned policy is compared against.

* fixed policies: always take the same action
* random policy: pick an action at random for every context
* threshold router: the binary baseline. Escalate from the direct answer to
  one routed action when a pre-routing signal (by default the direct run's
  uncertainty) exceeds a threshold. Sweeping the threshold traces its own
  cost-quality curve.
* oracle: the action with the best *realized* loss in hindsight. It uses
  outcomes that are unknown at decision time, so it is an unreachable upper
  bound, never a competitor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, DIRECT_ACTION, context_index, contexts
from mlproject.evaluation import select_actions


def fixed_policy(df: pd.DataFrame, action: str) -> pd.Series:
    """Choose the same action for every context in ``df``."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown action {action!r}; choose from {ACTIONS}.")
    return pd.Series(action, index=context_index(df), name="action")


def random_policy(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    probabilities: tuple[float, ...] | None = None,
) -> pd.Series:
    """Choose an action at random for every context.

    Args:
        df: The core table.
        seed: Random seed.
        probabilities: Probability of each action in ``ACTIONS`` order.
            Defaults to uniform.

    Returns:
        A policy indexed by ``(model, question_id)``.
    """
    index = context_index(df)
    rng = np.random.default_rng(seed)
    choice = rng.choice(len(ACTIONS), size=len(index), p=probabilities)
    return pd.Series(np.asarray(ACTIONS)[choice], index=index, name="action")


def threshold_router(
    df: pd.DataFrame,
    threshold: float,
    feature: str = "direct_uncertainty",
    routed_action: str = "routed_D2_T2",
) -> pd.Series:
    """Escalate to ``routed_action`` wherever ``feature`` exceeds ``threshold``.

    Args:
        df: The core table.
        threshold: Escalate when the feature is strictly above this value.
        feature: A pre-routing context column.
        routed_action: The action to escalate to.

    Returns:
        A policy indexed by ``(model, question_id)``.
    """
    signal = contexts(df)[feature]
    actions = np.where(signal > threshold, routed_action, DIRECT_ACTION)
    return pd.Series(actions, index=signal.index, name="action")


def oracle_policy(
    df: pd.DataFrame, lam: float = 0.0, cost: str = "agent_cost"
) -> pd.Series:
    """Choose the action with the lowest realized ``brier + lam * cost``.

    Uses outcomes that are unknown at decision time: a reference only.

    Args:
        df: The core table (train or validation rows).
        lam: Cost penalty in Brier points per USD.
        cost: Realized cost column.

    Returns:
        A policy indexed by ``(model, question_id)``.
    """
    return select_actions(df, lam, brier_col="brier", cost_col=cost)
