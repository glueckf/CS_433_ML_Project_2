"""Reference policies every learned policy is compared against.

* fixed policies: always take the same action
* random policy: pick an action at random for every context
* threshold router: the binary baseline. Escalate from the direct answer to
  one routed action when a pre-routing signal (by default the gap between
  the direct answer and the market) exceeds a threshold. Sweeping the
  threshold traces its own cost-quality curve.
* oracle: the action with the best *realized* loss in hindsight. It uses
  outcomes that are unknown at decision time, so it is an unreachable upper
  bound, never a competitor.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from mlproject.config import RANDOM_SEED
from mlproject.data import (
    ACTIONS,
    CONTEXT_KEYS,
    DIRECT_ACTION,
    context_index,
    contexts,
)
from mlproject.evaluation import chosen_rows, evaluate_policy, select_actions
from mlproject.validation import question_folds

# The simple rule: escalate to D=3 when the direct answer is far from the
# market. Every threshold function below uses these as its defaults, so the
# threshold is always tuned and applied on the same signal.
RULE_FEATURE = "direct_market_disagreement"
RULE_ACTION = "routed_D3_T2"
# The proposal's binary comparison baseline: direct versus the D=2 route.
RULE_D2_ACTION = "routed_D2_T2"


def fixed_policy(
    df: pd.DataFrame, action: str, actions: tuple[str, ...] = ACTIONS
) -> pd.Series:
    """Choose the same action for every context in ``df``."""
    if action not in actions:
        raise ValueError(f"Unknown action {action!r}; choose from {actions}.")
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
    feature: str = RULE_FEATURE,
    routed_action: str = RULE_ACTION,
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


def choose_threshold(
    train: pd.DataFrame,
    feature: str = RULE_FEATURE,
    routed_action: str = RULE_ACTION,
) -> float:
    """Choose the threshold with the lowest train Brier score.

    Candidate thresholds reproduce every distinct policy the strict
    ``feature > threshold`` rule can make, including all-routed and all-direct.
    Ties favor lower mean agent cost. This function should receive training
    data only; apply its returned threshold unchanged to validation data.

    Args:
        train: Training rows with observed outcomes.
        feature: Pre-routing context signal used by :func:`threshold_router`.
        routed_action: Action selected when the signal exceeds the threshold.

    Returns:
        The selected numeric cutoff. It may be negative or positive infinity
        when an always-routed or always-direct policy is best.
    """
    signal = contexts(train)[feature]
    candidates = np.r_[-np.inf, np.sort(signal.unique()), np.inf]
    ranked: list[tuple[float, float, float]] = []
    for threshold in candidates:
        policy = threshold_router(
            train,
            threshold=float(threshold),
            feature=feature,
            routed_action=routed_action,
        )
        rows = chosen_rows(train, policy)
        ranked.append((rows["brier"].mean(), rows["agent_cost"].mean(), threshold))
    return float(min(ranked, key=lambda row: (row[0], row[1], row[2]))[2])


def short_threshold(
    df: pd.DataFrame, threshold: float, feature: str = RULE_FEATURE
) -> float:
    """A short decimal that makes the same picks on ``df`` as ``threshold``.

    `choose_threshold()` returns one of the data values, and its last digits
    can differ between machines (0.37650000000000006 on one, 0.3765 on
    another). Plain rounding can move the context that sits exactly on the
    threshold to the other side. So we round the middle of the gap between
    the threshold and the next larger value of ``feature``. Every number in
    that gap gives the same picks on ``df``, and the middle stays clear of
    last-digit differences.

    Args:
        df: The rows the threshold was chosen on.
        threshold: A threshold from `choose_threshold()`.
        feature: The rule's pre-routing signal.

    Returns:
        The middle of that gap, rounded to the fewest decimals that stay
        inside it. Infinite thresholds, and thresholds at or above every
        value, come back as is.
    """
    signal = contexts(df)[feature]
    above = signal[signal > threshold]
    if not np.isfinite(threshold) or above.empty:
        return float(threshold)
    upper = float(above.min())
    middle = (threshold + upper) / 2
    for decimals in range(1, 16):
        candidate = round(middle, decimals)
        if threshold <= candidate < upper:
            return candidate
    return float(threshold)


def rule_held_out_policy(
    development: pd.DataFrame,
    feature: str = RULE_FEATURE,
    routed_action: str = RULE_ACTION,
) -> pd.Series:
    """The simple rule's pick for every context, from the fold that left it out.

    Args:
        development: Rows with outcomes used for grouped cross-validation.
        feature: Pre-routing signal used by the threshold rule.
        routed_action: Action selected when the signal exceeds the threshold.

    Returns:
        The chosen action per context, with the threshold chosen on the
        other four folds each time.
    """
    policies = []
    for train_positions, check_positions in question_folds(development):
        fold_train = development.iloc[train_positions]
        fold_check = development.iloc[check_positions]
        threshold = choose_threshold(fold_train, feature, routed_action)
        policies.append(threshold_router(fold_check, threshold, feature, routed_action))
    return pd.concat(policies)


def rule_held_out(
    development: pd.DataFrame,
    feature: str = RULE_FEATURE,
    routed_action: str = RULE_ACTION,
) -> pd.Series:
    """Pooled held-out Brier and cost of the rule, see `rule_held_out_policy()`."""
    policy = rule_held_out_policy(development, feature, routed_action)
    return evaluate_policy(development, policy)


def rule_scores(
    fit_on: pd.DataFrame,
    df: pd.DataFrame,
    threshold: float,
    feature: str = RULE_FEATURE,
) -> pd.DataFrame:
    """Predicted Brier and cost of every option, as the simple rule sees them.

    The rule itself only picks an option. This gives each option of ``df`` a
    predicted Brier and cost too, so the rule fills the same score table as
    the learned methods (and the submission template).

    The predicted Brier is the option's mean Brier in ``fit_on``, among the
    contexts on the same side of the threshold. Because the threshold was
    chosen on ``fit_on`` by lowest Brier, the rule's routed option has the
    lower mean above it and the direct answer below it. So unless the third
    option beats both, picking the lowest predicted Brier gives the rule's own
    picks. The direct answer's cost is known before routing
    (``direct_agent_cost``). A routed option's predicted cost is its mean cost
    for the same LLM in ``fit_on``.

    Args:
        fit_on: Rows with outcomes the threshold was chosen on.
        df: Rows to score, for example the test split.
        threshold: The rule's threshold, from :func:`choose_threshold`.
        feature: The rule's pre-routing signal.

    Returns:
        One row per row of ``df``, in the same order, with the context keys,
        ``action``, ``predicted_brier`` and ``predicted_agent_cost``.
    """
    above = fit_on[feature] > threshold
    brier = fit_on.groupby([above.rename("above"), "action"])["brier"].mean()
    # With an infinite threshold one side is empty. Fall back to the mean over
    # all rows, so every option still gets a number.
    pooled = fit_on.groupby("action")["brier"].mean()
    routed_cost = fit_on.groupby(["model", "action"])["agent_cost"].mean()

    scored = df[[*CONTEXT_KEYS, "action", feature, "direct_agent_cost"]].copy()
    keys = zip(scored[feature] > threshold, scored["action"], strict=True)
    scored["predicted_brier"] = [
        brier.get((side, action), pooled[action]) for side, action in keys
    ]
    is_direct = scored["action"] == DIRECT_ACTION
    model_action = pd.MultiIndex.from_frame(scored[["model", "action"]])
    scored["predicted_agent_cost"] = np.where(
        is_direct,
        scored["direct_agent_cost"],
        routed_cost.reindex(model_action).to_numpy(),
    )
    return scored[
        [*CONTEXT_KEYS, "action", "predicted_brier", "predicted_agent_cost"]
    ].reset_index(drop=True)


def market_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return one market-reference forecast row per context.

    The market forecast is not one of the router's selectable actions. Its
    Brier score is calculated directly from the market probability and outcome,
    and all its cost columns are zero because no agent or filter runs. This is
    an evaluation baseline only.

    Args:
        df: A train or validation subset with observed outcomes.

    Returns:
        One row per context, labeled ``market`` and retaining question IDs for
        evaluation and question-level bootstrap resampling.
    """
    rows = df[df["action"] == DIRECT_ACTION].copy()
    rows["brier"] = (rows["external_market_probability"] - rows["y"]) ** 2
    rows[["agent_cost", "filter_cost", "total_cost"]] = 0.0
    rows["action"] = "market"
    return rows


def threshold_frontier(
    df: pd.DataFrame,
    thresholds: Iterable[float],
    feature: str = RULE_FEATURE,
    routed_action: str = RULE_ACTION,
    cost: str = "agent_cost",
) -> pd.DataFrame:
    """Evaluate the threshold router at every threshold.

    This is the threshold router's counterpart to
    :func:`mlproject.evaluation.frontier`: the threshold plays the role of the
    cost penalty. ``inf`` gives always-direct, ``-inf`` always-routed.

    Args:
        df: The core table (train or validation rows).
        thresholds: Thresholds to sweep.
        feature: A pre-routing context column, see :func:`threshold_router`.
        routed_action: The action to escalate to.
        cost: Realized cost column used for evaluation.

    Returns:
        One row per threshold with the metrics of
        :func:`mlproject.evaluation.evaluate_policy`.
    """
    rows = [
        evaluate_policy(
            df, threshold_router(df, t, feature, routed_action), cost
        ).rename(t)
        for t in thresholds
    ]
    result = pd.DataFrame(rows)
    result.index.name = "threshold"
    return result


def oracle_policy(
    df: pd.DataFrame,
    lam: float = 0.0,
    cost: str = "agent_cost",
    actions: tuple[str, ...] = ACTIONS,
) -> pd.Series:
    """Choose the action with the lowest realized ``brier + lam * cost``.

    Uses outcomes that are unknown at decision time: a reference only.

    Args:
        df: The core table (train or validation rows).
        lam: Cost penalty in Brier points per USD.
        cost: Realized cost column.
        actions: Every action, cheapest first, for breaking ties.

    Returns:
        A policy indexed by ``(model, question_id)``.
    """
    return select_actions(df, lam, brier_col="brier", cost_col=cost, actions=actions)
