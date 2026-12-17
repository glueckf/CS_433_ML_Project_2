"""Evaluate routing policies on the logged outcomes.

A *policy* assigns one action to every context: a ``pd.Series`` indexed by
``(model, question_id)`` whose values are action labels. Because all three
actions were actually run for every context, evaluating a policy needs no
simulation: we look up what happened under the action it chose.

Policies are compared on two axes, quality (mean Brier score, lower is better)
and cost (mean agent-side USD). A cost penalty ``lam`` turns the two into one
loss, ``brier + lam * cost``; sweeping ``lam`` traces a cost-quality frontier.

Uncertainty is resampled by question, not by row. The up to five models that
answer one question share its difficulty and its outcome, so their rows are not
independent, and treating them as independent would make intervals too narrow.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, CONTEXT_KEYS

# Probabilities are clipped this far from 0 and 1 before taking logs.
LOG_LOSS_EPS = 1e-6


def chosen_rows(df: pd.DataFrame, policy: pd.Series) -> pd.DataFrame:
    """Return, for every context in ``policy``, the row of the action it chose.

    Args:
        df: The core table, containing every context of the policy.
        policy: Chosen action per context, indexed by ``(model, question_id)``.

    Returns:
        One row per context, in the order of ``policy``.

    Raises:
        ValueError: If the policy chooses an action that is not in ``df`` or
            covers a context that is not in ``df``.
    """
    # Check against the actions in ``df``, so the six-action table works too.
    unknown = set(policy.unique()) - set(df["action"])
    if unknown:
        raise ValueError(f"Policy chooses unknown actions {sorted(unknown)}.")

    choice = pd.DataFrame(
        {"action": policy.to_numpy()},
        index=pd.MultiIndex.from_tuples(policy.index, names=CONTEXT_KEYS),
    ).reset_index()
    rows = choice.merge(df, on=[*CONTEXT_KEYS, "action"], how="left", indicator=True)
    if (rows["_merge"] != "both").any():
        missing = int((rows["_merge"] != "both").sum())
        raise ValueError(f"{missing} contexts of the policy are not in the data.")
    return rows.drop(columns="_merge")


def evaluate_policy(
    df: pd.DataFrame, policy: pd.Series, cost: str = "agent_cost"
) -> pd.Series:
    """Compute the quality, cost and action mix of a policy.

    Args:
        df: The core table (train or validation rows; test outcomes are blank).
        policy: Chosen action per context.
        cost: Which realized cost column to average. ``agent_cost`` is the
            primary measure, ``total_cost`` a sensitivity check.

    Returns:
        ``brier``, ``cost``, ``accuracy``, ``log_loss``, ``n_contexts`` and one
        ``share_<action>`` per action.
    """
    rows = chosen_rows(df, policy)
    if rows[["brier", cost]].isna().any().any():
        raise ValueError("Chosen rows have no outcomes. Is this the test split?")

    p = rows["forecast_probability"].clip(LOG_LOSS_EPS, 1 - LOG_LOSS_EPS)
    y = rows["y"]
    metrics = {
        "brier": rows["brier"].mean(),
        "cost": rows[cost].mean(),
        "accuracy": rows["correct"].mean(),
        "log_loss": -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(),
        "n_contexts": len(rows),
    }
    for action in ACTIONS:
        metrics[f"share_{action}"] = (rows["action"] == action).mean()
    return pd.Series(metrics)


def select_actions(
    scores: pd.DataFrame,
    lam: float,
    brier_col: str = "predicted_brier",
    cost_col: str = "predicted_agent_cost",
    actions: tuple[str, ...] = ACTIONS,
) -> pd.Series:
    """Turn per-action predictions into a policy at cost penalty ``lam``.

    For each context, choose the action with the lowest
    ``brier + lam * cost``. Ties go to the cheaper action.

    Args:
        scores: One row per (context, action) with ``model``, ``question_id``,
            ``action`` and the two prediction columns. This is the same shape
            as the submission template.
        lam: Cost penalty in Brier points per USD. ``0`` ignores cost.
        brier_col: Column holding the (predicted) Brier score.
        cost_col: Column holding the (predicted) cost.
        actions: Every action, cheapest first, for breaking ties.

    Returns:
        A policy indexed by ``(model, question_id)``.
    """
    action_rank = {action: rank for rank, action in enumerate(actions)}
    # A fresh index, because .loc below looks rows up by label. Score tables
    # glued together with pd.concat repeat labels, and then .loc would return
    # several rows per context.
    scores = scores.reset_index(drop=True)
    ranked = scores.assign(
        _loss=scores[brier_col] + lam * scores[cost_col],
        _rank=scores["action"].map(action_rank),
    ).sort_values([*CONTEXT_KEYS, "_rank"], kind="stable")
    # idxmin returns the first minimum, which after sorting is the cheapest.
    best = ranked.loc[ranked.groupby(CONTEXT_KEYS, sort=False)["_loss"].idxmin()]
    return pd.Series(
        best["action"].to_numpy(),
        index=pd.MultiIndex.from_frame(best[CONTEXT_KEYS]),
        name="action",
    )


def frontier(
    df: pd.DataFrame,
    scores: pd.DataFrame,
    lambdas: Iterable[float],
    cost: str = "agent_cost",
    brier_col: str = "predicted_brier",
    cost_col: str = "predicted_agent_cost",
) -> pd.DataFrame:
    """Evaluate the policy induced by ``scores`` at every cost penalty.

    Args:
        df: The core table to evaluate on.
        scores: Per-action predictions, see :func:`select_actions`.
        lambdas: Cost penalties to sweep.
        cost: Realized cost column used for evaluation.
        brier_col: Prediction column passed to :func:`select_actions`.
        cost_col: Prediction column passed to :func:`select_actions`.

    Returns:
        One row per ``lam`` with the metrics of :func:`evaluate_policy`.
    """
    rows = []
    for lam in lambdas:
        policy = select_actions(scores, lam, brier_col=brier_col, cost_col=cost_col)
        rows.append(evaluate_policy(df, policy, cost).rename(lam))
    result = pd.DataFrame(rows)
    result.index.name = "lam"
    return result


def best_within_budget(
    curve: pd.DataFrame, budget: float, choose_on: pd.DataFrame | None = None
) -> pd.Series:
    """Pick the point of a curve with the lowest Brier that stays within budget.

    This turns a whole curve into one number for tables. We use the budget of
    always-D2: "how good does the strategy get if it may spend as much as
    always routing with D=2?"

    Picking the best point on the same data you report on is a mild form of
    tuning on it. Pass the training curve as ``choose_on`` to pick the point
    (the ``lam`` or threshold) on train and report its value on ``curve``.

    Args:
        curve: One row per setting with ``brier`` and ``cost``, for example
            the output of :func:`frontier`.
        budget: Highest allowed mean cost, measured on the curve the point is
            chosen on.
        choose_on: Optional curve with the same index on which to choose the
            point. Defaults to ``curve`` itself.

    Returns:
        The chosen row of ``curve``, named after its setting. All values are
        NaN if no point is within budget.
    """
    reference = curve if choose_on is None else choose_on
    affordable = reference[reference["cost"] <= budget]
    if affordable.empty:
        return pd.Series(np.nan, index=curve.columns)
    return curve.loc[affordable["brier"].idxmin()]


def bootstrap_draws(
    df: pd.DataFrame,
    policies: dict[str, pd.Series],
    cost: str = "agent_cost",
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap Brier and cost means for action policies.

    This action-policy convenience wrapper selects each policy's rows with
    :func:`chosen_rows`, then delegates the shared question resampling to
    :func:`bootstrap_metric_draws`. Every policy uses the same question draws.

    Args:
        df: The core table to evaluate on.
        policies: Policies to compare, by name. They must cover the same
            contexts.
        cost: Realized cost column.
        n_boot: Number of bootstrap resamples.
        seed: Random seed.

    Returns:
        ``(estimates, draws)``. ``estimates`` has one row per policy and
        columns ``brier`` and ``cost`` on the full data. ``draws`` has one row
        per resample and columns ``(policy, metric)``.
    """
    rows_by_policy = {}
    for name, policy in policies.items():
        rows = chosen_rows(df, policy).copy()
        rows["cost"] = rows[cost]
        rows_by_policy[name] = rows
    return bootstrap_metric_draws(
        rows_by_policy,
        metrics=("brier", "cost"),
        n_boot=n_boot,
        seed=seed,
    )


def bootstrap_metric_draws(
    rows_by_policy: dict[str, pd.DataFrame],
    metrics: tuple[str, ...],
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap arbitrary per-context metrics by question for each strategy.

    This supports metrics beyond the standard policy evaluator, such as action
    shares and reference forecasts that are not selectable actions (for
    example, the external market probability). Every input frame must contain
    one row per evaluated context, a ``question_id`` column, and non-null values
    for all requested metrics.

    All strategies use the same question resamples, making comparisons paired.

    Args:
        rows_by_policy: Per-context result rows keyed by strategy name.
        metrics: Numeric columns to estimate and bootstrap.
        n_boot: Number of bootstrap resamples.
        seed: Random seed used to generate the shared question weights.

    Returns:
        ``(estimates, draws)``. ``estimates`` has one row per strategy and one
        column per metric. ``draws`` has one row per resample and columns
        ``(strategy, metric)``.

    Raises:
        ValueError: If inputs are empty, metrics are missing, or strategies do
            not cover the same question IDs.
    """
    if not rows_by_policy:
        raise ValueError("At least one strategy is required for bootstrapping.")
    if not metrics or len(set(metrics)) != len(metrics):
        raise ValueError("Provide one or more unique metric column names.")

    first_rows = next(iter(rows_by_policy.values()))
    if "question_id" not in first_rows or first_rows.empty:
        raise ValueError("Each strategy needs non-empty rows with question_id.")
    questions = np.unique(first_rows["question_id"])
    rng = np.random.default_rng(seed)
    # weights[b, q] = how often question q is drawn in resample b.
    weights = rng.multinomial(
        len(questions), np.full(len(questions), 1 / len(questions)), size=n_boot
    )

    estimates, draws = {}, {}
    for name, rows in rows_by_policy.items():
        missing = {"question_id", *metrics} - set(rows.columns)
        if missing:
            raise ValueError(f"Strategy {name!r} is missing columns {sorted(missing)}.")
        if rows[list(metrics)].isna().any().any():
            raise ValueError(f"Strategy {name!r} has missing bootstrap metrics.")
        per_question = rows.groupby("question_id")[list(metrics)].agg(["sum", "size"])
        if set(per_question.index) != set(questions):
            raise ValueError(f"Strategy {name!r} covers different questions.")
        per_question = per_question.reindex(questions)
        if per_question.isna().any().any():
            raise ValueError(f"Strategy {name!r} has incomplete question metrics.")
        count = per_question[metrics[0], "size"].to_numpy()
        for metric in metrics:
            total = per_question[metric, "sum"].to_numpy()
            draws[name, metric] = weights @ total / (weights @ count)
            estimates.setdefault(name, {})[metric] = total.sum() / count.sum()

    return pd.DataFrame(estimates).T, pd.DataFrame(draws)


def bootstrap_group_means(
    rows: pd.DataFrame,
    by: str,
    metrics: list[str],
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Mean of each metric per group, with a range from the question bootstrap.

    Like :func:`bootstrap_metric_draws`, but for splitting one set of rows into
    groups (for example bins of a feature) instead of comparing strategies on
    the same rows. Questions are resampled once for all groups. A resample
    that happens to draw no question of a group is left out for that group.

    Args:
        rows: One row per context with ``question_id``, the column ``by`` and
            the metric columns.
        by: Column whose values define the groups.
        metrics: Numeric columns to average.
        n_boot: Number of bootstrap resamples.
        level: Confidence level of the ranges.
        seed: Random seed.

    Returns:
        One row per group, in the order of ``by`` (category order for a
        categorical column). Columns are ``n``, then ``<metric>``,
        ``<metric>_low`` and ``<metric>_high`` for every metric.
    """
    questions, question_pos = np.unique(rows["question_id"], return_inverse=True)
    rng = np.random.default_rng(seed)
    # weights[b, q] = how often question q is drawn in resample b.
    weights = rng.multinomial(
        len(questions), np.full(len(questions), 1 / len(questions)), size=n_boot
    )
    alpha = (1 - level) / 2
    result = {}
    for group, positions in rows.groupby(by, observed=True).indices.items():
        part = rows.iloc[positions]
        pos = question_pos[positions]
        count = np.bincount(pos, minlength=len(questions))
        drawn = weights @ count
        entry = {"n": len(part)}
        for metric in metrics:
            total = np.bincount(pos, part[metric], minlength=len(questions))
            with np.errstate(invalid="ignore"):
                draws = (weights @ total) / drawn
            draws = draws[drawn > 0]
            entry[metric] = part[metric].mean()
            entry[f"{metric}_low"] = np.quantile(draws, alpha)
            entry[f"{metric}_high"] = np.quantile(draws, 1 - alpha)
        result[group] = entry
    table = pd.DataFrame.from_dict(result, orient="index")
    if isinstance(rows[by].dtype, pd.CategoricalDtype):
        order = [c for c in rows[by].cat.categories if c in result]
    else:
        order = sorted(result)
    table = table.reindex(order)
    table.index.name = by
    return table


def summarize_bootstrap(
    estimates: pd.DataFrame,
    draws: pd.DataFrame,
    reference: str | None = None,
    level: float = 0.95,
) -> pd.DataFrame:
    """Turn bootstrap draws into percentile confidence intervals.

    Args:
        estimates: Point estimates from :func:`bootstrap_draws` or
            :func:`bootstrap_metric_draws`.
        draws: Bootstrap draws from :func:`bootstrap_draws` or
            :func:`bootstrap_metric_draws`.
        reference: Optional policy name. If given, also report each policy's
            difference to it (policy minus reference) with its interval.
        level: Confidence level of the intervals.

    Returns:
        One row per ``(policy, metric)`` with ``estimate``, ``ci_low`` and
        ``ci_high``, plus ``diff``, ``diff_low`` and ``diff_high`` if a
        reference is given.
    """
    alpha = (1 - level) / 2
    rows = []
    for (name, metric), values in draws.items():
        row = {
            "policy": name,
            "metric": metric,
            "estimate": estimates.loc[name, metric],
            "ci_low": np.quantile(values, alpha),
            "ci_high": np.quantile(values, 1 - alpha),
        }
        if reference is not None:
            diff = values - draws[reference, metric]
            row["diff"] = estimates.loc[name, metric] - estimates.loc[reference, metric]
            row["diff_low"] = np.quantile(diff, alpha)
            row["diff_high"] = np.quantile(diff, 1 - alpha)
        rows.append(row)
    return pd.DataFrame(rows).set_index(["policy", "metric"])
