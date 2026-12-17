"""Compare simple routing strategies on train and validation data.

Run from the repository root with ``python -m scripts.run_baselines``. The
generated CSV is a derived result under ``results/`` and is intentionally
excluded from Git; the script is the reproducible source of that table.

``--cost total_cost`` repeats the comparison with the contamination filter's
cost included (issue #22). The policies stay the same, only the cost column
used for evaluation changes, and the table goes to its own CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mlproject.baselines import (
    RULE_ACTION,
    RULE_D2_ACTION,
    RULE_FEATURE,
    choose_threshold,
    fixed_policy,
    market_rows,
    oracle_policy,
    random_policy,
    rule_held_out_policy,
    threshold_router,
)
from mlproject.config import RANDOM_SEED, RESULTS_DIR
from mlproject.data import ACTIONS, DIRECT_ACTION, load_core, select_split
from mlproject.evaluation import (
    bootstrap_metric_draws,
    chosen_rows,
    summarize_bootstrap,
)

# Resample whole questions so results from different models on the same
# question stay together in each bootstrap replicate.
N_BOOT = 2_000
# Realized cost columns the comparison can be scored with.
COSTS = ("agent_cost", "total_cost")


def output_path(cost: str) -> Path:
    """CSV for one cost column. The agent-cost table keeps its old name."""
    name = "baselines.csv" if cost == "agent_cost" else f"baselines_{cost}.csv"
    return RESULTS_DIR / name


def policy_rows(
    df: pd.DataFrame,
    policy: pd.Series,
    name: str,
    cost: str = "agent_cost",
    actions: tuple[str, ...] = ACTIONS,
) -> pd.DataFrame:
    """Build per-context metrics for the shared bootstrap helper.

    The market reference is calculated separately because it is not one of the
    router's selectable actions. ``cost`` picks the realized cost column that
    becomes the ``cost`` metric. ``actions`` lists the action shares to report.
    """
    rows = market_rows(df) if name == "market" else chosen_rows(df, policy).copy()

    rows["cost"] = rows[cost]
    for action in actions:
        rows[f"share_{action}"] = (rows["action"] == action).astype(float)
    metrics = ["question_id", "brier", "cost"] + [
        f"share_{action}" for action in actions
    ]
    return rows[metrics]


def summarize_split(
    df: pd.DataFrame,
    policies: dict[str, pd.Series],
    reference: str,
    split_seed: int,
    split_label: str | None = None,
    cost: str = "agent_cost",
    actions: tuple[str, ...] = ACTIONS,
) -> pd.DataFrame:
    """Bootstrap a split's strategy metrics and shape them for the output CSV."""
    materialized = {
        name: policy_rows(df, policy, name, cost, actions)
        for name, policy in policies.items()
    }
    metrics = (
        "brier",
        "cost",
        *(f"share_{action}" for action in actions),
    )
    estimates, draws = bootstrap_metric_draws(
        materialized,
        metrics=metrics,
        n_boot=N_BOOT,
        seed=split_seed,
    )
    intervals = summarize_bootstrap(estimates, draws, reference=reference)

    result: list[dict[str, object]] = []
    split = split_label or ("train" if df["split"].eq("train").all() else "validation")
    for name in policies:
        row: dict[str, object] = {"split": split, "strategy": name}
        for metric in metrics:
            stats = intervals.loc[(name, metric)]
            row[metric] = stats["estimate"]
            row[f"{metric}_ci_low"] = stats["ci_low"]
            row[f"{metric}_ci_high"] = stats["ci_high"]
            if metric in ("brier", "cost"):
                row[f"diff_{metric}_to_best_fixed"] = stats["diff"]
                row[f"diff_{metric}_to_best_fixed_ci_low"] = stats["diff_low"]
                row[f"diff_{metric}_to_best_fixed_ci_high"] = stats["diff_high"]
        result.append(row)
    return pd.DataFrame(result)


def main(cost: str = "agent_cost") -> None:
    """Build strategy policies and write the summary CSV for one cost column.

    Thresholds and the oracle are chosen exactly as for ``agent_cost``, so a
    ``total_cost`` run changes only how the same picks are scored.
    """
    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    development = select_split(core, "train", "validation")
    threshold = choose_threshold(train, feature=RULE_FEATURE, routed_action=RULE_ACTION)
    # The D2 rule's final threshold is learned on train and carried to validation.
    d2_threshold = choose_threshold(
        train, feature=RULE_FEATURE, routed_action=RULE_D2_ACTION
    )

    def strategies(df: pd.DataFrame, seed_offset: int) -> dict[str, pd.Series]:
        # Random choices are reproducible, with a separate stream for each
        # split. The oracle is a hindsight upper bound, not a deployable policy.
        return {
            "always_direct": fixed_policy(df, DIRECT_ACTION),
            "always_D2": fixed_policy(df, "routed_D2_T2"),
            "always_D3": fixed_policy(df, "routed_D3_T2"),
            "random": random_policy(df, seed=RANDOM_SEED + seed_offset),
            "simple_rule": threshold_router(
                df, threshold, feature=RULE_FEATURE, routed_action=RULE_ACTION
            ),
            "binary_direct_D2": threshold_router(
                df, d2_threshold, feature=RULE_FEATURE, routed_action=RULE_D2_ACTION
            ),
            "oracle": oracle_policy(df),
            "market": pd.Series("market", index=df.index[:0]),
        }

    train_policies = strategies(train, 0)
    validation_policies = strategies(validation, 1)
    # Cross-validated picks use a threshold learned without each held-out question.
    d2_cv_policy = rule_held_out_policy(
        development, feature=RULE_FEATURE, routed_action=RULE_D2_ACTION
    )
    # Keep fixed references in this bootstrap so the binary rule's CI is
    # comparable to the same best-fixed reference used for train and validation.
    d2_cv_policies = {
        name: fixed_policy(development, action)
        for name, action in (
            ("always_direct", DIRECT_ACTION),
            ("always_D2", "routed_D2_T2"),
            ("always_D3", "routed_D3_T2"),
        )
    }
    d2_cv_policies["simple_rule_cv"] = rule_held_out_policy(development)
    d2_cv_policies["binary_direct_D2_cv"] = d2_cv_policy
    fixed_names = ("always_direct", "always_D2", "always_D3")
    # Choose the reference using training Brier only, then keep that same fixed
    # option when reporting train and validation differences.
    best_fixed = min(
        fixed_names,
        key=lambda name: chosen_rows(train, train_policies[name])["brier"].mean(),
    )
    summaries = pd.concat(
        [
            summarize_split(train, train_policies, best_fixed, RANDOM_SEED, cost=cost),
            summarize_split(
                validation, validation_policies, best_fixed, RANDOM_SEED + 1, cost=cost
            ),
            summarize_split(
                development,
                d2_cv_policies,
                best_fixed,
                RANDOM_SEED + 2,
                split_label="cross_validation_train_validation",
                cost=cost,
            ),
        ],
        ignore_index=True,
    )
    summaries["cost_column"] = cost
    summaries["simple_rule_threshold"] = threshold
    summaries["binary_direct_D2_threshold"] = d2_threshold
    # CV learns a separate threshold per fold, so no single train threshold
    # applies to the cross-validated result row.
    cv_rows = summaries["split"].eq("cross_validation_train_validation")
    summaries.loc[cv_rows, ["simple_rule_threshold", "binary_direct_D2_threshold"]] = (
        pd.NA
    )
    output = output_path(cost)
    output.parent.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(output, index=False)
    print(f"Wrote {output}")
    print(f"Selected simple-rule threshold on train: {threshold:.6g}")
    print(f"Selected direct-versus-D2 threshold on train: {d2_threshold:.6g}")
    print(summaries[["split", "strategy", "brier", "cost"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cost",
        choices=COSTS,
        default="agent_cost",
        help="Realized cost column used to score the policies.",
    )
    main(parser.parse_args().cost)
