"""Repeat the baseline comparison on the optional six-action table (issue #24).

Run from the repository root with ``python -m scripts.run_six_actions``.

The six-action table adds a smaller tool budget (T1) and a bigger delegation
budget (D5). D5 was never run for many deepseek and gemini questions. A missing
run is unknown, not a failure, so we only compare on the models that have
every action for every question (mini, nano and sonnet). The script writes
two CSVs to ``results/``:

* ``six_action_coverage.csv``: how many contexts have each action, per model,
  over all splits and over train plus validation.
* ``six_actions.csv``: each fixed action, the simple rule escalating to D3 or
  to D5, and the oracle, on train, validation (threshold chosen on train) and
  question-grouped cross-validation over train plus validation. Every row has
  its difference to the best fixed action and to the D3 rule, with paired
  question-bootstrap intervals.
"""

from __future__ import annotations

import pandas as pd

from mlproject.baselines import (
    RULE_FEATURE,
    choose_threshold,
    fixed_policy,
    oracle_policy,
    rule_held_out_policy,
    threshold_router,
)
from mlproject.config import OPTIONAL_ACTIONS_CSV, RANDOM_SEED, RESULTS_DIR
from mlproject.data import OPTIONAL_ACTIONS, load_optional, select_split
from mlproject.evaluation import chosen_rows
from scripts.run_baselines import summarize_split

COVERAGE_CSV = RESULTS_DIR / "six_action_coverage.csv"
RESULTS_CSV = RESULTS_DIR / "six_actions.csv"
CV_LABEL = "cross_validation_train_validation"
# The simple rule escalates from the direct answer to one of these.
RULE_TARGETS = {"simple_rule_D3": "routed_D3_T2", "simple_rule_D5": "routed_D5_T2"}


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Count the contexts per model and action, over all rows and over dev rows.

    Args:
        df: The full optional table, gaps included.

    Returns:
        One row per (rows, model) with the number of questions the model
        answered and one column per action.
    """
    tables = []
    for label, rows in (("all", df), ("train_validation", df[df["split"] != "test"])):
        counts = (
            rows.groupby(["model", "action"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=list(OPTIONAL_ACTIONS), fill_value=0)
        )
        counts.insert(0, "questions", rows.groupby("model")["question_id"].nunique())
        tables.append(counts.reset_index().assign(rows=label))
    table = pd.concat(tables, ignore_index=True)
    return table[["rows", *table.columns.drop("rows")]]


def fixed_policies(df: pd.DataFrame) -> dict[str, pd.Series]:
    """One always-the-same policy per action, named like ``always_routed_D5_T2``."""
    return {
        f"always_{action}": fixed_policy(df, action, OPTIONAL_ACTIONS)
        for action in OPTIONAL_ACTIONS
    }


def main() -> None:
    """Write the coverage table and the six-action comparison."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    counts = coverage(load_optional(OPTIONAL_ACTIONS_CSV, complete_only=False))
    counts.to_csv(COVERAGE_CSV, index=False)
    print(f"Wrote {COVERAGE_CSV}")
    print(counts.to_string(index=False))

    optional = load_optional()
    train = select_split(optional, "train")
    validation = select_split(optional, "validation")
    development = select_split(optional, "train", "validation")
    thresholds = {
        name: choose_threshold(train, RULE_FEATURE, action)
        for name, action in RULE_TARGETS.items()
    }

    def strategies(df: pd.DataFrame) -> dict[str, pd.Series]:
        # The thresholds come from train. The oracle uses hindsight, so it
        # is a reference only.
        policies = fixed_policies(df)
        for name, action in RULE_TARGETS.items():
            policies[name] = threshold_router(
                df, thresholds[name], RULE_FEATURE, action
            )
        policies["oracle"] = oracle_policy(df, actions=OPTIONAL_ACTIONS)
        return policies

    # In cross-validation each fold chooses its own threshold without the
    # held-out questions.
    cv_policies = fixed_policies(development)
    for name, action in RULE_TARGETS.items():
        cv_policies[f"{name}_cv"] = rule_held_out_policy(
            development, RULE_FEATURE, action
        )
    cv_policies["oracle"] = oracle_policy(development, actions=OPTIONAL_ACTIONS)

    # The reference is the fixed action with the lowest train Brier.
    train_fixed = fixed_policies(train)
    best_fixed = min(
        train_fixed,
        key=lambda name: chosen_rows(train, train_fixed[name])["brier"].mean(),
    )
    runs = (
        (train, strategies(train), "train", "simple_rule_D3"),
        (validation, strategies(validation), "validation", "simple_rule_D3"),
        (development, cv_policies, CV_LABEL, "simple_rule_D3_cv"),
    )
    tables = []
    for offset, (df, policies, label, rule_d3) in enumerate(runs):
        # The same seed gives the same question draws, so the differences to
        # the best fixed action and to the D3 rule are paired in one sample.
        to_best, to_rule = (
            summarize_split(
                df,
                policies,
                reference,
                RANDOM_SEED + offset,
                split_label=label,
                actions=OPTIONAL_ACTIONS,
            )
            for reference in (best_fixed, rule_d3)
        )
        to_rule = to_rule.filter(like="_to_best_fixed")
        to_rule.columns = to_rule.columns.str.replace("best_fixed", "rule_D3")
        tables.append(pd.concat([to_best, to_rule], axis=1))
    summaries = pd.concat(tables, ignore_index=True)
    summaries["best_fixed"] = best_fixed
    for name in RULE_TARGETS:
        summaries[f"{name}_threshold"] = thresholds[name]
    # Cross-validation learns a threshold per fold, so no single one applies.
    cv_rows = summaries["split"].eq(CV_LABEL)
    summaries.loc[cv_rows, [f"{name}_threshold" for name in RULE_TARGETS]] = pd.NA
    summaries.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {RESULTS_CSV}")
    print(f"Thresholds chosen on train: {thresholds}, best fixed: {best_fixed}")
    columns = ["split", "strategy", "brier", "cost", "diff_brier_to_rule_D3"]
    columns += ["diff_brier_to_rule_D3_ci_low", "diff_brier_to_rule_D3_ci_high"]
    print(summaries[columns].to_string(index=False))


if __name__ == "__main__":
    main()
