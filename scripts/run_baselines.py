"""Compare simple routing strategies on train and validation data.

Run from the repository root with ``python -m scripts.run_baselines``. The
generated CSV is a derived result under ``results/`` and is intentionally
excluded from Git; the script is the reproducible source of that table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mlproject.baselines import (
    fixed_policy,
    oracle_policy,
    random_policy,
    threshold_router,
)
from mlproject.config import RANDOM_SEED
from mlproject.data import ACTIONS, DIRECT_ACTION, contexts, load_core, select_split
from mlproject.evaluation import chosen_rows

# Resample whole questions so results from different models on the same
# question stay together in each bootstrap replicate.
N_BOOT = 2_000
# The simple baseline escalates only when the direct forecast is far from the
# market probability. The distance is available before choosing an action.
RULE_FEATURE = "direct_market_disagreement"
RULE_ACTION = "routed_D3_T2"
# Keep output location independent of the shell's current working directory.
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "baselines.csv"


def choose_threshold(train: pd.DataFrame) -> float:
    """Choose the disagreement cutoff with the best train Brier score.

    Ties are resolved by lower mean agent cost. The rule escalates only when
    disagreement is strictly greater than the cutoff.
    """
    signal = contexts(train)[RULE_FEATURE]
    # A cutoff at each observed value covers every distinct policy this strict
    # ``> threshold`` rule can make, plus the all-routed and all-direct cases.
    candidates = np.r_[-np.inf, np.sort(signal.unique()), np.inf]
    ranked: list[tuple[float, float, float]] = []
    for threshold in candidates:
        policy = threshold_router(
            train,
            threshold=float(threshold),
            feature=RULE_FEATURE,
            routed_action=RULE_ACTION,
        )
        rows = chosen_rows(train, policy)
        # Select by forecast quality, then prefer the cheaper rule when scores
        # tie. Validation is deliberately not used to tune this cutoff.
        ranked.append((rows["brier"].mean(), rows["agent_cost"].mean(), threshold))
    return float(min(ranked, key=lambda row: (row[0], row[1], row[2]))[2])


def market_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return market-only forecasts, retaining question IDs for resampling.

    Market is a reference line rather than one of the actions the router can
    choose, so its Brier score is calculated directly and its agent cost is 0.
    """
    rows = df[df["action"] == DIRECT_ACTION].copy()
    rows["brier"] = (rows["external_market_probability"] - rows["y"]) ** 2
    rows["agent_cost"] = 0.0
    rows["action"] = "market"
    return rows


def policy_rows(df: pd.DataFrame, policy: pd.Series, name: str) -> pd.DataFrame:
    """Return the realized row for each context under one named strategy."""
    if name == "market":
        return market_rows(df)
    rows = chosen_rows(df, policy).copy()
    rows["action"] = policy.reindex(
        pd.MultiIndex.from_frame(rows[["model", "question_id"]])
    ).to_numpy()
    return rows


def summarize_split(
    df: pd.DataFrame,
    policies: dict[str, pd.Series],
    reference: str,
    split_seed: int,
) -> pd.DataFrame:
    """Summarize means, 95% question-bootstrap intervals and paired deltas.

    Each question can have several model contexts. The bootstrap draws question
    IDs and reweights all their contexts together, then divides by the number
    of contexts in that draw to recover the overall mean/share.
    """
    names = list(policies)
    materialized = {name: policy_rows(df, policies[name], name) for name in names}
    questions = np.sort(df["question_id"].unique())
    rng = np.random.default_rng(split_seed)
    # Each row of weights says how often each question was sampled in one
    # replicate. Reusing these weights across strategies makes comparisons
    # paired and reduces noise in the difference intervals.
    weights = rng.multinomial(
        len(questions), np.full(len(questions), 1 / len(questions)), size=N_BOOT
    )
    output: list[dict[str, object]] = []

    for name, rows in materialized.items():
        metrics = pd.DataFrame(index=rows.index)
        metrics["brier"] = rows["brier"].to_numpy()
        metrics["cost"] = rows["agent_cost"].to_numpy()
        for action in ACTIONS:
            metrics[f"share_{action}"] = (rows["action"] == action).astype(float)

        # Sum metric values within each question; apply the same question
        # weights to both sums and context counts to form each bootstrap mean.
        per_question = (
            metrics.assign(question_id=rows["question_id"].to_numpy())
            .groupby("question_id", sort=True)
            .sum()
            .reindex(questions, fill_value=0)
        )
        counts = rows.groupby("question_id").size().reindex(questions, fill_value=0)
        draw_denominator = weights @ counts.to_numpy()
        draw_values = weights @ per_question.to_numpy() / draw_denominator[:, None]
        means = metrics.mean()
        result: dict[str, object] = {
            "split": "train" if df["split"].eq("train").all() else "validation",
            "strategy": name,
        }
        for column, metric in enumerate(metrics.columns):
            result[metric] = means[metric]
            result[f"{metric}_ci_low"] = np.quantile(draw_values[:, column], 0.025)
            result[f"{metric}_ci_high"] = np.quantile(draw_values[:, column], 0.975)
        output.append(result)

    summary = pd.DataFrame(output).set_index("strategy", drop=False)
    # Add columns now so every strategy gets an explicit difference and interval
    # against the same fixed-policy reference.
    for metric in ("brier", "cost"):
        for suffix in ("", "_ci_low", "_ci_high"):
            summary[f"diff_{metric}_to_best_fixed{suffix}"] = np.nan
    ref_rows = materialized[reference]
    ref_metrics = pd.DataFrame(
        {"brier": ref_rows["brier"], "cost": ref_rows["agent_cost"]}
    )
    ref_per_question = (
        ref_metrics.assign(question_id=ref_rows["question_id"].to_numpy())
        .groupby("question_id", sort=True)
        .sum()
        .reindex(questions, fill_value=0)
    )
    ref_counts = ref_rows.groupby("question_id").size().reindex(questions, fill_value=0)
    ref_draws = (
        weights
        @ ref_per_question.to_numpy()
        / (weights @ ref_counts.to_numpy())[:, None]
    )
    ref_mean = ref_metrics.mean()

    # Paired question-level deltas answer whether a strategy beats the fixed
    # reference; for Brier, negative values favor the strategy being compared.
    for name, rows in materialized.items():
        metrics = pd.DataFrame({"brier": rows["brier"], "cost": rows["agent_cost"]})
        per_question = (
            metrics.assign(question_id=rows["question_id"].to_numpy())
            .groupby("question_id", sort=True)
            .sum()
            .reindex(questions, fill_value=0)
        )
        counts = rows.groupby("question_id").size().reindex(questions, fill_value=0)
        draws = (
            weights @ per_question.to_numpy() / (weights @ counts.to_numpy())[:, None]
        )
        for column, metric in enumerate(("brier", "cost")):
            delta = draws[:, column] - ref_draws[:, column]
            # ``at`` writes by the strategy/column labels. ``get_loc`` may be
            # typed as returning a slice or mask as well as an integer, which
            # does not satisfy ``iat``'s strictly positional index type.
            summary.at[name, f"diff_{metric}_to_best_fixed"] = (
                metrics[metric].mean() - ref_mean[metric]
            )
            summary.at[name, f"diff_{metric}_to_best_fixed_ci_low"] = np.quantile(
                delta, 0.025
            )
            summary.at[name, f"diff_{metric}_to_best_fixed_ci_high"] = np.quantile(
                delta, 0.975
            )
    return summary.reset_index(drop=True)


def main() -> None:
    """Build strategy policies and write the summary CSV."""
    core = load_core()
    train = select_split(core, "train")
    validation = select_split(core, "validation")
    threshold = choose_threshold(train)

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
            "oracle": oracle_policy(df),
            "market": pd.Series("market", index=df.index[:0]),
        }

    train_policies = strategies(train, 0)
    validation_policies = strategies(validation, 1)
    fixed_names = ("always_direct", "always_D2", "always_D3")
    # Choose the reference using training Brier only, then keep that same fixed
    # option when reporting train and validation differences.
    best_fixed = min(
        fixed_names,
        key=lambda name: chosen_rows(train, train_policies[name])["brier"].mean(),
    )
    summaries = pd.concat(
        [
            summarize_split(train, train_policies, best_fixed, RANDOM_SEED),
            summarize_split(
                validation, validation_policies, best_fixed, RANDOM_SEED + 1
            ),
        ],
        ignore_index=True,
    )
    summaries["simple_rule_threshold"] = threshold
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(OUTPUT, index=False)
    print(f"Wrote {OUTPUT}")
    print(f"Selected simple-rule threshold on train: {threshold:.6g}")
    print(summaries[["split", "strategy", "brier", "cost"]].to_string(index=False))


if __name__ == "__main__":
    main()
