import numpy as np
import pandas as pd
import pytest

from mlproject.baselines import fixed_policy, market_rows, oracle_policy
from mlproject.data import ACTIONS, DIRECT_ACTION
from mlproject.evaluation import (
    best_within_budget,
    bootstrap_draws,
    bootstrap_group_means,
    bootstrap_metric_draws,
    chosen_rows,
    evaluate_policy,
    frontier,
    select_actions,
    summarize_bootstrap,
)


def test_fixed_direct_policy_on_train(toy_train: pd.DataFrame) -> None:
    metrics = evaluate_policy(toy_train, fixed_policy(toy_train, DIRECT_ACTION))
    assert metrics["brier"] == pytest.approx((0.16 + 0.16 + 0.25 + 0.04) / 4)
    assert metrics["cost"] == pytest.approx(0.01)
    assert metrics["n_contexts"] == 4
    assert metrics[f"share_{DIRECT_ACTION}"] == 1.0


def test_evaluation_refuses_test_split(toy_core: pd.DataFrame) -> None:
    test = toy_core[toy_core["split"] == "test"]
    with pytest.raises(ValueError, match="test split"):
        evaluate_policy(test, fixed_policy(test, DIRECT_ACTION))


def test_policy_with_unknown_context_is_rejected(toy_train: pd.DataFrame) -> None:
    policy = fixed_policy(toy_train, DIRECT_ACTION)
    policy.index = policy.index.set_levels(["x", "y"], level="model")
    with pytest.raises(ValueError, match="not in the data"):
        evaluate_policy(toy_train, policy)


def test_select_actions_breaks_ties_towards_cheaper_action() -> None:
    scores = pd.DataFrame(
        {
            "model": "a",
            "question_id": "q1",
            "action": list(reversed(ACTIONS)),
            "predicted_brier": 0.2,
            "predicted_agent_cost": 0.0,
        }
    )
    assert select_actions(scores, lam=0.0).item() == DIRECT_ACTION


def test_select_actions_ignores_a_repeated_index(toy_train: pd.DataFrame) -> None:
    """Before, every repeated index label added extra rows to the policy."""
    halves = [toy_train.iloc[:6], toy_train.iloc[6:]]
    glued = pd.concat([half.reset_index(drop=True) for half in halves])
    assert not glued.index.is_unique
    policy = select_actions(glued, lam=0.0, brier_col="brier", cost_col="agent_cost")
    expected = oracle_policy(toy_train, lam=0.0)
    pd.testing.assert_series_equal(policy, expected)


def test_large_penalty_always_chooses_cheapest(toy_train: pd.DataFrame) -> None:
    policy = oracle_policy(toy_train, lam=1e6)
    assert (policy == DIRECT_ACTION).all()


def test_cost_never_increases_with_penalty(toy_core: pd.DataFrame) -> None:
    dev = toy_core[toy_core["split"] != "test"]
    lambdas = np.logspace(-2, 3, 20)
    curve = frontier(dev, dev, lambdas, brier_col="brier", cost_col="agent_cost")
    assert curve["cost"].is_monotonic_decreasing


def test_bootstrap_estimates_match_evaluation(toy_train: pd.DataFrame) -> None:
    policies = {
        "direct": fixed_policy(toy_train, DIRECT_ACTION),
        "oracle": oracle_policy(toy_train),
    }
    estimates, draws = bootstrap_draws(toy_train, policies, n_boot=200)
    for name, policy in policies.items():
        expected = evaluate_policy(toy_train, policy)
        assert estimates.loc[name, "brier"] == pytest.approx(expected["brier"])
        assert estimates.loc[name, "cost"] == pytest.approx(expected["cost"])
    assert draws.shape == (200, 4)


def test_bootstrap_is_reproducible_and_paired(toy_train: pd.DataFrame) -> None:
    policies = {
        "direct": fixed_policy(toy_train, DIRECT_ACTION),
        "same": fixed_policy(toy_train, DIRECT_ACTION),
    }
    first = summarize_bootstrap(
        *bootstrap_draws(toy_train, policies, n_boot=100), reference="direct"
    )
    second = summarize_bootstrap(
        *bootstrap_draws(toy_train, policies, n_boot=100), reference="direct"
    )
    pd.testing.assert_frame_equal(first, second)
    same = first.loc["same", "brier"]
    assert same["diff_low"] == same["diff_high"] == pytest.approx(0.0)
    assert same["ci_low"] <= same["estimate"] <= same["ci_high"]


def test_generic_bootstrap_handles_market_and_action_shares(
    toy_train: pd.DataFrame,
) -> None:
    direct_policy = fixed_policy(toy_train, DIRECT_ACTION)
    direct_rows = chosen_rows(toy_train, direct_policy)
    direct_rows["cost"] = direct_rows["agent_cost"]
    direct_rows["share_direct"] = 1.0

    market = market_rows(toy_train)
    market["cost"] = market["agent_cost"]
    market["share_direct"] = 0.0

    estimates, draws = bootstrap_metric_draws(
        {"direct": direct_rows, "market": market},
        metrics=("brier", "cost", "share_direct"),
        n_boot=100,
        seed=17,
    )
    summary = summarize_bootstrap(estimates, draws, reference="direct")

    assert estimates.loc["direct", "share_direct"] == 1.0
    assert estimates.loc["market", "share_direct"] == 0.0
    assert estimates.loc["market", "brier"] == pytest.approx(0.25)
    assert (draws["market", "cost"] == 0.0).all()
    assert summary.loc[("market", "brier"), "diff_low"] > 0.0


def test_group_means_resample_whole_questions() -> None:
    # Question q1 has two rows in group "a" and one in "b". Every resample
    # keeps or drops all of them together.
    rows = pd.DataFrame(
        {
            "question_id": ["q1", "q1", "q1", "q2", "q3"],
            "group": ["a", "a", "b", "b", "a"],
            "gain": [1.0, 1.0, 5.0, 3.0, 0.0],
        }
    )
    table = bootstrap_group_means(rows, by="group", metrics=["gain"], n_boot=500)
    assert list(table.index) == ["a", "b"]
    assert table.loc["a", "n"] == 3
    assert table.loc["a", "gain"] == pytest.approx(2 / 3)
    assert table.loc["b", "gain"] == pytest.approx(4.0)
    # Group "a" averages q1 (1, 1) and q3 (0): its range spans 0 to 1.
    assert table.loc["a", "gain_low"] == pytest.approx(0.0)
    assert table.loc["a", "gain_high"] == pytest.approx(1.0)
    assert table.loc["b", "gain_low"] == pytest.approx(3.0)
    assert table.loc["b", "gain_high"] == pytest.approx(5.0)


def test_group_means_keep_category_order() -> None:
    rows = pd.DataFrame(
        {
            "question_id": ["q1", "q2", "q3"],
            "bin": pd.Categorical(["high", "low", "high"], ["low", "high"]),
            "gain": [1.0, 2.0, 3.0],
        }
    )
    table = bootstrap_group_means(rows, by="bin", metrics=["gain"], n_boot=50)
    assert list(table.index) == ["low", "high"]


def test_best_within_budget_picks_lowest_affordable_brier() -> None:
    curve = pd.DataFrame(
        {"brier": [0.20, 0.15, 0.10], "cost": [0.01, 0.02, 0.05]}, index=[9, 1, 0]
    )
    assert best_within_budget(curve, budget=0.03).name == 1
    assert best_within_budget(curve, budget=0.001).isna().all()


def test_best_within_budget_chooses_on_another_curve() -> None:
    train = pd.DataFrame({"brier": [0.20, 0.10], "cost": [0.01, 0.02]}, index=[1, 0])
    validation = pd.DataFrame(
        {"brier": [0.12, 0.30], "cost": [0.01, 0.04]}, index=[1, 0]
    )
    # Chosen on train (lam=0), reported on validation, even though it is worse
    # there and costs more than the budget.
    best = best_within_budget(validation, budget=0.03, choose_on=train)
    assert best.name == 0
    assert best["brier"] == pytest.approx(0.30)


def test_policies_work_with_actions_outside_the_core_three() -> None:
    # Two contexts, two actions with tied Brier. The oracle must pick the
    # action listed first, and chosen_rows must accept actions of the data.
    df = pd.DataFrame(
        {
            "model": ["m"] * 4,
            "question_id": ["q1", "q1", "q2", "q2"],
            "action": ["routed_D5_T2", "direct_D0_T1"] * 2,
            "brier": [0.1, 0.1, 0.3, 0.2],
            "agent_cost": [0.1, 0.01, 0.1, 0.01],
        }
    )
    actions = ("direct_D0_T1", "routed_D5_T2")

    policy = oracle_policy(df, actions=actions)

    assert policy.tolist() == ["direct_D0_T1", "direct_D0_T1"]
    always_d5 = policy.replace("direct_D0_T1", "routed_D5_T2")
    assert chosen_rows(df, always_d5)["brier"].tolist() == [0.1, 0.3]
