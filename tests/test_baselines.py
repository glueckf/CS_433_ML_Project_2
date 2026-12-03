import numpy as np
import pandas as pd
import pytest

from mlproject.baselines import (
    RULE_ACTION,
    RULE_FEATURE,
    choose_threshold,
    fixed_policy,
    market_rows,
    oracle_policy,
    random_policy,
    threshold_frontier,
    threshold_router,
)
from mlproject.data import DIRECT_ACTION
from mlproject.evaluation import evaluate_policy


def test_oracle_picks_best_realized_brier(toy_train: pd.DataFrame) -> None:
    policy = oracle_policy(toy_train)
    assert policy[("a", "q1")] == "routed_D3_T2"
    assert policy[("a", "q2")] == "routed_D2_T2"
    metrics = evaluate_policy(toy_train, policy)
    assert metrics["brier"] == pytest.approx((0.01 + 0.09 + 0.09 + 0.01) / 4)


def test_threshold_router_escalates_only_above_threshold(
    toy_train: pd.DataFrame,
) -> None:
    # Direct uncertainty on train: a/q1 0.8, a/q2 0.8, b/q1 1.0, b/q2 0.4.
    policy = threshold_router(
        toy_train, 0.9, feature="direct_uncertainty", routed_action="routed_D2_T2"
    )
    assert policy[("b", "q1")] == "routed_D2_T2"
    assert (policy.drop(("b", "q1")) == DIRECT_ACTION).all()


def test_choose_threshold_selects_lowest_train_brier(toy_train: pd.DataFrame) -> None:
    threshold = choose_threshold(
        toy_train,
        feature="direct_market_disagreement",
        routed_action="routed_D3_T2",
    )
    # On this fixture, always choosing D3 has the lowest train Brier score.
    assert threshold == float("-inf")
    policy = threshold_router(
        toy_train,
        threshold,
        feature="direct_market_disagreement",
        routed_action="routed_D3_T2",
    )
    assert (policy == "routed_D3_T2").all()


def test_choose_threshold_can_pick_a_threshold_in_the_middle(
    toy_train: pd.DataFrame,
) -> None:
    # Escalating to D2 helps a/q1 and a/q2 (uncertainty 0.8), changes nothing
    # for b/q1 (1.0) and hurts b/q2 (0.4). So the best rule routes everything
    # above 0.4: Brier (0.04 + 0.09 + 0.25 + 0.04) / 4 = 0.105, better than
    # always direct (0.1525) and always D2 (0.135).
    threshold = choose_threshold(
        toy_train, feature="direct_uncertainty", routed_action="routed_D2_T2"
    )
    assert threshold == pytest.approx(0.4)


def test_threshold_functions_share_their_defaults(toy_train: pd.DataFrame) -> None:
    # Tuning on one signal and applying on another would go unnoticed, so the
    # defaults of both functions must be the same rule.
    threshold = choose_threshold(toy_train)
    explicit = threshold_router(
        toy_train, threshold, feature=RULE_FEATURE, routed_action=RULE_ACTION
    )
    pd.testing.assert_series_equal(threshold_router(toy_train, threshold), explicit)


def test_market_rows_are_reference_forecasts(toy_train: pd.DataFrame) -> None:
    rows = market_rows(toy_train)

    assert len(rows) == 4
    assert rows["action"].eq("market").all()
    # The fixture's market probability is 0.5 and every outcome is binary.
    assert rows["brier"].eq(0.25).all()
    assert rows["agent_cost"].eq(0.0).all()


def test_random_policy_is_reproducible(toy_train: pd.DataFrame) -> None:
    pd.testing.assert_series_equal(random_policy(toy_train), random_policy(toy_train))
    always_direct = random_policy(toy_train, probabilities=(1.0, 0.0, 0.0))
    assert (always_direct == DIRECT_ACTION).all()


def test_fixed_policy_rejects_unknown_action(toy_train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown action"):
        fixed_policy(toy_train, "routed_D5_T2")


def test_threshold_frontier_ends_at_the_fixed_policies(
    toy_train: pd.DataFrame,
) -> None:
    curve = threshold_frontier(
        toy_train, [np.inf, -np.inf], routed_action="routed_D3_T2"
    )
    direct = evaluate_policy(toy_train, fixed_policy(toy_train, DIRECT_ACTION))
    routed = evaluate_policy(toy_train, fixed_policy(toy_train, "routed_D3_T2"))
    assert curve.loc[np.inf, "brier"] == pytest.approx(direct["brier"])
    assert curve.loc[-np.inf, "cost"] == pytest.approx(routed["cost"])
