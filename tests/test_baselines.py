import pandas as pd
import pytest

from mlproject.baselines import (
    fixed_policy,
    oracle_policy,
    random_policy,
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
    policy = threshold_router(toy_train, threshold=0.9)
    assert policy[("b", "q1")] == "routed_D2_T2"
    assert (policy.drop(("b", "q1")) == DIRECT_ACTION).all()


def test_random_policy_is_reproducible(toy_train: pd.DataFrame) -> None:
    pd.testing.assert_series_equal(random_policy(toy_train), random_policy(toy_train))
    always_direct = random_policy(toy_train, probabilities=(1.0, 0.0, 0.0))
    assert (always_direct == DIRECT_ACTION).all()


def test_fixed_policy_rejects_unknown_action(toy_train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown action"):
        fixed_policy(toy_train, "routed_D5_T2")
