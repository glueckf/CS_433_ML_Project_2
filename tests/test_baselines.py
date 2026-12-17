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
    rule_scores,
    short_threshold,
    threshold_frontier,
    threshold_router,
)
from mlproject.data import ACTIONS, DIRECT_ACTION, select_split
from mlproject.evaluation import evaluate_policy, select_actions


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


def test_short_threshold_rounds_inside_the_gap(toy_train: pd.DataFrame) -> None:
    # Disagreement on train is 0, 0.6 - 0.5, 0.5 - 0.4 and 0.3. The middle
    # two come out as 0.09999999999999998, and the gap above them ends at 0.3.
    exact = 0.6 - 0.5
    short = short_threshold(toy_train, exact)
    assert short == 0.2
    pd.testing.assert_series_equal(
        threshold_router(toy_train, short), threshold_router(toy_train, exact)
    )
    assert short_threshold(toy_train, -np.inf) == -np.inf
    assert short_threshold(toy_train, 0.3) == 0.3


def test_market_rows_are_reference_forecasts(toy_train: pd.DataFrame) -> None:
    rows = market_rows(toy_train)

    assert len(rows) == 4
    assert rows["action"].eq("market").all()
    # The fixture's market probability is 0.5 and every outcome is binary.
    assert rows["brier"].eq(0.25).all()
    assert rows[["agent_cost", "filter_cost", "total_cost"]].eq(0.0).all().all()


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


def test_rule_scores_are_group_means_on_each_side(toy_core: pd.DataFrame) -> None:
    development = select_split(toy_core, "train", "validation")
    scores = rule_scores(development, development, 0.15).set_index(
        ["model", "question_id", "action"]
    )
    # Above 0.15: b/q2, a/q3 and b/q3, with D3 Brier 0.01, 0.16 and 0.04.
    assert scores.loc[("b", "q2", "routed_D3_T2"), "predicted_brier"] == (
        pytest.approx(0.07)
    )
    # Below: a/q1, a/q2 and b/q1, with direct Brier 0.16, 0.16 and 0.25.
    assert scores.loc[("a", "q1", DIRECT_ACTION), "predicted_brier"] == (
        pytest.approx(0.19)
    )


def test_rule_scores_costs(toy_core: pd.DataFrame) -> None:
    development = select_split(toy_core, "train", "validation")
    test = select_split(toy_core, "test")
    scores = rule_scores(development, test, 0.15)
    cost = scores.set_index("action")["predicted_agent_cost"]
    # The direct cost is the known direct_agent_cost, the routed costs are the
    # fixture's per-action costs, which are the same for every LLM.
    assert cost.loc[DIRECT_ACTION].tolist() == pytest.approx([0.01, 0.01])
    assert cost.loc["routed_D3_T2"].tolist() == pytest.approx([0.06, 0.06])
    assert len(scores) == len(test)
    assert not scores.isna().any().any()


def test_rule_scores_pick_what_the_rule_picks(toy_core: pd.DataFrame) -> None:
    development = select_split(toy_core, "train", "validation")
    threshold = choose_threshold(development)
    picks = select_actions(rule_scores(development, development, threshold), 0.0)
    rule = threshold_router(development, threshold)
    pd.testing.assert_series_equal(picks, rule.reindex(picks.index), check_names=False)


def test_rule_scores_fill_an_empty_side(toy_core: pd.DataFrame) -> None:
    development = select_split(toy_core, "train", "validation")
    # Without b/q2, no fitting context is above 0.25, but b/q2 is.
    fit_on = development[development["direct_market_disagreement"] <= 0.25]
    scores = rule_scores(fit_on, development, 0.25)
    assert not scores["predicted_brier"].isna().any()


def test_fixed_policy_accepts_a_longer_action_list(toy_train: pd.DataFrame) -> None:
    policy = fixed_policy(toy_train, "routed_D5_T2", (*ACTIONS, "routed_D5_T2"))
    assert policy.eq("routed_D5_T2").all()
