import pandas as pd
import pytest

from mlproject.baselines import fixed_policy
from mlproject.data import DIRECT_ACTION
from scripts.run_baselines import output_path, policy_rows


def test_policy_rows_score_the_chosen_cost_column(toy_train: pd.DataFrame) -> None:
    # Add a filter cost so agent and total cost differ.
    df = toy_train.assign(filter_cost=0.5, total_cost=toy_train["agent_cost"] + 0.5)
    policy = fixed_policy(df, DIRECT_ACTION)

    agent = policy_rows(df, policy, "always_direct")
    total = policy_rows(df, policy, "always_direct", cost="total_cost")

    assert total["cost"].to_numpy() == pytest.approx(agent["cost"].to_numpy() + 0.5)
    assert total["brier"].equals(agent["brier"])


def test_market_costs_nothing_under_total_cost(toy_train: pd.DataFrame) -> None:
    df = toy_train.assign(total_cost=toy_train["agent_cost"] + 0.5)
    rows = policy_rows(df, pd.Series(dtype=str), "market", cost="total_cost")
    assert rows["cost"].eq(0.0).all()


def test_agent_cost_table_keeps_its_name() -> None:
    assert output_path("agent_cost").name == "baselines.csv"
    assert output_path("total_cost").name == "baselines_total_cost.csv"
