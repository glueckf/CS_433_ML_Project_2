import pandas as pd
import pytest

from mlproject.baselines import fixed_policy
from mlproject.data import DIRECT_ACTION
from mlproject.reporting import cost_budgets, in_range, validation_table


def test_in_range_signs_only_differences() -> None:
    row = pd.Series(
        {
            "brier": 0.1641,
            "brier_low": 0.112,
            "brier_high": 0.2234,
            "brier_vs_rule": -0.01,
            "brier_vs_rule_low": -0.02,
            "brier_vs_rule_high": 0.005,
        }
    )
    assert in_range(row, "brier") == "0.164 [0.112, 0.223]"
    assert in_range(row, "brier_vs_rule") == "-0.010 [-0.020, +0.005]"


def test_cost_budgets_uses_always_d2_cost(toy_core: pd.DataFrame) -> None:
    development = toy_core[toy_core["split"] != "test"]
    budgets = cost_budgets(development, rule_cost=0.03)
    # Every context pays the toy D2 cost of 0.04.
    assert budgets["best Brier within the D2 budget"] == pytest.approx(0.04)
    assert budgets["best Brier within the rule's cost"] == 0.03


def test_validation_table_compares_with_rule_and_direct(
    toy_core: pd.DataFrame,
) -> None:
    validation = toy_core[toy_core["split"] == "validation"]
    policies = {
        "always direct": fixed_policy(validation, DIRECT_ACTION),
        "simple rule": fixed_policy(validation, "routed_D3_T2"),
        "always D2": fixed_policy(validation, "routed_D2_T2"),
    }
    table = validation_table(validation, policies, {"always D2": "a budget"}, 50)
    assert list(table.index) == list(policies)
    assert table.loc["simple rule", "brier_vs_rule"] == 0
    assert table.loc["always direct", "brier_vs_direct"] == 0
    assert table.loc["always D2", "picked_for"] == "a budget"
