"""Tests for the data overview tables, on the toy table from conftest.py.

The toy development contexts and their Brier scores (direct, D=2, D=3):

    a/q1: 0.16 0.04 0.01      b/q1: 0.25 0.25 0.09
    a/q2: 0.16 0.09 0.25      b/q2: 0.04 0.16 0.01
    a/q3: 0.09 0.01 0.16      b/q3: 0.49 0.16 0.04

The market probability is 0.5 everywhere, so the market's Brier is 0.25 and the
disagreement is |p_direct - 0.5|.
"""

import pandas as pd
import pytest

from mlproject.data import ACTIONS, DIRECT_ACTION
from mlproject.data_overview import (
    context_table,
    gain_by_disagreement,
    hindsight_best_shares,
    market_vs_direct,
    mean_by_action,
    shift_toward_market,
)

D2, D3 = ACTIONS[1], ACTIONS[2]


@pytest.fixture
def toy_dev(toy_core: pd.DataFrame) -> pd.DataFrame:
    """Train and validation rows of the toy table (the ones with outcomes)."""
    return toy_core[toy_core["split"] != "test"].reset_index(drop=True)


def test_mean_by_action_per_model(toy_dev: pd.DataFrame) -> None:
    table = mean_by_action(toy_dev, "model")
    assert list(table.columns) == list(ACTIONS)
    assert table.loc["a", DIRECT_ACTION] == pytest.approx((0.16 + 0.16 + 0.09) / 3)
    assert table.loc["b", D3] == pytest.approx((0.09 + 0.01 + 0.04) / 3)


def test_mean_by_action_averages_any_column(toy_dev: pd.DataFrame) -> None:
    table = mean_by_action(toy_dev, "model", value="agent_cost")
    assert table.loc["a"].tolist() == pytest.approx([0.01, 0.04, 0.06])


def test_tables_refuse_test_rows(toy_core: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="test split"):
        mean_by_action(toy_core, "model")
    with pytest.raises(ValueError, match="test split"):
        context_table(toy_core)


def test_hindsight_best_shares(toy_dev: pd.DataFrame) -> None:
    shares = hindsight_best_shares(toy_dev, by="model")
    # a: D3 wins q1, D2 wins q2 and q3. b: D3 wins every question.
    assert shares.loc["a"].tolist() == pytest.approx([0, 2 / 3, 1 / 3])
    assert shares.loc["b"].tolist() == pytest.approx([0, 0, 1])


def test_hindsight_best_breaks_ties_towards_cheaper_action(
    toy_dev: pd.DataFrame,
) -> None:
    # Give a/q1's D=3 the same Brier as its D=2 (0.04): D=2 must now win.
    tied = toy_dev.copy()
    row = (
        (tied["model"] == "a") & (tied["question_id"] == "q1") & (tied["action"] == D3)
    )
    tied.loc[row, "brier"] = 0.04
    shares = hindsight_best_shares(tied, by="model")
    assert shares.loc["a"].tolist() == pytest.approx([0, 1, 0])


def test_context_table_gains_and_market(toy_dev: pd.DataFrame) -> None:
    table = context_table(toy_dev)
    assert len(table) == 6
    assert table.loc[("b", "q3"), f"gain_{D3}"] == pytest.approx(0.49 - 0.04)
    assert table.loc[("a", "q2"), f"gain_{D3}"] == pytest.approx(0.16 - 0.25)
    assert table["market_brier"].tolist() == pytest.approx([0.25] * 6)


def test_market_vs_direct(toy_dev: pd.DataFrame) -> None:
    table = market_vs_direct(toy_dev, by="source")
    row = table.loc["polymarket"]
    assert row["market_brier"] == pytest.approx(0.25)
    assert row["direct_brier"] == pytest.approx(
        (0.16 + 0.16 + 0.09 + 0.25 + 0.04 + 0.49) / 6
    )
    assert row["n_contexts"] == 6


def test_gain_by_disagreement(toy_dev: pd.DataFrame) -> None:
    # Disagreements: b/q1 0.0, a/q1 0.1, a/q2 0.1 | a/q3 0.2, b/q3 0.2 | b/q2 0.3
    table = gain_by_disagreement(toy_dev, bins=(0.0, 0.15, 0.25, 1.0))
    assert table["n_contexts"].tolist() == [3, 2, 1]
    assert table[f"gain_{D3}"].tolist() == pytest.approx(
        [(0.16 + 0.15 - 0.09) / 3, (-0.07 + 0.45) / 2, 0.03]
    )


def test_shift_toward_market(toy_dev: pd.DataFrame) -> None:
    # Far (disagreement > 0.15): b/q2, a/q3, b/q3. D3 moves away from the
    # market on b/q2 (0.2 to 0.1) and towards it on a/q3 and b/q3.
    table = shift_toward_market(toy_dev, threshold=0.15)
    assert table["n_contexts"].tolist() == [3, 3]
    assert table.loc["far", f"toward_{D3}"] == pytest.approx(2 / 3)
    assert table.loc["far", f"distance_{DIRECT_ACTION}"] == pytest.approx(0.7 / 3)
    assert table.loc["far", f"distance_{D3}"] == pytest.approx(0.8 / 3)
    # Near: only a/q2 moves towards it. b/q1 starts at the market, so no move
    # counts as towards it.
    assert table.loc["near", f"toward_{D3}"] == pytest.approx(1 / 3)
