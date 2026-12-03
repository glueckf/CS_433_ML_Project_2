import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from mlproject import features
from mlproject.data import CONTEXT_KEYS, OUTCOME_COLUMNS, SOURCES, load_core
from mlproject.features import build_features

TOY_MODELS = ("a", "b")


def toy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features for the toy table, whose models are called a and b."""
    return build_features(df, models=TOY_MODELS)


def test_no_outcome_column_in_features(toy_core: pd.DataFrame) -> None:
    """The leakage guard asked for in #6."""
    leaked = set(toy_features(toy_core).columns) & set(OUTCOME_COLUMNS)
    assert not leaked, f"Outcome columns in the features: {sorted(leaked)}"


def test_features_ignore_outcomes_and_identifiers(toy_core: pd.DataFrame) -> None:
    """Scrambling everything a strategy may not see leaves the features as is.

    This also catches a feature that is derived from an outcome under a new
    name, which the column-name check above would miss.
    """
    rng = np.random.default_rng(0)
    scrambled = toy_core.copy()
    scrambled[OUTCOME_COLUMNS] = rng.random((len(toy_core), len(OUTCOME_COLUMNS)))
    scrambled["date"] = "2000-01-01-llm"
    scrambled["split"] = "train"
    pd.testing.assert_frame_equal(toy_features(scrambled), toy_features(toy_core))


def test_one_float_row_per_context(toy_core: pd.DataFrame) -> None:
    x = toy_features(toy_core)
    assert x.index.names == CONTEXT_KEYS
    assert x.index.is_unique
    assert len(x) == toy_core.groupby(CONTEXT_KEYS).ngroups
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in x.dtypes)
    assert x.notna().all().all(), "test rows must get features too"


def test_rows_do_not_depend_on_other_rows(toy_core: pd.DataFrame) -> None:
    """Nothing is fitted, so building features before a CV split is safe."""
    part = toy_features(toy_core[toy_core["question_id"] == "q2"])
    full = toy_features(toy_core)
    pd.testing.assert_frame_equal(part, full.loc[part.index])


def test_hand_checked_values(toy_core: pd.DataFrame) -> None:
    # Model a on q1: p_direct = 0.6, market q = 0.5, both costs as in conftest.
    row = toy_features(toy_core).loc["a", "q1"]
    assert row["direct_minus_market"] == pytest.approx(0.1)
    assert row["market_implied_direct_brier"] == pytest.approx(0.25 + 0.01)
    assert row["log_direct_agent_cost"] == pytest.approx(
        np.log(0.01 + features.COST_FLOOR_USD)
    )
    assert row["log_direct_filter_cost"] == pytest.approx(
        np.log(features.COST_FLOOR_USD)
    )
    assert row["log_direct_prompt_tokens"] == pytest.approx(np.log(1001))


def test_unparsable_direct_answer_maps_to_zero(toy_core: pd.DataFrame) -> None:
    df = toy_core.copy()
    df["yhat_direct"] = -1
    assert (toy_features(df)["yhat_direct"] == 0).all()


def test_one_hot_columns_are_fixed(toy_core: pd.DataFrame) -> None:
    """Every subset gets a column for every model and source, exactly one set."""
    x = toy_features(toy_core[toy_core["model"] == "a"])
    model_columns = [f"model_{m}" for m in TOY_MODELS]
    source_columns = [f"source_{s}" for s in SOURCES]
    assert set(model_columns + source_columns) <= set(x.columns)
    assert (x[model_columns].sum(axis=1) == 1).all()
    assert (x[source_columns].sum(axis=1) == 1).all()
    assert (x["model_b"] == 0).all()


def test_unknown_model_is_an_error(toy_core: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_features(toy_core)


def test_every_feature_is_documented(toy_core: pd.DataFrame) -> None:
    """The module docstring is the feature list for the report, keep it in sync."""
    doc = features.__doc__
    for column in toy_features(toy_core).columns:
        prefix = column.split("_")[0]
        documented = f"``{column}``" in doc or f"``{prefix}_<name>``" in doc
        assert documented, f"{column} is not described in the features docstring"


@requires_data
def test_real_data_features() -> None:
    core = load_core()
    x = build_features(core)
    assert len(x) == core.groupby(CONTEXT_KEYS).ngroups
    assert np.isfinite(x.to_numpy()).all()
