import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from mlproject import features
from mlproject.data import CONTEXT_KEYS, OUTCOME_COLUMNS, SOURCES, load_core
from mlproject.features import (
    CSV_NUMBER_COLUMNS,
    MARKET_COLUMNS,
    NEW_FEATURE_COLUMNS,
    OPTION_COLUMNS,
    build_features,
    build_option_features,
)

TOY_MODELS = ("a", "b")
BOTH_VERSIONS = pytest.mark.parametrize("new_features", [False, True])


def toy_features(df: pd.DataFrame, new_features: bool = True) -> pd.DataFrame:
    """Build features for the toy table, whose models are called a and b."""
    return build_features(df, new_features=new_features, models=TOY_MODELS)


@BOTH_VERSIONS
def test_no_outcome_column_in_features(
    toy_core: pd.DataFrame, new_features: bool
) -> None:
    """The leakage guard asked for in #6."""
    columns = toy_features(toy_core, new_features).columns
    leaked = set(columns) & set(OUTCOME_COLUMNS)
    assert not leaked, f"Outcome columns in the features: {sorted(leaked)}"


@BOTH_VERSIONS
def test_features_ignore_outcomes_and_identifiers(
    toy_core: pd.DataFrame, new_features: bool
) -> None:
    """Scrambling everything a method may not see leaves the features as is.

    This also catches a feature that is derived from an outcome under a new
    name, which the column-name check above would miss.
    """
    rng = np.random.default_rng(0)
    scrambled = toy_core.copy()
    scrambled[OUTCOME_COLUMNS] = rng.random((len(toy_core), len(OUTCOME_COLUMNS)))
    scrambled["date"] = "2000-01-01-llm"
    scrambled["split"] = "train"
    pd.testing.assert_frame_equal(
        toy_features(scrambled, new_features), toy_features(toy_core, new_features)
    )


def test_default_is_the_csv_columns(toy_core: pd.DataFrame) -> None:
    """Without new features, a method sees what it sees today."""
    one_hots = [f"source_{s}" for s in SOURCES] + [f"model_{m}" for m in TOY_MODELS]
    x = toy_features(toy_core, new_features=False)
    assert list(x.columns) == CSV_NUMBER_COLUMNS + one_hots


def test_new_features_only_add_columns(toy_core: pd.DataFrame) -> None:
    """A* sees everything A sees, plus the new columns."""
    old = toy_features(toy_core, new_features=False)
    new = toy_features(toy_core, new_features=True)
    assert list(new.columns) == list(old.columns) + NEW_FEATURE_COLUMNS
    pd.testing.assert_frame_equal(new[old.columns], old)


@BOTH_VERSIONS
def test_without_market_only_market_columns_go(
    toy_core: pd.DataFrame, new_features: bool
) -> None:
    """market=False drops the market columns and keeps everything else."""
    with_market = toy_features(toy_core, new_features)
    without = build_features(
        toy_core, new_features=new_features, market=False, models=TOY_MODELS
    )
    assert not set(MARKET_COLUMNS) & set(without.columns)
    kept = [c for c in with_market.columns if c not in MARKET_COLUMNS]
    pd.testing.assert_frame_equal(without, with_market[kept])


def test_without_market_a_new_market_price_changes_nothing(
    toy_core: pd.DataFrame,
) -> None:
    """No kept column is built from the market price."""
    moved = toy_core.assign(
        external_market_probability=1 - toy_core["external_market_probability"]
    )
    before, after = (
        build_features(df, new_features=True, market=False, models=TOY_MODELS)
        for df in (toy_core, moved)
    )
    pd.testing.assert_frame_equal(after, before)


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


def test_one_hot_columns_are_fixed(toy_core: pd.DataFrame) -> None:
    """Every subset gets a column for every model and source, exactly one set."""
    x = toy_features(toy_core[toy_core["model"] == "a"])
    model_columns = [f"model_{m}" for m in TOY_MODELS]
    source_columns = [f"source_{s}" for s in SOURCES]
    assert (x[model_columns].sum(axis=1) == 1).all()
    assert (x[source_columns].sum(axis=1) == 1).all()
    assert (x["model_b"] == 0).all()


def test_unknown_model_is_an_error(toy_core: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_features(toy_core)


def test_every_new_feature_is_documented() -> None:
    """The module docstring is the feature list for the report, keep it in sync."""
    for column in NEW_FEATURE_COLUMNS:
        assert f"``{column}``" in features.__doc__, f"{column} is not described"


@requires_data
@BOTH_VERSIONS
def test_real_data_features(new_features: bool) -> None:
    core = load_core()
    x = build_features(core, new_features=new_features)
    assert len(x) == core.groupby(CONTEXT_KEYS).ngroups
    assert np.isfinite(x.to_numpy()).all()


@BOTH_VERSIONS
def test_option_features_add_the_option_to_its_context(
    toy_core: pd.DataFrame, new_features: bool
) -> None:
    """One row per row of the input, in order: context columns, then option."""
    x = build_option_features(toy_core, new_features=new_features, models=TOY_MODELS)
    context = toy_features(toy_core, new_features)
    assert list(x.index) == list(
        toy_core[[*CONTEXT_KEYS, "action"]].itertuples(index=False, name=None)
    )
    assert list(x.columns) == list(context.columns) + OPTION_COLUMNS
    pd.testing.assert_frame_equal(
        x[context.columns].droplevel("action"),
        context.loc[x.index.droplevel("action")],
    )
    for column in OUTCOME_COLUMNS:
        assert column not in x.columns


def test_option_columns_describe_the_option(toy_core: pd.DataFrame) -> None:
    x = build_option_features(toy_core, models=TOY_MODELS)
    row = x.loc[("a", "q1", "routed_D2_T2")]
    assert row["action_routed_D2_T2"] == 1
    assert row["action_direct_D0_T2"] == row["action_routed_D3_T2"] == 0
    assert row["delegation_budget_D"] == 2
    assert row["subagent_tool_budget_T"] == 2
