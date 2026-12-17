import pandas as pd
import pytest
from conftest import requires_data

from mlproject import config
from mlproject.data import (
    ACTION_ATTRIBUTE_COLUMNS,
    ACTIONS,
    CONTEXT_COLUMNS,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    MODELS,
    OPTIONAL_ACTIONS,
    OUTCOME_COLUMNS,
    SOURCES,
    DataContractError,
    contexts,
    fully_covered,
    load_core,
    load_optional,
    select_split,
    to_wide,
    validate_core,
)


def test_features_never_include_outcomes() -> None:
    """The leakage guard: no outcome or identifier column is a feature."""
    assert not set(FEATURE_COLUMNS) & set(OUTCOME_COLUMNS)
    assert not set(FEATURE_COLUMNS) & {"question_id", "date", "split"}


def test_roles_partition_the_columns() -> None:
    roles = [
        IDENTIFIER_COLUMNS,
        CONTEXT_COLUMNS,
        ACTION_ATTRIBUTE_COLUMNS,
        OUTCOME_COLUMNS,
    ]
    columns = [column for role in roles for column in role]
    assert len(columns) == len(set(columns))


def test_toy_table_passes_validation(toy_core: pd.DataFrame) -> None:
    validate_core(toy_core)


def test_validation_catches_test_outcomes(toy_core: pd.DataFrame) -> None:
    leaked = toy_core.copy()
    leaked.loc[leaked["split"] == "test", "brier"] = 0.1
    with pytest.raises(DataContractError, match="test rows contain outcome"):
        validate_core(leaked)


def test_validation_catches_question_in_two_splits(toy_core: pd.DataFrame) -> None:
    mixed = toy_core.copy()
    mixed.loc[(mixed["model"] == "a") & (mixed["question_id"] == "q1"), "split"] = (
        "validation"
    )
    with pytest.raises(DataContractError, match="span several splits"):
        validate_core(mixed)


def test_validation_catches_missing_action(toy_core: pd.DataFrame) -> None:
    with pytest.raises(DataContractError, match="each action exactly once"):
        validate_core(toy_core.iloc[1:])


def test_validation_catches_context_varying_across_actions(
    toy_core: pd.DataFrame,
) -> None:
    broken = toy_core.copy()
    broken.loc[0, "p_direct"] = 0.99
    with pytest.raises(DataContractError, match="vary within a context"):
        validate_core(broken)


def test_contexts_has_one_row_per_context_and_no_outcomes(
    toy_core: pd.DataFrame,
) -> None:
    table = contexts(toy_core)
    assert len(table) == 8
    assert table.index.is_unique
    assert not set(table.columns) & set(OUTCOME_COLUMNS)


def test_to_wide_orders_actions_cheapest_first(toy_core: pd.DataFrame) -> None:
    wide = to_wide(select_split(toy_core, "train"))
    assert wide.shape == (4, 6)
    assert list(wide["brier"].columns) == list(ACTIONS)
    assert wide.loc[("a", "q1"), ("brier", "routed_D3_T2")] == pytest.approx(0.01)


def test_select_split_rejects_unknown_split(toy_core: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown splits"):
        select_split(toy_core, "dev")


@requires_data
def test_roles_match_data_dictionary() -> None:
    dictionary = pd.read_csv(config.DATA_DICTIONARY_CSV)
    roles = dictionary.groupby("role")["column"].apply(list).to_dict()
    assert roles["identifier"] == IDENTIFIER_COLUMNS
    assert roles["pre_routing_context"] == CONTEXT_COLUMNS
    assert roles["known_action_attribute"] == ACTION_ATTRIBUTE_COLUMNS
    assert roles["action_outcome"] == OUTCOME_COLUMNS


@requires_data
def test_models_and_sources_match_data() -> None:
    core = load_core()
    assert set(core["model"]) == set(MODELS)
    assert set(core["source"]) == set(SOURCES)


@requires_data
def test_real_core_table_loads_and_validates() -> None:
    core = load_core()
    assert len(contexts(core)) == 1099
    questions = core.groupby("split")["question_id"].nunique()
    assert questions.to_dict() == {"train": 151, "validation": 34, "test": 43}


def test_fully_covered_drops_models_with_any_missing_run() -> None:
    # Model b misses one action for q2, so all of b goes, also its complete q1.
    rows = [("a", q, action) for q in ("q1", "q2") for action in ACTIONS]
    rows += [("b", "q1", action) for action in ACTIONS]
    rows += [("b", "q2", action) for action in ACTIONS[:-1]]
    df = pd.DataFrame(rows, columns=["model", "question_id", "action"])

    kept = fully_covered(df, ACTIONS)

    assert set(kept["model"]) == {"a"}
    assert len(kept) == 2 * len(ACTIONS)


@requires_data
def test_real_optional_table_keeps_the_complete_models() -> None:
    optional = load_optional()
    assert set(optional["model"]) == {"mini", "nano", "sonnet"}
    assert optional.groupby(["model", "question_id"]).size().eq(6).all()
    assert tuple(optional["action"].iloc[:6]) == OPTIONAL_ACTIONS
    assert len(load_optional(complete_only=False)) == 6199
