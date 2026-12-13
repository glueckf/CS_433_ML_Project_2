"""Tests for the four learned methods and their estimator choices."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from mlproject.baselines import oracle_policy
from mlproject.data import ACTIONS, DIRECT_ACTION, OUTCOME_COLUMNS
from mlproject.evaluation import select_actions
from mlproject.features import MARKET_COLUMNS, NEW_FEATURE_COLUMNS
from mlproject.methods import (
    OutcomeModels,
    best_option_labels,
    fit_cost_sensitive_classifier,
    fit_incremental_models,
    fit_outcome_models,
    fit_pairwise_models,
    fit_per_llm,
    predict_action_scores,
    predict_cost_sensitive_scores,
    predict_incremental_scores,
    predict_pair_probabilities,
    predict_pairwise_scores,
    predict_per_llm,
)

# build_features() only knows the real model names. Renaming the toy models
# keeps every number in conftest.py as it is.
TOY_TO_REAL_MODEL = {"a": "deepseek", "b": "gemini"}
# The market columns that come from the CSV. The others are built from them.
MARKET_CSV_COLUMNS = MARKET_COLUMNS[:3]


@pytest.fixture
def toy_core(toy_core: pd.DataFrame) -> pd.DataFrame:
    """The toy table from conftest.py, with real model names."""
    return toy_core.replace({"model": TOY_TO_REAL_MODEL})


class ConstantPredictor:
    """Predict a constant value for every input row."""

    def __init__(self, value):
        """Store the value returned for every row."""
        self.value = value

    def predict(self, x):
        """Return the stored value once per input row."""
        return np.full(len(x), self.value)


def test_outcome_predictions_are_clipped(toy_train):

    models = OutcomeModels(
        brier=ConstantPredictor(-0.5),
        agent_cost=ConstantPredictor(-10),
        estimator="test",
    )

    scores = predict_action_scores(models, toy_train)

    assert (scores["predicted_brier"] == 0).all()
    assert (scores["predicted_agent_cost"] == 0).all()


def test_brier_predictions_upper_bound(toy_train):

    models = OutcomeModels(
        brier=ConstantPredictor(1.5),
        agent_cost=ConstantPredictor(2),
        estimator="test",
    )

    scores = predict_action_scores(models, toy_train)

    assert (scores["predicted_brier"] == 1).all()
    assert (scores["predicted_agent_cost"] == 2).all()


def test_outcome_modeling_rejects_missing_targets(toy_train):

    invalid_train = toy_train.copy()
    invalid_train.loc[invalid_train.index[0], "brier"] = np.nan

    with pytest.raises(ValueError, match="outcomes"):
        fit_outcome_models(invalid_train)


def test_outcome_modeling_rejects_missing_features(toy_train):

    invalid_train = toy_train.drop(columns=["source"])

    with pytest.raises(ValueError, match="Missing policy feature"):
        fit_outcome_models(invalid_train)


def test_outcome_modeling_rejects_nan_features(toy_train):

    invalid_train = toy_train.copy()
    invalid_train.loc[invalid_train.index[0], "source"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        fit_outcome_models(invalid_train)


def test_prediction_rejects_unknown_actions(toy_train):

    models = fit_outcome_models(toy_train)

    invalid_test = toy_train.copy()
    invalid_test.loc[invalid_test.index[0], "action"] = "unknown_action"

    with pytest.raises(ValueError, match="unknown action"):
        predict_action_scores(models, invalid_test)


def test_prediction_rejects_duplicate_actions(toy_train):

    models = fit_outcome_models(toy_train)

    invalid_test = pd.concat([toy_train, toy_train.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate"):
        predict_action_scores(models, invalid_test)


def _assert_scores(scores: pd.DataFrame, expected_rows: int) -> None:
    # 1. Correct number of predictions
    assert len(scores) == expected_rows
    # 2. No missing predictions
    assert scores[["predicted_brier", "predicted_agent_cost"]].notna().all().all()
    # 3. Brier score must be between 0 and 1
    assert scores["predicted_brier"].between(0, 1).all()
    # 4. Cost cannot be negative
    assert (scores["predicted_agent_cost"] >= 0).all()
    # 5. No duplicate context-action combinations
    assert not scores.duplicated(["model", "question_id", "action"]).any()
    # 6. Every context must have a selected action
    selected = select_actions(scores, lam=0)
    n_contexts = scores[["model", "question_id"]].drop_duplicates().shape[0]

    assert len(selected) == n_contexts
    assert selected.index.is_unique


def test_outcome_modeling_with_random_forest(toy_train: pd.DataFrame) -> None:
    models = fit_outcome_models(toy_train, estimator="random_forest")
    _assert_scores(predict_action_scores(models, toy_train), len(toy_train))


def test_outcome_modeling_with_ridge(toy_train: pd.DataFrame) -> None:
    models = fit_outcome_models(toy_train, estimator="ridge")
    _assert_scores(predict_action_scores(models, toy_train), len(toy_train))


@pytest.mark.parametrize("per_option", [False, True])
def test_outcome_modeling_with_gradient_boosting(
    toy_train: pd.DataFrame, per_option: bool
) -> None:
    models = fit_outcome_models(
        toy_train,
        estimator="gradient_boosting",
        settings={"n_estimators": 10, "max_depth": 1, "min_samples_leaf": 1},
        per_option=per_option,
    )

    _assert_scores(predict_action_scores(models, toy_train), len(toy_train))


@pytest.mark.parametrize("per_option", [False, True])
def test_multi_output_matches_separate_ridge_models(
    toy_train: pd.DataFrame, per_option: bool
) -> None:
    multi_output = fit_outcome_models(
        toy_train,
        estimator="multi_output",
        settings={"alpha": 1.0},
        per_option=per_option,
    )
    separate = fit_outcome_models(
        toy_train, estimator="ridge", settings={"alpha": 1.0}, per_option=per_option
    )

    multi_scores = predict_action_scores(multi_output, toy_train)
    separate_scores = predict_action_scores(separate, toy_train)
    _assert_scores(multi_scores, len(toy_train))
    np.testing.assert_allclose(
        multi_scores[["predicted_brier", "predicted_agent_cost"]],
        separate_scores[["predicted_brier", "predicted_agent_cost"]],
    )


def test_outcome_modeling_with_one_model_per_option(toy_train: pd.DataFrame) -> None:
    models = fit_outcome_models(toy_train, estimator="ridge", per_option=True)
    assert set(models.brier) == set(models.agent_cost) == set(ACTIONS)
    scores = predict_action_scores(models, toy_train)
    _assert_scores(scores, len(toy_train))

    # Each option's rows are scored by the model that only saw that option.
    direct = toy_train[toy_train["action"] == DIRECT_ACTION]
    alone = fit_outcome_models(direct, estimator="ridge")
    np.testing.assert_allclose(
        scores.loc[direct.index, "predicted_brier"],
        predict_action_scores(alone, direct)["predicted_brier"],
    )


def test_one_model_per_llm(toy_train: pd.DataFrame) -> None:
    def fit(rows: pd.DataFrame) -> OutcomeModels:
        return fit_outcome_models(rows, estimator="ridge")

    models = fit_per_llm(fit, toy_train)
    assert set(models) == set(toy_train["model"])
    scores = predict_per_llm(predict_action_scores, models, toy_train)
    _assert_scores(scores, len(toy_train))

    # Each LLM's rows are scored by the model that only saw that LLM.
    deepseek = toy_train[toy_train["model"] == "deepseek"]
    alone = predict_action_scores(fit(deepseek), deepseek)
    from_scores = scores[scores["model"] == "deepseek"].reset_index(drop=True)
    pd.testing.assert_frame_equal(from_scores, alone)


def test_one_model_per_llm_needs_every_llm_in_training(
    toy_train: pd.DataFrame,
) -> None:
    deepseek = toy_train[toy_train["model"] == "deepseek"]
    models = fit_per_llm(fit_outcome_models, deepseek)
    with pytest.raises(ValueError, match="gemini"):
        predict_per_llm(predict_action_scores, models, toy_train)


def test_incremental_modeling(toy_train: pd.DataFrame) -> None:
    models = fit_incremental_models(toy_train, estimator="ridge")
    _assert_scores(predict_incremental_scores(models, toy_train), len(toy_train))


def test_incremental_modeling_with_gradient_boosting(
    toy_train: pd.DataFrame,
) -> None:
    models = fit_incremental_models(
        toy_train,
        estimator="gradient_boosting",
        settings={"n_estimators": 10, "max_depth": 1},
    )

    _assert_scores(predict_incremental_scores(models, toy_train), len(toy_train))


def test_pairwise_ranking(toy_train: pd.DataFrame) -> None:
    models = fit_pairwise_models(toy_train, lam=0.1, estimator="random_forest")
    scores = predict_pairwise_scores(models, toy_train)
    _assert_scores(scores, len(toy_train))


def test_pair_probabilities_add_up_to_the_scores(toy_train: pd.DataFrame) -> None:
    models = fit_pairwise_models(toy_train, lam=0.1, estimator="decision_tree")
    p = predict_pair_probabilities(models, toy_train)
    contexts = toy_train.groupby(["model", "question_id"]).ngroups
    assert len(p) == 3 * contexts
    assert p.between(0, 1).all()
    # The direct answer's score is 1 minus its mean win chance over two pairs.
    direct, d2, d3 = ACTIONS
    wins = (p.loc[(direct, d2)] + p.loc[(direct, d3)]) / 2
    scores = predict_pairwise_scores(models, toy_train)
    direct_scores = scores[scores["action"] == direct].set_index(
        ["model", "question_id"]
    )["predicted_brier"]
    pd.testing.assert_series_equal(
        direct_scores.sort_index(), (1 - wins).sort_index(), check_names=False
    )


def test_cost_sensitive_classification(toy_train: pd.DataFrame) -> None:
    models = fit_cost_sensitive_classifier(toy_train, lam=0.1)
    scores = predict_cost_sensitive_scores(models, toy_train)
    _assert_scores(scores, len(toy_train))


@pytest.mark.parametrize("lam", [0.0, 1.0, 10.0])
def test_best_option_labels_match_the_oracle(
    toy_train: pd.DataFrame, lam: float
) -> None:
    """Method D learns exactly the options the oracle picks."""
    labels = best_option_labels(toy_train, lam)["label"]
    oracle = oracle_policy(toy_train, lam=lam)
    pd.testing.assert_series_equal(
        labels.sort_index(), oracle.sort_index(), check_names=False
    )


def test_best_option_margins(toy_train: pd.DataFrame) -> None:
    # At lam=0 the margin is the gap between the two lowest Brier scores,
    # see FORECASTS in conftest.py. deepseek is toy model "a".
    margins = best_option_labels(toy_train, 0.0)["margin"]
    assert margins["deepseek", "q1"] == pytest.approx(0.04 - 0.01)
    assert margins["deepseek", "q2"] == pytest.approx(0.16 - 0.09)
    # A tie gives margin 0 and the option that comes first in ACTIONS.
    tied = toy_train.copy()
    context = tied["model"].eq("deepseek") & tied["question_id"].eq("q1")
    tied.loc[context, "brier"] = 0.01
    labels = best_option_labels(tied, 0.0)
    assert labels.loc[("deepseek", "q1"), "margin"] == 0
    assert labels.loc[("deepseek", "q1"), "label"] == DIRECT_ACTION


def test_weight_by_margin_passes_the_margins(toy_train: pd.DataFrame) -> None:
    # Without class weights, a tree's root holds the sum of the sample weights.
    settings = {"class_weight": None}
    weighted = fit_cost_sensitive_classifier(
        toy_train,
        lam=0.0,
        estimator="decision_tree",
        settings=settings,
        weight_by_margin=True,
    )
    root_weight = weighted.classifier.named_steps["estimator"].tree_
    total = best_option_labels(toy_train, 0.0)["margin"].sum()
    assert root_weight.weighted_n_node_samples[0] == pytest.approx(total)
    _assert_scores(predict_cost_sensitive_scores(weighted, toy_train), len(toy_train))


@pytest.mark.parametrize(
    ("fit", "predict"),
    [
        (fit_outcome_models, predict_action_scores),
        (fit_incremental_models, predict_incremental_scores),
        (fit_pairwise_models, predict_pairwise_scores),
        (
            lambda df: fit_cost_sensitive_classifier(df, lam=0.1),
            predict_cost_sensitive_scores,
        ),
    ],
)
def test_predictions_ignore_test_outcomes(
    toy_train: pd.DataFrame, toy_core: pd.DataFrame, fit, predict
) -> None:
    """Filling in the outcomes of test rows must not change any method's scores."""
    models = fit(toy_train)
    test_rows = toy_core[toy_core["split"] == "test"].copy()
    before = predict(models, test_rows)
    test_rows.loc[:, OUTCOME_COLUMNS] = 0.123
    after = predict(models, test_rows)
    pd.testing.assert_frame_equal(before, after)


def test_incremental_direct_cost_is_the_known_cost(toy_train: pd.DataFrame) -> None:
    """The direct run already happened, so B uses its cost instead of a guess."""
    models = fit_incremental_models(toy_train, estimator="ridge")
    scores = predict_incremental_scores(models, toy_train)
    is_direct = (toy_train["action"] == "direct_D0_T2").to_numpy()
    np.testing.assert_allclose(
        scores.loc[is_direct, "predicted_agent_cost"],
        toy_train.loc[is_direct, "direct_agent_cost"],
    )


def test_fitting_refuses_test_rows(toy_core: pd.DataFrame) -> None:
    test_rows = toy_core[toy_core["split"] == "test"]
    with pytest.raises(ValueError, match="validation rows only"):
        fit_outcome_models(test_rows)
    with pytest.raises(ValueError, match="validation rows only"):
        fit_incremental_models(test_rows)
    with pytest.raises(ValueError, match="validation rows only"):
        fit_pairwise_models(test_rows)
    with pytest.raises(ValueError, match="validation rows only"):
        fit_cost_sensitive_classifier(test_rows, lam=0.1)


def test_fitting_accepts_validation_rows(toy_core: pd.DataFrame) -> None:
    """Cross-validation trains on train and validation questions together."""
    development = toy_core[toy_core["split"] != "test"]
    models = fit_outcome_models(development, estimator="ridge")
    _assert_scores(predict_action_scores(models, development), len(development))


def test_unknown_estimators_are_rejected(toy_train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown regressor"):
        fit_outcome_models(toy_train, estimator="not-a-model")
    with pytest.raises(ValueError, match="Unknown classifier"):
        fit_cost_sensitive_classifier(toy_train, lam=0.1, estimator="not-a-model")


def test_fit_functions_pass_settings_to_the_model(toy_train: pd.DataFrame) -> None:
    settings = {"max_depth": 3, "min_samples_leaf": 1}
    pairwise = fit_pairwise_models(toy_train, settings=settings)
    best = fit_cost_sensitive_classifier(toy_train, lam=0.1, settings=settings)
    outcome = fit_outcome_models(toy_train, settings=settings)
    for pipeline in (pairwise.classifier, best.classifier, outcome.brier):
        assert pipeline.named_steps["estimator"].max_depth == 3
        assert pipeline.named_steps["estimator"].min_samples_leaf == 1


@pytest.mark.parametrize(
    ("fit", "predict"),
    [
        (fit_outcome_models, predict_action_scores),
        (fit_incremental_models, predict_incremental_scores),
    ],
)
def test_option_methods_can_use_the_new_features(
    toy_train: pd.DataFrame, fit, predict
) -> None:
    models = fit(toy_train, new_features=True, estimator="ridge")
    first_model = next(
        value for value in vars(models).values() if hasattr(value, "predict")
    )
    assert set(NEW_FEATURE_COLUMNS) <= set(first_model.feature_names_in_)
    _assert_scores(predict(models, toy_train), len(toy_train))


@pytest.mark.parametrize(
    ("fit", "predict"),
    [
        (fit_pairwise_models, predict_pairwise_scores),
        (fit_cost_sensitive_classifier, predict_cost_sensitive_scores),
    ],
)
def test_question_methods_can_use_the_new_features(
    toy_train: pd.DataFrame, fit, predict
) -> None:
    models = fit(toy_train, lam=0.1, new_features=True)
    assert set(NEW_FEATURE_COLUMNS) <= set(models.classifier.feature_names_in_)
    _assert_scores(predict(models, toy_train), len(toy_train))


@pytest.mark.parametrize(
    ("fit", "predict"),
    [
        (fit_outcome_models, predict_action_scores),
        (fit_incremental_models, predict_incremental_scores),
        (partial(fit_pairwise_models, lam=0.1), predict_pairwise_scores),
        (
            partial(fit_cost_sensitive_classifier, lam=0.1),
            predict_cost_sensitive_scores,
        ),
    ],
)
def test_without_market_the_market_price_changes_nothing(
    toy_train: pd.DataFrame, fit, predict
) -> None:
    """With market=False, no method can see the market, in training or scoring."""
    moved = toy_train.copy()
    moved[MARKET_CSV_COLUMNS] = 1 - moved[MARKET_CSV_COLUMNS]
    before, after = (
        predict(fit(df, new_features=True, market=False), df)
        for df in (toy_train, moved)
    )
    pd.testing.assert_frame_equal(after, before)


def test_pairwise_needs_every_option(toy_train: pd.DataFrame) -> None:
    models = fit_pairwise_models(toy_train)
    one_option_missing = toy_train.drop(index=toy_train.index[1])
    with pytest.raises(ValueError, match="every option"):
        predict_pairwise_scores(models, one_option_missing)


def test_incremental_scoring_needs_a_direct_row_per_context(
    toy_core: pd.DataFrame, toy_train: pd.DataFrame
) -> None:
    """Before, a context without a direct row got NaN scores and no error."""
    models = fit_incremental_models(toy_train, estimator="ridge")
    validation = toy_core[toy_core["split"] == "validation"]
    no_direct = validation.drop(index=validation.index[0])
    assert (validation.loc[validation.index[0], "action"]) == "direct_D0_T2"
    with pytest.raises(ValueError, match="one direct action per context"):
        predict_incremental_scores(models, no_direct)
