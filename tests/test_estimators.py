"""Unit tests for the estimator factories in estimators.py."""

import numpy as np
import pandas as pd
import pytest

from mlproject.estimators import make_classifier, make_regressor


@pytest.fixture
def sample_features() -> pd.DataFrame:
    """Small mixed-type feature table for smoke-testing estimators."""
    return pd.DataFrame(
        {
            "source": ["market", "news", "market", "news", "market", "news"],
            "signal": [0.1, 0.8, 0.3, 0.6, 0.2, 0.9],
        }
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": 0},
        {"max_depth": -1},
        {"max_depth": 2.5},
        {"min_samples_leaf": 0},
        {"min_samples_leaf": -1},
        {"min_samples_leaf": 1.5},
    ],
)
def test_decision_tree_rejects_invalid_parameters(kwargs):

    with pytest.raises(ValueError, match="positive integers"):
        make_classifier("decision_tree", **kwargs)


@pytest.mark.parametrize(
    "factory",
    [make_regressor, make_classifier],
)
def test_unseen_categories_are_handled(factory, sample_features):
    if factory is make_regressor:
        model = factory(
            "ridge",
            categorical_columns=["source"],
        )
        target = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.9])
    else:
        model = factory(
            "decision_tree",
            categorical_columns=["source"],
            min_samples_leaf=1,
        )
        target = np.array(["direct", "routed", "direct", "routed", "direct", "routed"])

    model.fit(sample_features, target)

    new_data = sample_features.copy()
    new_data.loc[0, "source"] = "academic"

    predictions = (
        model.predict(new_data)
        if factory is make_regressor
        else model.predict_proba(new_data)
    )

    assert np.isfinite(predictions).all()


def test_random_forest_regressor_fits_and_predicts(
    sample_features: pd.DataFrame,
) -> None:
    model = make_regressor("random_forest", seed=5, categorical_columns=["source"])
    target = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.9])

    model.fit(sample_features, target)
    predictions = model.predict(sample_features)

    assert predictions.shape == (len(sample_features),)
    assert np.isfinite(predictions).all()


def test_ridge_regressor_fits_and_predicts(sample_features: pd.DataFrame) -> None:
    model = make_regressor("ridge", categorical_columns=["source"])
    target = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.9])

    model.fit(sample_features, target)
    predictions = model.predict(sample_features)

    assert predictions.shape == (len(sample_features),)
    assert np.isfinite(predictions).all()


def test_gradient_boosting_regressor_fits_and_predicts(
    sample_features: pd.DataFrame,
) -> None:
    model = make_regressor(
        "gradient_boosting",
        seed=5,
        categorical_columns=["source"],
        n_estimators=10,
        max_depth=1,
    )
    target = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.9])

    model.fit(sample_features, target)
    predictions = model.predict(sample_features)

    assert predictions.shape == (len(sample_features),)
    assert np.isfinite(predictions).all()
    assert model.named_steps["estimator"].max_depth == 1


def test_mlp_regressor_fits_scaled_and_is_reproducible(
    sample_features: pd.DataFrame,
) -> None:
    target = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.9])
    predictions = []
    for _ in range(2):
        model = make_regressor("mlp", seed=5, categorical_columns=["source"])
        model.fit(sample_features, target)
        predictions.append(model.predict(sample_features))

    assert predictions[0].shape == (len(sample_features),)
    assert np.isfinite(predictions[0]).all()
    np.testing.assert_allclose(predictions[0], predictions[1])
    scaler = model.named_steps["preprocessor"].named_transformers_["remainder"]
    np.testing.assert_allclose(scaler.mean_, sample_features["signal"].mean())


def test_multi_output_ridge_predicts_two_targets(
    sample_features: pd.DataFrame,
) -> None:
    model = make_regressor("multi_output", categorical_columns=["source"])
    targets = np.column_stack(
        ([0.1, 0.8, 0.2, 0.7, 0.15, 0.9], [0.01, 0.04, 0.02, 0.03, 0.015, 0.06])
    )

    model.fit(sample_features, targets)
    predictions = model.predict(sample_features)

    assert predictions.shape == (len(sample_features), 2)
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize("name", ["random_forest", "decision_tree"])
def test_classifier_factories_fit_and_return_probabilities(
    name: str, sample_features: pd.DataFrame
) -> None:
    model = make_classifier(
        name,
        seed=5,
        categorical_columns=["source"],
        max_depth=2,
        min_samples_leaf=1,
    )
    labels = np.array(["direct", "routed", "direct", "routed", "direct", "routed"])

    model.fit(sample_features, labels)
    probabilities = model.predict_proba(sample_features)

    assert probabilities.shape == (len(sample_features), 2)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_unknown_regressor_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown regressor"):
        make_regressor("not-a-regressor")


def test_unknown_classifier_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown classifier"):
        make_classifier("not-a-classifier")


def test_decision_tree_rejects_invalid_size_parameters() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        make_classifier("decision_tree", max_depth=0)
    with pytest.raises(ValueError, match="must be positive"):
        make_classifier("decision_tree", min_samples_leaf=0)


def test_random_forest_is_reproducible(sample_features):

    target = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.9])

    model_1 = make_regressor(
        "random_forest",
        seed=42,
        categorical_columns=["source"],
    )

    model_2 = make_regressor(
        "random_forest",
        seed=42,
        categorical_columns=["source"],
    )

    model_1.fit(sample_features, target)
    model_2.fit(sample_features, target)

    pred_1 = model_1.predict(sample_features)
    pred_2 = model_2.predict(sample_features)

    np.testing.assert_allclose(pred_1, pred_2)


def test_ridge_scales_numeric_features(sample_features):

    model = make_regressor(
        "ridge",
        categorical_columns=["source"],
    )

    target = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.9])

    model.fit(sample_features, target)

    preprocessor = model.named_steps["preprocessor"]

    scaler = preprocessor.named_transformers_["remainder"]

    np.testing.assert_allclose(
        scaler.mean_,
        sample_features["signal"].mean(),
    )


def test_random_forest_classifier_has_no_depth_limit_by_default() -> None:
    forest = make_classifier("random_forest").named_steps["estimator"]
    assert forest.max_depth is None
    assert forest.min_samples_leaf == 3


@pytest.mark.parametrize(
    ("factory", "name", "settings"),
    [
        (make_classifier, "random_forest", {"max_depth": 4, "min_samples_leaf": 2}),
        (make_classifier, "decision_tree", {"max_depth": None}),
        (make_regressor, "random_forest", {"max_depth": 3, "min_samples_leaf": 8}),
        (make_regressor, "ridge", {"alpha": 10.0}),
        (make_regressor, "mlp", {"alpha": 10.0, "hidden_layer_sizes": (4,)}),
    ],
)
def test_settings_reach_the_estimator(factory, name, settings) -> None:
    estimator = factory(name, **settings).named_steps["estimator"]
    for key, value in settings.items():
        assert getattr(estimator, key) == value
