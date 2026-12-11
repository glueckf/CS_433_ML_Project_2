"""Estimator factories used by the four methods.

A method decides what target to learn. This module decides which
scikit-learn model learns it, with shared preprocessing for mixed features.

Every model type has its default settings in ``REGRESSOR_DEFAULTS`` or
``CLASSIFIER_DEFAULTS``. Callers override single settings by passing them as
keyword arguments, for example ``make_regressor("ridge", alpha=10.0)``. That
is how cross-validation tries different model sizes.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

REGRESSOR_DEFAULTS = {
    "random_forest": {"n_estimators": 150, "min_samples_leaf": 5},
    # Shallow trees and a conservative learning rate keep boosting useful on
    # this project's small number of independent question contexts.
    "gradient_boosting": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_samples_leaf": 5,
    },
    "ridge": {"alpha": 1.0},
    # A small neural net with one hidden layer (#43). lbfgs is the solver
    # sklearn recommends for small data. With little weight penalty it needs
    # far more than the default 200 steps to converge on our data.
    "mlp": {
        "hidden_layer_sizes": (16,),
        "solver": "lbfgs",
        "alpha": 1.0,
        "max_iter": 5_000,
    },
    # Ridge natively accepts multiple target columns. Method A can therefore
    # fit one pipeline for Brier and cost; Ridge still estimates one coefficient
    # set per output rather than learning a dependency between the outputs.
    "multi_output": {"alpha": 1.0},
}
# Both classifiers weight the options by how rare they are as the best one.
# Otherwise they mostly predict whichever option is best most often.
CLASSIFIER_DEFAULTS = {
    "random_forest": {
        "n_estimators": 150,
        "max_depth": None,
        "min_samples_leaf": 3,
        "class_weight": "balanced",
    },
    # Kept shallow, so the tree stays readable and doesn't overfit.
    "decision_tree": {
        "max_depth": 2,
        "min_samples_leaf": 10,
        "class_weight": "balanced",
    },
}


def _preprocessor(
    categorical_columns: Sequence[str], scale_numeric: bool
) -> ColumnTransformer:
    """Build shared preprocessing for categorical and numeric features.

    Args:
        categorical_columns: Feature names to one-hot encode. Unlisted
            columns pass through, or are scaled when ``scale_numeric`` is true.
        scale_numeric: Whether to standardize the non-categorical columns.

    Returns:
        An unfitted ``ColumnTransformer``. Unknown categorical values at
        prediction time are ignored by the encoder.
    """
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                list(categorical_columns),
            ),
        ],
        remainder=StandardScaler() if scale_numeric else "passthrough",
    )


def _settings(defaults: dict[str, dict], kind: str, name: str, overrides: dict):
    """Return the default settings of model type ``name`` with ``overrides``.

    Raises:
        ValueError: If ``name`` is unknown, or a tree size setting is not a
            positive integer. ``max_depth=None`` means no depth limit.
    """
    if name not in defaults:
        raise ValueError(f"Unknown {kind} {name!r}; choose one of {sorted(defaults)}.")
    settings = {**defaults[name], **overrides}
    for key in ("max_depth", "min_samples_leaf"):
        if key not in settings or (key == "max_depth" and settings[key] is None):
            continue
        value = settings[key]
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(
                "max_depth and min_samples_leaf must be positive integers."
            )
    return settings


def make_regressor(
    name: str = "random_forest",
    *,
    seed: int = 42,
    categorical_columns: Sequence[str] = (),
    **settings,
) -> Pipeline:
    """Build a regression pipeline.

    The returned pipeline predicts one continuous target, or multiple targets
    when ``name="multi_output"``.

    Args:
        name: ``"random_forest"``, ``"gradient_boosting"``, ``"ridge"``,
            ``"mlp"`` or ``"multi_output"``. The multi-output option is a
            Ridge model that can be fitted with a two-column target matrix.
        seed: Random seed used by estimators that use randomness.
        categorical_columns: Feature names to one-hot encode before fitting.
        **settings: Overrides for ``REGRESSOR_DEFAULTS[name]``, passed on to
            the scikit-learn estimator.

    Returns:
        An unfitted scikit-learn pipeline with preprocessing and regressor.

    Raises:
        ValueError: If ``name`` is not a supported regressor.
    """
    settings = _settings(REGRESSOR_DEFAULTS, "regressor", name, settings)
    if name == "random_forest":
        estimator = RandomForestRegressor(**settings, random_state=seed, n_jobs=-1)
        scale_numeric = False
    elif name == "gradient_boosting":
        estimator = GradientBoostingRegressor(**settings, random_state=seed)
        scale_numeric = False
    elif name == "mlp":
        # Like Ridge, the net's weight penalty assumes features on one scale.
        estimator = MLPRegressor(**settings, random_state=seed)
        scale_numeric = True
    else:
        # Ridge handles one target as usual and also supports multiple target
        # columns in a single fit, which is used by the outcome method.
        estimator = Ridge(**settings)
        scale_numeric = True

    return Pipeline(
        [
            ("preprocessor", _preprocessor(categorical_columns, scale_numeric)),
            ("estimator", estimator),
        ]
    )


def make_classifier(
    name: str = "random_forest",
    *,
    seed: int = 42,
    categorical_columns: Sequence[str] = (),
    **settings,
) -> Pipeline:
    """Build a classification pipeline for action labels or pairwise wins.

    Args:
        name: ``"random_forest"`` or ``"decision_tree"``.
        seed: Random seed used by estimators that use randomness.
        categorical_columns: Feature names to one-hot encode before fitting.
        **settings: Overrides for ``CLASSIFIER_DEFAULTS[name]``, passed on to
            the scikit-learn estimator.

    Returns:
        An unfitted scikit-learn pipeline with preprocessing and classifier.

    Raises:
        ValueError: If the estimator name is unknown or a tree size setting
            is not a positive integer.
    """
    settings = _settings(CLASSIFIER_DEFAULTS, "classifier", name, settings)
    if name == "random_forest":
        estimator = RandomForestClassifier(**settings, random_state=seed, n_jobs=-1)
    else:
        estimator = DecisionTreeClassifier(**settings, random_state=seed)

    return Pipeline(
        [
            ("preprocessor", _preprocessor(categorical_columns, scale_numeric=False)),
            ("estimator", estimator),
        ]
    )
