"""Estimator factories used by the policy-learning formulations.

The policy module decides what target to learn. This module decides which
scikit-learn estimator learns it, with shared preprocessing for mixed features.
"""

from __future__ import annotations  # usefull before python 3.14

from collections.abc import Sequence
from numbers import Integral

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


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


def make_regressor(
    name: str = "random_forest",
    *,
    seed: int = 42,
    categorical_columns: Sequence[str] = (),
):
    """Build a regression pipeline.

    Supported ``name`` values are ``"random_forest"`` and ``"ridge"``. The
    returned object can predict one continuous target such as Brier, cost, or
    an incremental change.

    Args:
        name: ``"random_forest"`` or ``"ridge"``.
        seed: Random seed used by estimators that use randomness.
        categorical_columns: Feature names to one-hot encode before fitting.

    Returns:
        An unfitted scikit-learn pipeline with preprocessing and regressor.

    Raises:
        ValueError: If ``name`` is not a supported regressor.
    """
    if name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        )
        scale_numeric = False
    elif name == "ridge":
        estimator = Ridge(alpha=1.0)
        scale_numeric = True
    else:
        raise ValueError(
            f"Unknown regressor {name!r}; choose 'random_forest' or 'ridge'."
        )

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
    max_depth: int = 2,
    min_samples_leaf: int = 10,
):
    """Build a classification pipeline for action labels or pairwise wins.

    Supported ``name`` values are ``"random_forest"`` and
    ``"decision_tree"``. Decision trees are kept shallow by default for
    interpretability and to limit overfitting.

    Args:
        name: ``"random_forest"`` or ``"decision_tree"``.
        seed: Random seed used by estimators that use randomness.
        categorical_columns: Feature names to one-hot encode before fitting.
        max_depth: Maximum tree depth for either classifier. ``None`` is not
            accepted; use a positive integer to bound model complexity.
        min_samples_leaf: Minimum leaf size for either classifier.

    Returns:
        An unfitted scikit-learn pipeline with preprocessing and classifier.

    Raises:
        ValueError: If the estimator name is unknown or either tree-size
            parameter is not a positive integer.
    """
    if (
        not isinstance(max_depth, Integral)
        or isinstance(max_depth, bool)
        or max_depth < 1
        or not isinstance(min_samples_leaf, Integral)
        or isinstance(min_samples_leaf, bool)
        or min_samples_leaf < 1
    ):
        raise ValueError("max_depth and min_samples_leaf must be positive integers.")

    if name == "random_forest":
        # Apply both capacity controls here too, so callers can tune the
        # random forest with the same arguments used for the decision tree.
        # Class balancing gives rare optimal-action labels more influence;
        # this reduces majority-label bias, while changing the objective from
        # raw training accuracy to class-balanced accuracy.
        estimator = RandomForestClassifier(
            n_estimators=150,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "decision_tree":
        # Use the same class-balanced label objective as the forest above.
        estimator = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=seed,
        )
    else:
        raise ValueError(
            f"Unknown classifier {name!r}; choose 'random_forest' or 'decision_tree'."
        )

    return Pipeline(
        [
            ("preprocessor", _preprocessor(categorical_columns, scale_numeric=False)),
            ("estimator", estimator),
        ]
    )


# TODO: Add a gradient-boosted estimator
# TODO: Add a low-capacity multi-output estimator
