"""Common public API checks for the project estimators."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from dsm_project.algorithms.registry import create_student_algorithm

_FEATURES = np.array(
    [[-3, 0], [-2, 1], [-1, -1], [0, 0], [1, 2], [2, -1], [3, 1], [4, 0], [5, -1]],
    dtype=float,
)
_LABELS = np.repeat(["bottom", "middle", "top"], 3)
_RESPONSES = 35 + 3 * _FEATURES[:, 0] + _FEATURES[:, 1]


@pytest.mark.parametrize(
    ("name", "settings", "task"),
    [
        ("batch_linear_regression", {}, "regression"),
        ("ridge_wins", {}, "regression"),
        ("squared_error_tree", {"min_samples_leaf": 2}, "regression"),
        ("softmax", {}, "classification"),
        ("compact_neural", {}, "classification"),
        ("nearest_neighbors", {"n_neighbors": 3}, "classification"),
        ("gini_tree", {"min_samples_leaf": 2}, "classification"),
        ("bagged_tree", {"n_estimators": 8, "min_samples_leaf": 2}, "classification"),
        ("random_forest", {"n_estimators": 8, "min_samples_leaf": 2}, "classification"),
        ("linear_svm", {}, "margin"),
        ("lloyd_kmeans", {"n_clusters": 2}, "cluster"),
        ("dbscan", {"eps": 2.0, "min_samples": 2}, "density"),
        ("svd_pca", {"n_components": 1}, "projection"),
    ],
)
def test_public_estimator_contract(name, settings, task):
    estimator = create_student_algorithm(name, **settings)
    method = {
        "classification": "predict_proba",
        "margin": "decision_function",
        "density": "assign_to_core",
        "projection": "transform",
    }.get(task, "predict")
    output = getattr(estimator, method)
    query = _FEATURES[:2]
    with pytest.raises((NotFittedError, RuntimeError)):
        output(query)

    arguments = (
        (_RESPONSES,)
        if task == "regression"
        else (_LABELS,)
        if task in {"classification", "margin"}
        else ()
    )
    with pytest.raises(ValueError):
        invalid = _FEATURES.copy()
        invalid[0, 0] = np.nan
        estimator.fit(invalid, *arguments)
    if arguments:
        with pytest.raises(ValueError):
            estimator.fit(_FEATURES, arguments[0][:-1])

    assert estimator.fit(_FEATURES, *arguments) is estimator
    assert estimator.n_features_in_ == _FEATURES.shape[1]
    with pytest.raises(ValueError):
        output([[0.0]])
    result = output(query)
    width = {"classification": 3, "margin": 3, "projection": 1}.get(task)
    assert result.shape == ((len(query), width) if width else (len(query),))
    assert np.isfinite(result).all()

    if task == "classification":
        np.testing.assert_allclose(result.sum(axis=1), 1)
        assert np.all((result >= 0) & (result <= 1))
    if task in {"classification", "margin"}:
        np.testing.assert_array_equal(
            estimator.predict(query), estimator.classes_[result.argmax(axis=1)]
        )
