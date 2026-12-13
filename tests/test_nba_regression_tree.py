import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeRegressor

from dsm_project.algorithms.registry import create_student_algorithm


def test_regression_tree_reduces_squared_error_and_matches_reference():
    x = [[0], [1], [2], [3]]
    y = [20, 22, 38, 40]
    settings = {"max_depth": 1, "min_samples_leaf": 1}
    model = create_student_algorithm("squared_error_tree", **settings).fit(x, y)
    reference = DecisionTreeRegressor(**settings).fit(x, y)
    queries = [[0], [1.5], [2], [4]]
    assert model.tree_.threshold == pytest.approx(1.5)
    forecasts = model.predict(queries)
    np.testing.assert_allclose(forecasts, [21, 21, 39, 39])
    np.testing.assert_allclose(forecasts, reference.predict(queries))
    assert np.sum((model.predict(x) - y) ** 2) == pytest.approx(4)


def test_regression_tree_respects_depth_and_leaf_size():
    for settings in ({"max_depth": 0}, {"min_samples_leaf": 3}):
        model = create_student_algorithm("squared_error_tree", **settings)
        model.fit([[0], [1], [2], [3]], [20, 22, 38, 40])
        assert model.tree_.feature is None
        np.testing.assert_allclose(model.predict([[0], [3]]), [30, 30])


def test_regression_tree_rejects_invalid_and_unfitted_inputs():
    model = create_student_algorithm("squared_error_tree")
    with pytest.raises(NotFittedError):
        model.predict([[0]])
    with pytest.raises(ValueError):
        model.fit([[0], [np.nan]], [1, 2])
    model.fit([[0], [1]], [1, 2])
    with pytest.raises(ValueError, match="features"):
        model.predict([[0, 1]])
