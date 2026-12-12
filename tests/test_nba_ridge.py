"""Analytic and differential tests for the registered ridge estimator."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from dsm_project.algorithms.registry import create_student_algorithm


def test_ridge_has_expected_slope_and_unpenalized_intercept() -> None:
    model = create_student_algorithm("ridge_wins", alpha=2.0)
    model.fit([[1], [3]], [10, 14])
    # Centered x is [-1, 1], so the slope is 4 / (2 + 2) = 1.
    assert model.coef_ == pytest.approx([1])
    assert model.intercept_ == pytest.approx(10)
    assert model.predict([[4]]) == pytest.approx([14])


def test_ridge_matches_reference_on_collinear_features() -> None:
    x = np.array([[1, 2, 1], [4, 8, 2], [6, 12, 0], [7, 14, 3]])
    y = [35, 40, 51, 55]
    query = [[2, 4, 2], [5, 10, 1]]
    model = create_student_algorithm("ridge_wins", alpha=3.0).fit(x, y)
    reference = Ridge(alpha=3.0).fit(x, y)
    np.testing.assert_allclose(model.predict(query), reference.predict(query))
    np.testing.assert_allclose(model.fit(x, y).predict(query), reference.predict(query))


def test_ridge_validates_fit_and_prediction() -> None:
    model = create_student_algorithm("ridge_wins")
    with pytest.raises(RuntimeError, match="fit"):
        model.predict([[1]])
    with pytest.raises(ValueError, match="positive"):
        create_student_algorithm("ridge_wins", alpha=0).fit([[1]], [20])
    with pytest.raises(ValueError, match="one value"):
        model.fit([[1], [2]], [20])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[np.nan]], [20])
    model.fit([[1], [2]], [20, 24])
    with pytest.raises(ValueError, match="shape"):
        model.predict([[1, 2]])
