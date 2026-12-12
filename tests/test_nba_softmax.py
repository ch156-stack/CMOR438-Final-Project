import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.softmax import softmax_loss_gradient


def test_softmax_loss_and_gradient_match_analytic_example():
    design = np.array([[2.0, 1.0]])
    targets = np.array([1])
    weights = np.zeros((2, 3))
    loss, gradient = softmax_loss_gradient(design, targets, weights, 0.1)
    difference = np.array([1, -2, 1]) / 3
    assert loss == pytest.approx(np.log(3))
    np.testing.assert_allclose(gradient, np.outer(design[0], difference))


def test_softmax_penalized_gradient_matches_finite_differences():
    design = np.array([[2.0, 1.0], [-1.0, 1.0]])
    targets = np.array([1, 0])
    weights = np.array([[0.8, -0.7, 0.2], [0.5, 0.0, -0.1]])
    _, gradient = softmax_loss_gradient(design, targets, weights, 0.3)
    for index in np.ndindex(weights.shape):
        offset = np.zeros_like(weights)
        offset[index] = 1e-5
        upper, _ = softmax_loss_gradient(design, targets, weights + offset, 0.3)
        lower, _ = softmax_loss_gradient(design, targets, weights - offset, 0.3)
        assert gradient[index] == pytest.approx((upper - lower) / 2e-5, abs=1e-8)


def test_registered_softmax_matches_trusted_probabilities():
    features = np.array([[-2, 0], [-1, 1], [0, 0], [0, -1], [1, 1], [2, 0]])
    targets = np.array(["bottom", "bottom", "middle", "middle", "top", "top"])
    alpha = 0.1
    model = create_student_algorithm("softmax", alpha=alpha).fit(features, targets)
    reference = LogisticRegression(C=1 / (len(features) * alpha), tol=1e-12).fit(
        features, targets
    )
    evaluation = np.array([[-1, -1], [0.1, 0], [1, 2]])
    np.testing.assert_array_equal(model.classes_, reference.classes_)
    np.testing.assert_allclose(model.predict_proba(evaluation).sum(axis=1), 1)
    np.testing.assert_allclose(
        model.predict_proba(evaluation), reference.predict_proba(evaluation), atol=1e-7
    )
    np.testing.assert_array_equal(
        model.predict(evaluation), reference.predict(evaluation)
    )
