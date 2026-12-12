import numpy as np
import pytest

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.neural import neural_loss_gradient


def test_backpropagation_matches_finite_differences_for_all_layers():
    x = np.array([[1.0, -0.25], [-0.5, 1.0], [0, 0.5]])
    targets = np.array([0, 1, 2])
    rng = np.random.default_rng(438)
    parameters = tuple(rng.normal(size=shape) for shape in [(2, 2), (2,), (2, 3), (3,)])
    _, gradients = neural_loss_gradient(x, targets, parameters, 0.05)

    for parameter, gradient in zip(parameters, gradients, strict=True):
        for index in np.ndindex(parameter.shape):
            initial = parameter[index]
            parameter[index] = initial + 1e-5
            upper, _ = neural_loss_gradient(x, targets, parameters, 0.05)
            parameter[index] = initial - 1e-5
            lower, _ = neural_loss_gradient(x, targets, parameters, 0.05)
            parameter[index] = initial
            assert gradient[index] == pytest.approx((upper - lower) / 2e-5, abs=1e-8)


def test_registered_neural_network_learns_xor_and_repeats_with_same_seed():
    x = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    labels = ["same", "different", "different", "same"]
    settings = {"width": 4, "alpha": 0.01, "random_state": 438}
    model = create_student_algorithm("compact_neural", **settings).fit(x, labels)
    repeated = create_student_algorithm("compact_neural", **settings).fit(x, labels)
    np.testing.assert_array_equal(model.predict(x), labels)
    np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1)
    np.testing.assert_array_equal(model.predict_proba(x), repeated.predict_proba(x))
