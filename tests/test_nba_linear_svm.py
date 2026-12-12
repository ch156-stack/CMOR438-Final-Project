import numpy as np
import pytest
from sklearn.svm import LinearSVC

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.linear_svm import _fit_binary_svm


def test_binary_svm_matches_hand_computed_hinge_solution():
    design = np.array([[-1.0, 1.0], [1.0, 1.0]])
    signs = np.array([-1, 1])
    # Both points lie inside the margin when C=1/4, so both dual values equal C.
    weights = _fit_binary_svm(design, signs, 0.25, 5, 1e-9)
    np.testing.assert_allclose(weights, [0.5, 0])
    np.testing.assert_allclose(
        np.maximum(0, 1 - signs * (design @ weights)), [0.5, 0.5]
    )


def test_registered_multiclass_svm_matches_reference_on_separable_data():
    x = [[-3, 0], [-2, 0], [0, 2], [0, 3], [2, 0], [3, 0]]
    labels = ["bottom", "bottom", "middle", "middle", "top", "top"]
    model = create_student_algorithm("linear_svm", C=1).fit(x, labels)
    reference = LinearSVC(
        C=1, loss="hinge", dual=True, random_state=438, tol=1e-10, max_iter=10000
    ).fit(x, labels)
    np.testing.assert_array_equal(model.predict(x), labels)
    np.testing.assert_array_equal(model.predict(x), reference.predict(x))
    np.testing.assert_allclose(
        model.decision_function(x), reference.decision_function(x), atol=2e-6
    )


def test_svm_rejects_nonconverged_fit():
    model = create_student_algorithm("linear_svm", C=1, max_iter=1, tol=1e-12)
    with pytest.raises(RuntimeError, match="did not converge"):
        model.fit([[1], [2], [3]], ["a", "b", "b"])
