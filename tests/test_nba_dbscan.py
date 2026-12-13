import numpy as np
import pytest
from sklearn.cluster import DBSCAN
from sklearn.exceptions import NotFittedError

from dsm_project.algorithms.registry import create_student_algorithm


def test_dbscan_matches_hand_computed_core_border_and_noise():
    x = np.array([0, 1, 2, 3, 9, 10, 11, 12, 20]).reshape(-1, 1)
    settings = {"eps": 1.0, "min_samples": 3}
    model = create_student_algorithm("dbscan", **settings)
    np.testing.assert_array_equal(model.fit_predict(x), [0, 0, 0, 0, 1, 1, 1, 1, -1])
    np.testing.assert_array_equal(model.core_sample_indices_, [1, 2, 5, 6])
    reference = DBSCAN(**settings).fit(x)
    np.testing.assert_array_equal(model.labels_, reference.labels_)
    np.testing.assert_array_equal(
        model.core_sample_indices_, reference.core_sample_indices_
    )
    np.testing.assert_array_equal(model.assign_to_core([[0], [11.5], [20]]), [0, 1, -1])
    np.testing.assert_array_equal(model.fit_predict(x), reference.labels_)


def test_dbscan_all_noise_and_unfitted_assignment():
    model = create_student_algorithm("dbscan", eps=0.1, min_samples=2)
    with pytest.raises(NotFittedError):
        model.assign_to_core([[0]])
    model.fit([[0], [1]])
    assert model.components_.shape == (0, 1)
    np.testing.assert_array_equal(model.assign_to_core([[0], [1]]), [-1, -1])


@pytest.mark.parametrize("settings", [{"eps": 0}, {"min_samples": 0}])
def test_dbscan_rejects_invalid_settings(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        create_student_algorithm("dbscan", **settings).fit([[1], [2]])
