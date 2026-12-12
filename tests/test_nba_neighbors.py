import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from dsm_project.algorithms.registry import create_student_algorithm


def test_neighbors_match_hand_calculation_and_reference():
    x = [[0, 0], [1, 0], [3, 1], [5, 1], [8, 1]]
    y = ["bottom", "bottom", "middle", "top", "top"]
    query = [[0.25, 0], [7, 1]]
    model = create_student_algorithm("nearest_neighbors", n_neighbors=3).fit(x, y)
    reference = KNeighborsClassifier(n_neighbors=3, metric="euclidean").fit(x, y)
    expected = [[2 / 3, 1 / 3, 0], [0, 1 / 3, 2 / 3]]
    np.testing.assert_allclose(model.predict_proba(query), expected)
    np.testing.assert_allclose(
        model.predict_proba(query), reference.predict_proba(query)
    )
    np.testing.assert_array_equal(model.predict(query), reference.predict(query))


def test_distance_ties_prefer_earlier_training_rows():
    model = create_student_algorithm("nearest_neighbors", n_neighbors=1).fit(
        [[2], [0]], ["top", "bottom"]
    )
    np.testing.assert_array_equal(model.predict([[1]]), ["top"])


def test_vote_ties_prefer_first_sorted_class():
    model = create_student_algorithm("nearest_neighbors", n_neighbors=2).fit(
        [[2], [0]], ["top", "bottom"]
    )
    np.testing.assert_allclose(model.predict_proba([[1]]), [[0.5, 0.5]])
    np.testing.assert_array_equal(model.predict([[1]]), ["bottom"])


def test_neighbor_count_cannot_exceed_training_size():
    with pytest.raises(ValueError, match="n_neighbors"):
        create_student_algorithm("nearest_neighbors", n_neighbors=2).fit([[1]], ["top"])
