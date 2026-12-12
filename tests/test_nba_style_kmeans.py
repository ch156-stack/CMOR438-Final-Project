import numpy as np
import pytest
from sklearn.cluster import KMeans

from dsm_project.algorithms.registry import create_student_algorithm


def test_kmeans_matches_hand_computed_centroids_and_matched_reference():
    x = [[0], [2], [8], [10]]
    starts = [[0], [10]]
    model = create_student_algorithm(
        "lloyd_kmeans", n_clusters=2, initial_centers=starts
    ).fit(x)
    reference = KMeans(n_clusters=2, init=starts, n_init=1, tol=0).fit(x)
    np.testing.assert_allclose(model.cluster_centers_, [[1], [9]])
    assert model.inertia_ == pytest.approx(4)
    np.testing.assert_allclose(model.cluster_centers_, reference.cluster_centers_)
    np.testing.assert_array_equal(model.predict(x), reference.predict(x))
    np.testing.assert_array_equal(model.predict(x), model.labels_)


def test_kmeans_recovers_empty_cluster_and_repeats_seed():
    x = [[0], [2], [8], [10]]
    recovered = create_student_algorithm(
        "lloyd_kmeans", n_clusters=2, initial_centers=[[0], [0]]
    ).fit(x)
    np.testing.assert_allclose(recovered.cluster_centers_, [[1], [9]])
    first = create_student_algorithm("lloyd_kmeans", n_clusters=2).fit(x)
    second = create_student_algorithm("lloyd_kmeans", n_clusters=2).fit(x)
    np.testing.assert_array_equal(first.initial_centers_, second.initial_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)


def test_kmeans_requires_enough_distinct_points():
    with pytest.raises(ValueError, match="distinct rows"):
        create_student_algorithm("lloyd_kmeans", n_clusters=2).fit([[1], [1]])
