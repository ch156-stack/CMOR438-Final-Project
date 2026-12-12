import numpy as np
import pytest
from sklearn.decomposition import PCA

from dsm_project.algorithms.registry import create_student_algorithm


def test_pca_matches_hand_computed_variance_and_projection():
    x = [[1, 3], [3, 4], [5, 3], [3, 2]]
    model = create_student_algorithm("svd_pca", n_components=1).fit(x)
    np.testing.assert_allclose(model.mean_, [3, 3])
    np.testing.assert_allclose(model.components_, [[1, 0]])
    np.testing.assert_allclose(model.explained_variance_, [8 / 3])
    np.testing.assert_allclose(model.explained_variance_ratio_, [0.8])
    np.testing.assert_allclose(model.transform(x).ravel(), [-2, 0, 2, 0])
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(x)), [[1, 3], [3, 3], [5, 3], [3, 3]]
    )


def test_pca_matches_trusted_projection_up_to_component_signs():
    x = [[1, 4, 0], [2, 2, 1], [3, 1, 5], [5, 6, 2], [6, 4, -1]]
    validation = [[2, 5, 1], [7, 3, 4]]
    model = create_student_algorithm("svd_pca", n_components=2).fit(x)
    reference = PCA(n_components=2, svd_solver="full").fit(x)
    np.testing.assert_allclose(
        model.components_ @ model.components_.T, np.eye(2), atol=1e-12
    )
    np.testing.assert_allclose(
        model.explained_variance_ratio_, reference.explained_variance_ratio_
    )
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(validation)),
        reference.inverse_transform(reference.transform(validation)),
    )
    complete = create_student_algorithm("svd_pca", n_components=3).fit(x)
    np.testing.assert_allclose(
        complete.inverse_transform(complete.transform(validation)), validation
    )


def test_pca_rejects_constant_data():
    with pytest.raises(ValueError, match="nonzero total variance"):
        create_student_algorithm("svd_pca").fit([[1, 2], [1, 2]])
