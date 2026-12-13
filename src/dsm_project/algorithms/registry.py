"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.bagging import BaggedTreeClassifier
from dsm_project.algorithms.student.dbscan import DensityClusterer
from dsm_project.algorithms.student.forest import RandomForestClassifier
from dsm_project.algorithms.student.kmeans import LloydKMeans
from dsm_project.algorithms.student.linear_svm import LinearSVMClassifier
from dsm_project.algorithms.student.neighbors import NearestNeighborsClassifier
from dsm_project.algorithms.student.neural import CompactNeuralClassifier
from dsm_project.algorithms.student.pca import SVDPrincipalComponents
from dsm_project.algorithms.student.regression_tree import SquaredErrorTreeRegressor
from dsm_project.algorithms.student.ridge import RidgeWinsRegressor
from dsm_project.algorithms.student.softmax import SoftmaxClassifier
from dsm_project.algorithms.student.tree import GiniTreeClassifier

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "ridge_wins": RidgeWinsRegressor,
    "softmax": SoftmaxClassifier,
    "gini_tree": GiniTreeClassifier,
    "squared_error_tree": SquaredErrorTreeRegressor,
    "bagged_tree": BaggedTreeClassifier,
    "random_forest": RandomForestClassifier,
    "nearest_neighbors": NearestNeighborsClassifier,
    "linear_svm": LinearSVMClassifier,
    "compact_neural": CompactNeuralClassifier,
    "lloyd_kmeans": LloydKMeans,
    "dbscan": DensityClusterer,
    "svd_pca": SVDPrincipalComponents,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
