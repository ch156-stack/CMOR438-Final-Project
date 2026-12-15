"""Project-owned algorithms and explicit trusted-library adapters."""

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.registry import (
    STUDENT_ALGORITHMS,
    create_student_algorithm,
    registered_student_algorithms,
)

__all__ = [
    "STUDENT_ALGORITHMS",
    "BatchLinearRegressor",
    "create_student_algorithm",
    "registered_student_algorithms",
]
