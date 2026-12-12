"""Uniform-vote nearest-neighbors classification."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class NearestNeighborsClassifier(ClassifierMixin, BaseEstimator):
    """Estimate class probabilities using Euclidean neighbors.

    Equal distances prefer earlier training rows. Equal vote counts prefer
    the first class in sorted order.
    """

    def __init__(self, *, n_neighbors: int = 9):
        self.n_neighbors = n_neighbors

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        x, y = validate_data(self, features, targets, dtype=float)
        if not isinstance(self.n_neighbors, int) or not 1 <= self.n_neighbors <= len(x):
            raise ValueError(
                "n_neighbors must be an integer from 1 to the training size"
            )
        self.classes_, self.encoded_targets_ = np.unique(y, return_inverse=True)
        self.training_features_ = x.copy()
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray:
        check_is_fitted(self, "training_features_")
        x = validate_data(self, features, reset=False, dtype=float)
        probabilities = np.empty((len(x), len(self.classes_)))
        for index, row in enumerate(x):
            squared_distances = np.sum((self.training_features_ - row) ** 2, axis=1)
            neighbors = np.argsort(squared_distances, kind="stable")[: self.n_neighbors]
            counts = np.bincount(
                self.encoded_targets_[neighbors], minlength=len(self.classes_)
            )
            probabilities[index] = counts / self.n_neighbors
        return probabilities

    def predict(self, features: ArrayLike) -> NDArray:
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]
