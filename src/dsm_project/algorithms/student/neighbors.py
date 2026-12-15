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

    Parameters
    ----------
    n_neighbors : int
        Number of neighbors used for probability voting.

    Attributes
    ----------
    classes_ : ndarray
        Sorted labels in probability column order.
    training_features_, encoded_targets_ : ndarray
        Training features and class indices used for voting.
    """

    def __init__(self, *, n_neighbors: int = 9) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the training rows and their encoded labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        targets : array-like of shape (n_samples,)
            One class label per row.

        Returns
        -------
        self : NearestNeighborsClassifier
            Fitted estimator.
        """
        x, y = validate_data(self, features, targets, dtype=float)
        if not isinstance(self.n_neighbors, int) or not 1 <= self.n_neighbors <= len(x):
            raise ValueError(
                "n_neighbors must be an integer from 1 to the training size"
            )
        self.classes_, self.encoded_targets_ = np.unique(y, return_inverse=True)
        self.training_features_ = x.copy()
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Estimate class probabilities for each row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities in classes_ order.
        """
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
        """Predict one output per row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted class labels.
        """
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]
