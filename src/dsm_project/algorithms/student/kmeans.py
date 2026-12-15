"""Lloyd k-means with explicit assignment and centroid updates."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def _squared_distances(x: NDArray, centers: NDArray) -> NDArray:
    offsets = x[:, None, :] - centers
    return np.einsum("ijk,ijk->ij", offsets, offsets)


def _fill_empty_clusters(labels: NDArray, distances: NDArray, count: int) -> None:
    sizes = np.bincount(labels, minlength=count)
    errors = distances[np.arange(len(labels)), labels].copy()
    for empty in np.flatnonzero(sizes == 0):
        donor = int(np.argmax(np.where(sizes[labels] > 1, errors, -np.inf)))
        sizes[labels[donor]] -= 1
        labels[donor] = empty
        sizes[empty] += 1


class LloydKMeans(ClusterMixin, BaseEstimator):
    """Fit k-means until nearest-centroid assignments stabilize.

    Parameters
    ----------
    n_clusters : int
        Number of centers.
    max_iter : int
        Maximum assignment passes.
    random_state : int
        Seed for random initialization.
    initial_centers : array-like or None
        Optional starting centers of shape (n_clusters, n_features).

    Attributes
    ----------
    cluster_centers_ : ndarray
        Final centers of shape (n_clusters, n_features).
    labels_ : ndarray
        Cluster index for each training row.
    initial_centers_ : ndarray
        Starting centers used for this fit.
    inertia_ : float
        Sum of squared distances to the assigned centers.
    n_iter_ : int
        Number of assignment passes.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 3,
        max_iter: int = 300,
        random_state: int = 438,
        initial_centers: ArrayLike | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.initial_centers = initial_centers

    def fit(self, features: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Fit the cluster centers and training assignments.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        y : array-like or None
            Optional labels ignored by this unsupervised estimator.

        Returns
        -------
        self : LloydKMeans
            Fitted estimator.
        """
        x = validate_data(self, features, dtype=float)
        unique = np.unique(x, axis=0)
        if not isinstance(self.n_clusters, int) or not 1 <= self.n_clusters <= len(
            unique
        ):
            raise ValueError(
                "n_clusters must be between 1 and the number of distinct rows"
            )
        if not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if self.initial_centers is None:
            rng = np.random.default_rng(self.random_state)
            centers = unique[rng.choice(len(unique), self.n_clusters, replace=False)]
        else:
            centers = np.asarray(self.initial_centers, dtype=float)
            if (
                centers.shape != (self.n_clusters, x.shape[1])
                or not np.isfinite(centers).all()
            ):
                raise ValueError("initial_centers must have one finite row per cluster")

        self.initial_centers_ = centers.copy()
        previous = None
        for iteration in range(1, self.max_iter + 1):
            distances = _squared_distances(x, centers)
            labels = distances.argmin(axis=1)
            if np.array_equal(labels, previous):
                self.cluster_centers_ = centers
                self.labels_ = labels
                self.inertia_ = float(distances[np.arange(len(x)), labels].sum())
                self.n_iter_ = iteration
                return self
            _fill_empty_clusters(labels, distances, self.n_clusters)
            centers = np.stack(
                [x[labels == group].mean(axis=0) for group in range(self.n_clusters)]
            )
            previous = labels
        raise RuntimeError("K-means assignments did not stabilize")

    def predict(self, features: ArrayLike) -> NDArray[np.int_]:
        """Predict one output per row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Index of the nearest fitted center.
        """
        check_is_fitted(self, "cluster_centers_")
        x = validate_data(self, features, reset=False, dtype=float)
        return _squared_distances(x, self.cluster_centers_).argmin(axis=1)
