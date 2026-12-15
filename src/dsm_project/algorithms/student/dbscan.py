"""Density-based clustering with explicit neighborhood expansion."""

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def _distances(x: NDArray, y: NDArray) -> NDArray:
    return np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)


class DensityClusterer(ClusterMixin, BaseEstimator):
    """Cluster rows by density reachability in Euclidean neighborhoods.

    Parameters
    ----------
    eps
        Positive neighborhood radius. Points on the boundary are included.
    min_samples
        Minimum neighborhood size for a core point, counting the point itself.

    Attributes
    ----------
    labels_ : ndarray
        Cluster label for each fitted row. Noise is labeled -1.
    core_sample_indices_ : ndarray
        Training row indices of core samples.
    components_ : ndarray
        Copy of the fitted core samples, in training order.
    """

    def __init__(self, *, eps: float = 1.1, min_samples: int = 4) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, features: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Find core points and expand clusters in training row order.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        y : array-like or None
            Optional labels ignored by this unsupervised estimator.

        Returns
        -------
        self : DensityClusterer
            Fitted estimator.
        """
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive")
        if not isinstance(self.min_samples, int) or self.min_samples < 1:
            raise ValueError("min_samples must be a positive integer")
        x = validate_data(self, features, dtype=float)
        neighbors = _distances(x, x) <= self.eps
        core = neighbors.sum(axis=1) >= self.min_samples
        labels = np.full(len(x), -1, dtype=int)
        cluster = 0
        for seed in np.flatnonzero(core):
            if labels[seed] != -1:
                continue
            labels[seed] = cluster
            queue = deque([seed])
            while queue:
                point = queue.popleft()
                unseen = np.flatnonzero(neighbors[point] & (labels == -1))
                labels[unseen] = cluster
                queue.extend(unseen[core[unseen]])
            cluster += 1
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        self.components_ = x[core].copy()
        return self

    def assign_to_core(self, features: ArrayLike) -> NDArray[np.int_]:
        """Assign rows to the nearest fitted core point within the radius.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cluster indices, with -1 for unmatched rows.

        Notes
        -----
        Equal distances favor the earliest fitted core point.
        """
        check_is_fitted(self, "components_")
        x = validate_data(self, features, reset=False, dtype=float)
        labels = np.full(len(x), -1, dtype=int)
        if len(self.components_):
            distances = _distances(x, self.components_)
            nearest = distances.argmin(axis=1)
            covered = distances[np.arange(len(x)), nearest] <= self.eps
            labels[covered] = self.labels_[self.core_sample_indices_[nearest[covered]]]
        return labels
