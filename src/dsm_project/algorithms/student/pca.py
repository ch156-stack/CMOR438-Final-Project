"""Principal component analysis using a centered singular value decomposition."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted, validate_data


class SVDPrincipalComponents(TransformerMixin, BaseEstimator):
    """Project onto the leading directions of sample variance.

    Parameters
    ----------
    n_components : int
        Number of leading principal axes to retain.

    Attributes
    ----------
    mean_ : ndarray
        Training feature means.
    components_ : ndarray
        Principal axes of shape (n_components, n_features).
    explained_variance_, explained_variance_ratio_ : ndarray
        Sample variance and fraction of total variance for each axis.
    """

    def __init__(self, *, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, features: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Fit leading directions using centered training rows.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        y : array-like or None
            Optional labels ignored by this unsupervised estimator.

        Returns
        -------
        self : SVDPrincipalComponents
            Fitted estimator.
        """
        x = validate_data(self, features, dtype=float, ensure_min_samples=2)
        if not isinstance(self.n_components, int) or not 1 <= self.n_components <= min(
            x.shape
        ):
            raise ValueError(
                "n_components must be between 1 and min(samples, features)"
            )
        mean = x.mean(axis=0)
        _, singular_values, axes = np.linalg.svd(x - mean, full_matrices=False)
        variance = singular_values**2 / (len(x) - 1)
        total = variance.sum()
        if total == 0:
            raise ValueError("PCA requires nonzero total variance")

        components = axes[: self.n_components]
        # Choose signs by making each axis's largest absolute loading positive.
        pivots = np.abs(components).argmax(axis=1)
        components = (
            components
            * np.sign(components[np.arange(len(components)), pivots])[:, None]
        )
        self.mean_ = mean
        self.components_ = components
        self.explained_variance_ = variance[: self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / total
        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project rows onto the fitted principal axes.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples, n_components)
            Centered component scores.
        """
        check_is_fitted(self, "components_")
        x = validate_data(self, features, reset=False, dtype=float)
        return (x - self.mean_) @ self.components_.T

    def inverse_transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct features from component scores.

        Parameters
        ----------
        scores : array-like of shape (n_samples, n_components)
            Projected component scores.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Reconstructed features in the original input units.
        """
        check_is_fitted(self, "components_")
        z = check_array(scores, dtype=float)
        if z.shape[1] != self.components_.shape[0]:
            raise ValueError("scores must have one column per fitted component")
        return z @ self.components_ + self.mean_
