"""Principal component analysis using a centered singular value decomposition."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted, validate_data


class SVDPrincipalComponents(TransformerMixin, BaseEstimator):
    """Project onto the leading directions of sample variance."""

    def __init__(self, *, n_components: int = 2):
        self.n_components = n_components

    def fit(self, features: ArrayLike, y=None) -> Self:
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

    def transform(self, features: ArrayLike) -> NDArray:
        check_is_fitted(self, "components_")
        x = validate_data(self, features, reset=False, dtype=float)
        return (x - self.mean_) @ self.components_.T

    def inverse_transform(self, scores: ArrayLike) -> NDArray:
        check_is_fitted(self, "components_")
        z = check_array(scores, dtype=float)
        if z.shape[1] != self.components_.shape[0]:
            raise ValueError("scores must have one column per fitted component")
        return z @ self.components_ + self.mean_
