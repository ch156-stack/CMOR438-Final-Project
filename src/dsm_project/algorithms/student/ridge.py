"""Ridge regression with an unpenalized intercept."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class RidgeWinsRegressor(RegressorMixin, BaseEstimator):
    """Fit an affine model with L2 regularization on its slopes.

    Parameters
    ----------
    alpha
        Positive penalty multiplier on the sum of squared slopes. The loss
        is the sum of squared prediction errors plus this penalty.

    Notes
    -----
    Centering removes the intercept from the optimization. Appending
    sqrt(alpha) times the identity to the centered design adds the penalty
    to an ordinary least-squares problem. Use training-only scaling when
    comparing coefficients on features with different units.

    Attributes
    ----------
    coef_, intercept_ : ndarray, float
        Fitted slopes and intercept.
    """

    def __init__(self, *, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the regularized affine model with an unpenalized intercept.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        targets : array-like of shape (n_samples,)
            One numeric response per row.

        Returns
        -------
        self : RidgeWinsRegressor
            Fitted estimator.
        """
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim != 2 or not all(x.shape):
            raise ValueError("features must be a nonempty two-dimensional array")
        if y.shape != (len(x),):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("features and targets must be finite")

        x_mean = x.mean(axis=0)
        y_mean = y.mean()
        feature_count = x.shape[1]
        design = np.vstack((x - x_mean, np.sqrt(self.alpha) * np.eye(feature_count)))
        response = np.concatenate((y - y_mean, np.zeros(feature_count)))
        weights, _, _, _ = np.linalg.lstsq(design, response, rcond=None)
        self.coef_ = weights
        self.intercept_ = float(y_mean - x_mean @ weights)
        self.n_features_in_ = feature_count
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict one output per row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Continuous predictions.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        return x @ self.coef_ + self.intercept_
