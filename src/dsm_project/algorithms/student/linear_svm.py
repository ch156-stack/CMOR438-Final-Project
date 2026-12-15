"""One-vs-rest linear SVM with explicit dual coordinate updates."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def _fit_binary_svm(
    design: NDArray, signs: NDArray, C: float, max_iter: int, tol: float
) -> NDArray:
    """Solve the box-constrained dual of L2-regularized hinge loss."""
    signed = design * signs[:, None]
    curvature = np.einsum("ij,ij->i", signed, signed)
    dual = np.zeros(len(design))
    weights = np.zeros(design.shape[1])
    for _ in range(max_iter):
        for index, row in enumerate(signed):
            gradient = 1 - row @ weights
            updated = np.clip(dual[index] + gradient / curvature[index], 0, C)
            weights += (updated - dual[index]) * row
            dual[index] = updated
        gradient = 1 - signed @ weights
        projected = np.clip(dual + gradient, 0, C) - dual
        if np.max(np.abs(projected)) <= tol:
            return weights
    raise RuntimeError("Linear SVM did not converge")


class LinearSVMClassifier(ClassifierMixin, BaseEstimator):
    """Fit hinge-loss models with a penalized intercept for each class.

    Parameters
    ----------
    C : float
        Positive hinge-loss penalty.
    max_iter : int
        Maximum coordinate sweeps per class.
    tol : float
        Tolerance for the projected dual optimality check.

    Attributes
    ----------
    classes_ : ndarray
        Sorted labels in decision score column order.
    coef_, intercept_ : ndarray
        Class slopes of shape (n_classes, n_features) and class intercepts.
    """

    def __init__(
        self, *, C: float = 0.1, max_iter: int = 10000, tol: float = 1e-7
    ) -> None:
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit a regularized one-vs-rest hinge-loss model.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        targets : array-like of shape (n_samples,)
            One class label per row.

        Returns
        -------
        self : LinearSVMClassifier
            Fitted estimator.
        """
        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C must be finite and positive")
        if not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be finite and positive")

        x, y = validate_data(self, features, targets, dtype=float)
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("At least two classes are required")
        design = np.column_stack((x, np.ones(len(x))))
        weights = np.stack(
            [
                _fit_binary_svm(
                    design, np.where(y == label, 1, -1), self.C, self.max_iter, self.tol
                )
                for label in classes
            ]
        )
        self.classes_ = classes
        self.coef_ = weights[:, :-1]
        self.intercept_ = weights[:, -1]
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Compute one-vs-rest decision scores.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Margin scores in classes_ order.
        """
        check_is_fitted(self, "coef_")
        x = validate_data(self, features, reset=False, dtype=float)
        return x @ self.coef_.T + self.intercept_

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
        scores = self.decision_function(features)
        return self.classes_[scores.argmax(axis=1)]
