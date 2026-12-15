"""Multiclass logistic regression with an explicit softmax gradient."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def _log_probabilities(logits: NDArray) -> NDArray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax_loss_gradient(
    design: NDArray, targets: NDArray, weights: NDArray, alpha: float
) -> tuple[float, NDArray]:
    """Return mean cross-entropy plus slope penalty and its gradient."""
    log_probs = _log_probabilities(design @ weights)
    rows = np.arange(len(targets))
    loss = -log_probs[rows, targets].mean() + alpha / 2 * np.sum(weights[:-1] ** 2)
    residual = np.exp(log_probs)
    residual[rows, targets] -= 1
    gradient = design.T @ residual / len(targets)
    gradient[:-1] += alpha * weights[:-1]
    return float(loss), gradient


class SoftmaxClassifier(ClassifierMixin, BaseEstimator):
    """Fit multiclass logistic regression by full-batch gradient descent.

    Parameters
    ----------
    alpha : float
        Positive L2 coefficient for slopes.
    max_iter : int
        Maximum number of gradient checks.
    tol : float
        Maximum absolute gradient component for convergence.

    Attributes
    ----------
    classes_ : ndarray
        Sorted labels in probability column order.
    coef_, intercept_ : ndarray
        Class slopes of shape (n_classes, n_features) and class intercepts.
    n_iter_ : int
        Gradient checks performed during fitting.
    """

    def __init__(
        self, *, alpha: float = 0.1, max_iter: int = 10000, tol: float = 1e-8
    ) -> None:
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit multiclass weights using regularized cross-entropy.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        targets : array-like of shape (n_samples,)
            One class label per row.

        Returns
        -------
        self : SoftmaxClassifier
            Fitted estimator.
        """
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not isinstance(self.max_iter, int) or self.max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be finite and positive")
        x, y = validate_data(self, features, targets, dtype=float)
        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("At least two classes are required")
        design = np.column_stack((x, np.ones(len(x))))
        weights = np.zeros((design.shape[1], len(classes)))
        # The softmax Hessian in logit space has spectral norm at most 1/2.
        step = 1 / (np.linalg.norm(design, ord=2) ** 2 / (2 * len(x)) + self.alpha)
        for _iteration in range(1, self.max_iter + 1):
            _, gradient = softmax_loss_gradient(design, encoded, weights, self.alpha)
            if np.max(np.abs(gradient)) <= self.tol:
                break
            weights -= step * gradient
        else:
            raise RuntimeError("Softmax optimization did not converge")
        self.classes_ = classes
        self.coef_ = weights[:-1].T
        self.intercept_ = weights[-1]
        self.n_iter_ = _iteration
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
        check_is_fitted(self, "classes_")
        x = validate_data(self, features, reset=False, dtype=float)
        return np.exp(_log_probabilities(x @ self.coef_.T + self.intercept_))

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
