"""Binary regression trees with squared-error split search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


@dataclass(frozen=True)
class RegressionNode:
    """Store a fitted leaf mean or a split and its children."""

    mean: float
    feature: int | None = None
    threshold: float = 0.0
    left: RegressionNode | None = None
    right: RegressionNode | None = None

    def predict(self, row: NDArray[np.float64]) -> float:
        """Follow thresholds to a leaf and return its mean."""
        node = self
        while node.feature is not None:
            child = node.left if row[node.feature] <= node.threshold else node.right
            assert child is not None
            node = child
        return node.mean


class SquaredErrorTreeRegressor(RegressorMixin, BaseEstimator):
    """Fit a binary tree by greedily reducing residual sum of squares.

    Parameters
    ----------
    max_depth
        Maximum number of splits along a path. Zero fits a constant model.
    min_samples_leaf
        Minimum training rows required in either child of a split.

    Attributes
    ----------
    tree_ : RegressionNode
        Fitted root node. Each leaf predicts the mean of its training targets.
    """

    def __init__(self, *, max_depth: int = 2, min_samples_leaf: int = 5) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the squared-error tree from numeric responses.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        targets : array-like of shape (n_samples,)
            One numeric response per row.

        Returns
        -------
        self : SquaredErrorTreeRegressor
            Fitted estimator.
        """
        if not isinstance(self.max_depth, int) or self.max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if not isinstance(self.min_samples_leaf, int) or self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        x, y = validate_data(self, features, targets, dtype=float, y_numeric=True)
        self.tree_ = self._grow(x, y, depth=0)
        return self

    def _grow(
        self, x: NDArray[np.float64], y: NDArray[np.float64], depth: int
    ) -> RegressionNode:
        mean = float(y.mean())
        size = len(y)
        minimum = self.min_samples_leaf
        if depth == self.max_depth or size < 2 * minimum or np.all(y == y[0]):
            return RegressionNode(mean)

        centered = y - mean
        total = centered.sum()
        best_score = total**2 / size
        best_split = None
        positions = np.arange(minimum, size - minimum + 1)
        for feature in range(x.shape[1]):
            order = np.argsort(x[:, feature], kind="stable")
            values = x[order, feature]
            cuts = positions[values[positions - 1] < values[positions]]
            if cuts.size == 0:
                continue
            left_sum = centered[order].cumsum()[cuts - 1]
            # The sum of squared responses is fixed across candidate splits.
            scores = left_sum**2 / cuts + (total - left_sum) ** 2 / (size - cuts)
            index = int(scores.argmax())
            if scores[index] <= best_score:
                continue
            cut = cuts[index]
            lower, upper = values[cut - 1], values[cut]
            midpoint = lower / 2 + upper / 2
            best_score = scores[index]
            best_split = feature, float(midpoint if midpoint < upper else lower)

        if best_split is None:
            return RegressionNode(mean)
        feature, threshold = best_split
        left = x[:, feature] <= threshold
        return RegressionNode(
            mean,
            feature,
            threshold,
            self._grow(x[left], y[left], depth + 1),
            self._grow(x[~left], y[~left], depth + 1),
        )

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
        check_is_fitted(self, "tree_")
        x = validate_data(self, features, reset=False, dtype=float)
        return np.asarray([self.tree_.predict(row) for row in x])
