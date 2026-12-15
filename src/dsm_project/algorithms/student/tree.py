"""Shallow classification trees with exhaustive Gini split search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


@dataclass(frozen=True)
class TreeNode:
    probabilities: NDArray
    feature: int | None = None
    threshold: float = 0.0
    left: TreeNode | None = None
    right: TreeNode | None = None


class GiniTreeClassifier(ClassifierMixin, BaseEstimator):
    """Grow a binary tree using weighted Gini impurity and empirical leaves.

    Parameters
    ----------
    max_depth : int
        Maximum depth. Zero fits a single leaf.
    min_samples_leaf : int
        Minimum rows in either child.
    max_features : int or None
        Number of features sampled at each split. None uses all features.
    random_state : int or None
        Seed for feature sampling.

    Attributes
    ----------
    classes_ : ndarray
        Sorted labels in probability column order.
    tree_ : TreeNode
        Fitted root, with split thresholds and leaf probabilities.
    """

    def __init__(
        self,
        *,
        max_depth: int = 2,
        min_samples_leaf: int = 5,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow a tree by minimizing weighted child Gini impurity.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        targets : array-like of shape (n_samples,)
            One class label per row.

        Returns
        -------
        self : GiniTreeClassifier
            Fitted estimator.
        """
        if not isinstance(self.max_depth, int) or self.max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if not isinstance(self.min_samples_leaf, int) or self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        x, y = validate_data(self, features, targets, dtype=float)
        classes, encoded = np.unique(y, return_inverse=True)
        indicators = np.eye(len(classes), dtype=int)[encoded]
        if self.max_features is not None and (
            not isinstance(self.max_features, int)
            or not 1 <= self.max_features <= x.shape[1]
        ):
            raise ValueError("max_features must be between 1 and the feature count")
        rng = np.random.default_rng(self.random_state)
        self.tree_ = self._grow(x, indicators, depth=0, rng=rng)
        self.classes_ = classes
        return self

    def _candidate_features(
        self, feature_count: int, rng: np.random.Generator
    ) -> NDArray:
        if self.max_features is None or self.max_features == feature_count:
            return np.arange(feature_count)
        return np.sort(rng.choice(feature_count, self.max_features, replace=False))

    def _grow(
        self, x: NDArray, indicators: NDArray, depth: int, rng: np.random.Generator
    ) -> TreeNode:
        size = len(x)
        counts = indicators.sum(axis=0)
        probabilities = counts / size
        minimum = self.min_samples_leaf
        if depth == self.max_depth or size < 2 * minimum or counts.max() == size:
            return TreeNode(probabilities)

        # Maximizing weighted squared class proportions minimizes weighted Gini.
        best_score = float(counts @ counts / size)
        best_split = None
        positions = np.arange(minimum, size - minimum + 1)
        for feature in self._candidate_features(x.shape[1], rng):
            order = np.argsort(x[:, feature], kind="stable")
            values = x[order, feature]
            cuts = positions[values[positions - 1] < values[positions]]
            if not len(cuts):
                continue
            left_counts = indicators[order].cumsum(axis=0)[cuts - 1]
            right_counts = counts - left_counts
            scores = (left_counts**2).sum(axis=1) / cuts
            scores += (right_counts**2).sum(axis=1) / (size - cuts)
            index = int(scores.argmax())
            if scores[index] <= best_score + 1e-12:
                continue
            best_score = float(scores[index])
            cut = cuts[index]
            lower, upper = values[cut - 1], values[cut]
            midpoint = lower / 2 + upper / 2
            threshold = float(midpoint if midpoint < upper else lower)
            best_split = feature, threshold

        if best_split is None:
            return TreeNode(probabilities)
        feature, threshold = best_split
        left = x[:, feature] <= threshold
        return TreeNode(
            probabilities,
            feature,
            threshold,
            self._grow(x[left], indicators[left], depth + 1, rng),
            self._grow(x[~left], indicators[~left], depth + 1, rng),
        )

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
        check_is_fitted(self, "tree_")
        x = validate_data(self, features, reset=False, dtype=float)
        probabilities = []
        for row in x:
            node = self.tree_
            while node.left is not None and node.right is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            probabilities.append(node.probabilities)
        return np.asarray(probabilities)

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
