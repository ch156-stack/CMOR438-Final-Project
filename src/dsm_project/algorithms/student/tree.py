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
    """Grow a binary tree using weighted Gini impurity and empirical leaves."""

    def __init__(self, *, max_depth: int = 2, min_samples_leaf: int = 5):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        if not isinstance(self.max_depth, int) or self.max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if not isinstance(self.min_samples_leaf, int) or self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        x, y = validate_data(self, features, targets, dtype=float)
        classes, encoded = np.unique(y, return_inverse=True)
        indicators = np.eye(len(classes), dtype=int)[encoded]
        self.tree_ = self._grow(x, indicators, depth=0)
        self.classes_ = classes
        return self

    def _grow(self, x: NDArray, indicators: NDArray, depth: int) -> TreeNode:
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
        for feature in range(x.shape[1]):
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
            self._grow(x[left], indicators[left], depth + 1),
            self._grow(x[~left], indicators[~left], depth + 1),
        )

    def predict_proba(self, features: ArrayLike) -> NDArray:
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
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]
