"""Bootstrap aggregation of project classification trees."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from dsm_project.algorithms.student.tree import GiniTreeClassifier


class BaggedTreeClassifier(ClassifierMixin, BaseEstimator):
    """Fit project trees on bootstrap samples and average their probabilities."""

    def __init__(
        self,
        *,
        n_estimators: int = 50,
        max_depth: int = 2,
        min_samples_leaf: int = 5,
        random_state: int | None = 438,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        if not isinstance(self.n_estimators, int) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        x, y = validate_data(self, features, targets, dtype=float)
        classes, encoded = np.unique(y, return_inverse=True)
        rng = np.random.default_rng(self.random_state)
        estimators = []
        for _ in range(self.n_estimators):
            sample = rng.integers(0, len(x), size=len(x))
            tree = self._new_tree(rng)
            estimators.append(tree.fit(x[sample], encoded[sample]))
        self.classes_ = classes
        self.estimators_ = estimators
        return self

    def _new_tree(self, rng: np.random.Generator) -> GiniTreeClassifier:
        return GiniTreeClassifier(
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
        )

    def predict_proba(self, features: ArrayLike) -> NDArray:
        check_is_fitted(self, "estimators_")
        x = validate_data(self, features, reset=False, dtype=float)
        probabilities = np.zeros((len(x), len(self.classes_)))
        for tree in self.estimators_:
            probabilities[:, tree.classes_] += tree.predict_proba(x)
        return probabilities / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray:
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]
