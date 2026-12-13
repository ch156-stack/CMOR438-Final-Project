"""Random forest classification with per-node feature sampling."""

import numpy as np

from dsm_project.algorithms.student.bagging import BaggedTreeClassifier
from dsm_project.algorithms.student.tree import GiniTreeClassifier


class RandomForestClassifier(BaggedTreeClassifier):
    """Average bootstrap-trained trees with randomly restricted split searches.

    Parameters
    ----------
    n_estimators
        Number of bootstrap trees.
    max_depth
        Maximum depth of each tree.
    min_samples_leaf
        Minimum number of sampled rows in a child leaf.
    max_features
        Number of candidate features drawn without replacement at each split.
        If the sampled features have no improving split, the node is a leaf.
    random_state
        Seed for the bootstrap draws and each tree's feature-sampling seed.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels in the probability output's column order.
    estimators_ : list of GiniTreeClassifier
        Fitted trees. Each tree stores its own sampled classes and split nodes.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 50,
        max_depth: int = 2,
        min_samples_leaf: int = 5,
        max_features: int = 1,
        random_state: int | None = 438,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.max_features = max_features

    def _new_tree(self, rng: np.random.Generator) -> GiniTreeClassifier:
        if not isinstance(self.max_features, int) or self.max_features < 1:
            raise ValueError("max_features must be a positive integer")
        return GiniTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=int(rng.integers(0, 2**32)),
        )
