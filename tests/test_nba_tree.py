import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from dsm_project.algorithms.registry import create_student_algorithm


def test_tree_selects_hand_computed_gini_split():
    # At 2.5, each child has proportions (2/3, 1/3, 0) up to class order.
    features = np.arange(6).reshape(-1, 1)
    labels = ["bottom", "bottom", "middle", "middle", "top", "top"]
    tree = create_student_algorithm("gini_tree", max_depth=1, min_samples_leaf=3)
    tree.fit(features, labels)
    assert tree.tree_.feature == 0
    assert tree.tree_.threshold == pytest.approx(2.5)
    np.testing.assert_allclose(
        tree.predict_proba([[2.5], [3]]), [[2 / 3, 1 / 3, 0], [0, 1 / 3, 2 / 3]]
    )
    np.testing.assert_array_equal(tree.predict([[2.5], [3]]), ["bottom", "top"])


def test_tree_matches_reference_on_multiclass_split():
    features = np.arange(9).reshape(-1, 1)
    labels = np.repeat(["bottom", "middle", "top"], 3)
    settings = {"max_depth": 2, "min_samples_leaf": 2}
    tree = create_student_algorithm("gini_tree", **settings).fit(features, labels)
    reference = DecisionTreeClassifier(random_state=0, **settings).fit(features, labels)
    evaluation = np.array([[0], [2.5], [3], [5.5], [8]])
    np.testing.assert_array_equal(tree.classes_, reference.classes_)
    np.testing.assert_allclose(
        tree.predict_proba(evaluation), reference.predict_proba(evaluation)
    )
    np.testing.assert_array_equal(
        tree.predict(evaluation), reference.predict(evaluation)
    )


@pytest.mark.parametrize("settings", [{"max_depth": 0}, {"min_samples_leaf": 3}])
def test_tree_respects_stopping_rules(settings):
    tree = create_student_algorithm("gini_tree", **settings).fit(
        [[0], [1], [2], [3]], ["bottom", "bottom", "middle", "top"]
    )
    assert tree.tree_.feature is None
    np.testing.assert_allclose(tree.predict_proba([[0]]), [[0.5, 0.25, 0.25]])


def test_tree_does_not_split_constant_features():
    tree = create_student_algorithm("gini_tree", min_samples_leaf=1).fit(
        [[1], [1]], ["bottom", "top"]
    )
    assert tree.tree_.feature is None
