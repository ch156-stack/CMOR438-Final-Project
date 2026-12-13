import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.tree import GiniTreeClassifier


def test_forest_draws_candidate_features_at_each_node(monkeypatch):
    draws = []
    candidate_features = GiniTreeClassifier._candidate_features

    def record_draw(tree, feature_count, rng):
        chosen = candidate_features(tree, feature_count, rng)
        draws.append(chosen.tolist())
        return chosen

    monkeypatch.setattr(GiniTreeClassifier, "_candidate_features", record_draw)
    features = np.repeat(np.arange(90).reshape(-1, 1), 2, axis=1)
    targets = np.repeat(["bottom", "middle", "top"], 30)
    forest = create_student_algorithm(
        "random_forest", n_estimators=4, max_features=1, random_state=438
    )
    forest.fit(features, targets)
    assert len(draws) > len(forest.estimators_)
    assert {tuple(draw) for draw in draws} == {(0,), (1,)}


def test_forest_probabilities_are_reproducible_and_aligned():
    features = [[0, 1], [1, 0], [2, 3]]
    targets = ["bottom", "middle", "top"]
    settings = {"n_estimators": 8, "min_samples_leaf": 1, "random_state": 438}
    forest = create_student_algorithm("random_forest", **settings).fit(
        features, targets
    )
    repeated = create_student_algorithm("random_forest", **settings).fit(
        features, targets
    )
    assert any(len(tree.classes_) < 3 for tree in forest.estimators_)
    probabilities = forest.predict_proba(features)
    assert probabilities.shape == (3, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(probabilities, repeated.predict_proba(features))
    np.testing.assert_array_equal(
        forest.predict(features), forest.classes_[probabilities.argmax(axis=1)]
    )


def test_forest_rejects_invalid_feature_count_and_unfitted_prediction():
    forest = create_student_algorithm("random_forest", max_features=3)
    with pytest.raises(NotFittedError):
        forest.predict([[0, 1]])
    with pytest.raises(ValueError, match="max_features"):
        forest.fit([[0, 1], [1, 0]], ["bottom", "top"])
