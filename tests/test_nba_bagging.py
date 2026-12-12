import numpy as np
import pytest

from dsm_project.algorithms.registry import create_student_algorithm


def test_bagging_matches_manual_bootstrap_probabilities_with_missing_classes():
    features = np.array([[0], [1], [2]])
    targets = np.array(["bottom", "middle", "top"])
    settings = dict(n_estimators=8, max_depth=0, random_state=438)
    model = create_student_algorithm("bagged_tree", **settings).fit(features, targets)
    rng = np.random.default_rng(438)
    draws = rng.integers(0, 3, size=(8, 3))
    expected = np.bincount(draws.ravel(), minlength=3) / draws.size
    assert any(len(tree.classes_) < 3 for tree in model.estimators_)
    np.testing.assert_array_equal(model.classes_, targets)
    np.testing.assert_allclose(
        model.predict_proba([[0], [2]]), np.tile(expected, (2, 1))
    )
    np.testing.assert_allclose(model.predict_proba(features).sum(axis=1), 1)
    repeated = create_student_algorithm("bagged_tree", **settings).fit(
        features, targets
    )
    np.testing.assert_array_equal(
        model.predict_proba(features), repeated.predict_proba(features)
    )
    np.testing.assert_array_equal(
        model.predict(features), np.repeat(targets[expected.argmax()], 3)
    )


def test_bagging_rejects_an_empty_ensemble():
    with pytest.raises(ValueError, match="n_estimators"):
        create_student_algorithm("bagged_tree", n_estimators=0).fit([[0]], ["top"])
