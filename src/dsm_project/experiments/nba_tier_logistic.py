"""Compare registered softmax regression and its trusted reference."""

import numpy as np
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset
from dsm_project.experiments.nba_split import development_seasons
from dsm_project.experiments.nba_tier_baselines import (
    TIERS,
    game20_standings_predictions,
)


def evaluate_nba_tier_logistic(config: ProjectConfig) -> dict:
    return _evaluate_nba_tiers(config, include_trees=False)


def evaluate_nba_tier_tree(config: ProjectConfig) -> dict:
    return _evaluate_nba_tiers(config, include_trees=True)


def evaluate_nba_tier_bagging(config: ProjectConfig) -> dict:
    return _evaluate_nba_tiers(config, include_trees=True, include_bagging=True)


def evaluate_nba_tier_knn(config: ProjectConfig) -> dict:
    return _evaluate_nba_tiers(
        config, include_trees=True, include_bagging=True, include_knn=True
    )


def evaluate_nba_tier_svm(config: ProjectConfig) -> dict:
    return _evaluate_nba_tiers(
        config,
        include_trees=True,
        include_bagging=True,
        include_knn=True,
        include_svm=True,
    )


def evaluate_nba_tier_neural(config: ProjectConfig) -> dict:
    return _evaluate_nba_tiers(
        config,
        include_trees=True,
        include_bagging=True,
        include_knn=True,
        include_svm=True,
        include_neural=True,
    )


def evaluate_nba_tier_forest(config: ProjectConfig) -> dict:
    """Compare the random forest with the existing validation candidates."""
    return _evaluate_nba_tiers(
        config,
        include_trees=True,
        include_bagging=True,
        include_knn=True,
        include_svm=True,
        include_neural=True,
        include_forest=True,
    )


def _evaluate_nba_tiers(
    config: ProjectConfig,
    *,
    include_trees: bool,
    include_bagging: bool = False,
    include_knn: bool = False,
    include_svm: bool = False,
    include_neural: bool = False,
    include_forest: bool = False,
) -> dict:
    """Fit on training seasons and compare candidates on validation seasons."""
    if config.dataset["adapter"] != "nba_espn":
        raise ValueError("NBA conference-tier experiments require the ESPN adapter")
    dataset = load_project_dataset(development_seasons(config))
    rows = dataset.observations
    train = rows.loc[rows["season"].isin(config.split["train_seasons"])]
    validation = rows.loc[rows["season"].isin(config.split["validation_seasons"])]
    task = dataset.tasks["classification"]
    features = list(task.feature_columns)
    target = task.target_column
    actual = validation[target]
    standings, _ = game20_standings_predictions(validation)
    shared = validation["snapshot_id"].isin(standings)
    standings_predictions = validation.loc[shared, "snapshot_id"].map(standings)
    classes = sorted(TIERS)
    prior = train[target].value_counts(normalize=True).reindex(classes, fill_value=0)
    alpha = 0.1
    candidates = {
        "project_softmax": create_student_algorithm("softmax", alpha=alpha),
        "reference_logistic": LogisticRegression(
            C=1 / (len(train) * alpha), solver="lbfgs", tol=1e-12, max_iter=2000
        ),
    }
    candidates = {
        name: make_pipeline(StandardScaler(), estimator)
        for name, estimator in candidates.items()
    }
    tree_settings = {"max_depth": 2, "min_samples_leaf": 5}
    if include_trees:
        candidates.update(
            project_tree=create_student_algorithm("gini_tree", **tree_settings),
            reference_tree=DecisionTreeClassifier(
                criterion="gini", random_state=0, **tree_settings
            ),
        )
    bagging_settings = {"n_estimators": 50, "random_state": 438}
    if include_bagging:
        candidates.update(
            project_bagging=create_student_algorithm(
                "bagged_tree", **tree_settings, **bagging_settings
            ),
            reference_bagging=BaggingClassifier(
                estimator=DecisionTreeClassifier(criterion="gini", **tree_settings),
                bootstrap=True,
                **bagging_settings,
            ),
        )
    knn_settings = {"n_neighbors": 9}
    if include_knn:
        candidates.update(
            project_knn=make_pipeline(
                StandardScaler(),
                create_student_algorithm("nearest_neighbors", **knn_settings),
            ),
            reference_knn=make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(
                    algorithm="brute", metric="euclidean", **knn_settings
                ),
            ),
        )
    svm_settings = {"C": 0.1}
    if include_svm:
        candidates.update(
            project_svm=make_pipeline(
                StandardScaler(), create_student_algorithm("linear_svm", **svm_settings)
            ),
            reference_svm=make_pipeline(
                StandardScaler(),
                LinearSVC(
                    loss="hinge",
                    dual=True,
                    random_state=438,
                    tol=1e-8,
                    max_iter=10000,
                    **svm_settings,
                ),
            ),
        )
    neural_settings = {"width": 4, "alpha": 0.05, "random_state": 438}
    if include_neural:
        candidates.update(
            project_neural=make_pipeline(
                StandardScaler(),
                create_student_algorithm("compact_neural", **neural_settings),
            ),
            reference_neural=make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(neural_settings["width"],),
                    activation="tanh",
                    solver="lbfgs",
                    max_iter=2000,
                    alpha=neural_settings["alpha"] * len(train),
                    random_state=neural_settings["random_state"],
                    tol=1e-8,
                ),
            ),
        )
    forest_settings = {**tree_settings, **bagging_settings, "max_features": 1}
    if include_forest:
        candidates.update(
            project_forest=create_student_algorithm("random_forest", **forest_settings),
            reference_forest=RandomForestClassifier(
                criterion="gini", bootstrap=True, **forest_settings
            ),
        )
    results = {}
    for name, pipeline in candidates.items():
        pipeline.fit(train[features], train[target])

        predictions = pipeline.predict(validation[features])
        results[name] = {
            "macro_f1": f1_score(
                actual, predictions, labels=list(TIERS), average="macro"
            ),
            "shared_macro_f1": f1_score(
                actual.loc[shared],
                predictions[shared.to_numpy()],
                labels=list(TIERS),
                average="macro",
            ),
            "confusion_matrix": confusion_matrix(
                actual, predictions, labels=list(TIERS)
            ).tolist(),
        }
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(validation[features])
            results[name]["log_loss"] = log_loss(actual, probabilities, labels=classes)
    return {
        "training_rows": len(train),
        "validation_rows": len(validation),
        "shared_rows": int(shared.sum()),
        "reserved_test_seasons": config.split["test_seasons"],
        "tier_order": TIERS,
        "alpha": alpha,
        **({"tree_settings": tree_settings} if include_trees else {}),
        **({"bagging_settings": bagging_settings} if include_bagging else {}),
        **({"knn_settings": knn_settings} if include_knn else {}),
        **({"svm_settings": svm_settings} if include_svm else {}),
        **({"neural_settings": neural_settings} if include_neural else {}),
        **({"forest_settings": forest_settings} if include_forest else {}),
        "frequency_log_loss": log_loss(
            actual, np.tile(prior, (len(actual), 1)), labels=classes
        ),
        "standings_shared_macro_f1": f1_score(
            actual.loc[shared],
            standings_predictions,
            labels=list(TIERS),
            average="macro",
        ),
        "candidates": results,
    }
