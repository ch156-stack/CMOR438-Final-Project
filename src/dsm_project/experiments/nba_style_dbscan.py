"""Evaluate NBA offensive styles using training-only density clusters."""

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset
from dsm_project.experiments.nba_split import development_seasons


def _counts(labels: np.ndarray) -> dict[str, int | float]:
    return {
        "clusters": int(len(np.unique(labels[labels >= 0]))),
        "noise_rows": int((labels < 0).sum()),
        "coverage": float((labels >= 0).mean()),
    }


def evaluate_nba_style_dbscan(config: ProjectConfig) -> dict:
    """Compare a fixed radius grid and inspect held-out assignment coverage."""
    if config.dataset["adapter"] != "nba_style":
        raise ValueError("NBA style DBSCAN requires the NBA style adapter")
    dataset = load_project_dataset(development_seasons(config))
    rows = dataset.observations
    training = rows.loc[rows["season"].isin(config.split["train_seasons"])]
    validation = rows.loc[rows["season"].isin(config.split["validation_seasons"])]
    features = list(dataset.tasks["style"].feature_columns)
    scaler = StandardScaler().fit(training[features])
    train_x = scaler.transform(training[features])
    validation_x = scaler.transform(validation[features])

    candidates = []
    for eps in (0.8, 1.1, 1.4):
        for min_samples in (4, 6):
            params = {"eps": eps, "min_samples": min_samples}
            model = create_student_algorithm("dbscan", **params).fit(train_x)
            reference = DBSCAN(**params).fit(train_x)
            assigned = model.assign_to_core(validation_x)
            candidates.append(
                {
                    **params,
                    "training": _counts(model.labels_),
                    "validation": _counts(assigned),
                    "validation_by_season": {
                        year: _counts(
                            assigned[validation["season"].eq(year).to_numpy()]
                        )
                        for year in config.split["validation_seasons"]
                    },
                    "reference_training_ari": float(
                        adjusted_rand_score(model.labels_, reference.labels_)
                    ),
                    "reference_core_indices_match": bool(
                        np.array_equal(
                            model.core_sample_indices_, reference.core_sample_indices_
                        )
                    ),
                    "reference_noise_mask_matches": bool(
                        np.array_equal(model.labels_ < 0, reference.labels_ < 0)
                    ),
                }
            )
    return {
        "training_rows": len(training),
        "validation_rows": len(validation),
        "validation_seasons": config.split["validation_seasons"],
        "reserved_test_seasons": config.split["test_seasons"],
        "candidates": candidates,
    }
