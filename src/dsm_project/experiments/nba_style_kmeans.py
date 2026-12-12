"""Evaluate how NBA offensive styles cluster across development seasons."""

from itertools import combinations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset
from dsm_project.experiments.nba_split import development_seasons

_SEEDS = (438, 439, 440, 441, 442)


def style_silhouette(features: np.ndarray, labels: np.ndarray) -> float | None:
    if 1 < len(np.unique(labels)) < len(labels):
        return float(silhouette_score(features, labels))
    return None


def fit_style_cluster_runs(train_x: np.ndarray, count: int) -> list:
    """Fit style centroids from the fixed set of training initializations."""
    return [
        create_student_algorithm(
            "lloyd_kmeans", n_clusters=count, random_state=seed
        ).fit(train_x)
        for seed in _SEEDS
    ]


def evaluate_nba_style_kmeans(config: ProjectConfig) -> dict:
    """Fit on training seasons and audit validation assignments by season."""
    if config.dataset["adapter"] != "nba_style":
        raise ValueError("NBA style k-means requires the NBA style adapter")
    dataset = load_project_dataset(development_seasons(config))
    rows = dataset.observations
    training = rows.loc[rows["season"].isin(config.split["train_seasons"])]
    validation = rows.loc[rows["season"].isin(config.split["validation_seasons"])]
    features = list(dataset.tasks["style"].feature_columns)
    scaler = StandardScaler().fit(training[features])
    train_x = scaler.transform(training[features])
    validation_x = scaler.transform(validation[features])
    results = {}
    for count in (2, 3, 4):
        runs = fit_style_cluster_runs(train_x, count)
        model = min(runs, key=lambda run: run.inertia_)
        assigned = model.predict(validation_x)
        alternate = [run.predict(validation_x) for run in runs]
        seed_ari = [adjusted_rand_score(a, b) for a, b in combinations(alternate, 2)]
        reference = KMeans(
            n_clusters=count,
            init=model.initial_centers_,
            n_init=1,
            tol=0,
            random_state=model.random_state,
        ).fit(train_x)
        by_season = {}
        for year in config.split["validation_seasons"]:
            mask = validation["season"].eq(year).to_numpy()
            seasonal_labels = assigned[mask]
            profile = validation.loc[mask, features].assign(cluster=seasonal_labels)
            by_season[year] = {
                "silhouette": style_silhouette(validation_x[mask], seasonal_labels),
                "profiles": [
                    {
                        "cluster": int(cluster),
                        "teams": len(group),
                        "feature_means": group[features].mean().to_dict(),
                    }
                    for cluster, group in profile.groupby("cluster")
                ],
            }
        results[count] = {
            "selected_seed": model.random_state,
            "training_inertia": model.inertia_,
            "reference_training_inertia": float(reference.inertia_),
            "reference_validation_ari": float(
                adjusted_rand_score(assigned, reference.predict(validation_x))
            ),
            "validation_silhouette": style_silhouette(validation_x, assigned),
            "validation_seed_mean_ari": float(np.mean(seed_ari)),
            "validation_seed_min_ari": float(min(seed_ari)),
            "centroids_original_units": scaler.inverse_transform(
                model.cluster_centers_
            ).tolist(),
            "validation_by_season": by_season,
        }
    return {
        "features": features,
        "training_rows": len(training),
        "validation_rows": len(validation),
        "train_seasons": config.split["train_seasons"],
        "validation_seasons": config.split["validation_seasons"],
        "reserved_test_seasons": config.split["test_seasons"],
        "seeds": _SEEDS,
        "candidates": results,
    }
