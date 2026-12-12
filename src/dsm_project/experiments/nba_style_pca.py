"""Test how much game-20 style structure a two-component view retains."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset
from dsm_project.experiments.nba_split import development_seasons
from dsm_project.experiments.nba_style_kmeans import (
    fit_style_cluster_runs,
    style_silhouette,
)


def evaluate_nba_style_pca(config: ProjectConfig) -> dict:
    """Fit PCA on training profiles and evaluate reconstruction on validation."""
    if config.dataset["adapter"] != "nba_style":
        raise ValueError("NBA style PCA requires the NBA style adapter")
    dataset = load_project_dataset(development_seasons(config))
    rows = dataset.observations
    training = rows.loc[rows["season"].isin(config.split["train_seasons"])]
    validation = rows.loc[rows["season"].isin(config.split["validation_seasons"])]
    features = list(dataset.tasks["style"].feature_columns)
    scaler = StandardScaler().fit(training[features])
    train_x = scaler.transform(training[features])
    validation_x = scaler.transform(validation[features])
    model = create_student_algorithm("svd_pca", n_components=2).fit(train_x)
    reference = PCA(n_components=2, svd_solver="full").fit(train_x)
    scores = model.transform(validation_x)
    reference_variance = reference.explained_variance_ratio_.tolist()
    reference_scores = reference.transform(validation_x)
    reconstructed = model.inverse_transform(scores)
    reference_reconstructed = reference.inverse_transform(reference_scores)
    original_residuals = (
        scaler.inverse_transform(reconstructed) - validation[features].to_numpy()
    )
    clusters = min(fit_style_cluster_runs(train_x, 3), key=lambda run: run.inertia_)
    assignments = clusters.predict(validation_x)
    return {
        "features": features,
        "training_rows": len(training),
        "validation_rows": len(validation),
        "train_seasons": config.split["train_seasons"],
        "validation_seasons": config.split["validation_seasons"],
        "reserved_test_seasons": config.split["test_seasons"],
        "components": model.components_.tolist(),
        "training_explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "training_total_variance_retained": float(
            model.explained_variance_ratio_.sum()
        ),
        "validation_standardized_rmse": float(
            np.sqrt(np.mean((reconstructed - validation_x) ** 2))
        ),
        "validation_rmse_by_feature": dict(
            zip(
                features,
                np.sqrt(np.mean(original_residuals**2, axis=0)).tolist(),
                strict=True,
            )
        ),
        "reference_explained_variance_ratio": reference_variance,
        "reference_max_reconstruction_difference": float(
            np.max(np.abs(reconstructed - reference_reconstructed))
        ),
        "cluster_seed": clusters.random_state,
        "validation_cluster_silhouette_four_features": style_silhouette(
            validation_x, assignments
        ),
        "validation_cluster_silhouette_two_components": style_silhouette(
            scores, assignments
        ),
        "validation_projection": [
            {
                "snapshot_id": key,
                "season": int(season),
                "cluster": int(cluster),
                "pc1": float(point[0]),
                "pc2": float(point[1]),
            }
            for key, season, cluster, point in zip(
                validation["snapshot_id"],
                validation["season"],
                assignments,
                scores,
                strict=True,
            )
        ],
    }
