"""Chronological development comparisons for NBA final-win forecasts."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset
from dsm_project.experiments.nba_split import development_seasons


def _error_metrics(errors: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_signed_error": float(errors.mean()),
    }


def evaluate_nba_wins(config: ProjectConfig) -> dict[str, Any]:
    """Compare fixed candidates on validation seasons and seal the test seasons."""
    if config.dataset["adapter"] not in {"nba_game_log", "nba_espn"}:
        raise ValueError("NBA experiments require the NBA game-log adapter")
    development_config = development_seasons(config)
    partitions = [
        config.split[f"{role}_seasons"] for role in ("train", "validation", "test")
    ]
    dataset = load_project_dataset(development_config)
    observations = dataset.observations
    train = observations.loc[observations["season"].isin(partitions[0])]
    validation = observations.loc[observations["season"].isin(partitions[1])]
    task = dataset.tasks["regression"]
    features = list(task.feature_columns)
    target = task.target_column
    actual = validation[target].to_numpy()
    predictions = {
        "win_rate_extrapolation": validation["projected_wins"].to_numpy(),
        "training_mean": np.full(len(validation), train[target].mean()),
    }
    ridge_alpha = 1.0
    estimators = {
        "template_batch_linear": create_student_algorithm("batch_linear_regression"),
        "reference_least_squares": LinearRegression(),
        "project_ridge": create_student_algorithm("ridge_wins", alpha=ridge_alpha),
        "reference_ridge": Ridge(alpha=ridge_alpha),
    }
    for name, estimator in estimators.items():
        pipeline = make_pipeline(StandardScaler(), estimator)
        pipeline.fit(train[features], train[target])
        predictions[name] = pipeline.predict(validation[features])

    tree_settings = config.tasks["regression"].get("tree")
    if tree_settings is not None:
        trees = {
            "project_regression_tree": create_student_algorithm(
                "squared_error_tree", **tree_settings
            ),
            "reference_regression_tree": DecisionTreeRegressor(
                criterion="squared_error", random_state=438, **tree_settings
            ),
        }
        for name, tree in trees.items():
            tree.fit(train[features], train[target])
            predictions[name] = tree.predict(validation[features])

    candidates = {}
    for name, forecast in predictions.items():
        errors = forecast - actual
        candidates[name] = {
            **_error_metrics(errors),
            "by_season": {
                season: _error_metrics(
                    errors[validation["season"].eq(season).to_numpy()]
                )
                for season in partitions[1]
            },
            "validation_predictions": [
                {"snapshot_id": key, "actual_wins": int(wins), "forecast": float(value)}
                for key, wins, value in zip(
                    validation["snapshot_id"], actual, forecast, strict=True
                )
            ],
        }

    return {
        "train_seasons": partitions[0],
        "validation_seasons": partitions[1],
        "reserved_test_seasons": partitions[2],
        "training_rows": len(train),
        "validation_rows": len(validation),
        "ridge_alpha": ridge_alpha,
        **({"tree_settings": tree_settings} if tree_settings is not None else {}),
        "configured_primary_metric": task.metric,
        "candidates": candidates,
    }
