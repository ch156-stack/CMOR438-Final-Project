"""Chronological development comparisons for NBA final-win forecasts."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset


def evaluate_nba_wins(config: ProjectConfig) -> dict[str, Any]:
    """Compare fixed candidates on validation seasons and seal the test seasons."""
    if config.dataset["adapter"] != "nba_game_log":
        raise ValueError("NBA experiments require the NBA game-log adapter")
    partitions = [
        config.split.get(f"{role}_seasons", [])
        for role in ("train", "validation", "test")
    ]
    ordered_years = [year for partition in partitions for year in partition]
    if (
        not all(partitions)
        or ordered_years != sorted(set(ordered_years))
        or set(ordered_years) != set(config.dataset["seasons"])
    ):
        raise ValueError(
            "Declare distinct chronological train, validation, and test seasons "
            "covering all configured seasons"
        )

    development_config = replace(
        config, dataset={**config.dataset, "seasons": partitions[0] + partitions[1]}
    )
    dataset = load_project_dataset(development_config)
    observations = dataset.observations
    train = observations.loc[observations["season"].isin(partitions[0])]
    validation = observations.loc[observations["season"].isin(partitions[1])]
    task = dataset.tasks["regression"]
    features = list(task.feature_columns)
    target = "final_wins"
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

    candidates = {}
    for name, forecast in predictions.items():
        errors = forecast - actual
        candidates[name] = {
            "mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.mean(errors**2))),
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
        "candidates": candidates,
    }
