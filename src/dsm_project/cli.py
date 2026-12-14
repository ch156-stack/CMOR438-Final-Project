"""Command-line interface for reproducible project operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from dsm_project.artifacts import save_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments import (
    fit_supervised_candidate,
    run_clustering_example,
    run_pca_example,
)
from dsm_project.experiments.nba import evaluate_nba_wins
from dsm_project.experiments.nba_style_dbscan import evaluate_nba_style_dbscan
from dsm_project.experiments.nba_style_kmeans import evaluate_nba_style_kmeans
from dsm_project.experiments.nba_style_pca import evaluate_nba_style_pca
from dsm_project.experiments.nba_tier_baselines import evaluate_nba_tier_baselines
from dsm_project.experiments.nba_tier_logistic import (
    evaluate_nba_tier_bagging,
    evaluate_nba_tier_forest,
    evaluate_nba_tier_knn,
    evaluate_nba_tier_logistic,
    evaluate_nba_tier_neural,
    evaluate_nba_tier_svm,
    evaluate_nba_tier_tree,
)
from dsm_project.monitoring import configure_logging
from dsm_project.service.nba import create_nba_app


def verify(config_path: str) -> dict[str, object]:
    """Exercise data, supervised, and unsupervised paths without deployment."""

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    regression = fit_supervised_candidate(
        dataset,
        config,
        task_name="regression",
        model_name="linear_regression",
    )
    classification = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    clustering = run_clustering_example(dataset, config)
    representation = run_pca_example(dataset)
    return {
        "dataset": dataset.provenance.name,
        "rows": len(dataset.observations),
        "regression_rmse": regression.metric_value,
        "classification_balanced_accuracy": classification.metric_value,
        "clustering_silhouette": clustering.silhouette,
        "pca_retained_variance": float(representation.explained_variance_ratio.sum()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dsm-project")
    parser.add_argument("--config", default="configs/example.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("nba-baseline", help="summarize game-cutoff win forecasts")
    commands.add_parser("nba-experiment", help="compare NBA wins models on validation")
    commands.add_parser(
        "nba-tier-baselines", help="evaluate NBA tier baselines on validation"
    )
    commands.add_parser(
        "nba-tier-logistic", help="evaluate NBA tier logistic regression"
    )
    commands.add_parser(
        "nba-tier-tree", help="compare NBA tier trees and logistic regression"
    )
    commands.add_parser(
        "nba-tier-bagging", help="compare NBA tier bagging and single models"
    )
    commands.add_parser(
        "nba-tier-knn", help="compare NBA tier nearest neighbors and other models"
    )
    commands.add_parser("nba-tier-svm", help="compare NBA tier SVM and other models")
    commands.add_parser(
        "nba-tier-neural", help="compare NBA tier neural network and other models"
    )
    commands.add_parser(
        "nba-style-kmeans", help="evaluate NBA offensive style clusters"
    )
    commands.add_parser(
        "nba-style-pca", help="evaluate a two-component view of NBA styles"
    )
    commands.add_parser(
        "nba-tier-forest", help="compare NBA tier random forest and other models"
    )
    commands.add_parser(
        "nba-style-dbscan", help="evaluate NBA offensive style density clusters"
    )
    commands.add_parser("verify", help="verify the complete reference path")
    train = commands.add_parser("train-example", help="write an example model bundle")
    train.add_argument("--model", default="logistic_regression")
    train.add_argument("--output", default="artifacts/example-classifier")
    serve = commands.add_parser("serve", help="serve paired NBA model bundles")
    serve.add_argument("--artifact", default="artifacts/nba-frozen-v1")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main() -> None:
    """Execute one explicit project operation."""

    arguments = build_parser().parse_args()
    configure_logging()
    if arguments.command == "verify":
        print(json.dumps(verify(arguments.config), indent=2, sort_keys=True))
        return
    if arguments.command == "nba-experiment":
        report = evaluate_nba_wins(load_config(arguments.config))
        print(json.dumps(report, indent=2))
        return
    if arguments.command == "nba-style-dbscan":
        print(
            json.dumps(
                evaluate_nba_style_dbscan(load_config(arguments.config)), indent=2
            )
        )
        return
    if arguments.command == "nba-style-pca":
        print(
            json.dumps(evaluate_nba_style_pca(load_config(arguments.config)), indent=2)
        )
        return
    if arguments.command == "nba-style-kmeans":
        print(
            json.dumps(
                evaluate_nba_style_kmeans(load_config(arguments.config)), indent=2
            )
        )
        return
    if arguments.command == "nba-tier-forest":
        print(
            json.dumps(
                evaluate_nba_tier_forest(load_config(arguments.config)), indent=2
            )
        )
        return
    if arguments.command == "nba-tier-neural":
        print(
            json.dumps(
                evaluate_nba_tier_neural(load_config(arguments.config)), indent=2
            )
        )
        return
    if arguments.command == "nba-tier-svm":
        print(
            json.dumps(evaluate_nba_tier_svm(load_config(arguments.config)), indent=2)
        )
        return
    if arguments.command == "nba-tier-knn":
        print(
            json.dumps(evaluate_nba_tier_knn(load_config(arguments.config)), indent=2)
        )
        return
    if arguments.command == "nba-tier-bagging":
        print(
            json.dumps(
                evaluate_nba_tier_bagging(load_config(arguments.config)), indent=2
            )
        )
        return
    if arguments.command == "nba-tier-tree":
        print(
            json.dumps(evaluate_nba_tier_tree(load_config(arguments.config)), indent=2)
        )
        return
    if arguments.command == "nba-tier-logistic":
        print(
            json.dumps(
                evaluate_nba_tier_logistic(load_config(arguments.config)), indent=2
            )
        )
        return
    if arguments.command == "nba-tier-baselines":
        print(
            json.dumps(
                evaluate_nba_tier_baselines(load_config(arguments.config)), indent=2
            )
        )
        return
    if arguments.command == "nba-baseline":
        config = load_config(arguments.config)
        if config.dataset["adapter"] != "nba_game_log":
            raise SystemExit("nba-baseline requires an NBA game-log configuration")
        rows = load_project_dataset(config).observations
        errors = rows["projected_wins"] - rows["final_wins"]
        print(
            json.dumps(
                {
                    "teams_by_season": rows.groupby("season").size().to_dict(),
                    "cutoff": int(rows["games_played"].iloc[0]),
                    "mae": float(errors.abs().mean()),
                    "rmse": float(errors.pow(2).mean() ** 0.5),
                },
                indent=2,
            )
        )
        return
    if arguments.command == "train-example":
        config = load_config(arguments.config)
        dataset = load_project_dataset(config)
        result = fit_supervised_candidate(
            dataset,
            config,
            task_name="classification",
            model_name=arguments.model,
        )
        output = save_bundle(result, dataset, config, Path(arguments.output))
        print(f"Saved model bundle: {output}")
        return
    app = create_nba_app(arguments.artifact)
    uvicorn.run(app, host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
