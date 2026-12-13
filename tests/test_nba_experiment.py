"""Checks for the NBA development-only experiment boundary."""

from dataclasses import replace

import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.experiments import nba


@pytest.mark.parametrize("config_name", ["nba-historical", "nba-modern-wins"])
def test_nba_experiment_loads_only_development_seasons(
    monkeypatch, config_name
) -> None:
    config = load_config(f"configs/{config_name}.toml")
    train = config.split["train_seasons"]
    validation = config.split["validation_seasons"]
    rows = pd.DataFrame(
        {
            "snapshot_id": ["a", "b", "c", "d"],
            "season": [train[0], train[0], validation[0], validation[-1]],
            "wins": [5, 15, 7, 13],
            "projected_wins": [20.5, 61.5, 28.7, 53.3],
            "final_wins": [20, 60, 28, 52],
        }
    )

    def load_development(development_config):
        assert development_config.dataset["seasons"] == train + validation
        return ProjectDataset(
            rows,
            "snapshot_id",
            {
                "regression": TaskDefinition(
                    "wins", TaskKind.REGRESSION, ("wins",), "final_wins", "rmse"
                )
            },
            DatasetProvenance("fixture", "constructed", "constructed", "team-season"),
        )

    monkeypatch.setattr(nba, "load_project_dataset", load_development)
    report = nba.evaluate_nba_wins(config)
    assert report["reserved_test_seasons"] == config.split["test_seasons"]
    assert set(report["candidates"]["training_mean"]["by_season"]) == set(validation)
    assert report["candidates"]["reference_least_squares"]["mae"] == pytest.approx(0)
    assert report["candidates"]["template_batch_linear"]["mae"] < 0.001
    assert report["candidates"]["training_mean"]["mae"] == 12


def test_nba_experiment_rejects_overlapping_seasons() -> None:
    config = load_config("configs/nba-historical.toml")
    config = replace(config, split={**config.split, "validation_seasons": [2011]})
    with pytest.raises(ValueError, match="distinct chronological"):
        nba.evaluate_nba_wins(config)
