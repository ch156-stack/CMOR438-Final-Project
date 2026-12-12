from dataclasses import replace
from math import log
from types import SimpleNamespace

import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.experiments import nba_tier_baselines


def test_tier_baselines_use_training_frequencies_and_skip_reserved_seasons(monkeypatch):
    config = load_config("configs/nba-tiers.toml")
    records = [
        {"season": 2017, "conference_tier": tier}
        for tier in ["top"] * 6 + ["middle"] * 3 + ["bottom"]
    ]
    for index in range(15):
        wins = 16 - index
        if index in (5, 10):
            wins += 1
        records.append(
            {
                "season": 2023,
                "conference": "East",
                "snapshot_id": str(index),
                "wins": wins,
                "mean_scoring_margin": 1 if index == 4 else 0,
                "conference_tier": ("top", "middle", "bottom")[index // 5],
            }
        )

    def load_development(development_config):
        assert development_config.dataset["seasons"] == [
            2017,
            2018,
            2019,
            2022,
            2023,
            2024,
        ]
        return SimpleNamespace(
            observations=pd.DataFrame(records),
            tasks={"classification": SimpleNamespace(target_column="conference_tier")},
        )

    monkeypatch.setattr(nba_tier_baselines, "load_project_dataset", load_development)
    result = nba_tier_baselines.evaluate_nba_tier_baselines(config)
    prior = result["training_frequency"]
    assert prior["probabilities"] == {"top": 0.6, "middle": 0.3, "bottom": 0.1}
    assert sum(prior["probabilities"].values()) == pytest.approx(1)
    assert prior["log_loss"] == pytest.approx(-(log(0.6) + log(0.3) + log(0.1)) / 3)
    standings = result["game20_standings"]
    assert standings["confusion_matrix"] == [[5, 0, 0], [0, 4, 0], [0, 0, 4]]
    assert standings["coverage"] == pytest.approx(13 / 15)
    assert standings["boundary_ties"][0]["boundaries"] == [10]


def test_overlapping_season_partitions_are_rejected_before_loading():
    config = load_config("configs/nba-tiers.toml")
    config = replace(config, split={**config.split, "validation_seasons": [2022, 2024]})
    with pytest.raises(ValueError, match="distinct chronological"):
        nba_tier_baselines.evaluate_nba_tier_baselines(config)
