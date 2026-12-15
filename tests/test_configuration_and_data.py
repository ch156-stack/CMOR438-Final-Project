"""Contracts for configuration and bring-your-own-data boundaries."""

from dataclasses import replace

import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.contracts import TaskKind
from dsm_project.data import load_project_dataset


def test_default_configuration_loads_validated_nba_fixture() -> None:
    config = load_config()
    dataset = load_project_dataset(config)

    assert len(dataset.observations) == 1
    assert dataset.observations[dataset.identifier].is_unique
    assert dataset.tasks["regression"].kind is TaskKind.REGRESSION
    assert dataset.tasks["regression"].target_column == "final_wins"


def test_dataset_validation_detects_duplicate_identifiers() -> None:
    config = load_config()
    dataset = load_project_dataset(config)
    observations = pd.concat([dataset.observations] * 2, ignore_index=True)
    duplicate_dataset = replace(dataset, observations=observations)

    with pytest.raises(ValueError, match="must be unique"):
        duplicate_dataset.validate()
