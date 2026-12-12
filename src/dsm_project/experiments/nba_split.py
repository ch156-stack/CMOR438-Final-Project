"""Chronological development configuration for NBA experiments."""

from dataclasses import replace

from dsm_project.config import ProjectConfig


def development_seasons(config: ProjectConfig) -> ProjectConfig:
    """Validate all splits and return a config limited to development seasons."""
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

    return replace(
        config, dataset={**config.dataset, "seasons": partitions[0] + partitions[1]}
    )
