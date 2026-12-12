"""Evaluate NBA conference-tier baselines on chronological validation seasons."""

from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss

from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset
from dsm_project.data.nba_tiers import rank_conference_tiers
from dsm_project.experiments.nba_split import development_seasons

TIERS = ("top", "middle", "bottom")


def evaluate_nba_tier_baselines(config: ProjectConfig) -> dict:
    """Fit the frequency baseline and evaluate both methods on validation."""
    if config.dataset["adapter"] != "nba_espn":
        raise ValueError("NBA conference-tier baselines require the ESPN adapter")
    dataset = load_project_dataset(development_seasons(config))
    rows = dataset.observations
    train = rows.loc[rows["season"].isin(config.split["train_seasons"])]
    validation = rows.loc[rows["season"].isin(config.split["validation_seasons"])]
    target = dataset.tasks["classification"].target_column
    frequencies = (
        train[target].value_counts(normalize=True).reindex(TIERS, fill_value=0)
    )
    ordered_probabilities = frequencies.sort_index()
    probabilities = np.tile(ordered_probabilities.to_numpy(), (len(validation), 1))

    predictions, ties = game20_standings_predictions(validation)
    actual = validation.set_index("snapshot_id")[target]
    scored = actual.loc[list(predictions)]
    predicted = list(predictions.values())
    return {
        "train_seasons": config.split["train_seasons"],
        "validation_seasons": config.split["validation_seasons"],
        "reserved_test_seasons": config.split["test_seasons"],
        "training_rows": len(train),
        "validation_rows": len(validation),
        "tier_order": TIERS,
        "training_frequency": {
            "probabilities": frequencies.to_dict(),
            "log_loss": float(
                log_loss(
                    validation[target],
                    probabilities,
                    labels=list(ordered_probabilities.index),
                )
            ),
        },
        "game20_standings": {
            "macro_f1": float(
                f1_score(
                    scored,
                    predicted,
                    labels=list(TIERS),
                    average="macro",
                    zero_division=0,
                )
            ),
            "confusion_matrix": confusion_matrix(
                scored, predicted, labels=list(TIERS)
            ).tolist(),
            "scored_rows": len(scored),
            "coverage": len(scored) / len(validation),
            "boundary_ties": ties,
        },
    }


def game20_standings_predictions(validation: pd.DataFrame) -> tuple[dict, list]:
    """Return baseline predictions and ties for the given team-season rows."""
    predictions = {}
    ties = []
    for (season, conference), group in validation.groupby(["season", "conference"]):
        rankings = {
            row.snapshot_id: (
                Fraction(row.wins),
                Fraction(str(row.mean_scoring_margin)),
            )
            for row in group.itertuples(index=False)
        }
        assigned, boundaries = rank_conference_tiers(rankings)
        predictions.update(assigned)
        if boundaries:
            ties.append(
                {
                    "season": int(season),
                    "conference": conference,
                    "boundaries": boundaries,
                    "unassigned_rows": len(group) - len(assigned),
                }
            )
    return predictions, ties
