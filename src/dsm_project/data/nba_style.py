"""Build offensive style profiles from the first 20 regular-season games."""

import pandas as pd

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.nba_espn import load_espn_regular_games

_BOX_COLUMNS = (
    "field_goals_attempted",
    "field_goals_made",
    "three_point_field_goals_attempted",
    "free_throws_attempted",
    "assists",
    "offensive_rebounds",
)
FEATURES = (
    "three_point_attempt_share",
    "free_throw_attempt_rate",
    "assist_rate_on_made_baskets",
    "offensive_rebounds_per_game",
)
_CUTOFF = 20


def build_style_profile(games: pd.DataFrame) -> dict[str, float]:
    """Summarize one team's offensive box scores through its 20th game."""
    if len(games) < _CUTOFF:
        raise ValueError("At least 20 completed games are required")
    dates = pd.to_datetime(games["game_date_time"], utc=True)
    if dates.isna().any() or not dates.is_unique:
        raise ValueError("Style profiles require distinct game timestamps")
    prefix = (
        games.assign(game_date_time=dates).sort_values("game_date_time").head(_CUTOFF)
    )
    box = prefix.loc[:, list(_BOX_COLUMNS)]
    if (
        not box.mod(1).eq(0).all().all()
        or not box.ge(0).all().all()
        or not box["three_point_field_goals_attempted"]
        .le(box["field_goals_attempted"])
        .all()
        or not box["field_goals_made"].le(box["field_goals_attempted"]).all()
        or not box["assists"].le(box["field_goals_made"]).all()
    ):
        raise ValueError("Invalid box-score counts in the game-20 window")
    totals = box.sum()
    attempts = totals["field_goals_attempted"]
    made = totals["field_goals_made"]
    if attempts <= 0 or made <= 0:
        raise ValueError("Style profiles require positive field-goal denominators")
    return {
        "three_point_attempt_share": float(
            totals["three_point_field_goals_attempted"] / attempts
        ),
        "free_throw_attempt_rate": float(totals["free_throws_attempted"] / attempts),
        "assist_rate_on_made_baskets": float(totals["assists"] / made),
        "offensive_rebounds_per_game": float(totals["offensive_rebounds"] / _CUTOFF),
    }


class NBAStyleAdapter:
    """Load NBA profiles without reading final wins, points, or tier labels."""

    def load(self, config: ProjectConfig) -> ProjectDataset:
        settings = config.dataset
        root = config.root / settings["path"]
        rows = []
        for season in settings["seasons"]:
            identities = pd.read_csv(
                root / f"standings_{season}.csv",
                usecols=["team_id"],
                dtype={"team_id": str},
            )
            team_ids = set(identities["team_id"].dropna())
            games = load_espn_regular_games(
                root,
                season,
                team_ids,
                columns=("team_id", "game_id", "game_date_time", *_BOX_COLUMNS),
            )
            if (
                len(team_ids) != 30
                or set(games["team_id"]) != team_ids
                or games["game_id"].isna().any()
                or games.duplicated(["team_id", "game_id"]).any()
                or not games.groupby("team_id").size().eq(82).all()
            ):
                raise ValueError(f"{season} requires complete team game logs")
            for team, group in games.groupby("team_id"):
                rows.append(
                    {
                        "snapshot_id": f"{season}:{team}:{_CUTOFF}",
                        "season": season,
                        "espn_team_id": team,
                        **build_style_profile(group),
                    }
                )
        task = config.tasks["style"]
        dataset = ProjectDataset(
            observations=pd.DataFrame(rows),
            identifier="snapshot_id",
            tasks={
                "style": TaskDefinition(
                    task["name"], TaskKind.UNSUPERVISED, FEATURES, None, task["metric"]
                )
            },
            provenance=DatasetProvenance(
                settings["name"],
                settings["source"],
                settings["license"],
                settings["observation_unit"],
            ),
        )
        dataset.validate()
        return dataset
