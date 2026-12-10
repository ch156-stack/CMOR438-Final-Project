"""Load NBA game logs and build a final-wins dataset."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.nba import TeamGame, build_team_snapshot

FEATURES = ("wins", "mean_scoring_margin")
COLUMNS = (
    "lg_id",
    "is_playoffs",
    "year_id",
    "team_id",
    "game_id",
    "seasongame",
    "pts",
    "opp_pts",
    "game_result",
)


class NBAGameLogAdapter:
    """Build one snapshot and a separate target per complete team-season."""

    def load(self, config: ProjectConfig) -> ProjectDataset:
        """Load FiveThirtyEight-format rows for explicitly selected seasons."""
        settings = config.dataset
        seasons = settings["seasons"]
        games = pd.read_csv(
            config.root / settings["path"],
            usecols=list(COLUMNS),
            dtype={"game_id": "string", "team_id": "string"},
        )
        eligible = games.loc[games["year_id"].isin(seasons) & games["lg_id"].eq("NBA")]
        if not eligible["is_playoffs"].isin([0, 1]).all():
            raise ValueError("NBA game rows require a valid playoff flag")
        regular = eligible.loc[eligible["is_playoffs"].eq(0)]
        if set(regular["year_id"]) != set(seasons):
            raise ValueError(
                "Regular-season games are required for every selected season"
            )
        if regular.isna().any().any() or regular["team_id"].str.strip().eq("").any():
            raise ValueError("NBA game rows require all input fields")
        for column in ("seasongame", "pts", "opp_pts"):
            if not regular[column].mod(1).eq(0).all():
                raise ValueError(f"NBA game rows require integer {column}")
        outcomes = regular["pts"].gt(regular["opp_pts"]).map({True: "W", False: "L"})
        if not outcomes.eq(regular["game_result"]).all():
            raise ValueError("NBA game results must agree with final scores")
        cutoff = settings.get("cutoff", 20)
        scheduled_games = settings.get("scheduled_games", 82)
        rows = []
        for (season, team), group in regular.groupby(["year_id", "team_id"]):
            team_games = [
                TeamGame(
                    row.game_id, int(row.seasongame), int(row.pts), int(row.opp_pts)
                )
                for row in group.itertuples(index=False)
            ]
            if len(team_games) != scheduled_games:
                raise ValueError(
                    f"{season} {team} requires {scheduled_games} regular-season games"
                )
            full_season = build_team_snapshot(
                team_games, cutoff=scheduled_games, scheduled_games=scheduled_games
            )
            snapshot = build_team_snapshot(
                team_games, cutoff=cutoff, scheduled_games=scheduled_games
            )
            rows.append(
                {
                    "snapshot_id": f"{season}:{team}:{cutoff}",
                    "season": season,
                    "team": team,
                    **asdict(snapshot),
                    "final_wins": full_season.wins,
                }
            )

        regression = config.tasks["regression"]
        dataset = ProjectDataset(
            observations=pd.DataFrame(rows),
            identifier="snapshot_id",
            tasks={
                "regression": TaskDefinition(
                    name=regression["name"],
                    kind=TaskKind.REGRESSION,
                    feature_columns=FEATURES,
                    target_column="final_wins",
                    metric=regression["metric"],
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
