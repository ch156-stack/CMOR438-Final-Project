"""Build game-20 classification observations from local ESPN exports."""

from collections.abc import Collection
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.nba import TeamGame, build_team_snapshot
from dsm_project.data.nba_tiers import FinalTeamRecord, assign_conference_tiers

_CUP_FINALS = {"401607495", "401734908", "401809839"}
_MISSING_GAMES = {2017: "400900132", 2018: "400975285"}
_RECORD_COLUMNS = ("wins", "losses", "pointsFor", "pointsAgainst")
_GAME_COLUMNS = (
    "game_id",
    "game_date_time",
    "team_id",
    "team_score",
    "opponent_team_score",
)
_FEATURES = ("wins", "mean_scoring_margin")


def load_espn_regular_games(
    root: Path,
    season: int,
    team_ids: Collection[str],
    *,
    columns: tuple[str, ...] = _GAME_COLUMNS,
) -> pd.DataFrame:
    """Select eligible ESPN team games and recover known missing schedule scores."""
    games = pd.read_csv(
        root / f"team_box_{season}.csv",
        dtype={"game_id": str, "team_id": str, "opponent_team_id": str},
    )
    games = games.loc[
        games["season_type"].eq(2)
        & ~games["game_id"].isin(_CUP_FINALS)
        & games["team_id"].isin(team_ids)
        & games["opponent_team_id"].isin(team_ids),
        list(columns),
    ]
    missing_id = _MISSING_GAMES.get(season)
    if missing_id and not games["game_id"].eq(missing_id).any():
        schedule = pd.read_csv(
            root / f"schedule_{season}.csv",
            dtype={"game_id": str, "home_id": str, "away_id": str},
        )
        match = schedule.loc[
            schedule["game_id"].eq(missing_id)
            & schedule["season_type"].eq(2)
            & schedule["status_type_completed"].eq(True)
        ]
        if len(match) != 1:
            raise ValueError(f"Missing completed schedule game {missing_id}")
        game = next(match.itertuples(index=False))
        recovery = pd.DataFrame(
            [
                (
                    missing_id,
                    game.game_date_time,
                    game.home_id,
                    game.home_score,
                    game.away_score,
                ),
                (
                    missing_id,
                    game.game_date_time,
                    game.away_id,
                    game.away_score,
                    game.home_score,
                ),
            ],
            columns=list(_GAME_COLUMNS),
        )
        games = pd.concat([games, recovery], ignore_index=True)

    return games


def _season_rows(root: Path, season: int, *, include_final_wins: bool) -> list[dict]:
    standings = pd.read_csv(root / f"standings_{season}.csv", dtype={"team_id": str})
    stats = standings.loc[standings["stat_name"].isin(_RECORD_COLUMNS)].pivot(
        index=["group_name", "team_id"], columns="stat_name", values="value"
    )
    stats = stats[list(_RECORD_COLUMNS)]
    if (
        set(stats.index.get_level_values("group_name"))
        != {"Eastern Conference", "Western Conference"}
        or not stats.index.get_level_values("team_id").is_unique
        or not stats.mod(1).eq(0).all().all()
        or not (stats["wins"] + stats["losses"]).eq(82).all()
    ):
        raise ValueError(f"{season} requires complete 82-game conference standings")
    labels = {}
    for _, conference in stats.groupby(level="group_name"):
        labels.update(
            assign_conference_tiers(
                [
                    FinalTeamRecord(team, *map(int, values))
                    for (_, team), values in zip(
                        conference.index, conference.to_numpy(), strict=True
                    )
                ]
            )
        )

    games = load_espn_regular_games(root, season, labels.keys())
    if (
        games.isna().any().any()
        or games.duplicated(["team_id", "game_id"]).any()
        or not games.groupby("game_id").size().eq(2).all()
        or set(games["team_id"]) != labels.keys()
        or not games[["team_score", "opponent_team_score"]].mod(1).eq(0).all().all()
        or games["team_score"].eq(games["opponent_team_score"]).any()
    ):
        raise ValueError(f"{season} has invalid team-game rows")
    games["game_date_time"] = pd.to_datetime(games["game_date_time"], utc=True)
    pairs = games.set_index("game_id")
    reverse_scores = pairs[["opponent_team_score", "team_score"]].copy()
    reverse_scores.columns = ["team_score", "opponent_team_score"]
    scores = pairs[["team_score", "opponent_team_score"]]
    if (
        not scores.sort_values(list(scores.columns))
        .sort_index(kind="stable")
        .equals(
            reverse_scores.sort_values(list(scores.columns)).sort_index(kind="stable")
        )
        or not pairs.groupby(level=0)["game_date_time"].nunique().eq(1).all()
    ):
        raise ValueError(f"{season} team-game rows do not agree")
    conferences = dict(
        zip(
            stats.index.get_level_values("team_id"),
            stats.index.get_level_values("group_name"),
            strict=True,
        )
    )
    stats = stats.droplevel("group_name")
    rows = []
    for team, group in games.groupby("team_id"):
        final_wins = int(group["team_score"].gt(group["opponent_team_score"]).sum())
        if (
            len(group) != 82
            or final_wins != stats.at[team, "wins"]
            or not group["game_date_time"].is_unique
        ):
            raise ValueError(f"{season} {team} game log does not reconcile")
        prefix = group.sort_values("game_date_time").head(20)
        snapshot = build_team_snapshot(
            [
                TeamGame(
                    row.game_id,
                    number,
                    int(row.team_score),
                    int(row.opponent_team_score),
                )
                for number, row in enumerate(prefix.itertuples(index=False), 1)
            ]
        )
        rows.append(
            {
                "snapshot_id": f"{season}:{team}:20",
                "season": season,
                "espn_team_id": team,
                "conference": conferences[team],
                **asdict(snapshot),
                "conference_tier": labels[team],
                **({"final_wins": final_wins} if include_final_wins else {}),
            }
        )
    return rows


class NBAESPNAdapter:
    def load(self, config: ProjectConfig) -> ProjectDataset:
        settings = config.dataset
        root = config.root / settings["path"]
        regression = config.tasks.get("regression")
        observations = pd.DataFrame(
            [
                row
                for season in settings["seasons"]
                for row in _season_rows(
                    root, season, include_final_wins=regression is not None
                )
            ]
        )
        task = config.tasks["classification"]
        dataset = ProjectDataset(
            observations=observations,
            identifier="snapshot_id",
            tasks={
                "classification": TaskDefinition(
                    task["name"],
                    TaskKind.CLASSIFICATION,
                    _FEATURES,
                    "conference_tier",
                    task["metric"],
                ),
            },
            provenance=DatasetProvenance(
                settings["name"],
                settings["source"],
                settings["license"],
                settings["observation_unit"],
            ),
        )
        if regression is not None:
            dataset.tasks["regression"] = TaskDefinition(
                regression["name"],
                TaskKind.REGRESSION,
                _FEATURES,
                "final_wins",
                regression["metric"],
            )
        dataset.validate()
        return dataset
