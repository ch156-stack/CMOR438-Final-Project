"""Focused checks for the NBA snapshot information boundary."""

import pytest

from dsm_project.data.nba import TeamGame, TeamSnapshot, build_team_snapshot


def test_snapshot_excludes_later_games() -> None:
    games = [TeamGame("001", 1, 110, 100), TeamGame("002", 2, 95, 101)]
    expected = TeamSnapshot("002", 2, 1, 1, 2.0, 41.0)
    assert build_team_snapshot(games, cutoff=2) == expected
    assert (
        build_team_snapshot([TeamGame("003", 3, 150, 90), *reversed(games)], cutoff=2)
        == expected
    )


@pytest.mark.parametrize(
    ("games", "error"),
    [
        ([TeamGame("001", 1, 110, 100)], "exactly once"),
        (
            [TeamGame("001", 1, 110, 100), TeamGame("001", 2, 95, 101)],
            "duplicate",
        ),
        (
            [TeamGame("001", 1, 100, 100), TeamGame("002", 2, 95, 101)],
            "valid final scores",
        ),
    ],
)
def test_snapshot_rejects_invalid_prefix(games: list[TeamGame], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        build_team_snapshot(games, cutoff=2)


def test_configured_fixture_builds_snapshot_and_independent_target() -> None:
    from dsm_project.config import load_config
    from dsm_project.data import load_project_dataset

    dataset = load_project_dataset(load_config("configs/nba-fixture.toml"))
    row = dataset.observations.iloc[0]
    assert row["cutoff_game_id"] == "0020"
    assert (row["wins"], row["losses"]) == (15, 5)
    assert row["projected_wins"] == 61.5
    assert row["final_wins"] == 45
    assert dataset.tasks["regression"].feature_columns == (
        "wins",
        "mean_scoring_margin",
    )
