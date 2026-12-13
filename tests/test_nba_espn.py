from dataclasses import replace

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.supervised import evaluate_supervised_estimator


@pytest.mark.parametrize("config_name", ["nba-tiers", "nba-modern-wins"])
def test_espn_adapter_separates_late_results_from_game20_features(
    tmp_path, config_name
):
    standings = []
    games = []
    for team in range(30):
        conference = "Eastern Conference" if team < 15 else "Western Conference"
        score = 100 + team * team
        opponent = team ^ 1
        opponent_score = 100 + opponent * opponent
        stats = {
            "wins": 82 if score > opponent_score else 0,
            "losses": 82 if score < opponent_score else 0,
            "pointsFor": 82 * score,
            "pointsAgainst": 82 * opponent_score,
        }
        standings.extend(
            (conference, team, stat, value) for stat, value in stats.items()
        )
        for date in pd.date_range("2023-10-01", periods=82):
            games.append(
                (
                    f"{date.date()}-{team // 2}",
                    date,
                    team,
                    opponent,
                    2,
                    score,
                    opponent_score,
                )
            )

    pd.DataFrame(
        standings, columns=["group_name", "team_id", "stat_name", "value"]
    ).to_csv(tmp_path / "standings_2024.csv", index=False)
    game_log = pd.DataFrame(
        games,
        columns=[
            "game_id",
            "game_date_time",
            "team_id",
            "opponent_team_id",
            "season_type",
            "team_score",
            "opponent_team_score",
        ],
    )
    path = tmp_path / "team_box_2024.csv"
    game_log.to_csv(path, index=False)
    config = load_config(f"configs/{config_name}.toml")
    config = replace(
        config, dataset={**config.dataset, "path": str(tmp_path), "seasons": [2024]}
    )
    original = load_project_dataset(config)
    task = original.tasks["classification"]
    assert task.feature_columns == ("wins", "mean_scoring_margin")
    assert task.target_column == "conference_tier"
    assert original.observations[task.target_column].value_counts().to_dict() == {
        "top": 10,
        "middle": 10,
        "bottom": 10,
    }

    if config_name == "nba-modern-wins":
        regression = original.tasks["regression"]
        assert regression.feature_columns == ("wins", "mean_scoring_margin")
        assert regression.target_column == "final_wins"
        assert regression.metric == "mean_absolute_error"
        assert original.observations["final_wins"].value_counts().to_dict() == {
            0: 15,
            82: 15,
        }
    else:
        assert "final_wins" not in original.observations

    late_games = game_log["game_date_time"] >= pd.Timestamp("2023-11-01")
    game_log.loc[late_games, ["team_score", "opponent_team_score"]] += 10
    game_log.to_csv(path, index=False)
    revised = load_project_dataset(config)
    pd.testing.assert_frame_equal(revised.observations, original.observations)

    with pytest.raises(ValueError, match="chronological whole-season evaluation"):
        evaluate_supervised_estimator(
            original,
            config,
            task_name="classification",
            estimator_name="prior",
            estimator=DummyClassifier(),
        )
