import pandas as pd
import pytest

from dsm_project.data.nba_style import build_style_profile


@pytest.fixture
def games():
    return pd.DataFrame(
        {
            "game_date_time": pd.date_range("2023-10-01", periods=21),
            "field_goals_attempted": [50] * 10 + [100] * 11,
            "field_goals_made": [25] * 10 + [50] * 11,
            "three_point_field_goals_attempted": [25] * 10 + [25] * 11,
            "free_throws_attempted": [15] * 21,
            "assists": [15] * 21,
            "offensive_rebounds": [10] * 21,
        }
    )


def test_style_uses_ratios_of_totals_and_ignores_later_games(games):
    expected = {
        "three_point_attempt_share": 500 / 1500,
        "free_throw_attempt_rate": 300 / 1500,
        "assist_rate_on_made_baskets": 300 / 750,
        "offensive_rebounds_per_game": 10,
    }
    assert build_style_profile(games.iloc[::-1]) == pytest.approx(expected)
    games.loc[20, "offensive_rebounds"] = float("nan")
    games.loc[20, "assists"] = 100
    assert build_style_profile(games) == pytest.approx(expected)


@pytest.mark.parametrize("count", [float("nan"), -1, 1.5, 100])
def test_style_rejects_invalid_assist_counts_within_cutoff(games, count):
    games = games.astype({"assists": float})
    games.loc[0, "assists"] = count
    with pytest.raises(ValueError, match="Invalid box-score counts"):
        build_style_profile(games)


def test_style_rejects_zero_made_field_goals(games):
    games[["field_goals_made", "assists"]] = 0
    with pytest.raises(ValueError, match="positive field-goal denominators"):
        build_style_profile(games)
