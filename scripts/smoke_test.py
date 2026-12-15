"""Exercise the NBA wins pipeline on constructed records without network access."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from build_nba_service_fixture import build_fixture
from fastapi.testclient import TestClient
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.artifacts import load_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.service.nba import create_nba_app


def synthetic_games() -> pd.DataFrame:
    """Construct three training team-seasons and one later evaluation row."""
    rows = []
    for index, early_wins in enumerate((5, 10, 15, 12)):
        season = 2023 if index < 3 else 2024
        late_wins = early_wins + 15
        for game in range(1, 83):
            won = game <= early_wins or 20 < game <= 20 + late_wins
            rows.append(
                {
                    "lg_id": "NBA",
                    "is_playoffs": 0,
                    "year_id": season,
                    "team_id": f"SYN{index}",
                    "game_id": f"{season}-{index}-{game}",
                    "seasongame": game,
                    "pts": 110 if won else 90,
                    "opp_pts": 100,
                    "game_result": "W" if won else "L",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Check cutoff isolation, model fitting, artifact round trip, and prediction."""
    config = load_config("configs/nba-fixture.toml")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "games.csv"
        config = replace(
            config,
            dataset={**config.dataset, "path": str(path), "seasons": [2023, 2024]},
        )
        games = synthetic_games()
        games.to_csv(path, index=False)
        dataset = load_project_dataset(config)
        rows = dataset.observations
        task = dataset.tasks["regression"]
        features = list(task.feature_columns)
        target = task.target_column
        np.testing.assert_array_equal(rows["games_played"], [20] * 4)
        np.testing.assert_array_equal(rows["wins"], [5, 10, 15, 12])
        np.testing.assert_array_equal(rows[target], [25, 35, 45, 39])
        assert target not in features

        # Flip the first post-cutoff win. Only the affected target should change.
        game21 = games["game_id"].eq("2023-0-21")
        games.loc[game21, ["pts", "game_result"]] = [90, "L"]
        games.to_csv(path, index=False)
        revised = load_project_dataset(config).observations
        pd.testing.assert_frame_equal(revised[features], rows[features])
        np.testing.assert_array_equal(revised[target], [24, 35, 45, 39])

        train = rows.loc[rows["season"].eq(2023)]
        holdout = rows.loc[rows["season"].eq(2024)]
        model_name = "batch_linear_regression"
        model = make_pipeline(StandardScaler(), create_student_algorithm(model_name))
        model.fit(train[features], train[target])
        x = holdout[features]
        predictions = model.predict(x)
        np.testing.assert_allclose(predictions, [39], atol=1e-5)
        bundle_path = Path(directory) / "bundle"
        build_fixture(bundle_path, fitted_wins=model)
        reloaded = load_bundle(bundle_path / "regression")
        np.testing.assert_array_equal(reloaded.estimator.predict(x), predictions)
        with TestClient(create_nba_app(bundle_path)) as client:
            health = client.get("/health")
            health.raise_for_status()
            response = client.post(
                "/predict",
                json={
                    "wins": int(x.iloc[0]["wins"]),
                    "mean_scoring_margin": float(x.iloc[0]["mean_scoring_margin"]),
                },
            )
            response.raise_for_status()
            forecast = response.json()
            assert forecast["model_ids"] == health.json()["model_ids"]
            np.testing.assert_allclose(forecast["projected_final_wins"], predictions[0])
            assert set(forecast["tier_probabilities"]) == {"top", "middle", "bottom"}
            np.testing.assert_allclose(sum(forecast["tier_probabilities"].values()), 1)
    print("NBA fixture smoke test passed.")


if __name__ == "__main__":
    main()
