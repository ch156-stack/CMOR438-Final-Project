# NBA data setup

Keep downloaded inputs and derived CSVs under Git-ignored `data/local/`.
The [synthetic fixture](fixtures/README.md) supports verification without
downloading game data.

## Modern NBA datasets

`configs/nba-tiers.toml` and `configs/nba-modern-wins.toml` use the ESPN-derived exports
described in the [dataset card](../docs/DATASET_CARD.md). Place the audited files under `data/local/espn/`
using the names `team_box_<ending year>.csv` and
`standings_<ending year>.csv`. The 2017 and 2018 score recoveries also use
`schedule_2017.csv` and `schedule_2018.csv` when needed. Keep these exports
local while reuse and redistribution permissions are pending.

The configured classification inputs are game-20 wins and mean scoring margin.
The adapter derives `conference_tier` separately from the season-end standings.
Use the declared chronological season partitions for tier model development.
The wins and tier experiments both use whole-season splits.

The style configuration at `configs/nba-style.toml` uses the same local ESPN
exports. Load it through `development_seasons` before calling
`load_project_dataset` for exploratory work so the reserved seasons stay out of
the development run.

Train on season-ending years 2017, 2018, 2019, and 2022. Validate on 2023 and
2024. See the [reserved-season evaluation](../docs/RESERVED_SEASON_EVALUATION.md)
for scoring on 2025 and 2026 under the frozen model choices.

## NBA snapshot baseline

[Project task #9](https://github.com/ch156-stack/CMOR438-Final-Project/issues/9)
tracks the snapshot adapter and wins baseline.

From the repository root, run the configured baseline on the constructed fixture.

```bash
uv run dsm-project --config configs/nba-fixture.toml nba-baseline
```

The fixture contains one synthetic team's 82 completed games. It goes 15–5
through game 20 and finishes with 45 wins. The baseline projects 61.5 wins,
so its absolute error is 16.5. Season-end wins are stored as the target.

## Earlier FiveThirtyEight wins comparison

For the earlier wins comparison, download the [FiveThirtyEight Historical NBA Elo CSV](https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv)
to `data/local/fivethirtyeight-nbaallelo.csv`. FiveThirtyEight publishes the file
under its [CC BY 4.0 data terms](https://github.com/fivethirtyeight/data#readme)
and credits Basketball Reference for the game information.

```bash
uv run dsm-project --config configs/nba-historical.toml nba-baseline
```

This command scores the fixed win-rate formula across all configured seasons.
The aggregate describes this sample. The final evaluation uses the modern ESPN-derived dataset.

## NBA supervised development comparison

[Project task #11](https://github.com/ch156-stack/CMOR438-Final-Project/issues/11)
tracks the registered wins estimator and its verification.

Run the comparison with the historical CSV in place.

```bash
uv run dsm-project --config configs/nba-historical.toml nba-experiment
```

The initial development configuration trains on 2010–11, validates on
2013–14, and reserves 2014–15. Season identifiers use the ending year. This
comparison builds snapshots only for training and validation, fits each
scaler on training rows, and emits per-team validation predictions and MAE
and RMSE for all candidates. It compares batch-gradient linear
regression with scikit-learn least squares, win-rate extrapolation, and a
training-mean forecast. The registered project ridge estimator and the
scikit-learn Ridge reference both use a fixed alpha of 1 on scaled features.
The ridge penalty shrinks slopes while leaving the intercept unpenalized.

The descriptive baseline already included 2014–15. The project’s reserved-season
evidence comes from the separate modern dataset.
