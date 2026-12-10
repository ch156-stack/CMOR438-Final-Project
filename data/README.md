# Data boundary

`data/local/` is ignored by Git and is the default location for student-supplied
files. Do not weaken this rule to make a notebook convenient.

The untouched template uses the Wine Recognition dataset packaged with
scikit-learn. The original data are credited to the UCI Machine Learning
Repository and described in scikit-learn's dataset documentation. The template
loads them without network access; it does not redistribute a second raw copy.

`data/fixtures/` is reserved for small, public, CI-safe records. A project fixture
must preserve the relevant schema and failure cases without exposing private or
restricted observations. Document whether a fixture is sampled, deidentified,
aggregated, or constructed.

Every project must complete `docs/DATASET_CARD.md` and provide a repeatable
ingestion or authorized-access procedure.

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

For the historical run, download the [FiveThirtyEight Historical NBA Elo CSV](https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv)
to `data/local/fivethirtyeight-nbaallelo.csv`. FiveThirtyEight publishes the file
under its [CC BY 4.0 data terms](https://github.com/fivethirtyeight/data#readme)
and credits Basketball Reference for the game information.

```bash
uv run dsm-project --config configs/nba-historical.toml nba-baseline
```

This command scores the fixed win-rate formula across all configured seasons.
The aggregate describes this sample. Chronological model selection and held-out
evaluation will use separate season partitions.
