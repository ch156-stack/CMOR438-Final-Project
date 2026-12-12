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
and RMSE for all candidates. It compares the template's batch-gradient
exemplar with scikit-learn least squares, win-rate extrapolation, and a
training-mean forecast. The registered project ridge estimator and the
scikit-learn Ridge reference both use a fixed alpha of 1 on scaled features.
The ridge penalty shrinks slopes while leaving the intercept unpenalized.

The earlier descriptive baseline included 2014–15. The reserved season can
support a later candidate comparison, but a strictly untouched final audit
would need an additional season with suitable coverage. Historical
classification requires separately reconciled conference labels.

### Local conference-tier dataset

`configs/nba-tiers.toml` loads the ESPN-derived exports audited in
`docs/DATASET_CARD.md`. Place the audited files under `data/local/espn/`
using the names `team_box_<ending year>.csv` and
`standings_<ending year>.csv`. The 2017 and 2018 score recoveries also use
`schedule_2017.csv` and `schedule_2018.csv` when needed. Keep these exports
local while reuse and redistribution permissions are pending.

The configured classification inputs are game-20 wins and mean scoring margin.
The adapter derives `conference_tier` separately from the season-end standings.
Use the declared chronological season partitions for tier model development.
The template's generic supervised runner uses random row splits and is unsuitable
for this dataset.

The style configuration at `configs/nba-style.toml` uses the same local ESPN
exports. Load it through `development_seasons` before calling
`load_project_dataset` for exploratory work so the reserved seasons stay out of
the development run.
