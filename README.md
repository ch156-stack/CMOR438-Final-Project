# NBA Team Analytics & Standings Predictor

How much do the first 20 regular-season games tell us about an NBA team?
This project forecasts final wins and conference tier and explores offensive
style for fans and student analysts. Each row represents a team-season at
its 20th completed game. Forecasts are for educational comparison.

## What the project found

On 60 reserved team-seasons from 2024–25 and 2025–26, the frozen wins model
averaged **5.288 wins MAE**, compared with **6.385** for win-rate extrapolation.
Bagging reached **0.710 log loss**, compared with **1.099** for training tier
frequencies. It correctly identified **8 of 20 middle-tier teams**. Offensive
style groups overlap. In development, the density-based analysis found a
tradeoff between the number of groups and the share of teams assigned to them.
See the [reserved-season report](docs/RESERVED_SEASON_EVALUATION.md) and the
style notebook for details.

## Install and verify

Install Git and [uv](https://docs.astral.sh/uv/). To run notebooks in VS Code,
install the Python and Jupyter extensions. Clone this repository with an
account that has access and run the commands from its root.

```bash
git clone https://github.com/ch156-stack/CMOR438-Final-Project.git
cd CMOR438-Final-Project
uv python install
uv sync --locked
uv run --locked python scripts/setup_project.py
uv run --locked ruff check src tests scripts
uv run --locked pytest -q
uv run --locked python scripts/smoke_test.py
uv run --locked dsm-project nba-baseline
```

The fixture is synthetic. The tests and fixture command run without NBA
downloads. Project quality CI runs on pull requests and pushes to `main`.
It checks locked installation, lint, build, tests, and an NBA wins smoke path
using synthetic data. The smoke check verifies the game-20 cutoff, fits a model,
and checks predictions after saving, reloading, and calling the API in process.
The Docker check starts the NBA service with synthetic bundles and verifies a
prediction. CI validates notebook structure, kernel metadata, and cleared outputs.
Full execution uses the local development data.

## Data setup and case studies

See [data setup](data/README.md) and the [dataset card](docs/DATASET_CARD.md)
for the ESPN-derived [team box scores](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_team_boxscores),
[standings](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_standings),
and [schedules](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_schedules).
Download the audited seasons ending in 2017, 2018, 2019, 2022, 2023, 2024,
2025, and 2026. Place box scores and standings in `data/local/espn/` as
`team_box_<year>.csv` and `standings_<year>.csv`. Include the 2017 and 2018
schedule exports as `schedule_2017.csv` and `schedule_2018.csv` for the two
documented score recoveries. Development notebooks use the first six seasons.
Final scoring additionally requires the last two. Export revisions may differ
from the audited files. Refitting checks the development digests in
[ADR 0003](docs/decisions/0003-model-selection-freeze.md).

Keep the ESPN-derived exports local while upstream reuse and redistribution
permissions are pending. The optional historical FiveThirtyEight comparison
uses the separately documented CC BY 4.0 source.

Open each linked notebook in VS Code, select **DSM Project**, and choose
**Restart Kernel and Run All Cells**, or follow the [batch verification command](notebooks/README.md).

| Algorithm | Implementation | Notebook | Tests |
| --- | --- | --- | --- |
| Linear regression and ridge | [Batch gradient](src/dsm_project/algorithms/linear.py), [ridge](src/dsm_project/algorithms/student/ridge.py) | [Final wins](notebooks/01_final_wins_regression.ipynb) | [Linear](tests/test_algorithms.py), [ridge](tests/test_nba_ridge.py) |
| Logistic regression | [Softmax](src/dsm_project/algorithms/student/softmax.py) | [Conference tiers](notebooks/02_conference_tier_classification.ipynb) | [Tests](tests/test_nba_softmax.py) |
| Neural network | [Compact classifier](src/dsm_project/algorithms/student/neural.py) | [Conference tiers](notebooks/02_conference_tier_classification.ipynb) | [Tests](tests/test_nba_neural.py) |
| K-nearest neighbors | [KNN](src/dsm_project/algorithms/student/neighbors.py) | [Conference tiers](notebooks/02_conference_tier_classification.ipynb) | [Tests](tests/test_nba_neighbors.py) |
| Classification tree | [Gini tree](src/dsm_project/algorithms/student/tree.py) | [Conference tiers](notebooks/02_conference_tier_classification.ipynb) | [Tests](tests/test_nba_tree.py) |
| Regression tree | [Squared-error tree](src/dsm_project/algorithms/student/regression_tree.py) | [Final wins](notebooks/01_final_wins_regression.ipynb) | [Tests](tests/test_nba_regression_tree.py) |
| Random forest | [Forest](src/dsm_project/algorithms/student/forest.py) | [Conference tiers](notebooks/02_conference_tier_classification.ipynb) | [Tests](tests/test_nba_forest.py) |
| Additional ensemble | [Bagging](src/dsm_project/algorithms/student/bagging.py) | [Conference tiers](notebooks/02_conference_tier_classification.ipynb) | [Tests](tests/test_nba_bagging.py) |
| PCA | [SVD PCA](src/dsm_project/algorithms/student/pca.py) | [Offensive styles](notebooks/03_offensive_team_styles.ipynb) | [Tests](tests/test_nba_style_pca.py) |
| K-means | [Lloyd k-means](src/dsm_project/algorithms/student/kmeans.py) | [Offensive styles](notebooks/03_offensive_team_styles.ipynb) | [Tests](tests/test_nba_style_kmeans.py) |
| DBSCAN | [Density clustering](src/dsm_project/algorithms/student/dbscan.py) | [Offensive styles](notebooks/03_offensive_team_styles.ipynb) | [Tests](tests/test_nba_dbscan.py) |

## Package and evaluation

`src/dsm_project/data/` builds and validates snapshots.
`src/dsm_project/algorithms/` supplies the estimator registry and implementations.
`src/dsm_project/experiments/` runs the configured comparisons with separate
trusted-library references. `configs/` declares sources, tasks, and splits.
`scripts/` contains setup and final evaluation entry points.

Use the [artifact instructions](artifacts/README.md) to refit the frozen bundles
on the development seasons and reproduce the reserved-season report. The
[selection protocol](docs/decisions/0002-model-selection-and-final-evaluation.md)
describes the time boundary and prior data exposure. Raw exports and generated
artifacts are Git-ignored.

Results apply to the audited full-length seasons. Teams within a season share
opponents, and two reserved seasons offer limited evidence about future
performance. Game-20 features omit later roster and schedule changes. The style
profiles use four box-score features, so they describe only part of team play.

## Run the NBA browser locally

After generating the [frozen NBA bundles](artifacts/README.md), run:

```bash
uv run --locked dsm-project serve --artifact artifacts/nba-frozen-v1
```

Open http://127.0.0.1:8000 and enter wins and average scoring margin through
game 20. The API returns projected final wins, probabilities for each
conference tier, and SHA-256 model identifiers. See the [model card](docs/MODEL_CARD.md)
for evaluation and the [operations guide](docs/OPERATIONS.md) for service checks. Use bundles generated by the
project or obtained from a trusted source.

To try the same service with synthetic bundles, run `docker compose up --build`
from the repository root. The container uses constructed training inputs to
verify the interface. Use the frozen bundles for the audited NBA forecasts.

## Private reporting

Contact the repository owner privately through the course communication
channel for credentials, private student information, restricted data, or
security concerns. Keep sensitive details out of issues, pull requests, and logs.
