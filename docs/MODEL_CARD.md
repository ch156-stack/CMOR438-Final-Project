# NBA forecast model card

The game-20 predictor uses a batch-gradient linear regressor for final wins and
a bagged tree classifier for conference-tier probabilities. The bundle version
is `nba-frozen-v1`. The freeze records source commit
`b6319d19c065f6bb9426719eb738561f06ff1edc`, candidate settings, and data and configuration
checksums. Local bundle metadata and the generated manifest identify the fitted
files. [Selection freeze](decisions/0003-model-selection-freeze.md) ·
[Artifact instructions](../artifacts/README.md)

## Inputs and fitting

Both models take wins and average scoring margin through the first 20 regular-season
games. The linear model standardizes inputs using the fit sample. The classifier
uses the original units. Selection used 120 training and 60 validation team-seasons.
Final fitting combined those 180 rows. The subsequent evaluation scored 60
team-seasons ending in 2025 and 2026.

- Wins regression achieved 5.288 wins MAE, compared with 6.385 for win-rate extrapolation.
- Tier classification achieved 0.710 log loss, compared with 1.099 for training
  frequencies. Macro-F1 was 0.668. It correctly classified 8 of 20 middle-tier teams.

Per-season scores, calibration bins, and the confusion matrix are available in
the [reserved-season report](RESERVED_SEASON_EVALUATION.md).

## Use and limits

The forecasts support educational comparisons of NBA teams in standard 82-game
seasons. Avoid using them for wagering, roster choices, or live-game decisions.
Two reserved seasons provide limited evidence about performance across seasons.
Team observations within a season share opponents and schedules. The models use
team results through game 20, with no player availability or later-season inputs.
The browser also runs with synthetic bundles for interface checks.
