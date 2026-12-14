# ADR 0003 · NBA model selection freeze

Issue #56. This records the selected specifications. Fitted deployment artifacts and reserved-season scoring are subsequent work.

Development source commit: `b6319d19c065f6bb9426719eb738561f06ff1edc`. Evaluation uses season-ending years. Training used 2017, 2018, 2019, and 2022 (120 rows). Validation used 2023 and 2024 (60 rows). The 2025 and 2026 seasons were excluded from both experiment runs.

## Selected specifications

- Final wins: `batch_linear_regression` with parameters `{'learning_rate': 0.02, 'max_iterations': 5000, 'tolerance': 1e-08}`. Fit StandardScaler on the training features and apply it before prediction. Target: `final_wins`.
- Conference-tier probabilities: `bagged_tree` with parameters `{'max_depth': 2, 'min_samples_leaf': 5, 'n_estimators': 50, 'random_state': 438}`. Fit directly on the original feature units. Target: `conference_tier`. Preserve fitted class order for the probability columns.
- Both use `wins` and `mean_scoring_margin` through game 20. Keep the training mean and win-rate extrapolation for wins, and the training label frequencies and game-20 standings rule for tiers.

## Reproduced validation evidence

```bash
uv run dsm-project --config configs/nba-modern-wins.toml nba-experiment
uv run dsm-project --config configs/nba-tiers.toml nba-tier-forest
```

### Final wins

| Candidate | MAE | RMSE | 2023 MAE | 2024 MAE |
| --- | ---: | ---: | ---: | ---: |
| win_rate_extrapolation | 5.563333 | 6.930608 | 5.933333 | 5.193333 |
| training_mean | 9.333333 | 11.640447 | 7.466667 | 11.200000 |
| template_batch_linear | 5.117785 | 5.980380 | 5.116898 | 5.118671 |
| reference_least_squares | 5.117784 | 5.980380 | 5.116898 | 5.118670 |
| project_ridge | 5.125609 | 5.988851 | 5.120356 | 5.130862 |
| reference_ridge | 5.125609 | 5.988851 | 5.120356 | 5.130862 |
| project_regression_tree | 5.512076 | 6.717308 | 5.247754 | 5.776398 |
| reference_regression_tree | 5.512076 | 6.717308 | 5.247754 | 5.776398 |

The batch-gradient model meets the win-rate baseline gate and has the lowest MAE among eligible project estimators. Trusted references remain comparison evidence.

### Conference tiers

| Candidate | Log loss | Macro-F1 | Shared macro-F1 |
| --- | ---: | ---: | ---: |
| project_softmax | 0.82019763 | 0.679125 | 0.683598 |
| reference_logistic | 0.82019763 | 0.679125 | 0.683598 |
| project_tree | 1.36504248 | 0.590572 | 0.595101 |
| reference_tree | 1.36504248 | 0.590572 | 0.595101 |
| project_bagging | 0.79725381 | 0.604943 | 0.608881 |
| reference_bagging | 0.81314945 | 0.619032 | 0.623863 |
| project_knn | 1.34832259 | 0.628440 | 0.630878 |
| reference_knn | 1.34832259 | 0.628440 | 0.630878 |
| project_svm | — | 0.425121 | 0.438536 |
| reference_svm | — | 0.425121 | 0.438536 |
| project_neural | 0.82238883 | 0.696827 | 0.701772 |
| reference_neural | 0.82067638 | 0.679125 | 0.683598 |
| project_forest | 0.79734821 | 0.659368 | 0.664646 |
| reference_forest | 0.79158842 | 0.641975 | 0.646836 |
| Training frequencies | 1.09861229 | — | — |
| Game-20 standings | — | — | 0.636977 |

Bagging meets the frequency baseline gate and leads eligible project models on log loss. Its lead over the project forest is only 0.00009440, outside the numerical tie tolerance. This is a selection by the recorded rule. Two validation seasons provide limited evidence of a durable advantage. The standings comparison covers 58 of 60 teams.

## Reproduction checksums

| File | SHA-256 |
| --- | --- |
| `configs/nba-modern-wins.toml` | `01a69ec346a8b134fac2d6a68173ae0eefb7d4c3d89051d2282a1ce6bc5d2db3` |
| `configs/nba-tiers.toml` | `57ece34c053b4a28f2142375f9908c8385f837b4282af7a51016afe76ade032c` |
| `uv.lock` | `180a935156368a5c811b44e7ff33c627e944c4edd47d447a5ca125eef290b4fd` |
| `data/local/espn/team_box_2017.csv` | `a26a1b7d0998ce9b605e311610395b6208bd0f4b9565da41b78238fd19269257` |
| `data/local/espn/standings_2017.csv` | `06cd6dc09d8542594f1dcd355c68a712ff8fd23a9e19f37a061b733aae99c745` |
| `data/local/espn/team_box_2018.csv` | `065bbc64abb48eca3f1bc8dd16aec5399d8bc1af7a73c41dd581895a9d2a3315` |
| `data/local/espn/standings_2018.csv` | `0d31459cb871a924ae16515d47b64fccab377acc37fe50085f16cbfa594dfd1e` |
| `data/local/espn/team_box_2019.csv` | `71add99ff31eabdf69e58a95bc13de8000444e94959791ec268b9183218589cc` |
| `data/local/espn/standings_2019.csv` | `7cb3cdefe3b3d8afc75bee4daa539ea6811603977764fb8e476bcbf93d771976` |
| `data/local/espn/team_box_2022.csv` | `1d323d52014fb89abe08aa1ccba0fb6f443473cfa62cc1691a2b47c7878ae798` |
| `data/local/espn/standings_2022.csv` | `acaf20edf4601576d8f8f9e0610bc9ba9fe38100a372b4e1efab908871e968f5` |
| `data/local/espn/team_box_2023.csv` | `10daa4006b9f628ed4f45c5e7c3ca86141dfb6f1cf6a8be2d19fd266adad2706` |
| `data/local/espn/standings_2023.csv` | `6be292587a2626f25cdf7d170d44f131c496d846b86b48a4a9ff134291734ae8` |
| `data/local/espn/team_box_2024.csv` | `cdfcb44c26db3cd0431764c051e5e2badd6d94b73569a37146edc15d2ed42845` |
| `data/local/espn/standings_2024.csv` | `fc0e51b2155385fd308840030bc6b1f7b33b36650bfc1cc1ca09813332fbc913` |
| `data/local/espn/schedule_2017.csv` | `d17829cbcaaa5fee9f3cbb73289357e702786b02f5bc08ea9eb9b4ab4c718f03` |
| `data/local/espn/schedule_2018.csv` | `ce772be7fc1627c0be22d5d18a65eef3dc699683738538d922320e4546ad12aa` |

## Before reserved-season scoring

Refit the frozen models and fit-dependent baselines on the combined development seasons. Record artifact identifiers, final-scoring commands, metric definitions and reliability bins before opening the reserved seasons for scoring. Report pooled and separate season results and preserve the final scores even if a model loses to a baseline.
