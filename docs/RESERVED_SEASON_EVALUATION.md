# NBA reserved-season evaluation

Issue #60. The bundles selected in [ADR 0003](decisions/0003-model-selection-freeze.md) were fitted on 180 development team-seasons and scored without refitting on 60 reserved team-seasons. The [scoring command](../artifacts/README.md#reserved-season-scoring) was recorded before the run.

## Final wins

| Season | Linear MAE | Extrapolated MAE | Mean baseline MAE | Linear RMSE | Extrapolated RMSE | Mean baseline RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024–25 | 5.640 | 6.103 | 10.600 | 6.652 | 7.210 | 13.130 |
| 2025–26 | 4.936 | 6.667 | 11.600 | 6.223 | 8.506 | 13.611 |
| Pooled | 5.288 | 6.385 | 11.100 | 6.441 | 7.885 | 13.373 |

Linear regression reduced pooled MAE by 1.097 wins relative to extrapolation. It improved on that baseline in both seasons. Mean signed error was −0.128 wins.

## Conference tiers

| Season | Bagging log loss | Frequency log loss | Bagging macro-F1 | Game-20 standings macro-F1 | Standings coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024–25 | 0.835 | 1.099 | 0.563 | 0.533 | 30/30 |
| 2025–26 | 0.584 | 1.099 | 0.771 | 0.733 | 30/30 |
| Pooled | 0.710 | 1.099 | 0.668 | 0.633 | 60/60 |

The pooled bagging confusion matrix uses actual tiers as rows and predicted tiers as columns.

| Actual tier | Top | Middle | Bottom |
| --- | ---: | ---: | ---: |
| Top | 15 | 4 | 1 |
| Middle | 8 | 8 | 4 |
| Bottom | 0 | 2 | 18 |

Bagging improved pooled log loss by 0.389 and beat the game-20 standings rule on macro-F1 in both seasons. It identified 8 of 20 middle-tier teams, versus 15 top-tier and 18 bottom-tier teams. Macro-F1 differed substantially across seasons.

### Pooled reliability

Each cell gives count and mean predicted probability versus observed frequency. Bins are left-inclusive, with 1 included in the last bin.

| Tier | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
| --- | --- | --- | --- | --- | --- |
| Top | 25, 0.05 vs. 0.04 | 12, 0.31 vs. 0.33 | 4, 0.50 vs. 0.75 | 10, 0.68 vs. 0.40 | 9, 0.82 vs. 0.89 |
| Middle | 31, 0.10 vs. 0.19 | 15, 0.28 vs. 0.40 | 14, 0.49 vs. 0.57 | 0 | 0 |
| Bottom | 31, 0.10 vs. 0.03 | 6, 0.25 vs. 0.17 | 0 | 6, 0.71 vs. 0.67 | 17, 0.91 vs. 0.82 |

Several bins are sparse. For example, the 10 forecasts with top-tier probabilities between 0.6 and 0.8 averaged 0.68, and four teams finished top tier. Team results within each season are dependent. Treat these two seasons as a limited assessment of performance across time.

## Provenance

Artifact manifest SHA-256: `70f01e64708d073fc02f13e4bbff1f44dacd696b6ae8d011c3bd4568a22b3741`.

| Reserved input | SHA-256 |
| --- | --- |
| `data/local/espn/standings_2025.csv` | `d323b9eac0031187294ae333ca987b33d815b010d8e82d77a3ffad55233728fc` |
| `data/local/espn/standings_2026.csv` | `3bc4c3e776f05ae5421633a335d605dd82a89e2e815a90631a949a839e3fcb11` |
| `data/local/espn/team_box_2025.csv` | `b743e0ec639e9312764c463798008e8b7b913cc2a356b02eb12af90435222119` |
| `data/local/espn/team_box_2026.csv` | `a4c79702a01a13d5755092a3167300259e48111ddce65a1e9c79e9b836eb138d` |
