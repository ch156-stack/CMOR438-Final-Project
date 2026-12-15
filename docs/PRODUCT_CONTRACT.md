# NBA product contract

NBA fans, analysts, and students can compare team form after 20 completed
regular-season games. Forecasts support educational analysis of standard
82-game seasons. Avoid using them for wagering, roster decisions, or live-game
decisions.

| Task | Inputs | Output and implementation |
| --- | --- | --- |
| Final wins | Wins and mean scoring margin through game 20 | Projected final regular-season wins using batch-gradient linear regression |
| Conference tiers | Same game-20 features | Top, middle, and bottom probabilities using bagged trees |
| Offensive style | Three-point attempt share, free-throw attempt rate, assists per made field goal, and offensive rebounds per game through game 20 | Exploratory profiles using PCA, k-means, and DBSCAN in the style notebook |

Each supervised row is one team-season snapshot keyed by `snapshot_id`. Final
wins and conference tier are attached separately as season-end labels. Teams
are ranked within each conference by exact final win percentage, then exact
average scoring margin. Positions 1–5, 6–10, and 11–15 define the tiers. An exact
tie crossing a tier boundary requires review. [Dataset card](DATASET_CARD.md)

Training and validation use chronological whole-season partitions. The selected
model specifications were frozen before final scoring on the reserved seasons.
Wins use MAE as the primary metric. Tier probabilities use multiclass log loss.
The [case-study index](../notebooks/README.md) links the candidate comparisons.
The [reserved-season report](RESERVED_SEASON_EVALUATION.md) records scores and
limitations.

The browser serves at `GET /`. The prediction endpoint accepts an integer
`wins` from 0 through 20 and a finite numeric `mean_scoring_margin` in points
per game. It returns projected wins, three named tier probabilities, two model
IDs, and a request ID. `GET /health` reports loaded model identity.
