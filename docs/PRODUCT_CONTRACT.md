# Product contract draft

## Users and decisions

NBA fans, analysts, and students can compare team form at a historical regular-season cutoff and understand forecasts of final wins and top, middle, or bottom conference tier. Style profiles describe patterns in play. Forecasts are educational and should not drive wagering, roster, or live-game decisions.

## Dataset and information boundary

One supervised row is keyed by `season_id`, `team_id`, and `games_played`, with `conference`, `cutoff_game_id`, and `cutoff_at` identifying scope. Start with a proposed 20-game cutoff and standard 82-game seasons. Candidate features include wins, scoring margin and recent form using regular-season games completed by the cutoff. Exact fields, units and missing-value rules depend on the sample audit. Use only data that would have been available then, including for opponent and league aggregates.

Attach final regular-season wins and `conference_tier` separately during training. Within each conference, rank teams by exact final regular-season win percentage, then by exact average scoring margin, both descending. Average scoring margin is (points scored minus points allowed) divided by games played. Ranks 1–5, 6–10, and 11–15 define the top, middle, and bottom tiers. Flag exact ties on both criteria that cross a tier boundary for review before assigning the affected labels. Use full-season inputs only to construct labels. Estimate a probability for each tier from features available through game 20. An illustrative conference rank can be derived from projected wins at a comparable cutoff. Start style analysis with one cutoff profile per team-season using verified pace and possession-normalized box-score rates.

## Task-algorithm applicability draft

All rows are proposed candidates with implementation and evidence pending. Confirm course variants during review. Each family will document its objective and assumptions, test invalid inputs, prefit use and reproducibility where applicable, run through the configured experiment path, and link tests, trusted comparisons and diagnostics in its case study.

| Family | Proposed NBA use and mathematical objective | Interface and verification |
| --- | --- | --- |
| Linear regression | Final wins, minimize squared residuals | Fit/predict, analytic line and least-squares solver agreement |
| Logistic regression | Conference-tier probabilities, minimize stable multiclass log loss | Fit/predict/predict_proba, finite-difference gradient and matching trusted classifier |
| SVM and kernels | Conference-tier margin benchmark, one-vs-rest regularized hinge loss. Start with linear SVM and review kernel coverage | Fit/predict and margin score, separable geometry and matched linear reference. Calibrate with development data if using probabilities |
| Nearest neighbors | Conference-tier classification from similar standardized teams, distance-based vote | Fit/predict/predict_proba, hand-computed neighbors, ties and trusted KNN comparison |
| Decision trees | Conference-tier classification using interpretable thresholds and impurity reduction | Fit/predict/predict_proba, hand-computed split and matched shallow tree |
| Ensembles | Conference-tier classification using bootstrap tree aggregation | Fit/predict/predict_proba, fixed-seed aggregation check, single-tree baseline and trusted ensemble |
| Neural networks | Compact nonlinear conference-tier model, multiclass log loss with backpropagation | Fit/predict/predict_proba, gradient check and autodiff/reference comparison. Audit overfitting with season validation |
| Clustering | Team styles, minimize within-cluster squared distances with k-means | Fit/predict, hand-computable grouping, trusted k-means and stability across seeds/seasons |
| Dimensionality reduction | Compact style representation, PCA variance and reconstruction tradeoff | Fit/transform, reconstruction and explained-variance identities and trusted PCA |

## Evaluation contract

Split by complete seasons in chronological order. Fit transforms only on training seasons and freeze selection before opening final-test seasons. Compare wins to current-win-rate extrapolation and report MAE, RMSE and cutoff-stage residuals. Compare predicted tier probabilities against training tier frequencies using multiclass log loss. Report macro-F1, an ordered confusion matrix, and per-tier calibration. Compare predicted tiers with a game-20 standings baseline where available. Compare style models by stability, profile interpretation and explained variance. Predeclare season boundaries, primary metrics, promotion thresholds and season-level uncertainty once coverage is known.

## Interfaces

Keep the configured data registry, experiment boundary, artifact bundle and FastAPI client. Extend evaluation to use explicit chronological partitions since the example helper randomly splits rows. The example prediction endpoint accepts ordered numerical rows for one estimator and returns model identity and predictions. Design NBA-specific cutoff lookup and probability output during later integration.
