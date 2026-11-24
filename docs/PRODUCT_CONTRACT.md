# Product contract draft

## Users and decisions

NBA fans, analysts, and students can compare team form at a historical regular-season cutoff and understand forecasts of final wins and top-six conference finish. Style profiles describe patterns in play. Forecasts are educational and should not drive wagering, roster, or live-game decisions.

## Dataset and information boundary

One supervised row is keyed by `season_id`, `team_id`, and `games_played`, with `conference`, `cutoff_game_id`, and `cutoff_at` identifying scope. Start with a proposed 20-game cutoff and standard 82-game seasons. Candidate features include wins, scoring margin and recent form using regular-season games completed by the cutoff. Exact fields, units and missing-value rules depend on the sample audit. Use only data that would have been available then, including for opponent and league aggregates.

Attach final regular-season wins and `top_six` separately during training. `top_six` equals one for the six best regular-season records in each conference. Use the season’s official standings tiebreak to resolve a tie across sixth and seventh, and leave affected labels pending if that result cannot be verified. Estimate top-six probability with a classifier. An illustrative conference rank can be derived from projected wins at a comparable cutoff. Start style analysis with one cutoff profile per team-season using verified pace and possession-normalized box-score rates.

## Task-algorithm applicability draft

All rows are proposed candidates with implementation and evidence pending. Confirm course variants during review. Each family will document its objective and assumptions, test invalid inputs, prefit use and reproducibility where applicable, run through the configured experiment path, and link tests, trusted comparisons and diagnostics in its case study.

| Family | Proposed NBA use and mathematical objective | Interface and verification |
| --- | --- | --- |
| Linear regression | Final wins, minimize squared residuals | Fit/predict, analytic line and least-squares solver agreement |
| Logistic regression | Top-six probability, minimize stable binary log loss | Fit/predict/predict_proba, finite-difference gradient and matching trusted classifier |
| SVM and kernels | Top-six margin benchmark, regularized hinge loss. Start with linear SVM and review kernel coverage | Fit/predict and margin score, separable geometry and matched linear reference. Calibrate with development data if using probabilities |
| Nearest neighbors | Top-six classification from similar standardized teams, distance-based vote | Fit/predict/predict_proba, hand-computed neighbors, ties and trusted KNN comparison |
| Decision trees | Top-six classification using interpretable thresholds and impurity reduction | Fit/predict/predict_proba, hand-computed split and matched shallow tree |
| Ensembles | Top-six classification using bootstrap tree aggregation | Fit/predict/predict_proba, fixed-seed aggregation check, single-tree baseline and trusted ensemble |
| Neural networks | Compact nonlinear top-six model, binary log loss with backpropagation | Fit/predict/predict_proba, gradient check and autodiff/reference comparison. Audit overfitting with season validation |
| Clustering | Team styles, minimize within-cluster squared distances with k-means | Fit/predict, hand-computable grouping, trusted k-means and stability across seeds/seasons |
| Dimensionality reduction | Compact style representation, PCA variance and reconstruction tradeoff | Fit/transform, reconstruction and explained-variance identities and trusted PCA |

## Evaluation contract

Split by complete seasons in chronological order. Fit transforms only on training seasons and freeze selection before opening final-test seasons. Compare wins to current-win-rate extrapolation and report MAE, RMSE and cutoff-stage residuals. Compare top-six probabilities to training prevalence and assess Brier score, calibration and discrimination alongside current-rank classification where available. Compare style models by stability, profile interpretation and explained variance. Predeclare season boundaries, primary metrics, promotion thresholds and season-level uncertainty once coverage is known.

## Interfaces

Keep the configured data registry, experiment boundary, artifact bundle and FastAPI client. Extend evaluation to use explicit chronological partitions since the example helper randomly splits rows. The example prediction endpoint accepts ordered numerical rows for one estimator and returns model identity and predictions. Design NBA-specific cutoff lookup and probability output during later integration.
