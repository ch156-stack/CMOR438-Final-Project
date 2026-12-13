# ADR 0002 · Model selection and final evaluation

Status proposed for issue #39. This records the selection procedure. Record a
separate freeze entry after the development comparisons and before final scoring.

## Cohort and prior exposure

Use the same ESPN-derived 82-game seasons for both supervised tasks, with
one observation per team-season after its 20th completed game. Years below are
season-ending years.

| Partition | Seasons | Team-seasons |
| --- | --- | ---: |
| Training | 2017, 2018, 2019, 2022 | 120 |
| Validation | 2023, 2024 | 60 |
| Reserved for final scoring | 2025, 2026 | 60 |

Keep the FiveThirtyEight results as historical development evidence. The
descriptive win-rate baseline already used 2014–15, so its designation as test
in the historical config does not qualify it as fresh final evidence. Before
selection, add a modern final-wins task to the audited game pipeline and run
its development comparisons using the split above. Reconcile final wins to
the full-season game logs and keep them outside the feature list. The modern
regression configuration must declare MAE as primary. The historical
configuration declares RMSE and remains the record of that experiment.

The ESPN source audit, label construction, and snapshot verification already
covered 2025 and 2026. Describe them as reserved for **model performance
evaluation**. Their records and labels have been inspected for data checks.
Exclude those seasons from training, preprocessing, tuning, candidate scoring,
and model selection.

## Candidate eligibility and selection

| Task | Primary validation metric | Baselines and diagnostics |
| --- | --- | --- |
| Final wins | Lowest mean absolute error in wins | Win-rate extrapolation and training mean. Also report RMSE, signed residuals, and per-season error. |
| Conference-tier probabilities | Lowest multiclass log loss | Training tier frequencies. Also report macro-F1, ordered confusion matrix, per-tier reliability with bin counts, and per-season results. Compare the standings rule on its shared rows and give coverage. |
| Offensive style | Exploratory silhouette, agreement across seeds, and profile interpretation | Compare two, three, and four clusters, per-season occupancy and profiles, and PCA reconstruction and retained variance. |

Use identical validation rows for candidates on a given metric. Check that
predictions and metrics are finite and that the implementation passes its
mathematical and reference checks. Require a supervised model to beat the
corresponding simple validation baseline on the primary metric (win-rate
extrapolation for wins and training frequencies for tiers). If no eligible
model beats it, retain the baseline and record the outcome. Choose the lowest
primary score among eligible models. If scores differ by at most 1e-9, prefer
ridge over batch-gradient linear regression for its direct fit. For tiers,
use this preference order: softmax, single tree, nearest neighbors, compact
neural network, bagging. Margin models in this comparison are hard-label
benchmarks. Diagnostic metrics explain
tradeoffs and do not override the primary metric. Trusted references are
comparison evidence. The promotion pool is the project implementations and
the stated baseline fallback.

For wins, retain the registered batch-gradient linear estimator, ridge, the
trusted least-squares and ridge comparisons, and both baselines. Verify that
the gradient-based linear implementation demonstrably covers prediction,
loss, gradient, optimization, and fitted state, with an analytic and trusted
comparison. Resolve any gap before the freeze.

For tiers, retain softmax, the tree, bagging, nearest neighbors, the compact
neural network, the linear SVM, their trusted comparisons, and both baselines.
Before the freeze, add a bounded nonlinear kernel comparison on development
data to test whether a nonlinear margin can recover the middle tier that
the linear SVM missed. Retain uncalibrated margin models as hard-label
comparisons. Probability candidates must expose probabilities. If a future
margin candidate is proposed for probability promotion, fit its calibrator
within the training partition and verify it on validation. Report reliability
for all probability candidates.

The tier metric prioritizes probability quality because the product displays
tier probabilities. Validation results were already visible when this rule was
written. Bagging led the current project candidates on log loss (0.797), while
the compact neural network led on macro-F1 (0.697). Both remain development
findings until the candidate set and fit are frozen. For style, carry forward
three clusters and the two-component display as exploratory summaries. Report
the observed season variation and projection loss.

## Freeze and final scoring

1. Save the development report with all candidates and baselines, including
   losing candidates. Record source and file checksums, the Git commit and
   config, features, split, metric definitions, candidate settings and seeds,
   and the selected model or baseline for each task.
2. Refit the selected specification and transforms on the combined training
   and validation seasons. Record the fitted artifact identity and the exact
   final-scoring command before producing reserved-season metrics. Fit the
   frequency and mean baselines on the same combined development labels.
   Win-rate extrapolation and the game-20 standings rule require no fit.
3. Score the frozen models and their declared baselines together against the
   two reserved seasons. Save pooled and per-season metrics, diagnostics, and
   limitations. Team rows within a season are dependent. With two seasons,
   show both season results and avoid team-level independence intervals.
4. If the frozen model underperforms, report that result. Any revisions after
   seeing the final scores become development work and require a new holdout
   for another independent performance claim.

Keep raw exports and generated files Git-ignored. Publish only work
consistent with the documented data permissions.
