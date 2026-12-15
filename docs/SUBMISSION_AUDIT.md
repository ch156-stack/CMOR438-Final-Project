# Submission evidence audit

This audit follows the seven scoring areas in the updated rubric. The instructor’s assignment also lists product and operations deliverables.

| Rubric area | Evidence | Final review |
| --- | --- | --- |
| ML package · 30 points | The [algorithm map](../README.md#data-setup-and-case-studies) links all ten required families, including both tree types, random forest, bagging, and DBSCAN. The [registry](../src/dsm_project/algorithms/registry.py) identifies project implementations. | Public fit, prediction, and projection methods document shapes and fitted state. |
| Applied notebooks · 25 points | [Final wins](../notebooks/01_final_wins_regression.ipynb), [conference tiers](../notebooks/02_conference_tier_classification.ipynb), and [offensive styles](../notebooks/03_offensive_team_styles.ipynb) cover the required algorithms. | All three ran from clean kernels using the audited development files. Review the final notebook-to-algorithm map against the submission instructions. |
| Testing and correctness · 15 points | [Package tests](../tests/) cover worked examples, trusted comparisons, cutoff behavior, shapes, and seeded behavior. | The [estimator contract tests](../tests/test_estimator_contracts.py) cover invalid inputs, unfitted use, and output shapes across 13 estimators. Artifact and final-scoring checks were also run locally. |
| Software engineering and CI · 10 points | [Project quality workflow](../.github/workflows/quality.yml), [lockfile](../uv.lock), and [clean-checkout report](SETUP_REPORT.md). | CI validates NBA package behavior using fixtures. CI checks the applied NBA notebooks directly. Their opt-in execution tests require the audited local data. |
| Documentation and usability · 10 points | [README](../README.md), [data setup](../data/README.md), and [artifact instructions](../artifacts/README.md). | Fresh downloads may differ from the audited exports. Refit checks the recorded development digests. |
| Data, evaluation, and judgment · 5 points | [Dataset card](DATASET_CARD.md), [selection freeze](decisions/0003-model-selection-freeze.md), and [reserved-season evidence](RESERVED_SEASON_EVALUATION.md). | Preserve limits on upstream reuse, season-level dependence, and middle-tier error. Separate development from reserved-season performance. |
| Git and collaboration · 5 points | [Ownership and review workflow](TEAM_OWNERSHIP.md), [selection PR](https://github.com/ch156-stack/CMOR438-Final-Project/pull/57), and [reproducibility PR](https://github.com/ch156-stack/CMOR438-Final-Project/pull/63). | Check the final PR's CI and self-review, and confirm the submission branch has the intended commits. |

The container check exercises the NBA browser and API with synthetic bundles.
The NBA smoke script also exercises the paired prediction API.
The [model card](MODEL_CARD.md) reports the frozen NBA model results.
The [operations record](OPERATIONS.md) documents service verification, diagnosis,
and the rollback procedure. Live rollback, incident evidence, and a tagged
release remain open evidence items.

The package manifest and lockfile record the dependencies used by this checkout.
The project contains its implementation under `src/dsm_project/`. The
applicability of a separate reviewed course-package release remains unresolved.
