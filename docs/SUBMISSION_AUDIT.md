# Submission evidence audit

This audit follows the seven scoring areas in the updated rubric. The
[course assignment](../ASSIGNMENT.md) contains additional product and
operations deliverables. Confirm which of those apply to the submission.

| Rubric area | Evidence | Final review |
| --- | --- | --- |
| ML package · 30 points | The [algorithm map](../README.md#data-setup-and-case-studies) links all ten required families, including both tree types, random forest, bagging, and DBSCAN. The [registry](../src/dsm_project/algorithms/registry.py) identifies project implementations. | Review public method docstrings and type hints for consistency. Several estimators have shorter API documentation than the rubric's NumPy-style standard. |
| Applied notebooks · 25 points | [Final wins](../notebooks/01_final_wins_regression.ipynb), [conference tiers](../notebooks/02_conference_tier_classification.ipynb), and [offensive styles](../notebooks/03_offensive_team_styles.ipynb) cover the required algorithms. | All three ran from clean kernels using the audited development files. Review the final notebook-to-algorithm map against the submission instructions. |
| Testing and correctness · 15 points | [Package tests](../tests/) cover worked examples, trusted comparisons, cutoff behavior, shapes, and seeded behavior. | Invalid-input and unfitted-state tests exist. Coverage of these cases varies by estimator. Artifact and final-scoring checks were also run locally. |
| Software engineering and CI · 10 points | [Project quality workflow](../.github/workflows/quality.yml), [lockfile](../uv.lock), and [clean-checkout report](SETUP_REPORT.md). | CI validates NBA package behavior using fixtures. CI checks the applied NBA notebooks directly. Their opt-in execution tests require the audited local data. |
| Documentation and usability · 10 points | [README](../README.md), [data setup](../data/README.md), and [artifact instructions](../artifacts/README.md). | Fresh downloads may differ from the audited exports. Refit checks the recorded development digests. |
| Data, evaluation, and judgment · 5 points | [Dataset card](DATASET_CARD.md), [selection freeze](decisions/0003-model-selection-freeze.md), and [reserved-season evidence](RESERVED_SEASON_EVALUATION.md). | Preserve limits on upstream reuse, season-level dependence, and middle-tier error. Separate development from reserved-season performance. |
| Git and collaboration · 5 points | [Ownership and review workflow](TEAM_OWNERSHIP.md), [selection PR](https://github.com/ch156-stack/CMOR438-Final-Project/pull/57), and [reproducibility PR](https://github.com/ch156-stack/CMOR438-Final-Project/pull/63). | Check the final PR's CI and self-review, and confirm the submission branch has the intended commits. |

The container check starts the NBA browser and API with synthetic bundles. Project quality runs a
synthetic NBA wins smoke check covering the cutoff, model fit, artifact
round trip, and in-process API prediction. The NBA evidence also covers
local scoring and verified model bundles. The
[model card](MODEL_CARD.md) and [operations plan](OPERATIONS.md) retain
template fields. If the separate assignment applies in full, complete those
documents and verify monitoring, rollback, and release evidence.
