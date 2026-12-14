# NBA case studies

| Notebook | Investigation |
| --- | --- |
| [Final wins](01_final_wins_regression.ipynb) | How accurately can we forecast final wins after 20 games? |
| [Conference tiers](02_conference_tier_classification.ipynb) | How well do classifiers predict top, middle, and bottom conference tiers? |
| [Offensive styles](03_offensive_team_styles.ipynb) | How do early offensive profiles group and overlap? |

Follow the [project setup](../README.md#install-and-verify) and
[data instructions](../data/README.md). These notebooks use development
seasons ending in 2017, 2018, 2019, 2022, 2023, and 2024. They do not need
the reserved seasons.

In VS Code, select **DSM Project**, then **Restart Kernel and Run All Cells**.
For a batch run from the repository root on macOS or Linux:

```bash
RUN_NBA_NOTEBOOKS=1 uv run --locked pytest -q tests/test_notebooks.py
```

The execution tests start a fresh kernel for each notebook and keep results
in memory. Without the opt-in flag, CI checks the saved notebook structure
and metadata without downloading data. Clear outputs before committing.
