# Generated artifacts

Training commands write local model bundles beneath this directory. Generated
artifacts are ignored by Git because an artifact must be rebuilt or promoted
through a release workflow rather than silently committed from one laptop.

Each model bundle should include parameters, preprocessing, feature order,
task semantics, source revision, data identity, configuration, metrics, and
software versions.

## Frozen NBA evaluation artifacts

From the repository root, run:

```bash
uv run --locked python scripts/fit_nba_frozen_models.py
```

Use the local ESPN files described in [data setup](../data/README.md). The script
checks the development files and configuration against
[ADR 0003](../docs/decisions/0003-model-selection-freeze.md), then fits both
models on 180 team-seasons ending in 2017, 2018, 2019, 2022, 2023, and 2024.
It reloads both bundles and compares their outputs before publishing
`artifacts/nba-frozen-v1/`. An existing artifact directory causes the command
to stop. Move it aside if you want to regenerate the same specification.

The manifest records input and bundle SHA-256 digests, the development split,
and the fitted baseline values. Compare file digests with the manifest when
using an existing bundle. The 2025 and 2026 seasons are reserved. The separate
scoring task will record its command before evaluating those seasons.

### Reserved-season scoring

From the repository root, after verifying the frozen bundles, run:

```bash
uv run --locked python scripts/score_nba_frozen_models.py
```

The script checks the bundle digests and prediction contracts before loading
the two reserved seasons. It writes the aggregate report to
`artifacts/nba-frozen-v1/reserved-evaluation.json` and stops if a report already
exists. It uses five equal-width one-vs-rest reliability bins. Bins include
their left edge, with probability one included in the last bin.
