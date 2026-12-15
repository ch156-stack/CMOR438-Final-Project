## Purpose

<!-- What does this change improve in the NBA project? -->

## Contract

<!-- State task meaning, interfaces, assumptions, and expected failures. -->

## What changed

<!-- Summarize the smallest coherent change. -->

## Evidence

- [ ] Targeted tests pass.
- [ ] `uv run ruff check src tests scripts` passes.
- [ ] `uv run pytest -q` passes, or omissions are explained.
- [ ] Changed NBA notebooks restart and run from top to bottom in the DSM Project kernel, if applicable.
- [ ] Data provenance, units, schema, and split boundaries are documented.
- [ ] Reusable behavior is in `src/`, not only notebook state.
- [ ] No secrets, credentials, private data, or restricted data are included.
- [ ] Operational, compatibility, or artifact consequences are documented.

## Reviewer focus

<!-- Record what you reviewed and any remaining risks, such as look-ahead leakage, changes to model results, or prediction API compatibility. -->

## Related issue

<!-- Link the NBA task with the GitHub closing keyword and its issue number when merging should close it. -->
