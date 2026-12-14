# Milestone 0 setup report

Verified a temporary clone of the [professor's public template](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template/tree/27ba89c855c69069ce32229fbc46cf84798505e8) at commit `27ba89c855c69069ce32229fbc46cf84798505e8`. The VS Code workspace contained planning material only. The course repository for submission has yet to be verified. Local tools were Apple Git 2.50.1, uv 0.11.19 and CPython 3.12.10.

| README command | Result |
| --- | --- |
| `uv sync --locked` | Exit 0 on network-enabled retry. Resolved 78 packages and installed 75 for this environment |
| `uv run python scripts/setup_project.py` | Exit 0. Registered `dsm-project` under the test environment and loaded 178 example rows |
| `uv run dsm-project verify` | Exit 0. Returned verification results for the 178-row Wine recognition example |
| `uv run ruff check src tests scripts` | Exit 0. All checks passed |
| `uv run pytest -q` | Initial restricted run exited 1 with 52 passed and 11 notebook failures. Full retry with local sockets enabled exited 0 with 63 passed and 1 warning in 29.59 seconds |

The first clone attempt returned `Could not resolve host: github.com`. The clone and locked dependency installation succeeded with network access. The sandboxed notebook tests failed before cells executed with `PermissionError: [Errno 1] Operation not permitted` at `socket.bind` on `127.0.0.1`. Setup used a temporary IPython path because the default directory was unwritable. The initial sync emitted a uv-build version-range warning and still built the package. The CLI fell back to logical core count. The restricted test run also emitted a Starlette TestClient deprecation warning.

The retry retained the Starlette TestClient deprecation warning. A post-run Git status check showed zero tracked changes in the template checkout.

## Student repository baseline

The local `CMOR438-Final-Project` checkout was tested at commit `0a4cd85481ddfecbdf5c74cd7c1b000315fe7d55`. The reported result from `uv run pytest -q` was **63 passed, 1 warning in 29.75s**. The warning was the same Starlette TestClient deprecation observed in the public template baseline.

## Student-repository follow-up

Branch protection is pending. GitHub reported that branch rulesets would not be enforced on this private repository under its current plan. Confirm with the instructor whether to use a course-provided repository or follow the pull-request workflow manually while enforcement is unavailable.

As of November 24, 2026, the repository owner expects GitHub Pro around November 26. Verify that Pro is active, then configure and verify protection for `main` before merging the proposal PR.

## Proposal branch verification

The owner ran the local checks on `team/nba-product-contract` for [issue #7](https://github.com/ch156-stack/CMOR438-Final-Project/issues/7).

- `uv run ruff check src tests scripts` passed.
- `uv run pytest -q` passed all 63 tests in 21.69 seconds, with the existing Starlette TestClient deprecation warning.
- `uv build` produced both the source distribution and wheel. It warned that uv 0.11.19 falls outside the declared uv-build range `>=0.10.9,<0.11`.

Verify GitHub Actions, branch protection, and ownership in the student repository. Record how independent review will work. The local planning drafts can now be reconciled with the student repository.

## Final clean-checkout verification

For issue #62, a fresh local clone of `cc60600` with the updated README
used Python 3.12.10 and installed the locked dependencies into a new virtual
environment. The setup script registered the DSM Project kernel. Ruff
passed, pytest reported 126 passed with the existing Starlette warning, and
the synthetic NBA baseline reproduced 16.5 wins MAE. The local uv version
was 0.11.19 and emitted the existing build-backend version-range warning.

After supplying the documented ESPN development files, all three NBA
notebooks ran top to bottom with newly started DSM Project kernels. The
clean clone did not need the reserved-season files to run the notebooks.
This check used the existing audited local exports. Fresh source downloads
can differ, and matching the recorded checksums is required for the frozen
artifact workflow.
