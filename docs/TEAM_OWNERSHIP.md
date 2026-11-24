# Team ownership and integration

## Participants

- `ch156-stack` (sole participant)

## Shared core

`ch156-stack` owns proposal decisions, integration with the course template, and verification before review. The independent reviewer and the course-approved solo review process are pending confirmation. Any self-review will be identified as such.

## Issue and review workflow

For each coherent project change, check for a GitHub issue before starting, use a feature branch, and link the issue with `Closes #<number>` in the pull request. Record the checks actually run and document self-review as self-review. If an issue, PR, or review step still needs the repository owner's action, call it out in the handoff. Independent review follows the instructor's solo review guidance once confirmed.

### Proposal issue

[Issue #7](https://github.com/ch156-stack/CMOR438-Final-Project/issues/7) tracks the proposal. Use `Closes #7` in the proposal PR description.

**Title** — Propose NBA team-season forecasting scope

Build a course project that estimates final regular-season wins and the probability of a top-six conference finish. Each prediction uses one team-season snapshot immediately after the team's 20th completed regular-season game. Final wins and conference finish are attached separately as labels.

- [ ] Review the product contract, dataset card, ownership record, and scope decision.
- [ ] Check that features use only information available at the cutoff and that evaluation keeps whole seasons together.
- [ ] Document source permissions, historical coverage, and unresolved standings labels.
- [ ] Link the proposal PR and record its verification results and self-review.

## Individual vertical slices

`ch156-stack` owns the team-season snapshot and final-wins forecast slice, including its data and experiment interfaces, cutoff tests, and documentation. As the sole participant, `ch156-stack` also owns the top-six and style investigations and their integration. Add issue and PR links when available.

## Integration and conflict history

The scope proposal records the decision to keep the template's configured experiment path and evaluate NBA snapshots in chronological season partitions. Record subsequent integration decisions with their evidence as they occur.

## Maintenance responsibility

`ch156-stack` investigates data, model, service, CI, and documentation defects through final review and owns reproduction and rollback evidence.
