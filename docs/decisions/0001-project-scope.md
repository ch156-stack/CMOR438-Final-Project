# ADR 0001 · Project scope

Status proposed.

Build one product around reproducible NBA team-season snapshots. Project final regular-season wins and probabilities for the top, middle, and bottom conference tiers, and describe team styles from verified snapshot statistics. Start at a proposed 20-game cutoff in standard-length seasons, then revisit the cutoff and season coverage after the source audit. Extrapolated win rate provides the first baseline. A registered student linear model provides the first later model integration exercise.

Retain the professor's configured experiment and service architecture. Add chronological season partitions before evaluating NBA candidates. Keep the first release scoped to team-level regular-season analysis. A live feed and game-by-game simulation would add data and operational dependencies without answering the initial question.

## Conference tiers

Rank each conference by exact final regular-season win percentage, then by exact average scoring margin per game. Use ranks 1–5, 6–10, and 11–15 for the three tiers. Scoring margin uses season points scored minus points allowed, divided by games played. Flag an exact tie on both criteria at a tier boundary for review. The tier definition compares regular-season performance and uses full-season records and scores only for labels. Predictors continue to use information available through each team’s 20th game. Use the eight audited full-length seasons as candidates and set chronological evaluation boundaries before fitting models.
