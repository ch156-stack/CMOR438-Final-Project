# Dataset card · Milestone 1 source audit

## Identity, access, and provenance

Reviewed November 23, 2026. NBA.com is the source of record for this manual pilot. Sources were viewed as published pages and reports. No automated collection or raw data export was used.

| Purpose | Source and repeatable audit procedure | Result |
| --- | --- | --- |
| Team game results | Open the [NBA official scorer's report for Boston at Indiana](https://statsdmz.nba.com/pdfs/20231204/20231204_BOSIND.pdf) and the [Boston–New York game page](https://www.nba.com/game/0022301227). Read date, matchup, final score and record. Use the [December 4 box score](https://www.nba.com/game/0022301202/box-score) for the stable game ID | Publicly viewable. Verified records immediately at and after the cutoff |
| Official season-end labels | Open [NBA.com’s April 15 season-end recap](https://www.nba.com/news/nba-starting-5-april-15-2024) and the [official team media guide’s 2023–24 standings section](https://cdn.nba.com/teams/uploads/sites/1610612760/2024/10/2024-25-Thunder-Media-Guide.pdf). Confirm conference order and wins separately | Verified Boston finished first in the East with 64 wins and 18 losses. The media guide groups teams by division, so its row order alone does not give conference rank |

The [NBA.com terms](https://www.nba.com/termsofuse) require prominent NBA.com attribution when using NBA statistics and limit use to private noncommercial purposes or legitimate news reporting, with additional restrictions on products and databases. The [NBA Stats FAQ](https://api-hub.nba.com/stats/help/faq) says its stats are provided for viewing and are unavailable for academic or personal download. Access for manual inspection is confirmed. Permission for automated acquisition, bulk training use, artifact distribution, or public deployment has not been established. Treat `nba_api` and third-party mirrors as candidates whose underlying data rights still need verification. The pilot does not select a production training source.

## Observation and sampling

The raw schema is one team perspective per completed game, keyed by season, team, and game ID. A supervised row represents one team at the end of its 20th completed regular-season game in a completed standard 82-game season. The pilot examined the two adjacent Boston games around that boundary in 2023–24, plus Boston’s final standings and a tie at the classification threshold. This is a targeted case check.

| Audit check | Observation |
| --- | --- |
| Include game 20 | December 4, 2023, at Indiana (`0022301202`). Boston lost 112–122 and had 15 wins plus 5 losses through the cutoff. The score agrees with the loss and the record totals 20 |
| Exclude game 21 | December 8, 2023, vs. New York (`0022301227`). This later game advances the Boston record to 16–5. It has a different date and ID. Its result is excluded from snapshot features |
| Identify eligible games | Game 20 was a Cup quarterfinal. The NBA counts that round toward the regular season and excludes the Cup championship. Filter by regular-season eligibility, including completed status. Exclude preseason, postseason and play-in. [NBA Cup rules](https://www.nba.com/news/nba-starting-5-dec-4-2023) |
| Attach labels separately | After the season, Boston has `final_wins = 64` and `top_six = 1`. Both are targets only |
| Check ties at the threshold | Indiana and Philadelphia each finished 47–35. Indiana secured sixth at the end of the regular season. Equal win totals alone cannot assign the label. Use authoritative pre-play-in conference order or documented season-specific standings tiebreaks. [Final records](https://cdn.nba.com/teams/uploads/sites/1610612754/2024/04/2024-Indiana-Pacers-Playoff-Guide-compressed.pdf) · [Indiana’s clinch](https://www.nba.com/game/atl-vs-ind-0022301188) |

## Schema and measurement

- **Keys and ordering.** Keep `season_id`, stable `team_id`, stable `game_id` as text including leading zeros, `opponent_id`, `conference`, `game_date`, and regular-season game sequence. The pilot verifies date and game order for two records. A completion timestamp and consistent franchise mapping are pending source selection.
- **Game observations.** Venue from the team perspective, result, and integer points for and against. The adjacent records provide those core facts. Validate stable franchise IDs, reciprocal opponents, duplicate keys, score/result agreement, field completeness, and eligible game counts on the eventual authorized extract. Reject missing required values. No league-wide missingness or duplicate-rate claim follows from this sample.
- **Snapshot features.** Wins and losses through game 20, win rate and scoring margin use only completed games through the cutoff. Use game sequence for the initial single-team features. Require verified completion times before introducing same-day cross-team inputs. Verify additional box-score coverage and definitions before adding pace or efficiency.
- **Targets.** Season-end wins and the indicator for conference rank 1–6. Build these separately from features and join by team and season. Keep complete seasons together in chronological partitions.

## Data handling and remaining work

The project uses team-level facts. It has no need for player-level or sensitive attributes. The template keeps authorized raw files in ignored `data/local/` and reserves `data/fixtures/` for a small CI-safe fixture. Use constructed records to test duplicate keys, missing fields, game 21 exclusion, Cup eligibility and a sixth-place tie. No raw files or fixtures were added in this audit. See [template data rules](../data/README.md) and [security policy](../SECURITY.md).

The two-game check supports retaining the provisional 20-game boundary. Before expanding to multiple seasons, identify a source with documented permission for the intended training and sharing workflow, confirm rank availability for each season, and document scope, retrieval method and version or checksum. Audit short seasons, schedule-rule changes and franchise identifiers before admitting additional observations. Pipeline and fixture implementation belong to Milestone 2.

## Downloadable historical candidate

[Sports Reference's data-use policy](https://www.sports-reference.com/data_use.html) and [site terms](https://www.sports-reference.com/termsofuse.html) restrict using site data to support predictive or classification machine learning. Keep Basketball Reference as a manual reference. Direct acquisition for model training would require permission for that use.

[FiveThirtyEight Historical NBA Elo](https://github.com/fivethirtyeight/data/tree/master/nba-elo) is a candidate for the historical team-results baseline. Its publisher credits Basketball Reference for game information and publishes the dataset under the [repository's default CC BY 4.0 terms](https://github.com/fivethirtyeight/data#readme). Attribute the dataset and its stated provenance. This published file is the acquisition source.

Retrieved November 23, 2026 from the [publisher's CSV](https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv) into Git-ignored `data/local/fivethirtyeight-nbaallelo.csv`. SHA-256 is `d46ed3540ee8d9eca31b3e94cc8c777e0be5156173d814ebf65b8195e8d616bc`. The file contains 126,314 team-game rows across leagues and season-end years 1947–2015. Filtering to `lg_id == NBA` and `is_playoffs == 0` produced these results.

| Season | Team-game rows | Teams | Games per team |
| --- | ---: | ---: | --- |
| 2010–11 | 2,460 | 30 | 82 |
| 2011–12 | 1,980 | 30 | 66 |
| 2012–13 | 2,458 | 30 | 81 or 82 |
| 2013–14 | 2,460 | 30 | 82 |
| 2014–15 | 2,460 | 30 | 82 |

All five audited seasons had two perspectives per game and zero duplicate team/game keys. The [NBA confirmed the 2012–13 Indiana–Boston cancellation](https://pr.nba.com/pacers-celtics-game-canceled/), which explains the 81-game records. Initial modeling can use verified 82-game seasons. Use the raw date, team and opponent codes, score, venue and result to construct early-season features. Derive final wins separately from all eligible game outcomes and reconcile them against official records. Leave publisher Elo, win-equivalent and forecast columns out of the initial feature set.

The CSV does not supply conference rank, player statistics or team box-score inputs for pace and possession-based metrics. Use official season-end conference order for top-six labels and check how historical seeding rules differ from standings order. A separately licensed team box-score source is needed for the proposed style features. This historical source also stops in 2015, so newer seasons need a separate verified source before claiming modern coverage.

## Historical top-six boundary audit

Counted wins from the downloaded FiveThirtyEight CSV after selecting NBA regular-season rows. For this audit, mapped historical team codes to East or West and confirmed 15 teams per conference in each season. Compared sixth and seventh by regular-season wins. All three seasons had 82 games per team, so win counts and winning percentages induce the same order at the threshold.

| Season | East cut line | West cut line | Tie across sixth and seventh |
| --- | --- | --- | --- |
| 2010–11 | New York 42, Philadelphia 41 | Portland 48, Memphis and New Orleans 46 | None |
| 2013–14 | Brooklyn and Washington 44, Charlotte 43 | Golden State 51, Memphis 50 | None. Brooklyn and Washington occupy slots five and six by record |
| 2014–15 | Milwaukee 41, Boston 40 | Portland 51, Dallas 50 | None |

Official checks used the [2011 NBA final-day scoreboard](https://www.nba.com/games?date=2011-04-13), [Dallas’s 2011 Portland recap](https://www.nba.com/mavs/2011-revisited), and NBA Communications’ [2014](https://pr.nba.com/nba-draft-2014-order-of-selection/) and [2015](https://pr.nba.com/2015-nba-draft-ties-order/) regular-season records. The draft releases corroborate win-loss totals. Their draft-order tiebreaks were not used. The archived NBA conference standings pages did not expose historical rank rows in this review, and the official cross-check for 2010–11 was partial.

The NBA [changed its playoff seeding rules for 2015–16](https://pr.nba.com/nba-playoff-seeding-changes/). Our target is membership among the six best regular-season conference records, using the applicable standings tiebreak if a tie crosses sixth and seventh. The audited win totals uniquely determine that membership in these seasons. Exact rank within ties requires additional evidence. Validate the season-specific conference mapping and reconcile the complete official records before generating training labels. If an expanded season has an unresolved cutoff tie, leave its labels pending rather than breaking the tie alphabetically or using draft or playoff order.
