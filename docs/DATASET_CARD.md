# NBA dataset card

The current NBA models and style notebook use the ESPN-derived team exports
described in the [recent-season source audit](#recent-season-source-audit).
The original source pilot and binary-label audit below document earlier scope.

## Historical source pilot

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

The project uses team-level facts. It has no need for player-level or sensitive attributes. The project keeps authorized raw files in ignored `data/local/` and reserves `data/fixtures/` for a small CI-safe fixture. Use constructed records to test duplicate keys, missing fields, game 21 exclusion, Cup eligibility and a sixth-place tie. No raw files or fixtures were added in this audit. See [data setup](../data/README.md) and [private reporting](../README.md#private-reporting).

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

This records the original binary target investigation. The current classification target is defined in the conference tier label audit below.

Counted wins from the downloaded FiveThirtyEight CSV after selecting NBA regular-season rows. For this audit, mapped historical team codes to East or West and confirmed 15 teams per conference in each season. Compared sixth and seventh by regular-season wins. All three seasons had 82 games per team, so win counts and winning percentages induce the same order at the threshold.

| Season | East cut line | West cut line | Tie across sixth and seventh |
| --- | --- | --- | --- |
| 2010–11 | New York 42, Philadelphia 41 | Portland 48, Memphis and New Orleans 46 | None |
| 2013–14 | Brooklyn and Washington 44, Charlotte 43 | Golden State 51, Memphis 50 | None. Brooklyn and Washington occupy slots five and six by record |
| 2014–15 | Milwaukee 41, Boston 40 | Portland 51, Dallas 50 | None |

Official checks used the [2011 NBA final-day scoreboard](https://www.nba.com/games?date=2011-04-13), [Dallas’s 2011 Portland recap](https://www.nba.com/mavs/2011-revisited), and NBA Communications’ [2014](https://pr.nba.com/nba-draft-2014-order-of-selection/) and [2015](https://pr.nba.com/2015-nba-draft-ties-order/) regular-season records. The draft releases corroborate win-loss totals. Their draft-order tiebreaks were not used. The archived NBA conference standings pages did not expose historical rank rows in this review, and the official cross-check for 2010–11 was partial.

The NBA [changed its playoff seeding rules for 2015–16](https://pr.nba.com/nba-playoff-seeding-changes/). Our target is membership among the six best regular-season conference records, using the applicable standings tiebreak if a tie crosses sixth and seventh. The audited win totals uniquely determine that membership in these seasons. Exact rank within ties requires additional evidence. Validate the season-specific conference mapping and reconcile the complete official records before generating training labels. If an expanded season has an unresolved cutoff tie, leave its labels pending rather than breaking the tie alphabetically or using draft or playoff order.

### Issue #13 · 2013–14 full-season reconciliation

All 30 game-log win totals matched the regular-season records published by [NBA Communications](https://pr.nba.com/nba-draft-2014-order-of-selection/). The release was used to verify records. Conference membership was cross-checked against the [archived final conference tables](https://www.shrpsports.com/nba/stand/2014finalcnf.htm). In the FiveThirtyEight source, `CHA` is the Charlotte Bobcats and `NOP` is the New Orleans Pelicans for this season.

The game log contains 2,460 regular-season team-game rows, 82 per team, with no duplicate team/game keys. The conference cross-check yields 15 teams in each conference. Under the product's regular-season record definition, there are six positive labels per conference:

- **East:** Indiana, Miami, Toronto, Chicago, Washington, Brooklyn. Sixth and seventh are separated by 44 versus 43 wins.
- **West:** San Antonio, Oklahoma City, LA Clippers, Houston, Portland, Golden State. Sixth and seventh are separated by 51 versus 50 wins.

Ties within the top six leave binary membership unchanged. Neither conference requires a sixth-place tiebreak. This verifies 12 positive and 18 negative label assignments for 2013–14. The remaining configured seasons are reconciled below.

### Issue #13 · 2010–11 and 2014–15 reconciliation

Compared all 30 team records and conference assignments in each season to the archived conference tables for [2010–11](https://www.shrpsports.com/nba/stand/2011finalcnf.htm) and [2014–15](https://www.shrpsports.com/nba/stand/2015finalcnf.htm). Cross-checked the 2010–11 records with the [mirrored NBA media guide's year in review](https://www.yumpu.com/en/document/view/4388312/media-guide-nbacom) and the 2014–15 records with [NBA Communications](https://pr.nba.com/2015-nba-draft-ties-order/). Use regular-season records and conference membership to determine the label. Draft draws and historical playoff seeds have different rules.

Both seasons matched all 30 records, with 82 games per team, unique team/game keys, and reciprocal opponent rows in the source. In 2010–11, `NJN` is New Jersey and `NOH` is New Orleans. In 2014–15, `CHO` is Charlotte and `NOP` is New Orleans. Neither conference in either season has a sixth-place boundary tie.

| Season | Conference | Verified top six by membership | Sixth vs. seventh wins |
| --- | --- | --- | --- |
| 2010–11 | East | CHI, MIA, BOS, ORL, ATL, NYK | 42 vs. 41 |
| 2010–11 | West | SAS, LAL, DAL, OKC, DEN, POR | 48 vs. 46 |
| 2014–15 | East | ATL, CLE, CHI, TOR, WAS, MIL | 41 vs. 40 |
| 2014–15 | West | GSW, HOU, LAC, MEM, SAS, POR | 51 vs. 50 |

Across all three configured seasons, this gives 90 reconciled team-seasons with 36 positive and 54 negative labels. These checks establish label membership for the historical development sample. They do not qualify 2014–15 as an untouched final evaluation season. Use the published records for audit references and derive game counts and wins from the documented local source.

## Recent-season source audit

Audited the SportsDataverse releases for ESPN [team box scores](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_team_boxscores), [standings](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_standings), and [schedules](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_schedules) on December 12, 2026. The audit used downloaded CSVs. Reconciliation below compares the published ESPN-derived feeds. Independent NBA standings checks and upstream reuse and redistribution permissions are pending.

Selected regular-season rows, required both team IDs to appear in the season standings, and excluded the NBA Cup finals (ESPN game IDs `401607495`, `401734908`, and `401809839`). The [NBA documents Cup results](https://www.nba.com/news/history-emirates-nba-cup-winners-index) and [explains the Cup final's regular-season treatment](https://www.nba.com/news/starting-5-dec-16-2025). Retained box-score rows had unique team/game keys and reciprocal opponents and scores. The table counts games once each.

| Seasons | Games per season after score recovery | Games per team | Records reconciled per season |
| --- | ---: | ---: | ---: |
| 2016–17, 2017–18 | 1,230 | 82 | 30 of 30 |
| 2018–19 | 1,230 | 82 | 30 of 30 |
| 2019–20 | 1,059 | 64–75 | 30 of 30 |
| 2020–21 | 1,080 | 72 | 30 of 30 |
| 2021–22 through 2025–26 | 1,230 | 82 | 30 of 30 |

The box-score releases omit one game each in 2016–17 and 2017–18. Completed schedule rows supplied the scores for New York 139 at Atlanta 142 (2017-01-29, `400900132`) and Brooklyn 105 at Boston 108 (2017-12-31, `400975285`). Adding those results in memory reconciled all wins and losses. Schedule recovery leaves the two detailed box scores missing. Before using possession or style features, check coverage within the first 20 games and resolve any missing inputs.

Six conferences have a tie across sixth and seventh by exact regular-season win percentage. Verify the applicable standings tiebreak before assigning those labels.

| Season | Conference | Teams at the cutoff |
| --- | --- | --- |
| 2016–17 | East | Indiana and Milwaukee |
| 2017–18 | East | Miami and Milwaukee |
| 2018–19 | East | Brooklyn and Orlando |
| 2020–21 | West | Dallas and LA Lakers |
| 2023–24 | East | Indiana and Orlando |
| 2023–24 | West | New Orleans and Phoenix |

Eight 82-game seasons are candidates for the current final-wins scope. Keep both shortened seasons outside that scope unless the product contract and evaluation define how to handle schedule length. Select whole-season development and final evaluation boundaries before running expanded experiments. This audit reconciled source records and did not run model evaluation.

### Conference tier label audit

For the three-tier classification target, rank teams within each conference by exact final regular-season win percentage, then by exact average scoring margin for equal records. Compute margin as (points scored minus points allowed) divided by games played. Positions 1–5 are top tier, 6–10 middle tier, and 11–15 bottom tier. These are project-defined performance tiers. Final records and scoring margins are used for labels only. Game-20 features must be calculated from the first 20 completed games.

The downloaded standings contained all inputs for the ten audited seasons. Four fifth/sixth ties in the eight full-length seasons were resolved by average scoring margin. There were two more fifth/sixth ties in the shortened seasons. No conference had a tenth/eleventh win-percentage tie, and no cutoff pair was tied on both criteria. If a future season has a tie on both criteria at a tier boundary, require an explicit policy before assigning those labels.

### Game-20 offensive style profiles

The style configuration uses the audited ESPN box scores and reads standings
team IDs to identify eligible NBA teams. It derives no season-end outcome
columns. The six development seasons yielded 3,600 eligible first-20 team-game
rows and 180 complete team-season profiles. Three-point attempt share,
free-throw attempt rate, and assists per made field goal use ratios of summed
counts. Offensive rebounds per game uses the sum divided by 20.

The two audited score recoveries occur after the affected teams' cutoffs.
Missing box counts inside a game-20 window cause profile construction to fail.
Pace is deferred pending verification of possession fields. In the audited
development data, the source's play-by-play possession fields contain missing
values and unexpectedly small counts.
